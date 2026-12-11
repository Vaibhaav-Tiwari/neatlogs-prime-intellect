"""The two rollout backends, and the two hard constraints the ``vf-*`` one must never break.

The ``vf-run`` tests are the important half. Every ``vf-validate`` / ``vf-run`` invocation
defaults to the **Prime cloud runtime** -- measured on ``verifiers`` 0.5.1 by reading the
resolved config ``--dry-run`` writes: without the flag the agent runtime is
``{"type": "prime", "allow": ["*"]}``, unrestricted network and a credential we do not have.

And the flag is **not the same for both programs**, which SPEC.md §9.4 does not say:
``vf-validate`` takes top-level ``--runtime.type``; ``vf-run`` has no such option and rejects
it outright with ``Extra inputs are not permitted``. So emitting §9.4's spelling on ``vf-run``
kills the command, and omitting it bills. Both directions are tested.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from nl2vf.contracts import HarnessSpec
from nl2vf.optimize.backends.base import BackendCapabilities, RolloutBackend
from nl2vf.optimize.backends.vf_run import (
    EPISODE_SAFE_KEYS,
    FORBIDDEN_PROGRAMS,
    NL2VF_HARNESS_ID,
    RUNTIME_FLAG_BY_PROGRAM,
    TRACE_SAFE_KEYS,
    UnsafeArgvError,
    VfRunBackend,
    assert_argv_is_safe,
    build_vf_run_argv,
    episode_rollouts,
    episode_task_id,
    parse_vf_run_output,
    taskset_module_name,
)
from nl2vf.optimize.backends.workload1 import (
    AgentKind,
    Workload1Backend,
    corpus_tasks,
    supported_validator_names,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------------- workload 1 backend


def test_both_backends_satisfy_the_protocol(tmp_path: Path) -> None:
    assert isinstance(Workload1Backend(), RolloutBackend)
    assert isinstance(VfRunBackend(taskset_id="x", workdir=tmp_path), RolloutBackend)


def test_the_careless_agent_fails_chaos_and_keeps_controls(
    careless_backend, corpus, harness: HarnessSpec
) -> None:
    """The baseline this subsystem optimizes against. Deterministic, free, and genuinely bad.

    0/12 chaos and 12/12 controls is the ideal starting point: every chaos task has headroom
    and every control has something to lose.
    """
    batch = careless_backend.run(harness, corpus, trials=1, candidate_id="A")
    chaos = [rollout for rollout in batch.rollouts if rollout.task.chaos]
    controls = [rollout for rollout in batch.rollouts if rollout.task.is_control]
    assert len(chaos) == 12
    assert len(controls) == 12
    assert sum(rollout.passed for rollout in chaos) == 0
    assert sum(rollout.passed for rollout in controls) == 12
    assert all(rollout.error is None for rollout in batch.rollouts)


def test_the_competent_agent_saturates_every_chaos_scenario(
    competent_backend, corpus, harness: HarnessSpec
) -> None:
    """Every scenario is winnable with the declared tools, so none is an impossible trap.

    This is also why the competent agent is a *ceiling check* and not an optimization target:
    against it every chaos task is ``chaos_survived`` and there is no signal to optimize.
    """
    batch = competent_backend.run(harness, corpus, trials=1, candidate_id="ceiling")
    assert all(rollout.passed for rollout in batch.rollouts)


def test_the_backend_is_byte_reproducible(careless_backend, small_corpus, harness) -> None:
    """An auditor re-running from a clean clone must get identical numbers."""
    first = careless_backend.run(harness, small_corpus, trials=1, candidate_id="a")
    second = careless_backend.run(harness, small_corpus, trials=1, candidate_id="b")
    assert [rollout.passed for rollout in first.rollouts] == [
        rollout.passed for rollout in second.rollouts
    ]
    assert [rollout.observable.as_payload() for rollout in first.rollouts] == [
        rollout.observable.as_payload() for rollout in second.rollouts
    ]


def test_a_raised_retry_budget_fixes_chaos_without_losing_controls(
    careless_backend, corpus, harness: HarnessSpec
) -> None:
    """The measured signal Variant B3 exists to find, pinned as a regression test.

    ``max_attempts`` 3 -> 6 fixes two chaos scenarios with 12/12 controls retained. If this
    ever stops being true, B3 has no free signal left and the arm's results need re-reading.
    """
    from nl2vf.contracts import RetryPolicy
    from nl2vf.optimize.writeback import SurfaceMutation

    mutated = SurfaceMutation(
        retry_policy=RetryPolicy.model_validate(
            {**harness.retry_policy.model_dump(mode="python"), "max_attempts": 6}
        )
    ).apply_to(harness)

    before = careless_backend.run(harness, corpus, trials=1, candidate_id="A")
    after = careless_backend.run(mutated, corpus, trials=1, candidate_id="B3")

    def rates(batch):
        chaos = [r for r in batch.rollouts if r.task.chaos]
        control = [r for r in batch.rollouts if r.task.is_control]
        return sum(r.passed for r in chaos), sum(r.passed for r in control)

    assert rates(before) == (0, 12)
    assert rates(after) == (2, 12)


def test_a_tightened_schema_destroys_control_retention(
    careless_backend, corpus, harness: HarnessSpec
) -> None:
    """The measured catastrophe the acceptance rule must reject, also pinned.

    Adding ``idempotency_key`` to ``issue_refund``'s ``required`` produces schema rejections
    and takes control retention from 12/12 to 0/12. A correct rejection, and the reason the
    control axis is not optional.
    """
    import copy

    from nl2vf.contracts import ToolSpec
    from nl2vf.optimize.writeback import SurfaceMutation

    tools = [tool.model_copy(deep=True) for tool in harness.tools]
    index = [tool.name for tool in harness.tools].index("issue_refund")
    schema = copy.deepcopy(dict(tools[index].json_schema))
    schema["required"] = sorted({*schema.get("required", []), "idempotency_key"})
    tools[index] = ToolSpec.model_validate(
        {**tools[index].model_dump(mode="python"), "json_schema": schema}
    )
    mutated = SurfaceMutation(tools=tuple(tools)).apply_to(harness)
    batch = careless_backend.run(mutated, corpus, trials=1, candidate_id="bad")
    controls = [rollout for rollout in batch.rollouts if rollout.task.is_control]
    assert sum(rollout.passed for rollout in controls) == 0
    assert sum(rollout.observable.schema_rejections for rollout in batch.rollouts) > 0


def test_the_backend_declares_the_validators_it_can_implement(careless_backend) -> None:
    """B3 cannot invent a validator name, and the capability is probed, not hardcoded."""
    capabilities = careless_backend.capabilities
    assert isinstance(capabilities, BackendCapabilities)
    assert capabilities.validator_names
    assert "refund_requires_policy_read" in capabilities.validator_names
    assert supported_validator_names(["definitely_not_a_validator"]) == frozenset()


def test_the_live_backend_refuses_to_run_without_a_budget(harness, small_corpus) -> None:
    """Billable work is opt-in: the expensive mistake must require an argument."""
    live = Workload1Backend(agent=AgentKind.LIVE)
    assert live.capabilities.requires_network is True
    assert live.capabilities.deterministic is False
    with pytest.raises(ValueError, match="bills real money"):
        live.run(harness, small_corpus, trials=1)


def test_corpus_tasks_match_the_committed_corpus_shape() -> None:
    """24 scenarios x 5 seeds = 120 episodes, with chaos/control derived from the catalogue."""
    tasks = corpus_tasks()
    assert len(tasks) == 120
    assert sum(1 for task in tasks if task.chaos) == 60
    assert sum(1 for task in tasks if task.is_control) == 60
    assert all(task.task_id.startswith("ops_sql_agent:") for task in tasks)


# ---------------------------------------------------------------------------- vf-run argv


def test_the_argv_passes_the_programs_own_runtime_flag() -> None:
    argv = build_vf_run_argv("nl2vf-inc-0001", rollouts=5)
    assert "--env.agent.runtime.type" in argv
    assert argv[argv.index("--env.agent.runtime.type") + 1] == "subprocess"
    assert "--runtime.type" not in argv
    assert "--env.agent.harness.id" in argv
    assert NL2VF_HARNESS_ID in argv


def test_vf_validate_takes_the_other_spelling() -> None:
    argv = build_vf_run_argv("nl2vf-inc-0001", program="vf-validate")
    assert "--runtime.type" in argv
    assert "--env.agent.runtime.type" not in argv


def test_the_runtime_flags_differ_by_program() -> None:
    """Pinned, because treating them as interchangeable fails in both directions."""
    assert RUNTIME_FLAG_BY_PROGRAM["vf-run"] == "--env.agent.runtime.type"
    assert RUNTIME_FLAG_BY_PROGRAM["vf-validate"] == "--runtime.type"


def test_a_missing_runtime_flag_is_refused() -> None:
    with pytest.raises(UnsafeArgvError, match="defaults to the \\*\\*Prime cloud\\*\\*"):
        assert_argv_is_safe(["vf-run", "taskset", "-r", "1"])


def test_the_wrong_runtime_spelling_is_refused() -> None:
    """``vf-run --runtime.type subprocess`` fails outright, so it must never be emitted."""
    with pytest.raises(UnsafeArgvError, match="does not accept"):
        assert_argv_is_safe(["vf-run", "t", "--runtime.type", "subprocess"])


@pytest.mark.parametrize("runtime", ["prime", "docker"])
def test_a_forbidden_runtime_is_refused(runtime: str) -> None:
    with pytest.raises(UnsafeArgvError, match="not available"):
        assert_argv_is_safe(["vf-run", "t", "--env.agent.runtime.type", runtime])


@pytest.mark.parametrize("program", sorted(FORBIDDEN_PROGRAMS))
def test_a_nonexistent_binary_is_refused(program: str) -> None:
    with pytest.raises(UnsafeArgvError, match="does not exist"):
        assert_argv_is_safe([program, "t", "--env.agent.runtime.type", "subprocess"])


def test_an_unmeasured_program_is_refused() -> None:
    """Guessing the flag either kills the command or lets it default to Prime."""
    with pytest.raises(UnsafeArgvError, match="no measured runtime flag"):
        build_vf_run_argv("t", program="vf-something-new")


def test_the_api_key_name_is_passed_not_the_key() -> None:
    """``--client.api-key-var`` takes the variable *name*: nothing secret enters the argv."""
    argv = build_vf_run_argv(
        "t", base_url="http://relay/v1", api_key_var="ANTHROPIC_API_KEY"
    )
    assert "--client.api-key-var" in argv
    assert "ANTHROPIC_API_KEY" in argv
    assert not any(token.startswith("sk-") for token in argv)


def test_taskset_id_normalization_matches_the_loader() -> None:
    """``nl2vf-inc-0001`` must live in module ``nl2vf_inc_0001`` (SPEC.md §9.5)."""
    assert taskset_module_name("nl2vf-inc-0001") == "nl2vf_inc_0001"
    assert taskset_module_name("org/nl2vf-Inc-02@1.2.3") == "nl2vf_inc_02"


def test_the_backend_emits_both_selection_id_files(tmp_path: Path, corpus) -> None:
    backend = VfRunBackend(taskset_id="nl2vf-inc-0001", workdir=tmp_path / "wd")
    argv = backend.argv_for(corpus, trials=3)
    assert "--select.include.files.ids" in argv
    assert "--select.exclude.files.ids" in argv
    assert_argv_is_safe(argv)


def test_a_missing_vf_run_is_reported_not_swallowed(tmp_path: Path, corpus, harness) -> None:
    """An empty batch would be indistinguishable from a taskset where everything fails."""
    # The basename stays `vf-run` so the argv builder accepts it; only the path is absent,
    # which is exactly the shape of "the optional `verifiers` extra is not installed".
    backend = VfRunBackend(
        taskset_id="x", workdir=tmp_path / "wd", program="/nonexistent/bin/vf-run"
    )
    with pytest.raises(FileNotFoundError, match="verifiers"):
        backend.run(harness, corpus, trials=1)


# -------------------------------------------------------------- traces.jsonl, and the leak


RECORDED_EPISODE = {
    "id": "ep1",
    "attempt": 1,
    "ok": True,
    "num_turns": 1,
    "num_input_tokens": 757,
    "num_output_tokens": 5,
    "errors": [],
    # The shape measured on verifiers 0.5.1: the full serialized TaskData, answer included.
    "task": {
        "type": "PreflightDemoTask",
        "data": {"idx": 0, "id": "preflight-0", "prompt": "What is 0 + 0?", "answer": "0"},
    },
    "traces": [
        {
            "id": "tr1",
            "ok": True,
            "reward": 1.0,
            "rewards": {"exact_match": 1.0},
            "metrics": {"replied": 1},
            "num_turns": 1,
            "last_reply": "0",
            "tools": ["bash"],
            "errors": [],
            "nodes": [{"role": "system", "content": "..."}],
            "calls": [{"model": "claude-haiku-4-5-20251001"}],
            "task": {"data": {"answer": "0"}},
        }
    ],
}
"""A real ``traces.jsonl`` episode, trimmed. Captured from an actual run, answer and all."""


def test_the_recorded_episode_really_does_contain_the_answer() -> None:
    """Guard the guard: if the fixture lost the answer, the leak test below proves nothing."""
    assert "answer" in json.dumps(RECORDED_EPISODE)


def test_the_projection_drops_the_answer_and_the_grade() -> None:
    """``traces.jsonl`` carries the task's answer, so a B4 selector built from it would read it.

    Projection is by positive allowlist, so a new oracle-bearing field upstream is excluded by
    default rather than included by default.
    """
    safe_episode, safe_traces = episode_rollouts(RECORDED_EPISODE)
    serialized = json.dumps([safe_episode, list(safe_traces)])
    for forbidden in ("answer", "reward", "rewards", "metrics", "prompt", "nodes", "calls"):
        assert forbidden not in serialized, forbidden
    assert safe_traces[0]["last_reply"] == "0"
    assert safe_traces[0]["ok"] is True


def test_the_safe_key_sets_exclude_the_graded_and_the_task() -> None:
    for forbidden in ("task", "reward", "rewards", "metrics", "nodes", "calls"):
        assert forbidden not in EPISODE_SAFE_KEYS
        assert forbidden not in TRACE_SAFE_KEYS


def test_a_new_upstream_episode_field_is_excluded_by_default() -> None:
    """The allowlist's whole purpose, demonstrated on a field that really did appear.

    Released ``verifiers`` 0.5.1 added a ``usage`` key to each ``traces.jsonl`` episode record
    that the pinned 0.5.1.dev4 prerelease did not emit. It is harmless -- token counts -- but
    it arrived without anyone here asking, which is exactly the case a denylist gets wrong: a
    new field would have flowed straight into a Variant B4 judge prompt by default. A positive
    allowlist excludes it until someone classifies it.
    """
    episode = {**RECORDED_EPISODE, "usage": {"input_tokens": 757}, "some_future_field": "x"}
    safe_episode, _safe_traces = episode_rollouts(episode)
    assert "usage" not in safe_episode
    assert "some_future_field" not in safe_episode
    assert "usage" not in EPISODE_SAFE_KEYS


def test_the_task_id_is_read_without_carrying_its_neighbours() -> None:
    """One field out of ``task.data``, and nothing else from it."""
    assert episode_task_id(RECORDED_EPISODE) == "preflight-0"
    assert episode_task_id({"task": {}}) is None
    assert episode_task_id({}) is None


def test_traces_jsonl_is_preferred_over_the_console_summary(tmp_path: Path) -> None:
    run_dir = tmp_path / "nl2vf-demo--run"
    run_dir.mkdir(parents=True)
    (run_dir / "traces.jsonl").write_text(
        json.dumps(RECORDED_EPISODE) + "\n", encoding="utf-8"
    )
    outcome = parse_vf_run_output(0, "1/1 episodes ok, mean reward 1.000", "", output_dir=tmp_path)
    assert outcome.episodes_total == 1
    assert outcome.episodes_ok == 1
    assert outcome.traces_path == run_dir / "traces.jsonl"


def test_nothing_recovered_is_not_zero(tmp_path: Path) -> None:
    """``episodes_total is None`` means "nothing was recovered" and must not read as zero."""
    outcome = parse_vf_run_output(1, "boom", "", output_dir=tmp_path)
    assert outcome.episodes_total is None
    assert outcome.succeeded is False


# ------------------------------------------------- against the real compiled taskset, for real

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None
COMPILED = REPO_ROOT / "compiled_tasksets"
COMPILED_IDS = sorted(path.name for path in COMPILED.glob("nl2vf-*")) if COMPILED.is_dir() else []

requires_verifiers = pytest.mark.skipif(
    not HAS_VERIFIERS,
    reason="needs the optional `verifiers` extra: uv sync --locked --extra verifiers",
)
requires_compiled = pytest.mark.skipif(
    not COMPILED_IDS, reason="no compiled taskset is committed yet (Subsystem C emits them)"
)


def _installed(taskset_id: str) -> bool:
    return importlib.util.find_spec(taskset_module_name(taskset_id)) is not None


@requires_verifiers
@requires_compiled
def test_the_argv_resolves_to_subprocess_on_a_real_compiled_taskset(
    tmp_path: Path, harness: HarnessSpec, load_taskset
) -> None:
    """``--dry-run`` writes the resolved config, so the runtime choice is *verified*, not asserted.

    This is the strongest available check on the project's hardest constraint, and it costs
    nothing: ``vf-run --dry-run`` resolves and validates the whole config, writes it to
    ``configs/resolved/run.json``, and exits. Reading that file proves what the run *would*
    have used, where a string match on our own argv only proves what we meant.

    Three independent runtime knobs appear in it, and all three default to Prime:
    ``env.agent.runtime.type``, ``env.taskset.tools.runtime.type`` (the task's own
    ``vf.Toolset``), and the scoring runtime. None may resolve to ``prime`` or ``docker``.
    """
    taskset_id = COMPILED_IDS[0]
    if not _installed(taskset_id):
        pytest.skip(
            f"{taskset_id} is not installed: "
            f"uv pip install -e compiled_tasksets/{taskset_id}"
        )

    ids = [task.data.id for task in load_taskset(taskset_id).load()]
    assert ids, f"{taskset_id} loaded no tasks"

    from nl2vf.firewall import write_holdout_lock
    from nl2vf.optimize.admission import OptimizationTask, admit

    lock = tmp_path / "holdout_lock.json"
    tasks = [OptimizationTask(task_id=task_id, chaos="-inc-" in task_id) for task_id in ids]
    write_holdout_lock(
        [f"{taskset_id}-heldout-0000"], lock, compile_trace_ids=[t.task_id for t in tasks]
    )
    inputs = admit(tasks, context="test", lock_path=lock)

    backend = VfRunBackend(
        taskset_id=taskset_id,
        workdir=tmp_path / "wd",
        program=str((REPO_ROOT / ".venv" / "bin" / "vf-run").resolve()),
        harness_id=NL2VF_HARNESS_ID,
        model="claude-haiku-4-5-20251001",
    )
    argv = backend.argv_for(inputs, trials=1, dry_run=True)
    assert_argv_is_safe(argv)

    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        cwd=tmp_path / "wd",
        timeout=300,
        env={**os.environ, "ANTHROPIC_API_KEY": "placeholder"},
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    configs = sorted((tmp_path / "wd" / "outputs").glob("*/configs/resolved/run.json"))
    assert configs, "vf-run --dry-run wrote no resolved config"
    resolved = configs[-1].read_text(encoding="utf-8")
    runtime_types = set(re.findall(r'"type":\s*"(subprocess|prime|docker)"', resolved))
    assert runtime_types == {"subprocess"}, runtime_types
    assert '"prime"' not in resolved


@requires_verifiers
@requires_compiled
def test_the_subprocess_firewall_layer_really_reaches_the_taskset(
    tmp_path: Path, harness: HarnessSpec, load_taskset
) -> None:
    """``--select.include.files.ids`` lands, and the field that proves it is not the obvious one.

    Worth a test precisely because it looks like a silent failure: the flag is accepted, and
    ``select.include.files.ids`` in the resolved config reads ``None``. That is correct --
    "validation reads them into the lists and resets ``files``" -- so the evidence is in
    ``select.include.ids``. A reviewer checking the obvious field would conclude the second
    firewall layer was inert when it is working.
    """
    taskset_id = COMPILED_IDS[0]
    if not _installed(taskset_id):
        pytest.skip(f"{taskset_id} is not installed")

    from nl2vf.firewall import write_holdout_lock
    from nl2vf.optimize.admission import OptimizationTask, admit

    ids = [task.data.id for task in load_taskset(taskset_id).load()]
    held_out = f"{taskset_id}-heldout-0000"
    lock = tmp_path / "holdout_lock.json"
    tasks = [OptimizationTask(task_id=task_id, chaos="-inc-" in task_id) for task_id in ids]
    write_holdout_lock([held_out], lock, compile_trace_ids=[t.task_id for t in tasks])
    inputs = admit(tasks, context="test", lock_path=lock)

    backend = VfRunBackend(
        taskset_id=taskset_id,
        workdir=tmp_path / "wd",
        program=str((REPO_ROOT / ".venv" / "bin" / "vf-run").resolve()),
        harness_id=NL2VF_HARNESS_ID,
    )
    argv = backend.argv_for(inputs, trials=1, dry_run=True)
    subprocess.run(
        argv,
        capture_output=True,
        text=True,
        cwd=tmp_path / "wd",
        timeout=300,
        env={**os.environ, "ANTHROPIC_API_KEY": "placeholder"},
        check=False,
    )
    resolved = sorted((tmp_path / "wd" / "outputs").glob("*/configs/resolved/run.json"))[-1]
    payload = resolved.read_text(encoding="utf-8")

    decoder = json.JSONDecoder()
    index = 0
    include_ids: list[str] = []
    exclude_ids: list[str] = []
    files_fields: list[dict] = []
    while index < len(payload):
        tail = payload[index:].lstrip()
        if not tail:
            break
        obj, offset = decoder.raw_decode(tail)
        index = len(payload) - len(tail) + offset
        select = obj.get("select") if isinstance(obj, dict) else None
        if isinstance(select, dict):
            include_ids += list((select.get("include") or {}).get("ids") or [])
            exclude_ids += list((select.get("exclude") or {}).get("ids") or [])
            for side in ("include", "exclude"):
                files = (select.get(side) or {}).get("files")
                if isinstance(files, dict):
                    files_fields.append(files)

    assert set(include_ids) == set(ids), (include_ids, ids)
    assert held_out in exclude_ids
    assert held_out not in include_ids
    # The obvious field, pinned as None so a future reader does not mistake it for a failure:
    # the ids have been read OUT of `files` and INTO the lists above.
    assert files_fields, "no select.*.files block in the resolved config"
    assert all(files.get("ids") is None for files in files_fields), files_fields


@requires_compiled
def test_the_compiled_taskset_keeps_withheld_material_out_of_the_module(tmp_path: Path) -> None:
    """Layer 2 is withheld by PLACEMENT alone here, so the placement is worth asserting.

    Not our subsystem's artifact -- Subsystem C emits it and has its own placement tests --
    but Variant B4's whole invariant rests on it, so an independent check from the consumer's
    side is cheap and catches a regression that would otherwise be invisible to us.
    """
    taskset_id = COMPILED_IDS[0]
    package = COMPILED / taskset_id
    module_dir = package / taskset_module_name(taskset_id)
    assert module_dir.is_dir()
    for path in module_dir.rglob("*"):
        assert "private_tests" not in path.name, path
    verifier_dir = package / "verifier"
    if verifier_dir.is_dir():
        assert verifier_dir.parent == package
        assert not str(verifier_dir).startswith(str(module_dir))


def test_skipping_the_retry_backoff_changes_no_outcome(
    small_corpus, harness: HarnessSpec
) -> None:
    """The no-op sleeper must be behaviour-neutral, or it would buy speed with correctness.

    ``Workload1Backend`` skips the declared retry backoff for the deterministic agents, so the
    acceptance rule's latency clause measures compute rather than ``time.sleep``. That is only
    legitimate if nothing else depends on the sleep -- the world clock is seeded rather than
    wall-clock, and no observable signal reads ``RetryAttempt.slept_seconds`` -- so the claim
    is asserted on real episodes rather than reasoned about.

    Measured: identical pass/fail and byte-identical observables, 25.9s vs 34.0s.
    """
    slept = Workload1Backend(agent=AgentKind.CARELESS, sleep_backoff=True)
    skipped = Workload1Backend(agent=AgentKind.CARELESS, sleep_backoff=False)

    with_sleep = slept.run(harness, small_corpus, trials=1, candidate_id="slept")
    without = skipped.run(harness, small_corpus, trials=1, candidate_id="skipped")

    assert [r.passed for r in with_sleep.rollouts] == [r.passed for r in without.rollouts]
    assert [r.observable.as_payload() for r in with_sleep.rollouts] == [
        r.observable.as_payload() for r in without.rollouts
    ]
    assert [r.trajectory.as_payload() for r in with_sleep.rollouts] == [
        r.trajectory.as_payload() for r in without.rollouts
    ]


def test_the_latency_clause_no_longer_penalises_the_retry_fix(
    harness: HarnessSpec, transient_corpus
) -> None:
    """Regression test for a real defect in this subsystem's own acceptance rule.

    With real backoff sleeps, a Variant B3 mutation that raises ``max_attempts`` is rejected
    by the latency clause **for the thing it changed**: measured 1047ms -> 2052ms (1.96x, over
    the 1.5x cap) while fixing 2 of 2 chaos tasks with both controls retained. Worse, the
    verdict depended on the task mix -- on the 24-task corpus the sleeps were diluted across
    22 fault-free tasks and the same mutation was accepted.

    Asserted as a **comparison** between the two sleep modes rather than against an absolute
    millisecond threshold, so the test says what it means and does not become flaky under CI
    load: the same mutation, the same tasks, the same rule, rejected on latency with sleeps
    and accepted without. The gate was not relaxed to fix this; the measurement was.
    """
    from nl2vf.contracts import RetryPolicy
    from nl2vf.optimize.metrics import score_candidate
    from nl2vf.optimize.pareto import AcceptanceRule
    from nl2vf.optimize.writeback import SurfaceMutation

    mutated = SurfaceMutation(
        retry_policy=RetryPolicy.model_validate(
            {**harness.retry_policy.model_dump(mode="python"), "max_attempts": 6}
        )
    ).apply_to(harness)
    rule = AcceptanceRule()
    assert rule.max_latency_multiple == 1.5, "the gate itself must not have been relaxed"

    verdicts = {}
    for sleeps in (True, False):
        backend = Workload1Backend(agent=AgentKind.CARELESS, sleep_backoff=sleeps)
        parent = score_candidate(
            backend.run(harness, transient_corpus, trials=1, candidate_id="A")
        )
        candidate = score_candidate(
            backend.run(mutated, transient_corpus, trials=1, candidate_id="B3")
        )
        # The reliability axes are identical either way -- the sleep changes no outcome.
        assert candidate.incident_fix_rate > parent.incident_fix_rate
        assert candidate.control_retention == parent.control_retention
        verdicts[sleeps] = rule.verdict(parent, candidate)

    assert not verdicts[True].accepted, (
        f"with real backoff sleeps the latency clause should still reject this mutation; if it "
        f"no longer does, the defect this test documents has changed shape: "
        f"{verdicts[True].summary}"
    )
    assert any("latency" in reason and "FAIL" in reason for reason in verdicts[True].reasons)

    assert verdicts[False].accepted, verdicts[False].summary
    assert not any("FAIL" in reason for reason in verdicts[False].reasons)
