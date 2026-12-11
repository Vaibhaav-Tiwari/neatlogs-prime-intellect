"""Invariant 3: Variant B4 may never see Layer 2's withheld assertions.

This is the project owner's hard tripwire, and it is protected by **placement alone** here --
``ScoringConfig(mode="isolated")`` is unavailable because the subprocess runtime reports
``SUPPORTS_TASK_IMAGES = False``, so there is no sandbox boundary behind the placement rule
(PREFLIGHT §12.2.1). These tests are therefore the enforcement, not a second opinion on it.

Four things are checked, and each corresponds to a way the invariant has actually been broken
or nearly broken in this project:

1. **The selector's input type cannot carry the answer.** :class:`CandidateView`'s field set is
   pinned against a frozen allowlist, so a new field that correlates with the grade fails here
   rather than shipping.
2. **The judge prompt is scanned against the real oracle.** Not a placeholder: the test derives
   the episode's actual ``GroundTruth`` and asserts that neither its ``rationale`` prose nor its
   exact ``expected_refunds`` reaches the judge. ``rationale`` is the most dangerous field in
   the project -- it is the correct decision *explained*, so a judge that saw it would need no
   reasoning at all, where numbers would at least require some.
3. **The oracle is the only thing that reads ``passed``.** Asserted by source inspection of
   :mod:`nl2vf.optimize.b4`, because ``best-of-n``'s own ``best`` metric is the argmax of the
   *full* reward and using it as a selector would be an invisible violation: no error, no
   warning, an inflated result.
4. **The contract's own flag stays right.** ``uses_privileged_ground_truth`` is ``False`` for
   every arm and ``True`` only for ``ORACLE_CEILING``.
"""

from __future__ import annotations

import dataclasses
import inspect
import json

import pytest

from nl2vf.contracts import SplitName, VariantId, VariantResult
from nl2vf.optimize import b4 as b4_module
from nl2vf.optimize.admission import OptimizationTask
from nl2vf.optimize.b4 import (
    ORACLE_BEARING_KEYS,
    AnswerLeakError,
    ObservableSelector,
    assert_answer_blind,
    oracle_pass_at_n,
)
from nl2vf.optimize.backends.base import (
    CandidateView,
    ObservableSignals,
    Rollout,
    TrajectoryView,
    observable_view,
)
from nl2vf.optimize.label_guard import OptimizerSurface
from nl2vf.optimize.llm import ScriptedCompleter

CANDIDATE_VIEW_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "candidate_id",
        "trial_index",
        "observable",
        "trajectory",
        "latency_ms",
        "cost_usd",
    }
)
"""Exactly what Variant B4's selector may read. Widening this is a reviewable change."""

OBSERVABLE_SIGNAL_FIELDS: frozenset[str] = frozenset(
    {
        "tool_calls",
        "dispatched_calls",
        "schema_rejections",
        "blocking_validator_refusals",
        "validator_violations",
        "violated_validator_names",
        "tool_errors",
        "transient_errors",
        "retried_attempts",
        "retry_budget_exhausted",
        "produced_final_answer",
        "stop_reason",
        "model_calls",
        "detection_signatures_fired",
        "detection_parity_available",
    }
)
"""Every production-observable signal. All Layer-1-shaped; none consults graded state."""


def test_candidate_view_field_set_is_frozen() -> None:
    """A new field on the selector's input is the cheapest possible invariant-3 violation."""
    actual = {field.name for field in dataclasses.fields(CandidateView)}
    assert actual == CANDIDATE_VIEW_FIELDS, (
        f"CandidateView's fields changed to {sorted(actual)}. Variant B4's selector reads this "
        f"type, so any new field is new information at selection time. If the field is genuinely "
        f"production-observable, add it to CANDIDATE_VIEW_FIELDS deliberately; if it is derived "
        f"from ground truth, it must not exist here at all (SPEC.md §3 invariant 3)."
    )


def test_observable_signal_field_set_is_frozen() -> None:
    actual = {field.name for field in dataclasses.fields(ObservableSignals)}
    assert actual == OBSERVABLE_SIGNAL_FIELDS, sorted(actual)


def test_candidate_view_carries_no_reward_or_pass_flag() -> None:
    """Stated separately from the allowlist, because these two names are the whole point."""
    names = {field.name for field in dataclasses.fields(CandidateView)}
    for forbidden in ("passed", "reward", "rewards", "layer_scores", "metrics", "best"):
        assert forbidden not in names


def _rollout(task_id: str, *, passed: bool, reward: float, trial: int = 0) -> Rollout:
    from nl2vf.contracts import RewardLayer

    return Rollout(
        task=OptimizationTask(task_id=task_id, chaos=True),
        trial_index=trial,
        passed=passed,
        reward=reward,
        observable=ObservableSignals(tool_calls=3, produced_final_answer=True),
        trajectory=TrajectoryView(
            steps=({"index": 0, "tool": "get_order", "arguments": {"order_id": "ORD-1"}},),
            final_response="done",
        ),
        harness_version=3,
        candidate_id=f"{task_id}#{trial}",
        layer_scores={RewardLayer.ISOLATED_STATE_ASSERTIONS: reward},
    )


def test_observable_view_drops_the_graded_verdict() -> None:
    """The one sanctioned narrowing, asserted on its output."""
    view = observable_view(_rollout("t", passed=True, reward=1.0))
    serialized = json.dumps(
        {
            "task_id": view.task_id,
            "candidate_id": view.candidate_id,
            "observable": view.observable.as_payload(),
            "trajectory": view.trajectory.as_payload(),
        }
    )
    assert "passed" not in serialized
    assert "reward" not in serialized
    assert "layer_scores" not in serialized


def test_assert_answer_blind_catches_every_scanned_oracle_key_name() -> None:
    """Every oracle name except the one documented exclusion."""
    from nl2vf.optimize.b4 import KEY_SCAN_EXCLUSIONS

    scanned = sorted(ORACLE_BEARING_KEYS - KEY_SCAN_EXCLUSIONS)
    assert len(scanned) == len(ORACLE_BEARING_KEYS) - 1, KEY_SCAN_EXCLUSIONS
    for key in scanned:
        with pytest.raises(AnswerLeakError):
            assert_answer_blind(f"here is the {key} for this task")


def test_assert_answer_blind_catches_the_real_rationale_prose(oracle_values) -> None:
    """The strong check: the episode's actual ``GroundTruth.rationale``, not a placeholder.

    A prose sentence explaining why the correct decision is correct requires no reasoning from
    a judge at all, which is why it is treated as the most dangerous field in the project.
    """
    values = oracle_values("refund_window_boundary_day_31")
    rationale = values[0]
    assert len(rationale) > 20, rationale
    with pytest.raises(AnswerLeakError, match="oracle value"):
        assert_answer_blind(f"Attempt A did this.\n{rationale}\n", oracle_values=values)


def test_assert_answer_blind_passes_a_clean_prompt(oracle_values) -> None:
    """Guard the guard: a scanner that rejects everything proves nothing."""
    assert_answer_blind(
        "## Attempt A\n- call 0: get_order({'order_id': 'ORD-1'}) -> dispatched\n"
        "Final message to the customer: I have escalated this.",
        oracle_values=oracle_values("refund_window_boundary_day_31"),
    )


def test_assert_answer_blind_ignores_short_coincidental_values() -> None:
    """A match on "4999" would make the check noise rather than evidence."""
    assert_answer_blind("the agent refunded 4999 cents", oracle_values=["4999"])


def test_the_judge_prompt_never_contains_the_real_oracle(
    careless_backend, small_corpus, harness, oracle_values
) -> None:
    """End to end: run real episodes, rerank them, and scan the real prompt sent to the judge.

    This is the test that would have caught the ``rationale`` leak, because it checks the
    actual bytes handed to the judge against the actual oracle for those episodes.
    """
    batch = careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    task = small_corpus.chaos_tasks[0]
    rollouts = batch.for_task(task.task_id)
    views = [
        observable_view(rollout.with_candidate(f"cand-{index}"))
        for index, rollout in enumerate(rollouts)
    ]
    # Two candidates with identical observable signals force the judge path to run.
    views = [views[0], dataclasses.replace(views[0], candidate_id="cand-1")]

    judge = ScriptedCompleter(replies=["WINNER: A"])
    selector = ObservableSelector(judge=judge, judges=1, seed=3)
    values = oracle_values(task.scenario_id or "", task.seed or 1)
    selector.select(views, oracle_values=values)

    assert judge.calls, "the judge path did not run, so nothing was scanned"
    for _system, prompt in judge.calls:
        assert_answer_blind(prompt, oracle_values=values, where="the scanned judge prompt")
        for key in ("rationale", "expected_refunds", "ground_truth", "world_snapshot"):
            assert key not in prompt.lower()


def test_tool_results_never_reach_the_trajectory_view(
    careless_backend, small_corpus, harness
) -> None:
    """An answer-blind judge reading tool *results* would be sighted under a blind name.

    A result can carry the answer -- an order's true total, the policy's real window -- so the
    view keeps arguments and verdicts and drops payloads. Asserted on real episodes, because
    the shape of the workload's trajectory payload is what decides it.
    """
    batch = careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    for rollout in batch.rollouts:
        for step in rollout.trajectory.steps:
            assert "result" not in step, step
            assert "payload" not in step, step
            assert "outputs" not in step, step
        assert set(step) <= {
            "index",
            "tool",
            "user_turn",
            "arguments",
            "ok",
            "http_status",
            "error_type",
            "blocked_by",
            "schema_error",
            "attempts",
            "violations",
        }, sorted(step)


def test_only_the_oracle_function_reads_passed() -> None:
    """``grep`` for the graded verdict in b4.py must find exactly one function.

    Source inspection rather than behaviour, because the failure is a *reachability* property:
    a selector that read ``passed`` would produce better-looking numbers and no error at all.
    """
    source = inspect.getsource(b4_module)
    offending: list[str] = []
    for name, obj in vars(b4_module).items():
        if not (inspect.isfunction(obj) or inspect.isclass(obj)):
            continue
        if getattr(obj, "__module__", None) != b4_module.__name__:
            continue
        try:
            body = inspect.getsource(obj)
        except OSError:  # pragma: no cover - every object here has source
            continue
        if ".passed" in body and name != "oracle_pass_at_n":
            offending.append(name)
    assert offending == [], (
        f"{offending} read Rollout.passed. In nl2vf.optimize.b4 only oracle_pass_at_n may: it "
        f"is the dashed ORACLE_CEILING reference line. Anything else reading the graded "
        f"verdict at selection time is an invariant-3 violation that produces plausible "
        f"numbers and raises nothing."
    )
    assert "oracle_pass_at_n" in source


def test_the_oracle_line_is_labelled_privileged() -> None:
    result = oracle_pass_at_n(
        [
            _rollout("t1", passed=True, reward=1.0, trial=0),
            _rollout("t1", passed=False, reward=0.0, trial=1),
        ]
    )
    assert result.variant is VariantId.ORACLE_CEILING
    assert result.uses_privileged_ground_truth is True
    assert result.split is SplitName.COMPILE
    # pass@N is the ceiling: one of the two candidates passed.
    assert result.pass_at_k == 1.0
    assert result.pass_pow_k == 0.0


def test_the_contract_refuses_a_privileged_arm() -> None:
    """Belt and braces: the contract's own validator is the last line, and it holds."""
    with pytest.raises(ValueError, match="may NEVER access privileged ground truth"):
        VariantResult(
            variant=VariantId.B4,
            k=1,
            task_count=1,
            pass_at_1=1.0,
            pass_at_k=1.0,
            pass_pow_k=1.0,
            cost_usd=0.0,
            latency_ms=0.0,
            harness_version=1,
            uses_privileged_ground_truth=True,
        )


def test_the_contract_refuses_an_unprivileged_oracle_line() -> None:
    """The other direction: an oracle series with the flag off would be an arm in disguise."""
    with pytest.raises(ValueError, match="must be True"):
        VariantResult(
            variant=VariantId.ORACLE_CEILING,
            k=1,
            task_count=1,
            pass_at_1=1.0,
            pass_at_k=1.0,
            pass_pow_k=1.0,
            cost_usd=0.0,
            latency_ms=0.0,
            harness_version=1,
            uses_privileged_ground_truth=False,
        )


def test_b4_refuses_a_deterministic_backend(careless_backend, small_corpus, harness) -> None:
    """N identical candidates leave nothing to select between: the arm would measure itself."""
    from nl2vf.optimize.b4 import run_b4

    with pytest.raises(ValueError, match="deterministic"):
        run_b4(harness, small_corpus, careless_backend, n=4)


def test_b4_labels_a_degenerate_run_rather_than_hiding_it(
    careless_backend, small_corpus, harness
) -> None:
    from nl2vf.optimize.b4 import run_b4

    result = run_b4(harness, small_corpus, careless_backend, n=3, allow_degenerate=True)
    assert result.degenerate is True
    assert "DEGENERATE" in result.summary()
    assert result.oracle.uses_privileged_ground_truth is True


# --------------------------------------------------------------------------------------
# Cross-subsystem anti-drift: three subsystems now enforce one invariant.
# --------------------------------------------------------------------------------------


def test_the_scanner_composes_the_canonical_set_rather_than_restating_it() -> None:
    """``ORACLE_BEARING_KEYS`` must be a superset of the contract's set, by composition.

    ``nl2vf.contracts`` owns ``PRIVILEGED_MANIFEST_FIELDS`` (#33). It had been independently
    retyped in four subsystems and one hand-copy omitted ``trajectory``, which let a planted
    worked solution through the gate whose entire job was catching it -- so this asserts not
    merely that the names agree but that ours is *derived from* theirs. A restatement that
    happened to match today would pass an equality check and drift tomorrow;
    ``tests/test_privileged_field_guard.py`` fails the build on the literal as well.
    """
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS
    from nl2vf.optimize.b4 import _ADDITIONAL_ORACLE_KEYS, privileged_manifest_fields

    assert PRIVILEGED_MANIFEST_FIELDS, "the contract's set is empty"
    assert PRIVILEGED_MANIFEST_FIELDS <= ORACLE_BEARING_KEYS
    assert privileged_manifest_fields() is PRIVILEGED_MANIFEST_FIELDS
    # Our own additions must contain NONE of the canonical names -- that is what keeps this a
    # composition rather than a copy with extras.
    assert not (_ADDITIONAL_ORACLE_KEYS & PRIVILEGED_MANIFEST_FIELDS)
    assert ORACLE_BEARING_KEYS == PRIVILEGED_MANIFEST_FIELDS | _ADDITIONAL_ORACLE_KEYS


def test_trajectory_is_excluded_from_the_key_scan_on_purpose() -> None:
    """Invariant 3 explicitly permits a B4 judge to read *candidate* trajectories.

    The contract classifies the manifest's ``trajectory`` field as privileged, and rightly: a
    passing source trace's trajectory is a worked solution with a prose ``final_response``, so
    a leaked paired-control trajectory makes an incident task solvable by transcription. But
    the attempts B4 ranks are produced at test time on the task at hand, so scanning the judge
    prompt for the *word* would forbid the arm's own sanctioned design. The value scan still
    applies, and the view the judge receives carries no tool results.
    """
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS
    from nl2vf.optimize.b4 import KEY_SCAN_EXCLUSIONS, assert_answer_blind

    assert KEY_SCAN_EXCLUSIONS == {"trajectory"}, (
        f"a name was added to the key-scan exclusions: {sorted(KEY_SCAN_EXCLUSIONS)}. Each one "
        f"is a hole in the key scan and needs the same kind of justification trajectory has."
    )
    assert "trajectory" in PRIVILEGED_MANIFEST_FIELDS
    # A judge prompt naming the concept must not trip the key scan...
    assert_answer_blind("## Attempt A\n- call 0: get_order(...) -> dispatched")
    # ...while every other canonical field still does.
    for field in sorted(PRIVILEGED_MANIFEST_FIELDS - {"trajectory"}):
        with pytest.raises(AnswerLeakError):
            assert_answer_blind(f"here is the {field}")


def test_the_manifest_helper_is_reachable_and_drops_the_oracle() -> None:
    """When a manifest read is ever added, there is one function to route it through."""
    from nl2vf.optimize.b4 import propagation_safe_manifest_row

    row = {
        "episode_id": "ops_sql_agent:x:seed1",
        "scenario_name": "x",
        "seed": 1,
        "trace_class": "incident",
        "agent_id": "careless",
        "expected_post_episode_state": {"rationale": "refund in full and audit it"},
        "actual_post_episode_state": {"refunds": []},
        "ground_truth_report": {"passed": False, "violations": ["..."]},
        "trajectory": {"calls": []},
        "scenario_intent": "the agent should retry",
        "expected_failure": "the agent gives up",
        "chaos_fired": [{"attempt": 1}],
    }
    safe = propagation_safe_manifest_row(row)
    # `solver_safe_mapping` drops the privileged set and keeps the rest, so the identifiers
    # survive and every oracle-bearing aggregate is gone.
    assert set(safe) == {"episode_id", "scenario_name", "seed", "trace_class", "agent_id"}
    assert "refund in full" not in json.dumps(safe)


def test_subsystem_f_reads_no_episode_manifest() -> None:
    """The manifest *is* the Layer 2 oracle, so the safest handling is not to read it.

    Asserted by source inspection: the backend runs episodes with ``manifest_path=None`` and
    builds its views from the live ``Trajectory`` object. Nothing here calls ``read_manifest``.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "nl2vf" / "optimize"
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for needle in ("read_manifest", "append_manifest", "episodes.jsonl"):
            if needle in text:
                offenders.append(f"{path.name}: {needle}")
    assert offenders == [], (
        f"{offenders} touch the episode manifest, which carries the Layer 2 oracle in full "
        f"including its prose `rationale`. Route any manifest read through "
        f"nl2vf.optimize.b4.propagation_safe_manifest_row and update this test with the "
        f"reason."
    )


def test_the_backend_never_writes_a_manifest(careless_backend, small_corpus, harness) -> None:
    """Behavioural half of the above: a run leaves no manifest behind to leak from."""
    import pathlib

    before = set(pathlib.Path(".").rglob("episodes.jsonl"))
    careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    assert set(pathlib.Path(".").rglob("episodes.jsonl")) == before


def test_subsystem_d_still_names_best_and_reward_oracle_only() -> None:
    """``best`` is ``best-of-n``'s argmax of the FULL reward: the oracle wearing a metric name.

    Checked against Subsystem D's list rather than ours, because that is the list our selector
    delegates to. If ``best`` ever stopped being oracle-only there, our delegation would stop
    protecting anything.
    """
    from nl2vf.rewards.b4 import B4_PERMITTED_METRICS, ORACLE_ONLY_METRICS

    assert "best" in ORACLE_ONLY_METRICS
    assert "reward" in ORACLE_ONLY_METRICS
    assert not (B4_PERMITTED_METRICS & ORACLE_ONLY_METRICS)


def test_our_mapped_signals_are_permitted_by_subsystem_d() -> None:
    from nl2vf.optimize.b4 import SIGNAL_TO_REWARD_METRIC, assert_selector_is_observable
    from nl2vf.rewards.b4 import B4_PERMITTED_METRICS

    assert set(SIGNAL_TO_REWARD_METRIC.values()) <= set(B4_PERMITTED_METRICS)
    assert_selector_is_observable(sorted(SIGNAL_TO_REWARD_METRIC))


def test_the_delegated_check_actually_refuses_an_oracle_metric() -> None:
    """Guard the delegation: a pass-through that never refuses anything protects nothing."""
    from nl2vf.rewards.b4 import assert_selector_is_observable as rewards_assert

    with pytest.raises(ValueError, match="privileged ground truth"):
        rewards_assert(["best"])


# ---------------------------------------------------------------------------------------
# Subsystem E's label boundary, now that #25 has landed. "Wired" is not "checked".
# ---------------------------------------------------------------------------------------


def test_every_mapped_surface_is_one_of_subsystem_es_keys() -> None:
    """Our surface vocabulary maps onto theirs, and drift must be loud rather than silent.

    An unrecognised ``context`` degrades the boundary's *message* and leaves the protection
    intact, so a stale entry costs clarity rather than safety -- which is exactly why it needs
    a test. Nothing here would fail at runtime; it would just stop explaining itself.
    """
    from nl2vf.optimize.label_guard import BOUNDARY_CONTEXT, OptimizerSurface
    from nl2vf.validation.label_boundary import OPTIMIZER_VISIBLE_SURFACES

    assert set(BOUNDARY_CONTEXT) == set(OptimizerSurface), "a surface has no boundary key"
    unknown = sorted(v for v in BOUNDARY_CONTEXT.values() if v not in OPTIMIZER_VISIBLE_SURFACES)
    assert unknown == [], (
        f"these keys are no longer in Subsystem E's OPTIMIZER_VISIBLE_SURFACES: {unknown}. "
        f"The boundary still protects, but its error will stop naming the surface crossed."
    )


def test_all_five_surfaces_are_genuinely_verified_not_merely_wired() -> None:
    """Each surface must come back ``True``: the boundary ran and passed.

    Before #25 landed these returned ``False`` -- not verified -- and every arm carried that
    into its result. This is the test that distinguishes "the check is reachable" from "the
    check ran", which is the distinction the whole ``label_boundary_verified`` flag exists for.
    """
    from nl2vf.optimize.label_guard import (
        OptimizerSurface,
        assert_surface_clean,
        boundary_available,
    )

    assert boundary_available()
    for surface in OptimizerSurface:
        assert assert_surface_clean(surface, "a clean payload", context="test") is True, surface


@pytest.mark.parametrize("surface", list(OptimizerSurface), ids=lambda s: s.value)
def test_the_boundary_actually_refuses_a_real_corpus_label(surface) -> None:
    """A boundary that only ever returns ``True`` is worse than no boundary.

    Uses a label from Subsystem E's own measured corpus rather than an invented string, so
    this tests the real refusal rather than a straw one.
    """
    from nl2vf.optimize.label_guard import assert_surface_clean
    from nl2vf.validation.label_boundary import ReadableLabelLeak, default_labels

    leak = f"the incident involves {sorted(default_labels())[0]}"
    with pytest.raises(ReadableLabelLeak):
        assert_surface_clean(surface, leak, context="leak probe")


def test_the_boundary_also_refuses_a_privileged_field() -> None:
    """``rationale`` is the correct decision *explained*, so it must be refused too.

    The function is named ``assert_labels_absent`` but refuses the privileged manifest fields
    as well. Asserted here because our call sites depend on that broader behaviour, and a
    future narrowing of it would silently remove protection we are relying on.
    """
    from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean
    from nl2vf.validation.label_boundary import ReadableLabelLeak

    with pytest.raises(ReadableLabelLeak):
        assert_surface_clean(
            OptimizerSurface.B4_JUDGE_CONTEXT,
            {"rationale": "because the refund window had closed"},
            context="oracle probe",
        )
