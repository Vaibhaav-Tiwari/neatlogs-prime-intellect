"""``nl2vf optimize`` and ``nl2vf export-rl`` driven through the CLI, offline.

The arm modules are tested directly elsewhere; what is checked here is the wiring an auditor
would actually exercise: does the command run, does it refuse what it should refuse, does the
harness mutation land in the file, and does the run leave a research-log entry whose
counterevidence is substantive rather than a formality.

The research log is redirected to ``tmp_path`` in every test. The real
``research_log/iterations.jsonl`` is strictly append-only and the project owner holds any
change to it, so a test suite that appended to it on every run would be writing the record.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.harness import dump_harness_spec, load_harness_spec

# Invocation goes through the `cli` fixture, which carries both defences from
# docs/PREFLIGHT.md §12.7b: `NO_COLOR=1` on the runner and a normaliser on the output. CI sets
# `FORCE_COLOR`, Rich then styles the text, and a substring match against rendered output
# tests the renderer rather than the behaviour.


CLUSTER: tuple[str, ...] = (
    "transient_429_exhausts_retry_budget",
    "control_clean_refund_physical_us",
    "transient_503_exhausts_budget_policy_read",
    "control_clean_refund_marketplace_gb",
)
"""The transient-fault cluster, passed via ``--scenario``: 4 tasks instead of 24.

These tests check the CLI's wiring, not an arm's signal, and the wiring is identical at any
corpus size. The arms' measured numbers live in ``test_arms.py`` and the research log.
"""

CLUSTER_FLAGS: list[str] = [flag for name in CLUSTER for flag in ("--scenario", name)]


@pytest.fixture
def cli_lock(tmp_path: Path) -> Path:
    from nl2vf.firewall import write_holdout_lock
    from nl2vf.optimize.backends.workload1 import corpus_tasks

    tasks = corpus_tasks(seeds=(1,))
    path = tmp_path / "holdout_lock.json"
    write_holdout_lock(
        ["ops_sql_agent:held_back_scenario:seed99"],
        path,
        compile_trace_ids=[task.task_id for task in tasks],
    )
    return path


def test_optimize_refuses_the_manual_mode(cli_lock: Path, tmp_path: Path, cli) -> None:
    """``manual`` is the provenance of a hand edit, not an optimizer that can be run."""
    with pytest.raises(ValueError, match="does not name an optimizer"):
        cli.invoke(
            [
                "optimize",
                "--mode",
                "manual",
                "--holdout-lock",
                str(cli_lock),
                "--research-log",
                str(tmp_path / "log.jsonl"),
            ],
            catch_exceptions=False,
        )


def test_optimize_refuses_an_unknown_agent(cli_lock: Path, tmp_path: Path, cli) -> None:
    with pytest.raises(ValueError, match="--agent"):
        cli.invoke(
            [
                "optimize",
                "--mode",
                "b3_harness_coevo",
                "--agent",
                "nonexistent",
                "--holdout-lock",
                str(cli_lock),
                "--research-log",
                str(tmp_path / "log.jsonl"),
            ],
            catch_exceptions=False,
        )


def test_b3_through_the_cli_writes_the_harness_and_logs_the_iteration(
    cli_lock: Path, tmp_path: Path, cli
) -> None:
    """The end-to-end path: flags in, mutated artifact and a log entry out.

    Deliberately small (one generation, two candidates) -- the arm's real signal is pinned in
    ``test_arms.py``; what this checks is the plumbing.
    """
    spec_path = tmp_path / "harness_spec.yaml"
    dump_harness_spec(load_harness_spec(), spec_path)
    log_path = tmp_path / "iterations.jsonl"

    result = cli.invoke(
        [
            "optimize",
            "--mode",
            "b3_harness_coevo",
            "--agent",
            "careless",
            "--harness-spec",
            str(spec_path),
            "--holdout-lock",
            str(cli_lock),
            "--seeds",
            "1",
            "--generations",
            "1",
            "--population",
            "2",
            "--seed",
            "11",
            "--research-log",
            str(log_path),
            *CLUSTER_FLAGS,
        ]
    )
    assert result.exit_code == 0, cli.text(result.output)
    assert "admitted 4 compile-split task(s)" in cli.text(result.output)
    assert "2 chaos / 2 control" in cli.text(result.output)
    assert "logged iteration to" in cli.text(result.output)
    # The free path must stay free, so the ceiling is never touched.
    assert "spend: $0.0000" in cli.text(result.output)

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    record = records[0]
    assert record["agent"] == "Agent 5"
    assert record["subsystems"] == ["optimize"]
    assert record["variant"] == "B3"
    assert record["event"] == "optimizer_run"
    assert len(record["counterevidence"]) > 120
    assert record["details"]["backend"].startswith("workload1/ops_sql_agent")


def test_the_logged_counterevidence_names_a_concrete_failure(
    cli_lock: Path, tmp_path: Path, cli
) -> None:
    """§7 rule 3 asks for a concrete failing case, and the contract rejects non-answers.

    Assembled from what the run produced -- insensitive surfaces, rejected candidates,
    divergent consumers -- so it cannot decay into boilerplate.
    """
    log_path = tmp_path / "iterations.jsonl"
    spec_path = dump_harness_spec(load_harness_spec(), tmp_path / "spec.yaml")
    result = cli.invoke(
        [
            "optimize",
            "--mode",
            "b3_harness_coevo",
            "--harness-spec",
            str(spec_path),
            "--holdout-lock",
            str(cli_lock),
            "--generations",
            "1",
            "--population",
            "2",
            "--research-log",
            str(log_path),
            "--out-spec",
            str(tmp_path / "out.yaml"),
            *CLUSTER_FLAGS,
        ]
    )
    assert result.exit_code == 0, cli.text(result.output)
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    counter = record["counterevidence"]
    assert "INSENSITIVE" in counter or "rejected" in counter
    assert counter.strip().lower() not in {"none", "n/a", "tbd", "nothing"}


def test_b4_through_the_cli_states_that_it_writes_no_harness(
    cli_lock: Path, tmp_path: Path, cli
) -> None:
    """B4 is test-time scaling: no surface mutates, so there is nothing to serialize.

    Said explicitly, because "B4 produced no writeback" would otherwise read as a gap.
    """
    log_path = tmp_path / "iterations.jsonl"
    result = cli.invoke(
        [
            "optimize",
            "--mode",
            "b4_best_of_n",
            "--agent",
            "careless",
            "--holdout-lock",
            str(cli_lock),
            "--seeds",
            "1",
            "--best-of-n",
            "2",
            "--research-log",
            str(log_path),
            *CLUSTER_FLAGS,
        ]
    )
    assert result.exit_code == 0, cli.text(result.output)
    assert "DEGENERATE" in cli.text(result.output)
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["details"]["writeback"] is None
    assert "test-time scaling" in record["details"]["writeback_note"]
    assert record["details"]["oracle_uses_privileged_ground_truth"] is True


def test_export_rl_through_the_cli(tmp_path: Path, cli) -> None:
    import shutil

    template = Path(__file__).resolve().parents[2] / "docs" / "preflight_outputs" / (
        "minimal_taskset_template"
    )
    package = tmp_path / "nl2vf-preflight-demo"
    module = package / "nl2vf_preflight_demo"
    module.mkdir(parents=True)
    for name in ("__init__.py", "taskset.py"):
        shutil.copy(template / name, module / name)

    result = cli.invoke(
        ["export-rl", str(package), "--out", str(tmp_path / "rl"), "--package-hub"]
    )
    assert result.exit_code == 0, cli.text(result.output)
    assert "nl2vf-preflight-demo: ok" in cli.text(result.output)
    assert (tmp_path / "rl" / "rl.toml").is_file()
    assert "uploaded" in cli.text(result.output)


def test_export_rl_exits_nonzero_on_an_invalid_package(tmp_path: Path, cli) -> None:
    """A package nothing can load must not be reported as RL-ready."""
    package = tmp_path / "nl2vf-broken"
    (package / "nl2vf_broken").mkdir(parents=True)
    (package / "nl2vf_broken" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    result = cli.invoke(
        ["export-rl", str(package), "--out", str(tmp_path / "rl")], catch_exceptions=False
    )
    assert result.exit_code == 1
    assert "FAILED" in cli.text(result.output)


def test_b1_through_the_command_body_offline(cli_lock: Path, tmp_path: Path, cli) -> None:
    """Variant B1's *command path*, with a scripted completer instead of a provider.

    Exercised through ``run_optimize`` rather than the Typer app, because the only thing that
    differs is how the completer is built -- and without this seam B1 and B4 would be the two
    arms whose wiring went unchecked, which is exactly what a command body is.

    Also asserts the baseline reuse: on the live backend a redundant Variant A run is 24
    episodes of real inference measuring the same thing twice.
    """
    import json as json_module

    from nl2vf.contracts import OptimizerId
    from nl2vf.optimize.cli_impl import run_optimize
    from nl2vf.optimize.llm import ScriptedCompleter

    spec_path = dump_harness_spec(load_harness_spec(), tmp_path / "spec.yaml")
    log_path = tmp_path / "iterations.jsonl"
    completer = ScriptedCompleter(
        replies=[json_module.dumps({"why": "retry harder", "retry_policy": {"max_attempts": 6}})]
    )
    lines: list[str] = []

    run_optimize(
        mode=OptimizerId.B1_BRIEF_PATCH,
        taskset=None,
        harness_spec=spec_path,
        holdout_lock=cli_lock,
        model="claude-haiku-4-5-20251001",
        agent="careless",
        seeds="1",
        scenario=list(CLUSTER),
        trials=1,
        generations=1,
        population=1,
        best_of_n=2,
        budget_usd=0.0,
        seed=0,
        out_spec=tmp_path / "b1.yaml",
        echo=lines.append,
        research_log=log_path,
        completer_factory=lambda: completer,
    )
    output = cli.text("\n".join(lines))
    assert "OUR OWN CONSTRUCTION" in output, output
    assert "B1 patched" in output
    assert completer.calls, "the completer was never called"
    # The brief really was built from observable signals, not authored prose.
    assert "upper bound" not in output.lower()

    patched = load_harness_spec(tmp_path / "b1.yaml")
    assert patched.retry_policy.max_attempts == 6
    assert patched.provenance is not None
    assert patched.provenance.mutated_by is OptimizerId.B1_BRIEF_PATCH

    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["variant"] == "B1"
    assert record["details"]["brief"]["implies_neatlogs_parity"] is False


def test_b4_is_probed_for_no_surfaces_because_it_mutates_none() -> None:
    """B4 is test-time scaling: there is no mutation for a probe to be about.

    Reporting a reachability or sensitivity verdict on surfaces B4 does not touch would imply
    it touches them, which is the kind of plausible-looking detail that makes a report harder
    to read rather than easier. (It is also four fewer backend runs per invocation.)
    """
    from nl2vf.contracts import OptimizerId
    from nl2vf.optimize.cli_impl import ARM_SURFACES
    from nl2vf.optimize.surfaces import B2_SURFACES, B3_SURFACES

    assert ARM_SURFACES[OptimizerId.B4_BEST_OF_N] == ()
    assert ARM_SURFACES[OptimizerId.B2_VF_GEPA] == B2_SURFACES
    assert ARM_SURFACES[OptimizerId.B3_HARNESS_COEVO] == B3_SURFACES
    assert ARM_SURFACES[OptimizerId.B1_BRIEF_PATCH] == B3_SURFACES
    assert set(ARM_SURFACES) == {
        OptimizerId.B1_BRIEF_PATCH,
        OptimizerId.B2_VF_GEPA,
        OptimizerId.B3_HARNESS_COEVO,
        OptimizerId.B4_BEST_OF_N,
    }


def test_the_b4_run_says_why_it_probed_nothing(cli_lock: Path, tmp_path: Path, cli) -> None:
    """Silence would read as a missing probe rather than an inapplicable one."""
    log_path = tmp_path / "iterations.jsonl"
    result = cli.invoke(
        [
            "optimize",
            "--mode",
            "b4_best_of_n",
            "--holdout-lock",
            str(cli_lock),
            "--best-of-n",
            "2",
            "--research-log",
            str(log_path),
            *CLUSTER_FLAGS,
        ]
    )
    assert result.exit_code == 0, cli.text(result.output)
    assert "mutates no harness surface" in cli.text(result.output)
