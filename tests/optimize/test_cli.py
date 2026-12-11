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
from typer.testing import CliRunner

from nl2vf.cli import app
from nl2vf.harness import dump_harness_spec, load_harness_spec

runner = CliRunner()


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


def _invoke(args: list[str]):
    return runner.invoke(app, args, catch_exceptions=False)


def test_optimize_refuses_the_manual_mode(cli_lock: Path, tmp_path: Path) -> None:
    """``manual`` is the provenance of a hand edit, not an optimizer that can be run."""
    with pytest.raises(ValueError, match="does not name an optimizer"):
        runner.invoke(
            app,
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


def test_optimize_refuses_an_unknown_agent(cli_lock: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="--agent"):
        runner.invoke(
            app,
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
    cli_lock: Path, tmp_path: Path
) -> None:
    """The end-to-end path: flags in, mutated artifact and a log entry out.

    Deliberately small (one generation, two candidates) -- the arm's real signal is pinned in
    ``test_arms.py``; what this checks is the plumbing.
    """
    spec_path = tmp_path / "harness_spec.yaml"
    dump_harness_spec(load_harness_spec(), spec_path)
    log_path = tmp_path / "iterations.jsonl"

    result = _invoke(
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
        ]
    )
    assert result.exit_code == 0, result.output
    assert "admitted 24 compile-split task(s)" in result.output
    assert "12 chaos / 12 control" in result.output
    assert "logged iteration to" in result.output
    # The free path must stay free, so the ceiling is never touched.
    assert "spend: $0.0000" in result.output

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
    cli_lock: Path, tmp_path: Path
) -> None:
    """§7 rule 3 asks for a concrete failing case, and the contract rejects non-answers.

    Assembled from what the run produced -- insensitive surfaces, rejected candidates,
    divergent consumers -- so it cannot decay into boilerplate.
    """
    log_path = tmp_path / "iterations.jsonl"
    result = _invoke(
        [
            "optimize",
            "--mode",
            "b3_harness_coevo",
            "--harness-spec",
            str(tmp_path / "spec.yaml"),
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
        ]
        if (dump_harness_spec(load_harness_spec(), tmp_path / "spec.yaml"))
        else []
    )
    assert result.exit_code == 0, result.output
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    counter = record["counterevidence"]
    assert "INSENSITIVE" in counter or "rejected" in counter
    assert counter.strip().lower() not in {"none", "n/a", "tbd", "nothing"}


def test_b4_through_the_cli_states_that_it_writes_no_harness(
    cli_lock: Path, tmp_path: Path
) -> None:
    """B4 is test-time scaling: no surface mutates, so there is nothing to serialize.

    Said explicitly, because "B4 produced no writeback" would otherwise read as a gap.
    """
    log_path = tmp_path / "iterations.jsonl"
    result = _invoke(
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
        ]
    )
    assert result.exit_code == 0, result.output
    assert "DEGENERATE" in result.output
    record = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
    assert record["details"]["writeback"] is None
    assert "test-time scaling" in record["details"]["writeback_note"]
    assert record["details"]["oracle_uses_privileged_ground_truth"] is True


def test_export_rl_through_the_cli(tmp_path: Path) -> None:
    import shutil

    template = Path(__file__).resolve().parents[2] / "docs" / "preflight_outputs" / (
        "minimal_taskset_template"
    )
    package = tmp_path / "nl2vf-preflight-demo"
    module = package / "nl2vf_preflight_demo"
    module.mkdir(parents=True)
    for name in ("__init__.py", "taskset.py"):
        shutil.copy(template / name, module / name)

    result = _invoke(
        ["export-rl", str(package), "--out", str(tmp_path / "rl"), "--package-hub"]
    )
    assert result.exit_code == 0, result.output
    assert "nl2vf-preflight-demo: ok" in result.output
    assert (tmp_path / "rl" / "rl.toml").is_file()
    assert "uploaded" in result.output


def test_export_rl_exits_nonzero_on_an_invalid_package(tmp_path: Path) -> None:
    """A package nothing can load must not be reported as RL-ready."""
    package = tmp_path / "nl2vf-broken"
    (package / "nl2vf_broken").mkdir(parents=True)
    (package / "nl2vf_broken" / "__init__.py").write_text("x = 1\n", encoding="utf-8")
    result = runner.invoke(
        app, ["export-rl", str(package), "--out", str(tmp_path / "rl")], catch_exceptions=False
    )
    assert result.exit_code == 1
    assert "FAILED" in result.output
