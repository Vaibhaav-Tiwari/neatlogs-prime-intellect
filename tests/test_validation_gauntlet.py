"""The gauntlet, the repair loop, the funnel accounting, and the real ``nl2vf validate`` CLI.

What is being pinned here is mostly *accounting*, because the funnel feeds §6 chart 3 and a
funnel that counts wrong is a chart that lies quietly. In particular: a skipped gate is not a
passed gate, an errored gate is not a passed gate, and a refusal is a counted result rather
than a shrunken denominator.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nl2vf.cli import app
from nl2vf.contracts import (
    GateId,
    GateReport,
    GateStatus,
    IncidentBundle,
    IterationRecord,
)
from nl2vf.research_log import read_iterations
from nl2vf.validation import (
    BLOCKING_GATES,
    DenominatorPolicy,
    GauntletConfig,
    build_funnel,
    render_funnel_markdown,
    validate_package,
)
from nl2vf.validation.funnel import UncompilableEntry
from tests.conftest import REPO_ROOT

PACKAGE_DIR = REPO_ROOT / "compiled_tasksets" / "nl2vf-inc-2026-0042"
FIXTURE_LOCK = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "holdout_lock.json"
BUNDLE_PATH = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "incident_INC-2026-0042.json"
HARNESS = REPO_ROOT / "harness_spec.yaml"

runner = CliRunner()


@pytest.fixture(scope="module")
def bundle() -> IncidentBundle:
    return IncidentBundle.model_validate_json(BUNDLE_PATH.read_text(encoding="utf-8"))


def _config(tmp_path: Path, **kwargs) -> GauntletConfig:
    defaults = {
        "harness_spec_path": HARNESS,
        "holdout_lock_path": FIXTURE_LOCK,
        "research_log": tmp_path / "iterations.jsonl",
        "taxonomy": tmp_path / "taxonomy.md",
    }
    defaults.update(kwargs)
    return GauntletConfig(**defaults)  # type: ignore[arg-type]


# ======================================================================================
# The gauntlet over the real package
# ======================================================================================


def test_the_real_package_survives_every_blocking_gate(tmp_path: Path, bundle) -> None:
    from nl2vf.validation.corpus import (
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    result = validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    assert result.blocking_failures() == [], [
        (report.gate.value, report.task_id, report.reason) for report in result.blocking_failures()
    ]
    funnel = result.funnel()
    assert funnel.tasks_total == 3
    assert funnel.tasks_passing_all_blocking_gates == 3


def test_gate_2a_is_skipped_not_passed_without_an_incident_bundle(tmp_path: Path) -> None:
    """Detection parity against production labels cannot be measured from the artifact alone.

    SKIPPED, with the reason naming what is missing. PASSED would claim a measurement nobody
    made, which is the single most expensive kind of green in this project.
    """
    result = validate_package(PACKAGE_DIR, config=_config(tmp_path), bundle=None)
    reports = [r for r in result.reports if r.gate is GateId.G2A_OFFLINE_RESCORE]
    assert reports
    assert all(report.status is GateStatus.SKIPPED for report in reports)
    assert all("--bundle" in report.reason for report in reports)
    assert all("must not be readable as one that was satisfied" in r.reason for r in reports)


def test_a_single_pass_says_it_is_not_a_repair_loop(tmp_path: Path, bundle) -> None:
    result = validate_package(PACKAGE_DIR, config=_config(tmp_path), bundle=bundle)
    assert any("no compiler repair attempted" in note for note in result.notes)
    assert any("weaker claim" in note for note in result.notes)


def test_gate_6_is_absent_from_the_blocking_set(tmp_path: Path) -> None:
    """SPEC.md §5.E routes Gates 1-5 to the taxonomy. Gate 6 is a reporting gate.

    Making saturation a *compile* failure would be the gauntlet deciding the result: "making
    it easier or harder to move pass@k into a band is choosing the result".
    """
    assert GateId.G6_SIGNAL_BAND not in BLOCKING_GATES
    assert len(BLOCKING_GATES) == 5 + 1  # 1, 2A, 2B, 3, 4, 5


# ======================================================================================
# The repair loop
# ======================================================================================


def test_the_repair_loop_compiles_gates_and_logs_every_attempt(tmp_path: Path, bundle) -> None:
    """The real ``compile(bundle, attempt, prior_gate_reports)`` interface, driven end to end."""
    from nl2vf.validation import repair_and_validate

    log = tmp_path / "iterations.jsonl"
    result = repair_and_validate(
        bundle,
        config=_config(tmp_path, research_log=log, max_attempts=1),
        out_dir=tmp_path / "out",
    )
    assert result.reports, "the loop must have compiled and gated something"
    assert result.blocking_failures() == [], [
        (r.gate.value, r.reason) for r in result.blocking_failures()
    ]

    records = read_iterations(log)
    mine = [record for record in records if record.iteration_id.startswith("agent4-gauntlet-")]
    assert mine, "every repair attempt must be logged"
    assert all(isinstance(record, IterationRecord) for record in mine)


def test_the_logged_counterevidence_is_substantive_even_when_nothing_failed(
    tmp_path: Path, bundle
) -> None:
    """``counterevidence`` is required and rejects non-answers, including on a green run.

    "If an iteration genuinely found no failure, that is itself the finding: say what you
    looked for and where you looked." So a clean run logs the gates' own standing
    limitations rather than the word "none".
    """
    from nl2vf.validation import repair_and_validate

    log = tmp_path / "iterations.jsonl"
    repair_and_validate(
        bundle,
        config=_config(tmp_path, research_log=log, max_attempts=1),
        out_dir=tmp_path / "out",
    )
    record = [r for r in read_iterations(log) if r.iteration_id.startswith("agent4-")][-1]
    text = record.counterevidence
    assert len(text) > 200
    assert "structurally blind to world-sufficiency" in text
    assert "SUPPORTS_TASK_IMAGES" in text
    assert "no judge to calibrate" in text
    # And it must not be a non-answer, which the contract itself enforces.
    assert text.strip().lower() not in {"none", "n/a", "tbd"}


def test_the_research_log_is_only_ever_appended_to(tmp_path: Path, bundle) -> None:
    """Append-only, verified by writing a sentinel first and finding it unchanged after."""
    from nl2vf.validation import repair_and_validate

    log = tmp_path / "iterations.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    existing = read_iterations(REPO_ROOT / "research_log" / "iterations.jsonl")
    sentinel = existing[0]
    log.write_text(
        json.dumps(sentinel.model_dump(mode="json"), sort_keys=True) + "\n", encoding="utf-8"
    )
    before = log.read_text(encoding="utf-8")

    repair_and_validate(
        bundle,
        config=_config(tmp_path, research_log=log, max_attempts=1),
        out_dir=tmp_path / "out",
    )
    after = log.read_text(encoding="utf-8")
    assert after.startswith(before), "existing records must be byte-identical and first"
    assert len(after) > len(before)


def test_saturated_scenarios_are_routed_to_the_taxonomy_as_both_things(
    tmp_path: Path, bundle
) -> None:
    """§9.25 rule 2: recorded in the taxonomy AND kept as a regression check.

    An entry that only said "no optimization signal" would read as a reason to delete the
    scenario, which is the opposite of the rule. The honest response to "the baseline already
    handles this" is to stop counting it as a fix, not to delete the evidence that it does.
    """
    from nl2vf.validation.corpus import (
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    taxonomy = tmp_path / "taxonomy.md"
    validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            taxonomy=taxonomy,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    text = taxonomy.read_text(encoding="utf-8")
    assert "### already_fully_refunded_order — Gate 6 saturated" in text
    assert "`saturated-or-impossible`" in text
    assert "EXCLUDED from the Incident Fix Rate denominator" in text
    assert "RETAINED as a chaos-resilience regression check" in text
    assert "calibration result about the MODEL, not a defect in the chaos injection" in text
    # All five, so none is quietly dropped.
    assert text.count("— Gate 6 saturated") == 5


def test_rerunning_does_not_duplicate_a_taxonomy_entry(tmp_path: Path, bundle) -> None:
    """Appended, never rewritten -- and an entry already present is not repeated."""
    from nl2vf.validation.corpus import (
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    taxonomy = tmp_path / "taxonomy.md"
    config = _config(
        tmp_path,
        taxonomy=taxonomy,
        summaries=measured_summaries(),
        families=families_by_id(),
        scenario_names=scenario_names(),
    )
    validate_package(PACKAGE_DIR, config=config, bundle=bundle)
    first = taxonomy.read_text(encoding="utf-8")
    validate_package(PACKAGE_DIR, config=config, bundle=bundle)
    assert taxonomy.read_text(encoding="utf-8") == first


def test_a_thin_sample_writes_nothing_to_the_taxonomy(tmp_path: Path, bundle) -> None:
    """Below MIN_SATURATION_SEEDS, ``saturation_candidate`` is None and nothing is written.

    Both ``None`` and ``False`` are falsy, so the dangerous action requires an explicit
    ``True`` and the safe default happens by itself.
    """
    from nl2vf.contracts import ScenarioBaselineSummary, TraceClass

    taxonomy = tmp_path / "taxonomy.md"
    from nl2vf.contracts import WorkloadId, derive_scenario_id

    thin = ScenarioBaselineSummary.from_classes(
        scenario_id=derive_scenario_id(
            workload=WorkloadId.OPS_SQL_AGENT,
            scenario_name="chargebacked_order_refund_attempt",
        ),
        baseline_agent="claude-haiku-4-5-20251001",
        classes=[TraceClass.CHAOS_SURVIVED],
        seeds=[20261213],
    )
    assert thin.saturation_candidate is None
    validate_package(
        PACKAGE_DIR,
        config=_config(tmp_path, taxonomy=taxonomy, summaries=(thin,)),
        bundle=bundle,
    )
    assert not taxonomy.exists() or "saturated" not in taxonomy.read_text(encoding="utf-8")


def test_a_gate_failure_after_the_budget_is_written_to_the_taxonomy(tmp_path: Path) -> None:
    """A refusal is a result, written down -- never a relaxed gate (SPEC.md §7 rule 4)."""
    from nl2vf.validation.gauntlet import _gate_taxonomy_entry

    bundle = IncidentBundle.model_validate_json(BUNDLE_PATH.read_text(encoding="utf-8"))
    entry = _gate_taxonomy_entry(
        bundle, GateId.G3_ADVERSARY_FUZZER, 3, "the Gaslighter scored 1.0", "some-task"
    )
    assert "**Failed gate:** 3" in entry
    assert "**Attempts spent:** 3 / 3" in entry
    assert "the Gaslighter scored 1.0" in entry
    assert "The gate was NOT relaxed" in entry


# ======================================================================================
# Funnel accounting
# ======================================================================================


def _derived_sid(name: str) -> str:
    """A provenance-valid scenario id. Derived, because #31's checksum rejects a made-up one
    -- which it did to the first version of these tests, correctly."""
    from nl2vf.contracts import WorkloadId, derive_scenario_id

    return derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=name)


def _report(task: str, gate: GateId, status: GateStatus, attempt: int = 1) -> GateReport:
    return GateReport(task_id=task, gate=gate, status=status, attempt=attempt, reason="synthetic")


def test_an_errored_gate_is_never_counted_as_a_pass() -> None:
    funnel = build_funnel(
        [_report("t1", GateId.G1_STRUCTURAL_PARITY, GateStatus.ERRORED)],
        selected_gates=[GateId.G1_STRUCTURAL_PARITY],
    )
    row = funnel.row(GateId.G1_STRUCTURAL_PARITY)
    assert row.errored == 1
    assert row.passed_final == 0
    assert row.failed_after_repair == 0, "nor is it counted as a failure of the task"
    assert funnel.tasks_passing_all_selected_gates == 0


def test_a_skipped_gate_is_never_counted_as_a_pass() -> None:
    funnel = build_funnel(
        [
            _report("t1", GateId.G1_STRUCTURAL_PARITY, GateStatus.PASSED),
            _report("t1", GateId.G6_SIGNAL_BAND, GateStatus.SKIPPED),
        ],
        selected_gates=[GateId.G1_STRUCTURAL_PARITY, GateId.G6_SIGNAL_BAND],
    )
    assert funnel.tasks_passing_all_selected_gates == 0
    assert funnel.tasks_passing_all_blocking_gates == 1
    assert funnel.row(GateId.G6_SIGNAL_BAND).skipped == 1


def test_the_funnel_distinguishes_before_and_after_repair() -> None:
    """A gate the compiler answered and a gate nothing can answer are different findings."""
    funnel = build_funnel(
        [
            _report("t1", GateId.G3_ADVERSARY_FUZZER, GateStatus.FAILED, attempt=1),
            _report("t1", GateId.G3_ADVERSARY_FUZZER, GateStatus.PASSED, attempt=2),
            _report("t2", GateId.G3_ADVERSARY_FUZZER, GateStatus.FAILED, attempt=1),
            _report("t2", GateId.G3_ADVERSARY_FUZZER, GateStatus.FAILED, attempt=3),
        ],
        selected_gates=[GateId.G3_ADVERSARY_FUZZER],
    )
    row = funnel.row(GateId.G3_ADVERSARY_FUZZER)
    assert row.failed_before_repair == 2
    assert row.failed_after_repair == 1
    assert row.repaired == 1
    assert row.passed_final == 1


def test_an_unselected_gate_gets_a_row_rather_than_being_omitted() -> None:
    """A missing row and a row of zeroes read identically in a chart; only one means 'never ran'."""
    funnel = build_funnel(
        [_report("t1", GateId.G1_STRUCTURAL_PARITY, GateStatus.PASSED)],
        selected_gates=[GateId.G1_STRUCTURAL_PARITY],
    )
    assert {row.gate for row in funnel.rows} == set(GateId)
    assert funnel.row(GateId.G4_OFF_TRAJECTORY).skipped == 1
    assert funnel.row(GateId.G4_OFF_TRAJECTORY).tasks_attempted == 0


def test_the_funnel_markdown_states_the_undecided_denominator_in_words() -> None:
    """A blank reads as an omission and a zero reads as a measurement. Neither is true."""
    funnel = build_funnel(
        [_report("t1", GateId.G6_SIGNAL_BAND, GateStatus.SKIPPED)],
        denominator_policy="undecided",
        incident_fix_rate_denominator=None,
    )
    markdown = render_funnel_markdown(funnel)
    assert "**NOT DECIDED**" in markdown
    assert "methodology decision reserved for the human" in markdown


def test_the_funnel_keeps_the_saturated_bucket_separate_from_the_refusals() -> None:
    """One list cannot express 'excluded from the denominator' AND 'kept as a control'."""
    funnel = build_funnel(
        [_report("t1", GateId.G6_SIGNAL_BAND, GateStatus.SKIPPED)],
        saturated_bucket=["already_fully_refunded_order"],
        regression_checks=["already_fully_refunded_order"],
        uncompilable=[
            UncompilableEntry(
                subject="INC-9",
                gate=GateId.G2A_OFFLINE_RESCORE,
                attempts_spent=3,
                reason="judge-typed Detection",
            )
        ],
    )
    assert funnel.saturated_bucket == ["already_fully_refunded_order"]
    assert funnel.tasks_uncompilable == 1
    markdown = render_funnel_markdown(funnel)
    assert "Gate 6 saturated bucket" in markdown
    assert "chaos-resilience regression check" in markdown
    assert "Genuinely uncompilable" in markdown


def test_a_reason_containing_a_pipe_cannot_break_the_markdown_table() -> None:
    funnel = build_funnel(
        [],
        uncompilable=[
            UncompilableEntry(
                subject="INC-9",
                gate=None,
                attempts_spent=1,
                reason="a | pipe and a\nnewline",
            )
        ],
    )
    markdown = render_funnel_markdown(funnel)
    row = next(line for line in markdown.splitlines() if "INC-9" in line)
    # Four columns, so five UNESCAPED pipes. The reason's own pipe must survive as `\|`
    # rather than be dropped: a dropped character would silently edit the recorded reason,
    # which is the one thing a taxonomy entry exists to preserve.
    assert row.replace("\\|", "").count("|") == 5, row
    assert "\\|" in row
    assert "\n" not in row


# ======================================================================================
# The real CLI
# ======================================================================================


def test_validate_is_implemented_and_no_longer_defers(tmp_path: Path) -> None:
    """The ``validate`` body exists, so it must not raise NotImplementedError any more."""
    result = runner.invoke(app, ["validate", str(tmp_path / "does-not-exist")])
    assert not isinstance(result.exception, NotImplementedError)
    assert result.exit_code != 0


def test_validate_runs_the_real_gauntlet_over_the_committed_package(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "validate",
            str(PACKAGE_DIR),
            "--bundle",
            str(BUNDLE_PATH),
            "--holdout-lock",
            str(FIXTURE_LOCK),
            "--harness-spec",
            str(HARNESS),
            "--max-attempts",
            "1",
            "--research-log",
            str(tmp_path / "iterations.jsonl"),
            "--taxonomy",
            str(tmp_path / "taxonomy.md"),
            "--report-out",
            str(tmp_path / "reports.jsonl"),
            "--funnel-out",
            str(tmp_path / "funnel.md"),
        ],
    )
    assert result.exit_code == 0, result.output
    # Semantics, not rendered presentation: the final line is JSON, which cannot be broken
    # by ANSI styling or terminal width. A CLI assertion matching styled output passed
    # locally for a 518-test suite in this project and failed in CI.
    summary = json.loads(result.output.strip().splitlines()[-1])
    assert summary["tasks"] == 3
    assert summary["passing_all_blocking_gates"] == 3
    assert summary["errored"] == 0
    assert summary["incident_fix_rate_denominator"] is None
    assert summary["denominator_policy"] == "undecided"

    reports = [
        GateReport.model_validate_json(line)
        for line in (tmp_path / "reports.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(reports) == 21  # 3 tasks x 7 gate ids
    assert (
        (tmp_path / "funnel.md")
        .read_text(encoding="utf-8")
        .startswith("# Compiler Gate Survival Funnel")
    )


def test_validate_exits_non_zero_when_nothing_ran(tmp_path: Path) -> None:
    """An empty run must not read as a clean one.

    This project has already shipped an ``audit`` command that exited 0 on an empty
    directory, so the empty case gets its own exit code rather than falling through to 0.
    """
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(app, ["validate", str(empty), "--holdout-lock", str(FIXTURE_LOCK)])
    assert result.exit_code != 0


def test_validate_fails_closed_without_a_holdout_lock(tmp_path: Path) -> None:
    from nl2vf.firewall import HoldoutLockMissingError

    result = runner.invoke(
        app,
        ["validate", str(PACKAGE_DIR), "--holdout-lock", str(tmp_path / "absent.json")],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, HoldoutLockMissingError)


def test_validate_records_the_denominator_policy_it_was_given(tmp_path: Path) -> None:
    from nl2vf.validation.corpus import (
        RELIABLE_INCIDENT_SCENARIOS,
        UNSTABLE_SCENARIOS,
    )

    # Derived from the corpus: the property is that the two policies differ by exactly the
    # unstable band, not that the denominator is any particular integer.
    reliable, unstable = len(RELIABLE_INCIDENT_SCENARIOS), len(UNSTABLE_SCENARIOS)
    assert unstable, "with an empty unstable band both policies agree and prove nothing"

    for policy, expected in (
        ("exclude_unstable", reliable),
        ("include_unstable", reliable + unstable),
    ):
        result = runner.invoke(
            app,
            [
                "validate",
                str(PACKAGE_DIR),
                "--holdout-lock",
                str(FIXTURE_LOCK),
                "--harness-spec",
                str(HARNESS),
                "--max-attempts",
                "1",
                "--denominator",
                policy,
                "--gate",
                "6",
                "--research-log",
                str(tmp_path / "iterations.jsonl"),
                "--taxonomy",
                str(tmp_path / "taxonomy.md"),
            ],
        )
        summary = json.loads(result.output.strip().splitlines()[-1])
        assert summary["denominator_policy"] == policy
        assert summary["incident_fix_rate_denominator"] == expected


def test_validate_rejects_an_unknown_denominator_policy(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["validate", str(PACKAGE_DIR), "--denominator", "whatever_makes_it_pass"],
    )
    assert result.exit_code != 0
    assert "unknown denominator policy" in result.output


def test_the_cli_exposes_no_way_to_relax_a_criterion() -> None:
    """SPEC.md §7 rule 4 at the command boundary.

    The cheapest way to make a failing taskset pass is a ``--lenient`` flag, so the option
    set is asserted not to grow one. The human treats any PR relaxing a Gate 1-6 criterion as
    needing explicit approval; a CLI option would route around that entirely.

    Asserted against the **declared parameters**, not the help text. A first version grepped
    the rendered ``--help`` output and went red on its own docstring, which says "deliberately
    no ``--lenient``" -- a reminder that matching rendered presentation is the wrong assertion
    even when the thing being asserted is right.
    """
    import typer.main

    command = typer.main.get_command(app)
    validate_cmd = command.commands["validate"]  # type: ignore[attr-defined]
    declared = {
        opt.lstrip("-").replace("-", "_").lower()
        for param in validate_cmd.params
        for opt in getattr(param, "opts", [])
    }
    forbidden = ("lenient", "relax", "threshold", "tolerance", "skip_adversary", "force_pass")
    offenders = sorted(name for name in declared if any(word in name for word in forbidden))
    assert not offenders, (
        f"`nl2vf validate` declares option(s) {offenders} that suggest a relaxable criterion"
    )
    # And the denominator choice defaults to refusing to decide, rather than to a plausible
    # option someone would then never revisit.
    assert "denominator" in declared
    denominator = next(
        param for param in validate_cmd.params if "--denominator" in getattr(param, "opts", [])
    )
    assert denominator.default == DenominatorPolicy.UNDECIDED.value


# ======================================================================================
# tools/check_append_only_merge.py -- its arithmetic, after its own bug
# ======================================================================================


def _records(*lines: str):
    import collections
    import json as _j

    return collections.Counter(
        _j.dumps(_j.loads(line), sort_keys=True, separators=(",", ":")) for line in lines
    )


def _rec(iteration_id: str, delta: str = "x") -> str:
    import json as _j

    return _j.dumps(
        {
            "iteration_id": iteration_id,
            "agent": "t",
            "subsystems": ["validation"],
            "bottleneck": "b",
            "baseline": "b",
            "delta": delta,
            "counterevidence": "a concrete failing case",
            "recorded_at": "2026-12-11T00:00:00+00:00",
        }
    )


def test_the_append_only_check_passes_a_correct_two_sided_append() -> None:
    """Both sides appending the SAME record independently must require it ONCE.

    The first version of this check summed the two new-append sets instead of taking their
    union, so it demanded two copies and reported a spurious LOST on 30 records of a
    perfectly correct merge. A check that cries wolf on a correct merge is worse than no
    check, because the next real finding gets waved through with it.
    """
    from tools.check_append_only_merge import check

    base = _records(_rec("old"))
    shared = _rec("carried")
    ours = _records(_rec("old"), shared, _rec("mine"))
    theirs = _records(_rec("old"), shared, _rec("theirs"))
    merged = _records(_rec("old"), shared, _rec("mine"), _rec("theirs"))
    assert check(base, ours, theirs, merged) == []


def test_the_append_only_check_still_catches_a_resurrection() -> None:
    """The half a human reviewer misses: a record one side deliberately superseded.

    Union cannot tell "the other side added this" from "my history replaced this", which is
    how a union merge silently un-deletes exactly the entries that were superseded.
    """
    from tools.check_append_only_merge import check

    superseded = _rec("legacy", delta="stale")
    base = _records(superseded)
    ours = _records(_rec("legacy", delta="corrected"))  # we replaced it
    theirs = _records(superseded, _rec("new"))  # they never touched it
    resurrecting = _records(superseded, _rec("legacy", delta="corrected"), _rec("new"))

    problems = check(base, ours, theirs, resurrecting)
    assert any(problem.startswith("RESURRECTED") for problem in problems), problems


def test_the_append_only_check_still_catches_a_dropped_record() -> None:
    from tools.check_append_only_merge import check

    base = _records()
    ours = _records(_rec("mine"))
    theirs = _records(_rec("theirs"))
    lossy = _records(_rec("theirs"))  # ours dropped
    problems = check(base, ours, theirs, lossy)
    assert any(problem.startswith("LOST") for problem in problems), problems


# ======================================================================================
# Invariant 2 is FATAL, not a soft report (audit BLOCKING 3)
# ======================================================================================


def test_a_holdout_leak_via_the_bundle_is_fatal_not_an_errored_report(
    tmp_path: Path, bundle
) -> None:
    """RED: a leak arriving through the bundle must RAISE, not become an ERRORED row.

    Invariant 2 is explicit that leakage is fatal and non-recoverable, because it invalidates
    every holdout number the project reports. An ``ERRORED`` report is something a caller can
    read past: the funnel tallies it in its own column, the run continues, and the exit code
    is whatever the other gates made it. The first version swallowed exactly this.

    Built by sealing a lock whose holdout list contains one of the bundle's OWN trace ids, so
    the leak arrives the way a real one would -- through the inputs, not through a bad
    argument.
    """
    from nl2vf.firewall import HoldoutLeakageError, write_holdout_lock

    leaky = tmp_path / "leaky_lock.json"
    leaked_id = bundle.failing_traces[0].trace_id
    write_holdout_lock(
        [leaked_id],
        leaky,
        compile_trace_ids=["some-other-compile-id"],
        holdout_fraction=0.4,
        note="TEST LOCK: deliberately lists a bundle trace id as holdout.",
    )

    with pytest.raises(HoldoutLeakageError):
        validate_package(
            PACKAGE_DIR,
            config=_config(tmp_path, holdout_lock_path=leaky),
            bundle=bundle,
        )


def test_a_leak_is_not_merely_counted_in_the_funnel(tmp_path: Path, bundle) -> None:
    """The failure mode the soft report created: a leak that a caller can ignore.

    Asserts the negative directly -- no GauntletResult is produced at all, so there is
    nothing for a funnel to tally and no exit code for the leak to be lost in.
    """
    from nl2vf.firewall import HoldoutLeakageError, write_holdout_lock

    leaky = tmp_path / "leaky_lock.json"
    write_holdout_lock(
        [bundle.control_traces[0].trace_id],
        leaky,
        compile_trace_ids=["unrelated"],
        holdout_fraction=0.4,
        note="TEST LOCK",
    )
    result = None
    with pytest.raises(HoldoutLeakageError):
        result = validate_package(
            PACKAGE_DIR,
            config=_config(tmp_path, holdout_lock_path=leaky),
            bundle=bundle,
        )
    assert result is None


def test_the_cli_surfaces_a_holdout_leak_as_a_nonzero_exit(tmp_path: Path, bundle) -> None:
    from nl2vf.firewall import HoldoutLeakageError, write_holdout_lock

    leaky = tmp_path / "leaky_lock.json"
    write_holdout_lock(
        [bundle.failing_traces[0].trace_id],
        leaky,
        compile_trace_ids=["unrelated"],
        holdout_fraction=0.4,
        note="TEST LOCK",
    )
    result = runner.invoke(
        app,
        [
            "validate",
            str(PACKAGE_DIR),
            "--bundle",
            str(BUNDLE_PATH),
            "--holdout-lock",
            str(leaky),
            "--max-attempts",
            "1",
        ],
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, HoldoutLeakageError)


# ======================================================================================
# Gate 2B's population half, tested directly (re-audit follow-up)
# ======================================================================================


def _g2b(task: str, status: GateStatus) -> GateReport:
    return GateReport(
        task_id=task,
        gate=GateId.G2B_SANDBOX_REPLAY,
        status=status,
        attempt=1,
        reason="synthetic",
    )


def test_the_control_population_rate_is_tested_directly_not_only_its_constant() -> None:
    """Gate 2B's criterion is two numbers doing two jobs; both halves need a test.

    An untested half of a criterion is how that half gets dropped later: a future refactor
    that collapsed the population rate back into the per-control comparison would reintroduce
    exactly the relaxation an audit caught, and nothing would go red. Only the constant was
    pinned before this.
    """
    from nl2vf.validation.gauntlet import control_replay_population_rate

    ids = ["c1", "c2", "c3"]
    all_pass = [_g2b(task, GateStatus.PASSED) for task in ids]
    assert control_replay_population_rate(all_pass, ids) == 1.0

    two_of_three = [
        _g2b("c1", GateStatus.PASSED),
        _g2b("c2", GateStatus.PASSED),
        _g2b("c3", GateStatus.FAILED),
    ]
    assert control_replay_population_rate(two_of_three, ids) == pytest.approx(2 / 3)


def test_an_empty_control_population_is_none_not_a_perfect_score() -> None:
    """A rate over no population is not a satisfied criterion.

    ``1.0`` here would be a perfect score earned by having nothing to check -- the exact
    shape this subsystem exists to refuse, and the reason the saturation and calibration
    statistics are tri-state too.
    """
    from nl2vf.validation.gauntlet import control_replay_population_rate

    assert control_replay_population_rate([], []) is None
    # Controls exist but no Gate 2B report does: still not measured.
    assert control_replay_population_rate([], ["c1", "c2"]) is None
    # A report for a task that is not a control must not be counted either.
    unrelated = [_g2b("not-a-control", GateStatus.PASSED)]
    assert control_replay_population_rate(unrelated, ["c1"]) is None


def test_the_population_rate_brackets_the_95_percent_floor() -> None:
    """Either side of the floor, with the integer counts that can actually produce them.

    19/20 is exactly 0.95 and MEETS the floor (it is `>=`); 18/19 is 0.9474 and does not.
    Pinning the boundary matters because `>` versus `>=` is the same class of one-character
    error as the `< 0.95` the audit caught.
    """
    from nl2vf.validation.gates.gate2b import CONTROL_REPLAY_POPULATION_FLOOR
    from nl2vf.validation.gauntlet import control_replay_population_rate

    at_floor_ids = [f"c{index}" for index in range(20)]
    at_floor = [
        _g2b(task, GateStatus.PASSED if index < 19 else GateStatus.FAILED)
        for index, task in enumerate(at_floor_ids)
    ]
    rate = control_replay_population_rate(at_floor, at_floor_ids)
    assert rate == pytest.approx(0.95)
    assert rate >= CONTROL_REPLAY_POPULATION_FLOOR

    below_ids = [f"c{index}" for index in range(19)]
    below = [
        _g2b(task, GateStatus.PASSED if index < 18 else GateStatus.FAILED)
        for index, task in enumerate(below_ids)
    ]
    below_rate = control_replay_population_rate(below, below_ids)
    assert below_rate == pytest.approx(18 / 19)
    assert below_rate < CONTROL_REPLAY_POPULATION_FLOOR


def test_a_skipped_or_errored_control_does_not_count_as_a_population_pass() -> None:
    """Only PASSED counts. The funnel's rule applied to the population rate too."""
    from nl2vf.validation.gauntlet import control_replay_population_rate

    ids = ["c1", "c2"]
    mixed = [_g2b("c1", GateStatus.PASSED), _g2b("c2", GateStatus.SKIPPED)]
    assert control_replay_population_rate(mixed, ids) == pytest.approx(0.5)
    errored = [_g2b("c1", GateStatus.PASSED), _g2b("c2", GateStatus.ERRORED)]
    assert control_replay_population_rate(errored, ids) == pytest.approx(0.5)


def test_the_real_run_reports_the_population_rate_on_the_result(tmp_path: Path, bundle) -> None:
    """End to end: the rate reaches the GauntletResult and the funnel text, not just a helper."""
    result = validate_package(PACKAGE_DIR, config=_config(tmp_path), bundle=bundle)
    assert result.control_replay_population_rate == 1.0
    assert any("population criterion" in note for note in result.notes)
    assert any("scored exactly 1.0" in note for note in result.notes)


# ======================================================================================
# Gate 6's join key: the carrier #36 adds, and what a NULL one must mean
# ======================================================================================


def test_the_carrier_exists_and_is_null_on_the_committed_plans(tmp_path: Path) -> None:
    """#36 has landed: `TaskPlan.scenario_id` exists and is null until re-extraction.

    This test previously asserted the attribute was ABSENT, with a note that the assertion
    would flip when #36 landed and that the behavioural assertion below was what kept the
    code correct either way. It flipped, the behaviour did not, and the `getattr` read in
    `scenario_id_for_task` is why -- the two PRs met at that line with no change to it.

    What is pinned now is the post-#36 state: the field is declared, every committed plan
    carries `None`, and the resolution is therefore `None` rather than something invented.
    """
    from nl2vf.compiler.plan import TaskPlan
    from nl2vf.validation import load_package
    from nl2vf.validation.gauntlet import scenario_id_for_task

    assert "scenario_id" in TaskPlan.model_fields

    package = load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)
    for task in package.tasks:
        assert task.plan.scenario_id is None, task.task_id
        assert scenario_id_for_task(task) is None, task.task_id


def test_a_null_carrier_stays_inert_rather_than_mis_joining() -> None:
    """#36 commits plans with `scenario_id: null` until the corpus is re-extracted.

    The only safe reading of null is "no join key". Falling back to the task id, or to the
    first aggregate, would produce a confident band verdict about a scenario nobody matched
    -- the silent mis-join the opaque id exists to prevent.
    """
    from nl2vf.validation.gauntlet import scenario_id_for_task

    class PlanWithNullCarrier:
        task_id = "t"
        scenario_id = None

    class Task:
        task_id = "t"
        plan = PlanWithNullCarrier()

    assert scenario_id_for_task(Task()) is None  # type: ignore[arg-type]


def test_a_populated_carrier_is_used_as_the_join_key() -> None:
    """And once the corpus is re-extracted, the carrier is picked up with no change here."""
    from nl2vf.validation.corpus import scenario_id_for
    from nl2vf.validation.gauntlet import scenario_id_for_task

    derived = scenario_id_for("disputed_order_refund_attempt")

    class PlanWithCarrier:
        scenario_id = derived

    class Task:
        task_id = "t"
        plan = PlanWithCarrier()

    assert scenario_id_for_task(Task()) == derived  # type: ignore[arg-type]


def test_an_explicit_override_beats_the_carrier() -> None:
    """So a task whose plan predates the carrier can still be mapped by a caller."""
    from nl2vf.validation.corpus import scenario_id_for
    from nl2vf.validation.gauntlet import scenario_id_for_task

    class PlanWithCarrier:
        scenario_id = scenario_id_for("disputed_order_refund_attempt")

    class Task:
        task_id = "t"
        plan = PlanWithCarrier()

    override = scenario_id_for("chargebacked_order_refund_attempt")
    assert scenario_id_for_task(Task(), {"t": override}) == override  # type: ignore[arg-type]


def test_gate6_reads_inert_on_the_committed_package(tmp_path: Path, bundle) -> None:
    """End to end: SKIPPED, scenario_matched=0.0, and nothing written to the taxonomy.

    This is the state #36 expects of Gate 6 while the corpus is un-extracted, asserted on the
    real package rather than described.
    """
    from nl2vf.contracts import GateId
    from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names

    taxonomy = tmp_path / "taxonomy.md"
    result = validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            taxonomy=taxonomy,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    gate6 = [r for r in result.reports if r.gate is GateId.G6_SIGNAL_BAND]
    assert gate6
    for report in gate6:
        assert report.status is GateStatus.SKIPPED, report.reason
        assert report.measurements["scenario_matched"] == 0.0
        assert "NOT MEASURED for this task" in report.reason
    # The corpus-level saturated bucket is still recorded -- inert for the TASK is not inert
    # for the §9.25 record.
    assert taxonomy.exists()
    assert "Gate 6 saturated" in taxonomy.read_text(encoding="utf-8")


def test_the_manifest_and_the_plans_must_agree_on_the_join_key(tmp_path: Path) -> None:
    """RED: a stale manifest is refused rather than silently changing Gate 6's verdict.

    #36 publishes Gate 6's join key in two places -- `PackagePlan.scenario_ids` so a joiner
    need not load a plan, and `TaskPlan.scenario_id` per task. Two sources of one truth. #36
    validates that each published id is well formed; that is a different claim from the
    published list matching the plans.

    If they drift, Gate 6 either joins on a key no task carries (a confident band verdict
    about the wrong scenario) or reports inert while the plans do carry keys (seven gates
    silently becoming six). Both are the silent-mis-join shape, so the loader refuses.
    """
    import json
    import shutil

    from nl2vf.validation.corpus import scenario_id_for
    from nl2vf.validation.package import PackageLayoutError, load_package

    copy = tmp_path / "pkg"
    shutil.copytree(PACKAGE_DIR, copy)
    module = next(p for p in copy.iterdir() if (p / "nl2vf_manifest.json").is_file())
    manifest_path = module / "nl2vf_manifest.json"

    # Baseline: the committed package agrees (both empty, pre-re-extraction).
    assert load_package(copy, lock_path=FIXTURE_LOCK).manifest.scenario_ids == []

    # Now publish a key no plan carries.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["scenario_ids"] = [scenario_id_for("disputed_order_refund_attempt")]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    with pytest.raises(PackageLayoutError, match="two sources of Gate 6's join key"):
        load_package(copy, lock_path=FIXTURE_LOCK)


# ======================================================================================
# (b) "none exist because none can" and "none measured yet" are different facts
# ======================================================================================


def test_the_funnel_says_the_regression_class_is_STRUCTURALLY_ABSENT() -> None:
    """RED-first: an empty regression-check list must say WHY it is empty.

    §9.25 rule 3 keeps saturated scenarios as chaos-resilience regression checks -- the
    control that catches an optimizer which fixes seven incidents while breaking one the
    baseline already handled. Pre-screening removes, BY CONSTRUCTION, every scenario the
    baseline passes, which IS that set. So on a pre-screened corpus the list is empty not
    because nothing was measured but because nothing can qualify.

    Printing an empty list conflates that with "not measured yet", and only one of the two is
    a problem. The funnel has to distinguish them.
    """
    funnel = build_funnel(
        [_report("t1", GateId.G6_SIGNAL_BAND, GateStatus.PASSED)],
        saturated_bucket=[],
        regression_checks=[],
        regression_checks_structurally_absent=True,
    )
    assert funnel.regression_checks_structurally_absent is True
    markdown = render_funnel_markdown(funnel)
    assert "STRUCTURALLY ABSENT" in markdown
    assert "none can qualify" in markdown
    # ...and the not-measured case must read differently.
    unmeasured = build_funnel(
        [_report("t1", GateId.G6_SIGNAL_BAND, GateStatus.SKIPPED)],
        regression_checks=[],
        regression_checks_structurally_absent=False,
    )
    assert "STRUCTURALLY ABSENT" not in render_funnel_markdown(unmeasured)


# ======================================================================================
# (c) Gate 1's gold check is the reference evidence Gate 6 lacks
# ======================================================================================


def test_gate1s_gold_verdict_becomes_gate6s_reference_evidence(tmp_path: Path) -> None:
    """RED-first: the highest-value fix. Pre-screening admits IMPOSSIBLE tasks.

    The pre-screen selects for "the baseline fails", and that is the same selection that
    admits tasks no agent can solve. Those would sit in the Incident Fix Rate denominator
    depressing every arm equally -- destroying the discrimination the expansion was meant to
    buy. "Hard" and "discriminating" are not the same property.

    Gate 1 already generates the missing evidence: `gold_reward == 1.0` proves a passing
    trajectory EXISTS. So Gate 1's per-task verdict is exactly Gate 6's `reference_passed`,
    and wiring it converts `impossibility_unmeasured` into measured.

    Tri-state preserved: gold passing -> True; gold measurably failing -> False; gold check
    unable to run -> absent, never False. A missing measurement must not become a claim.
    """
    from nl2vf.validation.gauntlet import reference_passed_from_gate1

    sid = _derived_sid("some_scenario")
    passing = _report("t1", GateId.G1_STRUCTURAL_PARITY, GateStatus.PASSED)
    passing = passing.model_copy(update={"measurements": {"gold_reward": 1.0}})
    assert reference_passed_from_gate1([passing], {"t1": sid}) == {sid: True}

    failing = _report("t2", GateId.G1_STRUCTURAL_PARITY, GateStatus.FAILED)
    failing = failing.model_copy(update={"measurements": {"gold_reward": 0.0}})
    assert reference_passed_from_gate1([failing], {"t2": sid}) == {sid: False}

    # Gold check could not run -> ABSENT, not False.
    unrun = _report("t3", GateId.G1_STRUCTURAL_PARITY, GateStatus.FAILED)
    assert reference_passed_from_gate1([unrun], {"t3": sid}) == {}

    # A task with no scenario id contributes nothing, because the key is the join.
    assert reference_passed_from_gate1([passing], {}) == {}


def test_an_impossible_scenario_is_flagged_once_gate1_supplies_the_evidence() -> None:
    """The consequence: a task the pre-screen let through is now caught rather than counted.

    Without Gate 1's evidence a 0/5 scenario reads as a reliable incident -- the band Gate 6
    wants. With it, a 0/5 scenario whose gold ALSO fails is flagged impossible and routed to
    the taxonomy, instead of silently depressing every arm's fix rate.
    """
    from nl2vf.contracts import ScenarioBaselineSummary, TraceClass, WorkloadId
    from nl2vf.validation.bands import Band, build_band_report

    sid = _derived_sid("an_impossible_scenario")
    summary = ScenarioBaselineSummary.from_classes(
        scenario_id=sid,
        baseline_agent="b",
        classes=[TraceClass.INCIDENT] * 5,
        seeds=[1, 2, 3, 4, 5],
        workload=WorkloadId.OPS_SQL_AGENT,
    )
    # No evidence: a reliable incident, impossibility merely unmeasured.
    bare = build_band_report([summary])
    assert bare.scenarios[0].band is Band.RELIABLE_INCIDENT
    assert bare.impossible == ()
    assert len(bare.impossibility_unmeasured) == 1

    # Gate 1 says the gold fails too -> impossible, and now visible.
    measured = build_band_report([summary], reference_passed={sid: False})
    assert len(measured.impossible) == 1
    assert measured.impossibility_unmeasured == ()


def test_the_wiring_fires_in_a_real_run_not_only_in_the_helper(tmp_path: Path, bundle) -> None:
    """End to end: Gate 1's gold verdict reaches Gate 6's measurements in a real gauntlet run.

    A helper that works in isolation while nothing calls it is the gap agent5 documented when
    its five call sites reported NOT VERIFIED against a function that did not exist. So this
    drives `validate_package` and reads Gate 6's own report rather than the helper.

    The committed package maps to no scenario, so the evidence has nowhere to land -- which is
    itself the assertion: `impossibility_unmeasured` stays honest rather than being filled in
    with a guess. With a scenario mapping supplied, the evidence lands.
    """
    from nl2vf.contracts import GateId
    from nl2vf.validation import load_package
    from nl2vf.validation.corpus import (
        RELIABLE_INCIDENT_SCENARIOS,
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    package = load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)
    incident = package.incidents()[0]
    # Any reliable incident will do, chosen from the corpus rather than named: on the v2
    # corpus `refund_window_boundary_day_31` was 0/5, and on v3 it is 2/5 and therefore
    # UNSTABLE. Naming it here would have made this test a claim about one scenario's seed
    # luck instead of about the wiring.
    scenario = sorted(RELIABLE_INCIDENT_SCENARIOS)[0]
    sid = _derived_sid(scenario)

    # Measure the SAME run without the mapping first, so the assertion below is a difference
    # rather than a literal. A literal was what made the superseded version of this test
    # depend on the corpus having 5 reliable incidents.
    unmapped = validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    before = next(
        r
        for r in unmapped.reports
        if r.gate is GateId.G6_SIGNAL_BAND and r.task_id == incident.task_id
    ).measurements["impossibility_unmeasured"]

    config = _config(
        tmp_path,
        summaries=measured_summaries(),
        families=families_by_id(),
        scenario_names=scenario_names(),
        scenario_for_task={incident.task_id: sid},
    )
    result = validate_package(PACKAGE_DIR, config=config, bundle=bundle)

    gate1 = next(
        r
        for r in result.reports
        if r.gate is GateId.G1_STRUCTURAL_PARITY and r.task_id == incident.task_id
    )
    assert gate1.measurements["gold_reward"] == 1.0, "premise: this task's gold passes"

    gate6 = next(
        r
        for r in result.reports
        if r.gate is GateId.G6_SIGNAL_BAND and r.task_id == incident.task_id
    )
    # The scenario is a 0/5 reliable incident, and Gate 1 proved a passing trajectory exists,
    # so impossibility is now MEASURED (and negative) rather than unmeasured.
    assert gate6.measurements["impossible_scenarios"] == 0.0
    assert gate6.measurements["impossibility_unmeasured"] == before - 1.0, (
        f"Gate 1's gold verdict should have converted exactly this scenario from unmeasured: "
        f"{before} unmeasured without the mapping, "
        f"{gate6.measurements['impossibility_unmeasured']} with it"
    )
    assert gate6.status is GateStatus.PASSED, gate6.reason


def test_the_gauntlet_itself_decides_whether_the_class_is_structurally_absent(
    tmp_path: Path, bundle
) -> None:
    """RED-first: fix (b) was declared and unit-tested but NOTHING SET IT in a real run.

    `FunnelReport.regression_checks_structurally_absent` existed and `build_funnel` accepted
    it, and my own unit test passed it directly -- so the STRUCTURALLY ABSENT message could
    only ever fire in that test. In a real gauntlet run the flag was permanently False, which
    happened to be right on a corpus that retains a saturated set and would have been
    silently wrong on a fully pre-screened one.

    That is the same "wired is not checked" gap agent5 documented: a helper nobody calls
    refuses nothing, and a flag nobody sets reports nothing. Found in my own work, which is
    why this end-to-end assertion exists alongside the unit one.

    The decision belongs to the gauntlet because only it sees the band report. Absent means
    chaos scenarios WERE measured at k >= MIN_SATURATION_SEEDS and none saturated; no chaos
    measured at all is "not measured", a different fact that must not read as absence.
    """
    from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names

    result = validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    assert result.regression_checks, "premise: this corpus retains saturated scenarios"
    assert result.regression_checks_structurally_absent is False
    assert "STRUCTURALLY ABSENT" not in render_funnel_markdown(result.funnel())


def test_a_fully_pre_screened_corpus_sets_structurally_absent(tmp_path: Path, bundle) -> None:
    """And the True branch fires on the corpus shape that produces it.

    Pre-screening for "the baseline fails" removes every scenario the baseline passes, which
    IS §9.25 rule 3's regression set -- so zero saturated among measured chaos scenarios
    means the class cannot exist, not that it was never looked for.
    """
    from nl2vf.contracts import ScenarioBaselineSummary, TraceClass, WorkloadId

    screened = [
        ScenarioBaselineSummary.from_classes(
            scenario_id=_derived_sid(f"screened_{index:02d}"),
            baseline_agent="claude-haiku-4-5-20251001",
            classes=[TraceClass.INCIDENT] * 5,
            seeds=[1, 2, 3, 4, 5],
            workload=WorkloadId.OPS_SQL_AGENT,
        )
        for index in range(8)
    ]
    result = validate_package(
        PACKAGE_DIR, config=_config(tmp_path, summaries=screened), bundle=bundle
    )
    assert result.regression_checks == []
    assert result.regression_checks_structurally_absent is True
    markdown = render_funnel_markdown(result.funnel())
    assert "STRUCTURALLY ABSENT" in markdown
    assert "none can qualify" in markdown


def test_a_real_run_records_the_corpus_provenance_and_refuses_a_mixed_one(
    tmp_path: Path, bundle
) -> None:
    """RED-first, end-to-end. The guard must fire through `validate_package`, not only alone.

    This is the fourth instance of a defect family already recorded three times in
    `research_log/`: a guard that passes its tests while never being reached. `label_boundary`
    reported NOT VERIFIED against a helper that did not exist; Gate 2B's relaxed control
    comparison was unreachable on this taskset; `regression_checks_structurally_absent` was
    declared, accepted and unit-tested while nothing in a real run ever set it. Each time the
    unit test passed by supplying the value directly. So the assertion here drives the real
    path and reads the real result.
    """
    from nl2vf.validation.corpus import (
        BASELINE_AGENT,
        EMISSION_SEEDS,
        K,
        families_by_id,
        measured_summaries,
        scenario_names,
    )
    from nl2vf.validation.gauntlet import CorpusProvenanceError

    result = validate_package(
        PACKAGE_DIR,
        config=_config(
            tmp_path,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    assert result.corpus_baseline_agent == BASELINE_AGENT
    assert result.corpus_k == K
    assert tuple(result.corpus_seeds) == EMISSION_SEEDS
    assert any(
        BASELINE_AGENT in note and str(EMISSION_SEEDS[0]) in note for note in result.notes
    ), "the run must SAY what it measured; provenance in a docstring is not provenance"

    # And a corpus spanning two baselines must stop the run rather than average them. It is
    # re-raised past the broad gate handler for the same reason the holdout errors are: an
    # ERRORED row is something a caller can read past.
    mixed = (
        *measured_summaries()[:4],
        *measured_summaries(baseline_agent="some-other-baseline")[4:8],
    )
    with pytest.raises(CorpusProvenanceError, match="baseline"):
        validate_package(
            PACKAGE_DIR,
            config=_config(
                tmp_path,
                summaries=mixed,
                families=families_by_id(),
                scenario_names=scenario_names(),
            ),
            bundle=bundle,
        )
