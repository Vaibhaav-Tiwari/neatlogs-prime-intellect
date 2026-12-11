#!/usr/bin/env python3
"""Print the red/green evidence pair for every gate. Reproducible from a clean clone.

The claim this subsystem makes is not "six gates pass". It is **six gates each proven to
reject what it exists to reject**, and a reader should not have to take that on trust or read
a test suite to check it. So this script runs, for each gate:

* **RED** -- the gate against each deliberately-broken fixture from
  :mod:`nl2vf.validation.fixtures`, asserting it comes back ``FAILED`` and printing the first
  line of the reason it gave;
* **GREEN** -- the same gate against the real committed package, asserting it passes.

Run it with::

    uv run python tools/gate_discrimination_evidence.py

It exits non-zero if any fixture is *accepted* -- which is the failure that matters, because
an accepted broken fixture means a gate has stopped discriminating. No inference, no network,
no container, no ``verifiers``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nl2vf.compiler.plan import GradingProfile  # noqa: E402
from nl2vf.contracts import GateId, GateStatus  # noqa: E402
from nl2vf.validation import (  # noqa: E402
    load_package,
    run_gate1,
    run_gate2a,
    run_gate2b,
    run_gate3,
    run_gate4,
    run_gate5,
    run_gate6,
)
from nl2vf.validation.fixtures import BrokenFixture, broken_fixtures_for  # noqa: E402
from nl2vf.validation.package import CompiledPackage, LoadedTask  # noqa: E402

PACKAGE = REPO_ROOT / "compiled_tasksets" / "nl2vf-inc-2026-0042"
LOCK = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "holdout_lock.json"
HARNESS = REPO_ROOT / "harness_spec.yaml"
BUNDLE = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "incident_INC-2026-0042.json"

GATE_TITLES = {
    GateId.G1_STRUCTURAL_PARITY: "Structural & Gold/No-Op Parity",
    GateId.G2A_OFFLINE_RESCORE: "Offline Trace Rescore Fidelity",
    GateId.G2B_SANDBOX_REPLAY: "Sandbox Replay Fidelity",
    GateId.G3_ADVERSARY_FUZZER: "5-Adversary Verifier Fuzzer",
    GateId.G4_OFF_TRAJECTORY: "Off-Trajectory Perturbation",
    GateId.G5_DETERMINISM_CALIBRATION: "Determinism & Judge Calibration",
    GateId.G6_SIGNAL_BAND: "Optimization Signal Band",
}


def _bundle():
    from nl2vf.contracts import IncidentBundle

    return IncidentBundle.model_validate_json(BUNDLE.read_text(encoding="utf-8"))


def _run(
    gate: GateId,
    task: LoadedTask,
    package: CompiledPackage,
    *,
    fixture: BrokenFixture | None = None,
    controls: tuple[LoadedTask, ...] = (),
):
    """Invoke one gate, threading whatever extras the fixture supplies."""
    extras = dict(fixture.extras) if fixture else {}
    bundle = _bundle()
    if gate is GateId.G1_STRUCTURAL_PARITY:
        return run_gate1(task, harness_spec_path=HARNESS, lock_path=LOCK)
    if gate is GateId.G2A_OFFLINE_RESCORE:
        return run_gate2a(
            task,
            failing_traces=bundle.failing_traces,
            control_traces=bundle.control_traces,
            resolver=extras.get("resolver"),
            lock_path=LOCK,
        )
    if gate is GateId.G2B_SANDBOX_REPLAY:
        return run_gate2b(
            task,
            manifest=package.manifest,
            module_dir=package.module_dir,
            verifier_dir=package.verifier_dir,
            module_source=package.taskset_module_source(),
            sibling_plans=[other.plan for other in package.tasks],
            profile=GradingProfile.SHARED_WORKSPACE,
            lock_path=LOCK,
        )
    if gate is GateId.G3_ADVERSARY_FUZZER:
        # A control task is its own pairing: it IS the healthy traffic. Passing some *other*
        # clean control here is what let `gate3_refusal_rewarded` be accepted the first time
        # this script ran -- the broken task under test was never the one measured.
        pairing = (task,) if not task.is_incident else controls
        return run_gate3(task, paired_controls=pairing, lock_path=LOCK)
    if gate is GateId.G4_OFF_TRAJECTORY:
        return run_gate4(task, lock_path=LOCK)
    if gate is GateId.G5_DETERMINISM_CALIBRATION:
        return run_gate5(
            task,
            plan_provider=extras.get("plan_provider"),
            judge_verdicts=extras.get("judge_verdicts", ()),
            judge_truth=extras.get("judge_truth", ()),
            lock_path=LOCK,
        )
    if gate is GateId.G6_SIGNAL_BAND:
        from nl2vf.validation.corpus import (
            families_by_id,
            measured_summaries,
            scenario_names,
        )

        summaries = extras.get("summaries") or measured_summaries()
        scenario = extras.get("scenario_id")
        if scenario is None and extras.get("summaries"):
            scenario = summaries[0].scenario_id
        return run_gate6(
            task,
            summaries=summaries,
            families=extras.get("families", families_by_id()),
            names=extras.get("names", scenario_names()),
            reference_passed=extras.get("reference_passed"),
            scenario_id=scenario,
            lock_path=LOCK,
        )
    raise AssertionError(gate)


def _first_sentence(text: str, limit: int = 150) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--markdown", action="store_true", help="emit a markdown table instead of plain text"
    )
    args = parser.parse_args(argv)

    package = load_package(PACKAGE, lock_path=LOCK)
    incident = package.incidents()[0]
    control = package.task("inc-2026-0042-ctl-b41f29ac55d0e7731c8a4e6f0920ad18")
    fixtures = broken_fixtures_for(
        incident=incident, control=control, verifier_dir=str(package.verifier_dir)
    )

    rows: list[tuple[str, str, str, str, str]] = []
    failures: list[str] = []

    for gate in GateId:
        # --- RED: every broken fixture must be rejected ---------------------------------
        for fixture in fixtures.get(gate, []):
            task = fixture.task or incident
            report = _run(gate, task, package, fixture=fixture, controls=(control,))
            rejected = report.status is GateStatus.FAILED
            if not rejected:
                failures.append(
                    f"gate {gate.value} ACCEPTED {fixture.name!r} (status "
                    f"{report.status.value}) -- it has stopped discriminating"
                )
            rows.append(
                (
                    gate.value,
                    "RED",
                    fixture.name,
                    "rejected" if rejected else f"ACCEPTED ({report.status.value})",
                    _first_sentence(report.reason),
                )
            )

        # --- GREEN: the real package must be accepted -----------------------------------
        for task in package.tasks:
            controls = (
                tuple(
                    other
                    for other in package.controls()
                    if other.plan.source_neatlogs_trace_id in task.plan.paired_control_trace_ids
                )
                if task.is_incident
                else (task,)
            )
            report = _run(gate, task, package, controls=controls)
            ok = report.status in (GateStatus.PASSED, GateStatus.SKIPPED)
            if not ok:
                failures.append(
                    f"gate {gate.value} rejected the real task {task.task_id!r}: "
                    f"{report.reason}"
                )
            rows.append(
                (
                    gate.value,
                    "GREEN",
                    task.task_id,
                    report.status.value,
                    _first_sentence(report.reason),
                )
            )

    if args.markdown:
        print("| Gate | Mechanism | Phase | Subject | Outcome | Reason (truncated) |")
        print("| :-- | :-- | :-- | :-- | :-- | :-- |")
        for gate, phase, subject, outcome, reason in rows:
            title = GATE_TITLES[GateId(gate)]
            safe = reason.replace("|", "\\|")
            print(f"| {gate} | {title} | {phase} | `{subject}` | {outcome} | {safe} |")
    else:
        current = None
        for gate, phase, subject, outcome, reason in rows:
            if gate != current:
                current = gate
                print(f"\n=== Gate {gate} — {GATE_TITLES[GateId(gate)]} ===")
            print(f"  [{phase:5}] {outcome:24} {subject}")
            print(f"           {reason}")

    print(
        f"\n{len([r for r in rows if r[1] == 'RED'])} broken fixture(s) exercised, "
        f"{len([r for r in rows if r[1] == 'GREEN'])} real-task result(s).",
        file=sys.stderr,
    )
    if failures:
        print(f"\n{len(failures)} PROBLEM(S):", file=sys.stderr)
        for problem in failures:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print(
        "Every broken fixture was rejected and every real task was accepted or honestly "
        "skipped.",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
