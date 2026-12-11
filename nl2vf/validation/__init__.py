"""[Agent 4] The 6-Gate Compiler Validation & Fuzzing Engine (SPEC.md §5 Subsystem E).

These gates decide which compiled tasks are allowed to produce numbers, so every §6 result
rests on them. The deliverable is therefore **not** "six gates that pass" -- it is six gates
each proven to reject what it exists to reject. A gate that runs but does not discriminate is
worse than no gate, because it certifies a broken task with a green check.

    from nl2vf.validation import GauntletConfig, repair_and_validate, validate_package

    result = validate_package("compiled_tasksets/nl2vf-inc-2026-0042", bundle=bundle)
    print(render_funnel_markdown(result.funnel()))

The discrimination is testable, and that is the point of the layout:
:mod:`nl2vf.validation.fixtures` ships a deliberately-broken artifact per gate, built by
mutating a real compiled package, and ``tests/test_gate*.py`` asserts each rejection. Each
was observed RED against the broken fixture before being made green against the good one.

**What a clean run does not establish.** Each gate carries its own qualification in its
``GateReport.reason`` rather than in a footnote, because a pass that reads stronger than it is
does more damage than a fail:

* **Gate 1** is structurally blind to world-sufficiency. ``--only-gold`` replays the gold
  *literal*, so it passes whether or not the world could have produced the values the gold
  used. Solvability is established by :mod:`nl2vf.compiler.sufficiency` at compile time.
* **Gate 2B** ran under **shared** grading. ``ScoringConfig(mode="isolated")`` needs a
  backend with ``SUPPORTS_TASK_IMAGES`` and there is none here, so anti-gaslighting holds and
  anti-tampering does **not**. Withheld material is protected by *placement* alone -- there is
  no sandbox boundary behind it -- which is why placement is checked directly rather than
  trusted. Isolation is opt-in and its three controls default to OFF, so the gate asserts
  them instead of inferring them. And the isolation tests **skip in CI** (GitHub runners have
  no user namespaces): a green CI run is not evidence that isolation works.
* **Gate 5**'s judge calibration has no judge to calibrate on the Workload 1 taskset, which is
  reported as not-applicable rather than as a pass.
* **Gate 6**'s per-task rollout band is degenerate without inference, and its real verdict
  comes from ``k >= 5`` per-seed aggregates for a *named* baseline. Saturation is never
  decided from one rollout.

Nothing here imports ``verifiers``, so the whole gauntlet runs from a clean clone with no
extras, no inference, no network and no container.
"""

from __future__ import annotations

from nl2vf.validation.bands import (
    Band,
    BandReport,
    DenominatorDecision,
    DenominatorPolicy,
    ScenarioBand,
    build_band_report,
    classify_band,
)
from nl2vf.validation.calibration import (
    FALSE_PASS_CEILING,
    KAPPA_FLOOR,
    Calibration,
    calibrate,
    cohens_kappa,
    false_pass_rate,
)
from nl2vf.validation.funnel import (
    FunnelReport,
    GateFunnelRow,
    UncompilableEntry,
    build_funnel,
    render_funnel_markdown,
)
from nl2vf.validation.gates import (
    run_gate1,
    run_gate2a,
    run_gate2b,
    run_gate3,
    run_gate4,
    run_gate5,
    run_gate6,
)
from nl2vf.validation.gauntlet import (
    BLOCKING_GATES,
    MAX_ATTEMPTS,
    GauntletConfig,
    GauntletResult,
    repair_and_validate,
    validate_package,
)
from nl2vf.validation.label_boundary import (
    OPTIMIZER_VISIBLE_SURFACES,
    ReadableLabelLeak,
    assert_labels_absent,
    readable_label_leakage,
)
from nl2vf.validation.package import CompiledPackage, LoadedTask, load_package
from nl2vf.validation.placement import (
    ORACLE_MARKERS,
    WITHHELD_MARKERS,
    IsolationSnapshot,
    isolation_findings,
    isolation_support_summary,
    oracle_leakage,
    placement_findings,
)
from nl2vf.validation.rollout import Rollout, Trajectory, run_trajectory, score_rollout

__all__ = [
    "BLOCKING_GATES",
    "FALSE_PASS_CEILING",
    "KAPPA_FLOOR",
    "MAX_ATTEMPTS",
    "OPTIMIZER_VISIBLE_SURFACES",
    "ORACLE_MARKERS",
    "WITHHELD_MARKERS",
    "Band",
    "BandReport",
    "Calibration",
    "CompiledPackage",
    "DenominatorDecision",
    "DenominatorPolicy",
    "FunnelReport",
    "GateFunnelRow",
    "GauntletConfig",
    "GauntletResult",
    "IsolationSnapshot",
    "LoadedTask",
    "ReadableLabelLeak",
    "Rollout",
    "ScenarioBand",
    "Trajectory",
    "UncompilableEntry",
    "build_band_report",
    "assert_labels_absent",
    "build_funnel",
    "calibrate",
    "classify_band",
    "cohens_kappa",
    "false_pass_rate",
    "isolation_findings",
    "isolation_support_summary",
    "load_package",
    "oracle_leakage",
    "placement_findings",
    "readable_label_leakage",
    "render_funnel_markdown",
    "repair_and_validate",
    "run_gate1",
    "run_gate2a",
    "run_gate2b",
    "run_gate3",
    "run_gate4",
    "run_gate5",
    "run_gate6",
    "run_trajectory",
    "score_rollout",
    "validate_package",
]
