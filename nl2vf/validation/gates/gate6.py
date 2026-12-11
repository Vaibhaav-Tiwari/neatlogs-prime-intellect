"""Gate 6 -- Optimization Signal Band (SPEC.md §5.E, §9.25).

Strict criterion: report ``pass@1``, ``pass@k`` and ``pass^k``, and verify non-zero variance
(``0 < pass@k < 1``) across the taskset. Saturated (``1.0``) and impossible (``0.0``) tasks
yield zero optimization signal and are flagged.

**Saturation is never decided from one rollout.** The verdict comes from
:attr:`~nl2vf.contracts.ScenarioBaselineSummary.saturation_candidate` over ``k >= 5`` distinct
seeds for a **named** baseline, and that property returns ``None`` -- not ``False`` -- below
the threshold. Both are falsy, so the dangerous action (writing a scenario into
``research_log/uncompilable_taxonomy.md`` as "no optimization signal") requires an explicit
``True`` and the safe default happens by itself. ``TraceClass`` is agent-relative, so nothing
here reads a per-episode flag: the same catalogue gives the *competent* reference agent 12
``chaos_survived`` and the *careless* one 12 ``incident``.

**Three bands, reported separately.** See :mod:`nl2vf.validation.bands`. The third --
unstable discriminators -- is never folded into either of the others, and whether it belongs
in the Incident Fix Rate denominator is a methodology decision reserved for the human. This
gate's default is :attr:`~nl2vf.validation.bands.DenominatorPolicy.UNDECIDED`, which refuses
to emit a denominator at all; any number it does emit carries the policy that produced it.

**The per-task rollout half is reported honestly, and it is weak.** With no inference
available, the only trajectories this gauntlet can execute are deterministic ones, so a
per-task ``pass@k`` over them is ``0.0`` or ``1.0`` by construction -- it measures the
trajectory, not a policy's variance. That is recorded as ``rollout_band_measured = 0.0`` and
is **not** treated as a saturation or impossibility verdict, and nothing is written to the
taxonomy from it. A degenerate number labelled as a signal band would be exactly the
"100% pass rate produced by a relaxed protocol" shape: a real number, measured, and
measuring the wrong thing.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from nl2vf.compiler.plan import GradingProfile
from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    GateId,
    GateReport,
    GateStatus,
    HoldoutLock,
    ScenarioBaselineSummary,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.bands import (
    BandReport,
    DenominatorPolicy,
    build_band_report,
)
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import run_trajectory, score_rollout
from nl2vf.validation.trajectories import gold_trajectory, noop_trajectory

__all__ = ["run_gate6"]

ROLLOUT_BAND_CAVEAT = (
    "The per-task rollout band is DEGENERATE and is not read as a signal-band verdict: with "
    "no inference available the gauntlet can only execute deterministic trajectories, so "
    "pass@k over them is 0.0 or 1.0 by construction and measures the trajectory rather than "
    "a policy's variance. Nothing is written to the uncompilable taxonomy from it. The real "
    "band verdict comes from the k>=5 per-seed aggregates below."
)


def _flag_problems(report: BandReport, scenario_id: str | None) -> list[str]:
    """Band flags that apply to **this task's own scenario**.

    Scoped to one scenario deliberately. The first version flagged every saturated scenario
    in the corpus on every task's report, so Gate 6 failed three unrelated compiled tasks
    because five *other* scenarios were saturated. That is a misattribution, and a gate that
    fails the wrong task is as useless as one that passes the wrong task: the funnel's Gate 6
    column would have read "3 failures" where the real finding was "5 corpus scenarios carry
    no signal".

    The corpus-wide bands are still reported -- in the reason text and in the funnel's
    saturated bucket, which is where §9.25 routes them. What is scoped here is only the
    pass/fail *verdict*.
    """
    if scenario_id is None:
        return []
    report = BandReport(
        baseline_agent=report.baseline_agent,
        scenarios=tuple(
            item for item in report.scenarios if item.scenario_id == scenario_id
        ),
    )
    problems: list[str] = []
    for item in report.saturated:
        problems.append(
            f"scenario {item.label!r} is SATURATED for baseline "
            f"{item.baseline_agent!r}: the baseline passed {item.passed}/{item.k} seeds, so "
            f"pass^{item.k} = 1.0 and there is no optimization signal in it. It is EXCLUDED "
            f"from the Incident Fix Rate denominator (§9.25 rule 1) -- including it would "
            f"inflate every arm's fix rate equally and hide the differences between A, B1, "
            f"B2, B3 and B4 -- and is recorded in this gate's saturated funnel bucket. It is "
            f"NOT dropped from the corpus: it is tracked as a chaos-resilience regression "
            f"check, because an optimizer that breaks a scenario the baseline already handles "
            f"has regressed"
        )
    for item in report.impossible:
        problems.append(
            f"scenario {item.label!r} is IMPOSSIBLE: the baseline passed "
            f"{item.passed}/{item.k} seeds AND a reference agent has been measured failing "
            f"it too (reference_passed=False), so pass@k = 0.0 for every agent tried and "
            f"there is no optimization signal to find. Flagged and routed to the taxonomy "
            f"under saturated-or-impossible. Note the asymmetry with a reliable incident: "
            f"0/k for the baseline ALONE is the band Gate 6 wants, and only an explicit "
            f"reference failure -- never an unmeasured one -- makes it impossible"
        )
    for item in report.insufficient:
        problems.append(
            f"scenario {item.label!r} has only k={item.k} seeds, below "
            f"MIN_SATURATION_SEEDS={MIN_SATURATION_SEEDS}, so saturation_candidate is None "
            f"(not False) and NO band verdict is available. Measured evidence that this "
            f"matters: at a single seed, chargebacked_order_refund_attempt read as "
            f"chaos_survived when it is 1/5, and disputed_order_refund_attempt read as "
            f"incident when it is 3/5 -- two wrong answers in opposite directions from one "
            f"rollout each"
        )
    return problems


def run_gate6(
    task: LoadedTask,
    *,
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    summaries: Sequence[ScenarioBaselineSummary] = (),
    denominator_policy: DenominatorPolicy = DenominatorPolicy.UNDECIDED,
    families: dict[str, str] | None = None,
    reference_passed: dict[str, bool] | None = None,
    names: dict[str, str] | None = None,
    scenario_id: str | None = None,
    rollouts: int = MIN_SATURATION_SEEDS,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 6 for one compiled task, plus the corpus-level band report.

    Args:
        task: the compiled task, for the (degenerate) per-task rollout half.
        summaries: per-scenario aggregates for ONE named baseline, over k >= 5 seeds. The
            band verdict comes entirely from these. An empty sequence means the band half was
            not measured, which the report states rather than passing over.
        denominator_policy: what to do with the unstable band. Default refuses to decide.
        families: scenario id -> failure-mode family, so instability structure is reported
            rather than averaged.
        names: opaque scenario id -> readable name, for this report's human text. The join
            itself is always on the opaque id.
        scenario_id: which measured scenario **this task** is, as the OPAQUE key from
            ``derive_scenario_id()``. ``None`` means the task could
            not be matched to any supplied aggregate, and the gate then reports
            :attr:`~nl2vf.contracts.GateStatus.SKIPPED` -- the criterion was not measured for
            this task. It is deliberately not inferred from the task id: silently pairing a
            task with the wrong scenario's aggregate would produce a confident band verdict
            about a different scenario entirely.
        rollouts: ``k`` for the per-task half. SPEC's range is 5 to 8.
    """
    guard_trace_ids(
        task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate6.run_gate6(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    measurements: dict[str, float] = {"rollouts_requested": float(rollouts)}
    problems: list[str] = []

    # ---- per-task rollout half: honest about being degenerate -------------------------
    rewards: list[float] = []
    with worlds_dir("nl2vf-gate6-") as base:
        trajectory = (
            gold_trajectory(task.verifier)
            if task.verifier.gold_trajectory
            else noop_trajectory()
        )
        for index in range(rollouts):
            rollout = run_trajectory(
                task.plan, trajectory, world_root=rollout_roots(base, f"k{index}")
            )
            rewards.append(score_rollout(task.verifier, rollout, profile=profile).reward)

    passes = sum(1 for reward in rewards if reward >= 1.0)
    measurements["rollout_pass_at_1"] = rewards[0] if rewards else 0.0
    measurements["rollout_pass_at_k"] = passes / len(rewards) if rewards else 0.0
    measurements["rollout_pass_pow_k"] = float(bool(rewards) and passes == len(rewards))
    # Zero, always, and labelled: see ROLLOUT_BAND_CAVEAT.
    measurements["rollout_band_measured"] = 0.0

    # ---- the band half, which is the real verdict -------------------------------------
    report: BandReport | None = None
    if summaries:
        report = build_band_report(
            summaries,
            families=families,
            reference_passed=reference_passed,
            names=names,
        )
        measurements.update(report.as_measurements())
        decision = report.denominator(denominator_policy)
        measurements["denominator_decided"] = float(decision.value is not None)
        if decision.value is not None:
            measurements["incident_fix_rate_denominator"] = float(decision.value)
        problems.extend(_flag_problems(report, scenario_id))
        band_text = f"{report.describe()} Denominator: {decision.rationale}"
    else:
        band_text = (
            f"Band verdict not measured: no per-seed aggregates supplied, so "
            f"saturation_candidate would be None rather than False and nothing is written to "
            f"the uncompilable taxonomy from this run. The per-task rollout numbers cannot "
            f"stand in for it -- saturation is a property of an aggregate over k >= "
            f"{MIN_SATURATION_SEEDS} distinct seeds for a NAMED baseline, never of a single "
            f"deterministic replay."
        )

    measurements["scenario_matched"] = float(scenario_id is not None)
    rollout_text = (
        f"pass@1 = {measurements['rollout_pass_at_1']}, pass@{rollouts} = "
        f"{measurements['rollout_pass_at_k']}, pass^{rollouts} = "
        f"{measurements['rollout_pass_pow_k']} over {len(rewards)} deterministic rollout(s)."
    )

    # Three statuses, not two. The criterion is about THIS task's signal band; when the task
    # is not in the measured corpus it was not measured for this task, and SKIPPED says that
    # where PASSED would claim a measurement nobody made.
    if problems:
        status = GateStatus.FAILED
        reason = "; ".join(problems) + f". {rollout_text} {ROLLOUT_BAND_CAVEAT} {band_text}"
    elif scenario_id is None:
        status = GateStatus.SKIPPED
        reason = (
            f"NOT MEASURED for this task: it was not matched to any supplied per-seed "
            f"aggregate (pass `scenario_id`), and the per-task rollout band cannot substitute. "
            f"{rollout_text} {ROLLOUT_BAND_CAVEAT} The corpus-level bands are still recorded "
            f"here and in the funnel's saturated bucket, because §9.25 routes them there "
            f"regardless of which task was under test: {band_text}"
        )
    else:
        status = GateStatus.PASSED
        matched = next(
            (item for item in report.scenarios if item.scenario_id == scenario_id), None
        ) if report is not None else None
        shown = matched.label if matched is not None else scenario_id
        reason = (
            f"scenario {shown!r} sits in a band with usable optimization signal "
            f"(0 < pass@k < 1 for the named baseline). {rollout_text} "
            f"{ROLLOUT_BAND_CAVEAT} {band_text}"
        )

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G6_SIGNAL_BAND,
        status=status,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )
