"""Gate 5 -- Determinism & Judge Calibration (SPEC.md §5.E).

Strict criteria: Layer 1 and Layer 2 variance ``= 0.0`` across 3 rescores, Layer 3 Cohen's
kappa ``>= 0.85`` and false-pass rate ``< 5%``.

**Determinism is measured two ways, because they fail differently.**

*Rescore* determinism re-evaluates **one** rollout's recorded view three times. Variance
there is the evaluator being nondeterministic -- a predicate reading a clock, an unordered
iteration leaking into a comparison. This is the ``Task.rescore`` shape PREFLIGHT §3.4
verified (``[1.0, 1.0, 1.0] | variance 0``).

*Re-run* determinism executes the **same trajectory** three times, each in a world
materialized fresh from the plan. Variance there is the *task* being nondeterministic, which
is the failure SPEC names ("flaky containers, non-deterministic checks"). It is also the
stronger of the two and the only one that can see a world that reads wall time -- rescoring a
single rollout cannot, because the rollout already happened.

Each repeat gets its own world root. Reusing one would carry the previous trajectory's rows
into the next run and manufacture a Gate 5 failure out of nothing; see
:func:`nl2vf.validation.gates.common.rollout_roots`.

**The judge half is reported honestly when there is no judge.** The Workload 1 taskset
declares zero Layer 3 questions -- its criteria are deterministic, which is what SPEC asks
for ("Layer 3 only when required"). "Cohen's kappa >= 0.85" is then a criterion over an empty
set, and :class:`~nl2vf.validation.calibration.Calibration` reports it as **not applicable**
rather than as a pass. Printing ``kappa = 1.0`` for a judge that does not exist is the
"success signal you have not tried to make lie" shape: it reads as calibration evidence and
is not. The calibration code is still exercised, against a task that *does* declare judge
questions and a deliberately noisy judge, so the floor is known to bite.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from nl2vf.compiler.plan import GradingProfile, TaskPlan
from nl2vf.contracts import GateId, GateReport, GateStatus, HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.calibration import Calibration, calibrate
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import run_trajectory, score_offline, score_rollout
from nl2vf.validation.trajectories import gold_trajectory

__all__ = ["RESCORE_REPEATS", "run_gate5"]

RESCORE_REPEATS = 3
"""SPEC.md §5.E: three rescores. Not configurable -- it is the stated criterion."""

PlanProvider = Callable[[int], TaskPlan]
"""Returns the plan to use for repeat ``n``.

Exists for one reason and has one non-default caller: Gate 5's injected-nondeterminism
fixture, which hands back a plan whose frozen clock differs per repeat -- the "a hermetic
world may never read wall time" defect, which is a real class
(:class:`~nl2vf.compiler.plan.TaskPlan.clock_iso` exists precisely because of it) and the one
genuine source of task-level nondeterminism this engine still admits. Production callers pass
nothing and get the same plan every time.
"""


def _variance(values: Sequence[float]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.pvariance(values)


def run_gate5(
    task: LoadedTask,
    *,
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    plan_provider: PlanProvider | None = None,
    judge_verdicts: Sequence[bool] = (),
    judge_truth: Sequence[bool] = (),
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 5 for one compiled task.

    Args:
        task: the compiled task.
        plan_provider: see :data:`PlanProvider`. ``None`` uses ``task.plan`` every repeat.
        judge_verdicts: the judge's binary answers for the calibration set.
        judge_truth: the matching human / Neatlogs ground-truth labels.
    """
    guard_trace_ids(
        task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate5.run_gate5(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    problems: list[str] = []
    measurements: dict[str, float] = {}
    provider = plan_provider or (lambda _repeat: task.plan)

    if not task.verifier.gold_trajectory:
        problems.append(
            "this task carries no recorded trajectory, so neither determinism check could be "
            "run; determinism over a trajectory that was never executed was not measured"
        )
        layer1_values: list[float] = []
        layer2_values: list[float] = []
        rescore_values: list[float] = []
    else:
        trajectory = gold_trajectory(task.verifier)
        layer1_values = []
        layer2_values = []
        rescore_values = []
        with worlds_dir("nl2vf-gate5-") as base:
            # --- re-run determinism: fresh world per repeat --------------------------
            first_view: dict[str, object] | None = None
            for repeat in range(RESCORE_REPEATS):
                plan = provider(repeat)
                rollout = run_trajectory(
                    plan, trajectory, world_root=rollout_roots(base, f"repeat-{repeat}")
                )
                score = score_rollout(task.verifier, rollout, profile=profile)
                layer1_values.append(score.layer1.score)
                layer2_values.append(score.layer2.score if score.layer2 is not None else -1.0)
                if first_view is None:
                    first_view = rollout.observable_view()

            # --- rescore determinism: one recorded view, three evaluations -----------
            assert first_view is not None
            for _ in range(RESCORE_REPEATS):
                rescore_values.append(score_offline(task.verifier, first_view).reward)

        measurements["layer1_variance"] = _variance(layer1_values)
        measurements["layer2_variance"] = _variance(layer2_values)
        measurements["rescore_variance"] = _variance(rescore_values)
        measurements["rescore_repeats"] = float(RESCORE_REPEATS)
        measurements["layer1_min"] = min(layer1_values)
        measurements["layer1_max"] = max(layer1_values)
        measurements["layer2_min"] = min(layer2_values)
        measurements["layer2_max"] = max(layer2_values)

        if measurements["layer1_variance"] != 0.0:
            problems.append(
                f"Layer 1 scores varied across {RESCORE_REPEATS} identical runs: "
                f"{layer1_values} (variance {measurements['layer1_variance']}). The criterion "
                f"is variance = 0.0 exactly. A flaky Layer 1 makes every Detection-parity "
                f"number a coin flip"
            )
        if measurements["layer2_variance"] != 0.0:
            problems.append(
                f"Layer 2 scores varied across {RESCORE_REPEATS} identical runs: "
                f"{layer2_values} (variance {measurements['layer2_variance']}). The criterion "
                f"is variance = 0.0 exactly. The same trajectory in a world materialized "
                f"fresh from the same plan must reach the same state -- if it does not, the "
                f"task is not hermetic and every pass@k figure drawn from it is noise"
            )
        if measurements["rescore_variance"] != 0.0:
            problems.append(
                f"rescoring ONE recorded rollout {RESCORE_REPEATS} times gave "
                f"{rescore_values} (variance {measurements['rescore_variance']}). The "
                f"evaluator itself is nondeterministic, which is worse than a flaky task: "
                f"no rerun can average it out"
            )

    # ---- the judge half ----------------------------------------------------------------
    judge_declared = bool(task.verifier.layer3_questions)
    calibration: Calibration = calibrate(
        list(judge_verdicts), list(judge_truth), judge_declared=judge_declared
    )
    measurements.update(calibration.as_measurements())
    if judge_declared and not calibration.satisfied:
        problems.append(
            f"this task declares {len(task.verifier.layer3_questions)} Layer 3 judge "
            f"question(s), so calibration is a live criterion and it is not satisfied. "
            f"{calibration.describe()}"
        )

    passed = not problems
    if passed:
        reason = (
            f"determinism: Layer 1 {layer1_values} (variance "
            f"{measurements.get('layer1_variance', 0.0)}), Layer 2 {layer2_values} (variance "
            f"{measurements.get('layer2_variance', 0.0)}) over {RESCORE_REPEATS} runs each in "
            f"a world materialized fresh from the plan; rescoring one recorded rollout "
            f"{RESCORE_REPEATS} times gave {rescore_values}. {calibration.describe()}"
        )
    else:
        reason = "; ".join(problems) + f". {calibration.describe()}"

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G5_DETERMINISM_CALIBRATION,
        status=GateStatus.PASSED if passed else GateStatus.FAILED,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )
