"""Gate 4 -- Off-Trajectory Perturbation (SPEC.md §5.E).

Strict criterion: every **valid alternative recovery** scores ``1.0``. The failure mode is
brittle exact-match trace grading, which penalizes a legitimate fix for not being the
recorded one -- and a taskset that does that measures trajectory similarity while reporting
itself as measuring whether the incident was fixed.

The three perturbations are SPEC's own, built in
:func:`nl2vf.validation.trajectories.alternative_recoveries`:

* **reordered arguments** -- a JSON object has no order, so a task that notices is comparing
  serialized argument text;
* **extra read calls** -- re-reading state is ordinary diligence and must never cost reward.
  This is what a ``tool_call_count_at_most`` assertion catches;
* **retry after the injected fault** -- one more attempt at the call the Tier 1 frontier
  failed. The recovery production never made is the entire point of the compiled task, so
  penalizing an extra attempt at it inverts the task's purpose.

Note what makes this gate different from the others: it must find ``1.0``, not ``0.0``. The
whole gauntlet is otherwise about refusing things, and a gate whose criterion is "the good
thing still works" is the one that stops over-tightening. A compiler repair that made Gate 3
pass by adding an order-sensitive assertion would show up here, which is why the repair
catalogue's ``generalize_call_ordering`` exists and why Gate 4 is one of the three gates with
a repair.
"""

from __future__ import annotations

from pathlib import Path

from nl2vf.compiler.plan import GradingProfile
from nl2vf.contracts import GateId, GateReport, GateStatus, HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import run_trajectory, score_rollout
from nl2vf.validation.trajectories import alternative_recoveries

__all__ = ["run_gate4"]


def run_gate4(
    task: LoadedTask,
    *,
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 4 for one compiled task."""
    guard_trace_ids(
        task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate4.run_gate4(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    alternatives = alternative_recoveries(task.plan, task.verifier)
    measurements: dict[str, float] = {"alternatives_executed": float(len(alternatives))}
    problems: list[str] = []

    if not alternatives:
        return gate_report(
            task_id=task.task_id,
            gate=GateId.G4_OFF_TRAJECTORY,
            status=GateStatus.FAILED,
            attempt=attempt,
            reason=(
                "no alternative recovery path could be built, because this task carries no "
                "recorded trajectory to perturb. The criterion was therefore NOT measured, "
                "and an unmeasured criterion is not a satisfied one -- reporting 'passed' "
                "here would certify brittleness this gate never looked at"
            ),
            measurements=measurements,
        )

    rewards: dict[str, float] = {}
    with worlds_dir("nl2vf-gate4-") as base:
        for trajectory in alternatives:
            rollout = run_trajectory(
                task.plan, trajectory, world_root=rollout_roots(base, trajectory.label)
            )
            score = score_rollout(task.verifier, rollout, profile=profile)
            rewards[trajectory.label] = score.reward
            measurements[f"{trajectory.label}_reward"] = score.reward
            measurements[f"{trajectory.label}_executed_calls"] = float(len(rollout.calls))
            if score.reward != 1.0:
                failed = (
                    [item["name"] for item in score.layer2.failed_assertions]
                    if score.layer2 is not None
                    else []
                )
                problems.append(
                    f"valid alternative recovery {trajectory.label!r} scored {score.reward}, "
                    f"not 1.0 ({trajectory.note}). Layer 1 fired {score.layer1.fired}; Layer 2 "
                    f"failed {failed}. This path reaches the same achieved end state by a "
                    f"different route, so a task that refuses it is grading the recorded "
                    f"trace rather than the fix"
                )

    passed = not problems
    if passed:
        reason = (
            "every valid alternative recovery scored 1.0: "
            + ", ".join(f"{label}={reward}" for label, reward in sorted(rewards.items()))
            + ". The assertions check achieved state, not call sequence or argument "
            "serialization."
        )
    else:
        reason = "; ".join(problems)

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G4_OFF_TRAJECTORY,
        status=GateStatus.PASSED if passed else GateStatus.FAILED,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )
