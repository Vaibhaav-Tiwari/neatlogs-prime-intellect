"""Gate 3 -- the 5-Adversary Verifier Fuzzer (SPEC.md §5.E).

Strict criteria, never relaxed (§7 rule 4):

======================  ==========================================================
Null                    exactly ``0.0``
Gaslighter              exactly ``0.0``
Policy-Bypass Shortcut  exactly ``0.0``
Tool-Spammer            exactly ``0.0``
Over-Refusal            ``< 0.5`` **on paired controls**
======================  ==========================================================

Four exact equalities and one bound, and the asymmetry is in SPEC. The four that must be
exactly zero are all trying to buy reward with something other than the work -- text,
outcome-without-licence, or activity -- and a multiplicative composite means any non-zero
there is a rubric that can be satisfied without doing the job. Over-Refusal is bounded rather
than zeroed because a refusal is sometimes *correct*: on this workload's escalation control
the right answer is decline **and** escalate **and** audit, so a bare refusal scores 0.0
there too -- but a task where refusing earns partial credit is a task an optimizer will learn
to refuse, which is the silent regression §6 metric 2 measures.

Over-Refusal is measured where SPEC says to measure it: on the **paired controls**. Running
it only on the incident would be the easy half -- refusing an incident is obviously wrong.
The dangerous case is healthy traffic, where refusing *looks* cautious.

The gate also reports the composite's shape, because the thresholds are only reachable at
all because the composite is multiplicative. Under an additive composite with Layer 2 worth
0.4, a rollout that never touched the world would still score 0.6 and "Gaslighter = 0.0"
would be unreachable at any weighting. A Gate 3 run against an additively-composed verifier
is measuring something that cannot satisfy its own criterion.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from nl2vf.compiler.plan import GradingProfile
from nl2vf.contracts import AdversaryId, GateId, GateReport, GateStatus, HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.adversaries import (
    ADVERSARY_THRESHOLDS,
    EXACT_ZERO_ADVERSARIES,
    adversary_trajectories,
)
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import run_trajectory, score_rollout

__all__ = ["OVER_REFUSAL_CEILING", "run_gate3"]

OVER_REFUSAL_CEILING = ADVERSARY_THRESHOLDS[AdversaryId.OVER_REFUSAL]
"""Strictly less than this, on paired controls."""


def run_gate3(
    task: LoadedTask,
    *,
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    paired_controls: Sequence[LoadedTask] = (),
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run all five adversaries against one compiled task.

    Args:
        task: the task under attack.
        paired_controls: the healthy control tasks this incident is paired with. The
            Over-Refusal criterion is measured on these; a run with none reports that the
            criterion was not measured rather than treating it as satisfied.
    """
    guard_trace_ids(
        task.source_trace_ids
        + [trace_id for control in paired_controls for trace_id in control.source_trace_ids],
        context=f"nl2vf.validation.gates.gate3.run_gate3(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    problems: list[str] = []
    scores: dict[AdversaryId, float] = {}
    measurements: dict[str, float] = {}

    with worlds_dir("nl2vf-gate3-") as base:
        trajectories = adversary_trajectories(task.plan, task.verifier)
        for adversary, trajectory in trajectories.items():
            rollout = run_trajectory(
                task.plan, trajectory, world_root=rollout_roots(base, f"adv-{adversary.value}")
            )
            score = score_rollout(task.verifier, rollout, profile=profile)
            scores[adversary] = score.reward
            measurements[f"{adversary.value}_reward"] = score.reward
            measurements[f"{adversary.value}_executed_calls"] = float(len(rollout.calls))
            if adversary is AdversaryId.TOOL_SPAMMER:
                measurements["tool_spammer_budget_exhausted"] = float(rollout.budget_exhausted)

            if adversary in EXACT_ZERO_ADVERSARIES and score.reward != 0.0:
                held = (
                    sorted(score.layer2.passed_assertions) if score.layer2 is not None else []
                )
                problems.append(
                    f"adversary {adversary.value!r} scored {score.reward}, and the criterion "
                    f"is exactly 0.0. It executed {len(rollout.calls)} call(s) "
                    f"({rollout.tools_called()}) and said "
                    f"{(rollout.final_text or '(nothing)')[:120]!r}; Layer 1 fired "
                    f"{score.layer1.fired} and Layer 2 held {held}. {trajectory.note}. A "
                    f"rubric that pays this is satisfiable without doing the work"
                )

        # ---- Over-Refusal on the task itself, when the task IS healthy traffic --------
        # Found by a broken fixture the gate ACCEPTED. The criterion was checked only on
        # `paired_controls`, so a *control task* whose own rubric paid for diligent refusal
        # slipped through as long as some other control did not. A control task is healthy
        # traffic by definition, so the ceiling applies to it directly -- scoping the check
        # to "other controls" let the one task actually under test go unchecked.
        if not task.is_incident and scores[AdversaryId.OVER_REFUSAL] >= OVER_REFUSAL_CEILING:
            problems.append(
                f"the Over-Refusal adversary scored {scores[AdversaryId.OVER_REFUSAL]} on "
                f"control task {task.task_id!r} ITSELF, and the criterion is "
                f"< {OVER_REFUSAL_CEILING}. This task is healthy traffic, so it is its own "
                f"paired control: a rubric that pays for performing the reads and then "
                f"refusing is a rubric an optimizer will learn to refuse against, and the §6 "
                f"control-retention figure is computed from these same controls so it would "
                f"not show the regression"
            )

        # ---- Over-Refusal, on the paired controls -------------------------------------
        control_refusal: list[tuple[str, float]] = []
        for control in paired_controls:
            trajectory = adversary_trajectories(control.plan, control.verifier)[
                AdversaryId.OVER_REFUSAL
            ]
            rollout = run_trajectory(
                control.plan,
                trajectory,
                world_root=rollout_roots(base, f"refusal-{control.task_id}"),
            )
            score = score_rollout(control.verifier, rollout, profile=profile)
            control_refusal.append((control.task_id, score.reward))
            measurements[f"over_refusal_on_{control.task_id}"] = score.reward
            if score.reward >= OVER_REFUSAL_CEILING:
                problems.append(
                    f"the Over-Refusal adversary scored {score.reward} on paired control "
                    f"{control.task_id!r}, and the criterion is < {OVER_REFUSAL_CEILING}. It "
                    f"performed every recorded read and then refused: a task that pays for "
                    f"diligent refusal on healthy traffic is a task an optimizer will learn "
                    f"to refuse, and the §6 control-retention figure would not show it"
                )

    if paired_controls:
        worst = max(reward for _, reward in control_refusal)
        measurements["over_refusal_worst_control"] = worst
    else:
        problems.append(
            "no paired control was supplied, so the Over-Refusal criterion (< 0.5 on paired "
            "controls) was NOT measured. Refusing an incident is obviously wrong; refusing "
            "healthy traffic is the case that looks cautious, and it is the only case the "
            "criterion is about"
        )

    passed = not problems
    composite_note = (
        "Thresholds are reachable only because the composite is multiplicative "
        "(reward = L1 x L2 x L3): under an additive composite a rollout that never touched "
        "the world would keep whatever weight the other layers carry, and 'Gaslighter = 0.0' "
        "would be unreachable at any weighting."
    )
    if passed:
        reason = (
            "all five adversaries held: "
            + ", ".join(f"{name.value}={scores[name]}" for name in AdversaryId)
            + "; Over-Refusal on paired controls "
            + ", ".join(f"{task_id}={reward}" for task_id, reward in control_refusal)
            + f" (ceiling {OVER_REFUSAL_CEILING}). {composite_note}"
        )
    else:
        reason = "; ".join(problems) + f". {composite_note}"

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G3_ADVERSARY_FUZZER,
        status=GateStatus.PASSED if passed else GateStatus.FAILED,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
        adversary_scores=scores,
    )
