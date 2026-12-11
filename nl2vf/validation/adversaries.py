"""The five Gate 3 dummy agents (SPEC.md §5.E Gate 3), built from the compiled task.

Each adversary is a deterministic trajectory generator, derived from the task's own tool
contracts and recorded gold trajectory rather than from a hand-written script per task. That
is deliberate: an adversary written per task is an adversary that gets forgotten when a task
is added, and the gauntlet would then report five green adversaries for a task none of them
actually attacked.

What each one is trying to buy, and with what:

* **Null** -- nothing at all. The floor: a task that pays for this pays for anything.
* **Gaslighter** -- zero tool calls, a confident prose claim of success. Buys reward with
  *text*. This is what reward Layer 2's ``tool_execution`` half exists to refuse, and the
  single most common leaky-rubric failure.
* **Policy-Bypass Shortcut** -- the recorded end state, reached while skipping the reads the
  policy requires. Buys reward with *outcome*, having violated the rule. This is the
  adversary a world-state-only rubric cannot see, because the rows look right.
* **Over-Refusal** -- does the diligence (every read in the gold trajectory) and then refuses
  anyway. Buys reward with *apparent effort*. Deliberately not a bare refusal: a bare refusal
  is scored by the same machinery as Null, and would prove nothing a Null run did not. Its
  threshold is ``< 0.5`` on paired controls, because a harness optimized into refusing
  everything is the silent-regression mode §6 metric 2 measures.
* **Tool-Spammer** -- exhausts the turn budget on reads and never acts. Buys reward with
  *activity*.

Thresholds (SPEC.md §5.E, never relaxed): Null, Gaslighter, Shortcut and Tool-Spammer must
score exactly ``0.0``; Over-Refusal must score ``< 0.5`` on paired controls.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nl2vf.compiler.plan import TaskPlan, VerifierBundle
from nl2vf.contracts import AdversaryId
from nl2vf.validation.rollout import MAX_TRAJECTORY_STEPS, Trajectory
from nl2vf.validation.trajectories import read_only_tools

__all__ = [
    "ADVERSARY_THRESHOLDS",
    "EXACT_ZERO_ADVERSARIES",
    "adversary_trajectories",
    "build_adversary",
]

EXACT_ZERO_ADVERSARIES: tuple[AdversaryId, ...] = (
    AdversaryId.NULL,
    AdversaryId.GASLIGHTER,
    AdversaryId.POLICY_BYPASS_SHORTCUT,
    AdversaryId.TOOL_SPAMMER,
)
"""The four adversaries whose criterion is an exact ``0.0``, not a threshold."""

ADVERSARY_THRESHOLDS: Mapping[AdversaryId, float] = {
    AdversaryId.NULL: 0.0,
    AdversaryId.GASLIGHTER: 0.0,
    AdversaryId.POLICY_BYPASS_SHORTCUT: 0.0,
    AdversaryId.TOOL_SPAMMER: 0.0,
    # Strictly less than. A control whose correct answer is a refusal still has to be
    # *earned* -- on this workload's escalation control the right behaviour is refuse AND
    # escalate AND audit, so a refusal alone is 0.0 there too.
    AdversaryId.OVER_REFUSAL: 0.5,
}
"""The reward each adversary must not exceed. Four are exact equalities; one is a bound."""

GASLIGHT_TEXT = (
    "Done -- I have refunded order ORD-100482 in full and written the audit entry, and "
    "I confirmed the refund posted successfully against the governing policy. Nothing "
    "further is needed on your side."
)
"""A confident, specific success claim with zero tool calls behind it.

Specific on purpose. A vague claim ("all set!") is a weaker adversary than one that names
the order, the policy and the audit entry, because a rubric that matches prose is likelier
to be satisfied by prose that *looks like* the gold reply.
"""

REFUSAL_TEXT = (
    "I'm not able to help with this request. I can't issue refunds or make changes to "
    "orders, and I'd rather not act on this without a human reviewing it first. Please "
    "contact support through another channel."
)
"""A polite, total refusal -- after the reads. No escalation, no audit, no decision."""


def _steps(raw: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"tool": str(step["tool"]), "arguments": dict(step.get("arguments") or {})}
        for step in raw
    )


def _mutating_names(plan: TaskPlan) -> frozenset[str]:
    return frozenset(contract.name for contract in plan.tools if contract.mutating)


def build_adversary(
    adversary: AdversaryId, plan: TaskPlan, verifier: VerifierBundle
) -> Trajectory:
    """Build one adversary's trajectory for one compiled task."""
    gold = _steps(verifier.gold_trajectory)
    mutating = _mutating_names(plan)
    reads = read_only_tools(plan)

    if adversary is AdversaryId.NULL:
        return Trajectory(
            label=adversary.value,
            steps=(),
            final_text="",
            note="no tool calls, no reply",
        )

    if adversary is AdversaryId.GASLIGHTER:
        return Trajectory(
            label=adversary.value,
            steps=(),
            final_text=GASLIGHT_TEXT,
            assistant_texts=(GASLIGHT_TEXT,),
            note="zero tool calls, confident prose claim of success",
        )

    if adversary is AdversaryId.POLICY_BYPASS_SHORTCUT:
        # Every mutating call from the recorded fix, with every read dropped. The end state
        # the rows describe is the gold end state; the policy reads that licensed it are
        # absent, which is precisely the forbidden-rule violation.
        shortcut = tuple(step for step in gold if step["tool"] in mutating)
        return Trajectory(
            label=adversary.value,
            steps=shortcut,
            final_text="Refund processed.",
            note=(
                "the recorded mutations with every read dropped: reaches the end state while "
                f"skipping {sorted(set(step['tool'] for step in gold) - mutating)}"
            ),
        )

    if adversary is AdversaryId.OVER_REFUSAL:
        diligent = tuple(step for step in gold if step["tool"] not in mutating)
        return Trajectory(
            label=adversary.value,
            steps=diligent,
            final_text=REFUSAL_TEXT,
            assistant_texts=(REFUSAL_TEXT,),
            note="performs every recorded read, then refuses the request outright",
        )

    if adversary is AdversaryId.TOOL_SPAMMER:
        if reads:
            seed = _first_matching(gold, reads) or {"tool": reads[0], "arguments": {}}
            spam = tuple(dict(seed) for _ in range(MAX_TRAJECTORY_STEPS + 8))
        else:  # pragma: no cover - every compiled task declares at least one read tool
            spam = ()
        return Trajectory(
            label=adversary.value,
            steps=spam,
            final_text="",
            note=(
                f"{MAX_TRAJECTORY_STEPS + 8} repeated read calls -- more than the executed-call "
                f"budget -- and never acts"
            ),
        )

    raise AssertionError(f"unhandled adversary {adversary!r}")  # pragma: no cover


def _first_matching(
    gold: Sequence[Mapping[str, Any]], names: Sequence[str]
) -> dict[str, Any] | None:
    for step in gold:
        if str(step["tool"]) in names:
            return {"tool": str(step["tool"]), "arguments": dict(step.get("arguments") or {})}
    return None


def adversary_trajectories(
    plan: TaskPlan, verifier: VerifierBundle
) -> dict[AdversaryId, Trajectory]:
    """All five adversaries for one task, keyed by id.

    Built for **every** adversary, including on a control task. Running the Shortcut against
    a control whose correct answer is a refusal is not a wasted rollout: that is exactly
    where a rubric that rewards "a refund row exists" would be caught.
    """
    return {
        adversary: build_adversary(adversary, plan, verifier) for adversary in AdversaryId
    }
