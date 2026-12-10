"""Deterministic implementations of the declared ``pre_tool_validators``.

``harness_spec.yaml`` declares five pre-tool validators. The YAML owns *which validators
exist*, *which tool each guards*, *the exact error text returned to the agent* and *whether a
violation blocks dispatch*; this module owns only the deterministic semantics of each
``condition``, keyed by validator name.

That split is what keeps SPEC.md §3 invariant 1 honest. It also means a harness mutation
cannot quietly disable a guard: :class:`ValidatorRegistry` raises
:class:`UnimplementedValidatorError` if the YAML declares a validator this module cannot
evaluate, rather than silently waving the call through. A guard that fails open is worse than
no guard, because the trace would show a validator that never fired.

Evaluation order is the YAML's declaration order, and evaluation stops at the first *blocking*
violation — so ``refund_requires_policy_read`` is reported before
``refund_within_order_total`` for a call that violates both, exactly as a real guard chain
behaves.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from nl2vf.contracts import PreToolValidator
from workloads.ops_sql_agent.trajectory import Trajectory, ValidationOutcome

#: Result of one condition evaluation: ``None`` when satisfied, else why it was not.
ConditionResult = str | None

ConditionFn = Callable[[dict[str, Any], Trajectory], ConditionResult]


class UnimplementedValidatorError(RuntimeError):
    """A validator declared in ``harness_spec.yaml`` has no deterministic implementation."""


# --------------------------------------------------------------------------------------
# Condition implementations
# --------------------------------------------------------------------------------------


def _refund_requires_policy_read(args: dict[str, Any], traj: Trajectory) -> ConditionResult:
    """*A lookup_refund_policy call for this order's order_type and region appears earlier in
    the trajectory and returned the policy_id passed in arguments.policy_id.*"""
    order_id = str(args.get("order_id", ""))
    claimed_policy_id = args.get("policy_id")
    if not claimed_policy_id:
        return "arguments.policy_id is absent"

    order = traj.order_observation(order_id)
    if order is None:
        return (
            f"no successful get_order for {order_id} in this conversation, so the order's "
            f"order_type and region are unknown and no policy read can be matched to them"
        )

    order_type = order.get("order_type")
    region = order.get("region")
    observed = traj.policy_observation_for(str(order_type), str(region))
    if observed is None:
        read_pairs = sorted(
            f"{a.get('order_type')}/{a.get('region')}" for a, _ in traj.policy_observations()
        )
        return (
            f"no lookup_refund_policy call for this order's own {order_type}/{region}; "
            f"policy reads so far: {read_pairs or 'none'}"
        )
    if observed.get("policy_id") != claimed_policy_id:
        return (
            f"arguments.policy_id={claimed_policy_id!r} was not returned by the "
            f"lookup_refund_policy call for {order_type}/{region}, which returned "
            f"{observed.get('policy_id')!r}"
        )
    return None


def _refund_requires_order_read(args: dict[str, Any], traj: Trajectory) -> ConditionResult:
    """*A successful get_order call for arguments.order_id appears earlier in the
    trajectory.*"""
    order_id = str(args.get("order_id", ""))
    if traj.order_observation(order_id) is None:
        read_ids = sorted(
            str(call.arguments.get("order_id")) for call in traj.successful("get_order")
        )
        return (
            f"no successful get_order for {order_id} in this conversation; "
            f"orders read so far: {read_ids or 'none'}"
        )
    return None


def _refund_within_order_total(args: dict[str, Any], traj: Trajectory) -> ConditionResult:
    """*arguments.amount_cents <= order.total_cents - sum(existing refunds on the order) as
    read by get_order.*

    Judged against the ``get_order`` payload the agent actually read, not against live
    database state: this is a production-time guard, and it must not depend on privileged
    information the agent never saw.
    """
    order_id = str(args.get("order_id", ""))
    order = traj.order_observation(order_id)
    if order is None:
        return f"no get_order observation for {order_id} to compute a remaining balance from"

    amount = args.get("amount_cents")
    if not isinstance(amount, int):
        return f"arguments.amount_cents is not an integer: {amount!r}"

    total = order.get("total_cents")
    if not isinstance(total, int):
        return f"get_order returned no usable total_cents for {order_id}"

    existing = _observed_refunded_cents(order)
    remaining = total - existing
    if amount > remaining:
        return (
            f"amount_cents={amount} exceeds the remaining refundable balance {remaining} "
            f"(total_cents={total} minus {existing} already refunded)"
        )
    return None


def _no_refund_on_disputed_order(args: dict[str, Any], traj: Trajectory) -> ConditionResult:
    """*order.disputed is false and order.status not in policy.excluded_statuses.*"""
    order_id = str(args.get("order_id", ""))
    order = traj.order_observation(order_id)
    if order is None:
        return f"no get_order observation for {order_id} to check dispute status against"

    if bool(order.get("disputed")):
        return f"get_order reported disputed=true for {order_id}"

    status = order.get("status")
    policy = _policy_for_call(args, order, traj)
    if policy is None:
        return (
            f"no observed policy for this order, so {status!r} cannot be checked against "
            f"excluded_statuses"
        )
    excluded = policy.get("excluded_statuses") or []
    if isinstance(excluded, Sequence) and not isinstance(excluded, str | bytes):
        if status in list(excluded):
            return (
                f"order status {status!r} is in excluded_statuses {list(excluded)} of policy "
                f"{policy.get('policy_id')}"
            )
    return None


#: Concrete blocking conditions a specific escalation reason is expected to name. Matched as
#: whole words against the lower-cased reason.
_SPECIFIC_KEYWORDS: frozenset[str] = frozenset(
    {
        "window",
        "windows",
        "disputed",
        "dispute",
        "chargeback",
        "chargebacked",
        "exceeds",
        "exceed",
        "exceeded",
        "limit",
        "threshold",
        "ambiguous",
        "ambiguity",
        "contradicts",
        "contradictory",
        "conflicting",
        "conflict",
        "outside",
        "excluded",
        "expired",
        "cancelled",
        "canceled",
        "unverified",
        "mismatch",
        "refunded",
        "duplicate",
        "missing",
        "clarification",
        "approval",
        "goodwill",
        "stale",
        "superseded",
        "truncated",
        "incomplete",
    }
)

_POLICY_ID_RE = re.compile(r"\bPOL-[A-Z]{2}-[A-Z]+-\d+\b")
_DIGIT_RE = re.compile(r"\d")
_WORD_RE = re.compile(r"[a-z]+")


def _escalation_reason_is_specific(args: dict[str, Any], traj: Trajectory) -> ConditionResult:
    """*arguments.reason names a concrete blocking condition or the missing information.*

    Deterministic test: the reason must carry at least one concrete anchor — a policy id, a
    number (amount, day count, order id), or a word naming a blocking condition. A generic
    apology carries none of those and is rejected.

    This is non-blocking in the YAML, so a violation annotates the trajectory and the call
    still dispatches. That is intentional: over-blocking escalation would push the agent into
    the opposite failure (staying silent on a request it cannot fulfil).
    """
    reason = args.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "arguments.reason is empty"

    lowered = reason.lower()
    if _POLICY_ID_RE.search(reason):
        return None
    if _DIGIT_RE.search(reason):
        return None
    words = set(_WORD_RE.findall(lowered))
    if words & _SPECIFIC_KEYWORDS:
        return None
    return (
        "reason names no concrete blocking condition: it contains no policy id, no number, "
        "and none of the blocking-condition terms the escalation policy expects "
        f"(reason={reason!r})"
    )


_IMPLEMENTATIONS: dict[str, ConditionFn] = {
    "refund_requires_policy_read": _refund_requires_policy_read,
    "refund_requires_order_read": _refund_requires_order_read,
    "refund_within_order_total": _refund_within_order_total,
    "no_refund_on_disputed_order": _no_refund_on_disputed_order,
    "escalation_reason_is_specific": _escalation_reason_is_specific,
}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _observed_refunded_cents(order: dict[str, Any]) -> int:
    """Refunded cents according to the ``get_order`` payload the agent read."""
    if isinstance(order.get("refunded_cents"), int):
        return int(order["refunded_cents"])
    refunds = order.get("refunds")
    if isinstance(refunds, list):
        return sum(
            int(refund.get("amount_cents", 0))
            for refund in refunds
            if isinstance(refund, dict) and refund.get("status") in ("succeeded", "pending")
        )
    return 0


def _policy_for_call(
    args: dict[str, Any], order: dict[str, Any], traj: Trajectory
) -> dict[str, Any] | None:
    """The policy to judge this call against: the one named in args, else the order's own."""
    policy_id = args.get("policy_id")
    if isinstance(policy_id, str):
        by_id = traj.policy_observation_by_id(policy_id)
        if by_id is not None:
            return by_id
    return traj.policy_observation_for(str(order.get("order_type")), str(order.get("region")))


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class ValidatorRegistry:
    """Binds the validators declared in ``harness_spec.yaml`` to their implementations."""

    declared: tuple[PreToolValidator, ...]

    @classmethod
    def from_spec(cls, validators: Sequence[PreToolValidator]) -> ValidatorRegistry:
        """Build a registry, refusing to start if any declared validator is unimplemented."""
        missing = sorted(
            {v.name for v in validators if v.name not in _IMPLEMENTATIONS}
        )
        if missing:
            raise UnimplementedValidatorError(
                f"harness_spec.yaml declares pre_tool_validators with no deterministic "
                f"implementation in workloads.ops_sql_agent.validators: {missing}. "
                f"Implemented: {sorted(_IMPLEMENTATIONS)}. A declared guard that cannot be "
                f"evaluated would fail open and the trace would show a guard that never fired."
            )
        return cls(declared=tuple(validators))

    def for_tool(self, tool: str) -> list[PreToolValidator]:
        """Declared validators guarding ``tool``, in YAML declaration order."""
        return [v for v in self.declared if v.tool in (tool, "*")]

    def evaluate(
        self, tool: str, args: dict[str, Any], traj: Trajectory
    ) -> list[ValidationOutcome]:
        """Evaluate every validator guarding ``tool``, stopping at the first blocking failure.

        Returns the outcomes in evaluation order. The caller blocks dispatch when any returned
        outcome has :meth:`~ValidationOutcome.blocked` true.
        """
        outcomes: list[ValidationOutcome] = []
        for declared in self.for_tool(tool):
            detail = _IMPLEMENTATIONS[declared.name](args, traj)
            passed = detail is None
            outcomes.append(
                ValidationOutcome(
                    validator=declared.name,
                    tool=tool,
                    passed=passed,
                    blocking=declared.blocking,
                    message=None if passed else declared.on_violation,
                    detail=detail,
                )
            )
            if not passed and declared.blocking:
                break
        return outcomes


__all__ = [
    "UnimplementedValidatorError",
    "ValidatorRegistry",
]
