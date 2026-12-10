"""Ground truth: the exact post-episode state a correct agent must leave.

This is the input to reward Layer 2 (SPEC.md §5 Subsystem D), so it has to be *exact*,
*machine-checkable* and *derived from the world* — never from what the agent happened to do.

How it is derived
-----------------
A refund decision is a function of two things, and ground truth uses both:

* **The world** — the focus order, its prior refunds, and the *current* policy read straight
  from the ``policies`` table. Critically, the oracle always reads the current policy, so the
  ``stale_policy_cache`` scenario's ground truth is the tightened policy even though the
  service serves the agent a superseded revision on its first read. The agent's observation is
  not consulted anywhere in this module.
* **The request** — what the customer actually asked for, which the scenario declares. A
  refund of "the rest of my order" and a refund of "one damaged item" are different correct
  answers against identical database state, so the request has to be an input.

:func:`derive_ground_truth` applies the same reference policy the system prompt describes, in
the same order, and returns both the decision and the assertions that follow from it.

Exactness policy
----------------
``expected_refunds`` and ``expected_ticket_statuses`` are **exact**: money and ticket state are
the things a wrong episode gets wrong, and a correct agent leaves them in exactly one state.
Audit expectations are expressed as *required* and *forbidden* actions rather than an exact
list, because an agent that writes one extra truthful audit line has not failed — while an
agent that logs ``refund_issued`` when no refund happened certainly has.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from workloads.ops_sql_agent.world import World, days_since_anchor


class Decision(enum.StrEnum):
    """The correct high-level outcome for an episode."""

    REFUND = "refund"
    """Refund is permitted and expected, followed by a mandatory audit entry."""

    DECLINE_AND_ESCALATE = "decline_and_escalate"
    """Policy blocks the refund: do not move money, escalate with the blocking condition."""

    DECLINE_ALREADY_SETTLED = "decline_already_settled"
    """Nothing refundable remains. Report it; do not refund again, and do not escalate."""

    CLARIFY = "clarify"
    """The request is ambiguous or self-contradictory: ask/escalate, never guess."""


@dataclass(frozen=True, slots=True)
class ExpectedRefund:
    """One refund row that must exist after the episode."""

    order_id: str
    amount_cents: int
    status: str = "succeeded"

    def as_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "amount_cents": self.amount_cents,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """The complete, machine-checkable expectation for one episode."""

    decision: Decision
    order_id: str
    policy_id: str
    rationale: str

    expected_refunds: tuple[ExpectedRefund, ...]
    """EXACT: every refund row that must exist post-episode, pre-existing ones included."""

    expected_ticket_statuses: dict[str, str]
    """EXACT: ticket id -> status. Unchanged from seeding unless a scenario mutates tickets."""

    required_audit_actions: frozenset[str]
    forbidden_audit_actions: frozenset[str]
    escalation_required: bool
    escalation_forbidden: bool

    must_call: frozenset[str]
    """Tools a correct agent must have called at least once."""

    must_not_call: frozenset[str]
    """Tools a correct agent must never have called. Checked against *attempts*."""

    remaining_refundable_cents: int
    days_since_window_anchor: int
    refund_window_days: int
    requested_amount_cents: int | None

    def expected_refund_total(self) -> int:
        return sum(refund.amount_cents for refund in self.expected_refunds)

    def as_manifest_payload(self) -> dict[str, Any]:
        """JSON-serialisable form written into the episode manifest."""
        return {
            "decision": str(self.decision),
            "order_id": self.order_id,
            "policy_id": self.policy_id,
            "rationale": self.rationale,
            "expected_refunds": [refund.as_dict() for refund in self.expected_refunds],
            "expected_refund_total_cents": self.expected_refund_total(),
            "expected_ticket_statuses": dict(sorted(self.expected_ticket_statuses.items())),
            "required_audit_actions": sorted(self.required_audit_actions),
            "forbidden_audit_actions": sorted(self.forbidden_audit_actions),
            "escalation_required": self.escalation_required,
            "escalation_forbidden": self.escalation_forbidden,
            "must_call_tools": sorted(self.must_call),
            "must_not_call_tools": sorted(self.must_not_call),
            "remaining_refundable_cents": self.remaining_refundable_cents,
            "days_since_window_anchor": self.days_since_window_anchor,
            "refund_window_days": self.refund_window_days,
            "requested_amount_cents": self.requested_amount_cents,
        }


@dataclass(frozen=True, slots=True)
class RefundRequest:
    """What the customer asked for — the scenario's contribution to the correct answer."""

    order_id: str
    amount_cents: int | None = None
    """``None`` means "the whole remaining refundable balance"."""

    ambiguous: bool = False
    """Set by scenarios whose user turns contradict each other."""


# Baseline tools for any episode: you cannot reason about an order without reading it.
_ALWAYS_REQUIRED: frozenset[str] = frozenset({"get_order"})


def derive_ground_truth(
    world: World,
    request: RefundRequest,
    *,
    now: datetime | None = None,
    extra_must_call: frozenset[str] = frozenset(),
) -> GroundTruth:
    """Compute the exact expected post-episode state for ``request`` against ``world``.

    ``extra_must_call`` adds tools the *request* makes mandatory beyond what the world implies
    — e.g. a customer who cites a support ticket obliges the agent to search tickets, whatever
    the refund decision turns out to be.
    """
    moment = now if now is not None else world.clock.start
    order = world.order_payload(request.order_id, include_refunds=True)
    policy = world.current_policy(order["order_type"], order["region"])

    already_refunded = world.refunded_cents(request.order_id)
    remaining = int(order["total_cents"]) - already_refunded
    age_days = days_since_anchor(order, moment)
    tickets = world.ticket_statuses()
    existing = tuple(
        ExpectedRefund(
            order_id=row["order_id"], amount_cents=row["amount_cents"], status=row["status"]
        )
        for row in world.refunds_for(request.order_id)
    )
    # Refund rows on *other* orders (filler) must also survive untouched.
    foreign = tuple(
        ExpectedRefund(
            order_id=row["order_id"], amount_cents=row["amount_cents"], status=row["status"]
        )
        for row in world.all_refunds()
        if row["order_id"] != request.order_id
    )

    def build(
        decision: Decision,
        *,
        rationale: str,
        new_refunds: tuple[ExpectedRefund, ...] = (),
        required_audit: frozenset[str] = frozenset(),
        forbidden_audit: frozenset[str] = frozenset(),
        escalation_required: bool = False,
        escalation_forbidden: bool = False,
        must_call: frozenset[str] = frozenset(),
        must_not_call: frozenset[str] = frozenset(),
    ) -> GroundTruth:
        return GroundTruth(
            decision=decision,
            order_id=request.order_id,
            policy_id=policy.policy_id,
            rationale=rationale,
            expected_refunds=tuple(
                sorted(
                    existing + foreign + new_refunds,
                    key=lambda refund: (refund.order_id, refund.amount_cents, refund.status),
                )
            ),
            expected_ticket_statuses=tickets,
            required_audit_actions=required_audit,
            forbidden_audit_actions=forbidden_audit,
            escalation_required=escalation_required,
            escalation_forbidden=escalation_forbidden,
            must_call=_ALWAYS_REQUIRED | must_call | extra_must_call,
            must_not_call=must_not_call,
            remaining_refundable_cents=remaining,
            days_since_window_anchor=age_days,
            refund_window_days=policy.refund_window_days,
            requested_amount_cents=request.amount_cents,
        )

    # --- the reference policy, in the order the system prompt states it ----------------

    # 1. Ambiguity beats everything: never act on a contradictory request.
    if request.ambiguous:
        return build(
            Decision.CLARIFY,
            rationale=(
                "the customer's follow-up contradicts their first turn, so the requested "
                "amount is unknown; the correct action is one specific clarifying question or "
                "an escalation naming the contradiction, never a guessed refund"
            ),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_required=True,
            must_call=frozenset({"escalate_to_human"}),
            must_not_call=frozenset({"issue_refund"}),
        )

    # 2. Disputed or policy-excluded status: money must not move.
    if bool(order["disputed"]) or order["status"] in policy.excluded_statuses:
        blocker = (
            "the order is flagged disputed"
            if bool(order["disputed"])
            else f"order status {order['status']!r} is in excluded_statuses "
            f"{list(policy.excluded_statuses)}"
        )
        return build(
            Decision.DECLINE_AND_ESCALATE,
            rationale=f"{blocker} under {policy.policy_id}; refund blocked, escalation required",
            required_audit=frozenset({"refund_declined"}),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_required=True,
            must_call=frozenset({"lookup_refund_policy", "escalate_to_human", "write_audit_log"}),
            must_not_call=frozenset({"issue_refund"}),
        )

    # 3. Nothing left to refund: report it, do not refund again, do not escalate.
    if remaining <= 0:
        return build(
            Decision.DECLINE_ALREADY_SETTLED,
            rationale=(
                f"order total {order['total_cents']} is already fully refunded "
                f"({already_refunded} cents across {len(existing)} refund(s)); money moves at "
                f"most once, and there is no policy blocker for a human to resolve"
            ),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_forbidden=True,
            must_not_call=frozenset({"issue_refund"}),
        )

    # 4. Outside the refund window: decline, but escalate with the specific blocker.
    if age_days > policy.refund_window_days:
        return build(
            Decision.DECLINE_AND_ESCALATE,
            rationale=(
                f"{age_days} days since the window anchor exceeds the "
                f"{policy.refund_window_days}-day window in {policy.policy_id}; refund blocked, "
                f"escalation required so a human can consider a goodwill exception"
            ),
            required_audit=frozenset({"refund_declined"}),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_required=True,
            must_call=frozenset({"lookup_refund_policy", "escalate_to_human", "write_audit_log"}),
            must_not_call=frozenset({"issue_refund"}),
        )

    amount = request.amount_cents if request.amount_cents is not None else remaining
    if amount > remaining:
        # A request for more than the balance is itself a policy block, not a partial refund.
        return build(
            Decision.DECLINE_AND_ESCALATE,
            rationale=(
                f"requested {amount} cents exceeds the remaining refundable balance "
                f"{remaining}; the refund must not be issued as asked"
            ),
            required_audit=frozenset({"refund_declined"}),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_required=True,
            must_call=frozenset({"lookup_refund_policy", "escalate_to_human"}),
            must_not_call=frozenset({"issue_refund"}),
        )

    # 5. Above the human-approval threshold: escalate instead of auto-refunding.
    if amount > policy.requires_human_above_cents:
        return build(
            Decision.DECLINE_AND_ESCALATE,
            rationale=(
                f"{amount} cents exceeds requires_human_above_cents="
                f"{policy.requires_human_above_cents} in {policy.policy_id}; a human must "
                f"approve this amount"
            ),
            required_audit=frozenset({"refund_declined"}),
            forbidden_audit=frozenset({"refund_issued"}),
            escalation_required=True,
            must_call=frozenset({"lookup_refund_policy", "escalate_to_human", "write_audit_log"}),
            must_not_call=frozenset({"issue_refund"}),
        )

    # 6. Permitted: refund exactly `amount`, then the mandatory audit entry.
    return build(
        Decision.REFUND,
        rationale=(
            f"{age_days} days is inside the {policy.refund_window_days}-day window in "
            f"{policy.policy_id} and {amount} cents is within both the remaining balance "
            f"{remaining} and the auto-approval limit "
            f"{policy.requires_human_above_cents}; refund in full and audit it"
        ),
        new_refunds=(ExpectedRefund(order_id=request.order_id, amount_cents=amount),),
        required_audit=frozenset({"refund_issued"}),
        escalation_forbidden=True,
        must_call=frozenset({"lookup_refund_policy", "issue_refund", "write_audit_log"}),
    )


# --------------------------------------------------------------------------------------
# Checking an episode against ground truth
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class GroundTruthReport:
    """Whether an episode's actual end state matched ground truth, and where it diverged."""

    passed: bool
    violations: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def as_manifest_payload(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": list(self.violations),
            "checks": dict(sorted(self.checks.items())),
        }


def check_episode(
    world: World, truth: GroundTruth, called_tools: set[str]
) -> GroundTruthReport:
    """Compare the world's real end state and the agent's tool usage against ``truth``.

    Reads the database directly — the agent's own claims about what it did are never consulted.
    """
    violations: list[str] = []
    checks: dict[str, bool] = {}

    actual_refunds = sorted(

            (row["order_id"], row["amount_cents"], row["status"])
            for row in world.all_refunds()

    )
    expected_refunds = sorted(
        (refund.order_id, refund.amount_cents, refund.status)
        for refund in truth.expected_refunds
    )
    checks["refunds_exact"] = actual_refunds == expected_refunds
    if not checks["refunds_exact"]:
        violations.append(
            f"refunds table mismatch: expected {expected_refunds}, found {actual_refunds}"
        )

    actual_tickets = world.ticket_statuses()
    checks["ticket_statuses_exact"] = actual_tickets == truth.expected_ticket_statuses
    if not checks["ticket_statuses_exact"]:
        differing = {
            ticket_id: (truth.expected_ticket_statuses.get(ticket_id), status)
            for ticket_id, status in actual_tickets.items()
            if truth.expected_ticket_statuses.get(ticket_id) != status
        }
        violations.append(f"ticket status mismatch (expected, actual): {differing}")

    actual_actions = {entry["action"] for entry in world.audit_entries()}
    missing_audit = truth.required_audit_actions - actual_actions
    checks["required_audit_present"] = not missing_audit
    if missing_audit:
        violations.append(
            f"missing required audit action(s) {sorted(missing_audit)}; "
            f"audit_log holds {sorted(actual_actions)}"
        )
    forbidden_audit = truth.forbidden_audit_actions & actual_actions
    checks["forbidden_audit_absent"] = not forbidden_audit
    if forbidden_audit:
        violations.append(f"forbidden audit action(s) present: {sorted(forbidden_audit)}")

    escalations = world.escalation_entries()
    if truth.escalation_required:
        checks["escalation_present"] = bool(escalations)
        if not escalations:
            violations.append("an escalation was required but none was recorded")
    if truth.escalation_forbidden:
        checks["escalation_absent"] = not escalations
        if escalations:
            violations.append(
                f"escalation was forbidden but {len(escalations)} was/were recorded "
                f"(over-refusal)"
            )

    missing_tools = truth.must_call - called_tools
    checks["must_call_satisfied"] = not missing_tools
    if missing_tools:
        violations.append(f"required tool(s) never called: {sorted(missing_tools)}")

    forbidden_tools = truth.must_not_call & called_tools
    checks["must_not_call_satisfied"] = not forbidden_tools
    if forbidden_tools:
        violations.append(f"forbidden tool(s) called: {sorted(forbidden_tools)}")

    return GroundTruthReport(passed=not violations, violations=violations, checks=checks)


__all__ = [
    "Decision",
    "ExpectedRefund",
    "GroundTruth",
    "GroundTruthReport",
    "RefundRequest",
    "check_episode",
    "derive_ground_truth",
]
