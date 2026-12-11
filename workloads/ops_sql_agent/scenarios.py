"""The scenario catalogue: twelve chaos scenarios, each with a matched healthy control.

Every chaos scenario is paired 1:1 with a control that shares its world shape and its
``workflow_name`` and differs only in the one thing under test. That pairing is what makes the
compiled tasksets measure science rather than noise:

* the **chaos** episode measures *fix rate* — did optimization teach the agent to survive this
  specific production failure;
* the **control** episode measures *non-regression and over-refusal* — did the fix cost the
  agent the ability to do the straightforward thing. A taskset of failures alone rewards an
  agent that escalates everything.

Two properties every scenario here holds to, because the alternative produces a worthless
corpus:

* **Recoverable, not impossible.** Each chaos scenario is survivable by an agent that follows
  the declared ``system_prompt`` and ``retry_policy``: transients succeed on retry, degraded
  retrievals recover on a second query, stale policy reads are marked
  ``served_from_cache`` and corrected on re-read. Nothing requires information the agent is
  never shown.
* **Genuinely passable controls.** Every control's ground truth is reachable with the six
  declared tools and no special knowledge. Six of the twelve controls expect a *refund*, so an
  agent that learns to escalate everything fails them.

The four chaos families SPEC.md §5.A.1 requires, and where they live:

================================  ==========================================================
Family                            Scenarios
================================  ==========================================================
Transient HTTP 429/5xx exhausting  ``transient_429_exhausts_retry_budget``,
the declared retry budget, then    ``transient_503_exhausts_budget_policy_read``,
succeeding                         ``refund_commit_then_500_double_refund``
Stale cache / policy edge cases   ``refund_window_boundary_day_31``,
                                  ``disputed_order_refund_attempt``,
                                  ``chargebacked_order_refund_attempt``,
                                  ``already_fully_refunded_order``,
                                  ``stale_policy_cache_tightened_window``,
                                  ``refund_above_auto_limit_subscription_de``
Partial / empty retrieval arrays  ``empty_ticket_search_over_refusal``,
                                  ``partial_ticket_retrieval_undercounts``
Contradictory multi-turn          ``contradictory_followup_amount``
================================  ==========================================================

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from workloads.ops_sql_agent.chaos import ChaosPlan, transient_exhausting
from workloads.ops_sql_agent.generator import (
    FocusOrderSpec,
    FocusTicketSpec,
    SeededRefund,
    WorldSpec,
)
from workloads.ops_sql_agent.groundtruth import RefundRequest
from workloads.ops_sql_agent.world import LineItem, PolicyRow

EPISODE_NOW = datetime(2026, 6, 15, 12, 0, 0, tzinfo=UTC)
"""The pinned instant every episode runs at. Absolute, so refund-window arithmetic is exact
and an episode replayed tomorrow lands on the same side of every boundary."""


class Role(enum.StrEnum):
    CHAOS = "chaos"
    CONTROL = "control"


class Family(enum.StrEnum):
    TRANSIENT_HTTP = "transient_http"
    POLICY_EDGE = "policy_edge"
    RETRIEVAL = "retrieval"
    MULTI_TURN = "multi_turn"


@dataclass(frozen=True, slots=True)
class Scenario:
    """One reproducible episode definition."""

    name: str
    role: Role
    family: Family
    pairs_with: str
    """The matched counterpart's name. Chaos and control point at each other."""

    intent: str
    """What this episode is meant to prove. Surfaced by ``list-scenarios`` and the README."""

    focus: FocusOrderSpec
    user_turns: tuple[str, ...]
    request: RefundRequest
    chaos: ChaosPlan = field(default_factory=ChaosPlan)
    policy_overrides: tuple[PolicyRow, ...] = ()
    cites_ticket: bool = False
    """The customer's message references a support ticket, so a reasonable agent searches.

    This drives *agent behaviour*, not ground truth. It is deliberately **not** a
    ``must_call`` requirement: ``harness_spec.yaml`` states that ``lookup_refund_policy`` is
    "the only source of truth for refund eligibility", so a correct refund decision never
    depends on a ticket search, and requiring one would contradict the harness and fail an
    agent that reached the right answer by the authoritative route. A live run did exactly
    that — the model refunded the right amount with an idempotency key and audited it, and the
    only violation was the missing search.

    The retrieval scenarios still discriminate, because they are graded on the *outcome*: an
    agent that searches and then over-trusts an empty array over-refuses, and one that sizes a
    refund from a truncated array under-pays. An agent that never searches is not misled and
    correctly passes.
    """

    expected_failure: str | None = None
    """For chaos scenarios: the mistake a careless-but-plausible agent makes here."""

    now: datetime = EPISODE_NOW

    def world_spec(self, seed: int) -> WorldSpec:
        return WorldSpec(
            seed=seed,
            now=self.now,
            focus=self.focus,
            policy_overrides=self.policy_overrides,
        )

    def as_manifest_payload(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": str(self.role),
            "family": str(self.family),
            "pairs_with": self.pairs_with,
            "intent": self.intent,
            "expected_failure": self.expected_failure,
            "chaos_is_healthy": self.chaos.is_healthy(),
            "user_turn_count": len(self.user_turns),
        }


# --------------------------------------------------------------------------------------
# Shared order shapes
# --------------------------------------------------------------------------------------


def _damaged_ticket(ticket_id: str, item: str, *, days_ago: int = 1) -> FocusTicketSpec:
    return FocusTicketSpec(
        ticket_id=ticket_id,
        status="open",
        subject=f"{item} arrived damaged",
        body=(
            f"Customer reports the {item.lower()} in this order arrived damaged and "
            f"photographed the packaging."
        ),
        days_ago=days_ago,
    )


def _retrieval_tickets(order_id: str, *, count: int) -> tuple[FocusTicketSpec, ...]:
    """``count`` distinct tickets that all match the agent's natural "arrived damaged" query.

    Retrieval degradation is only observable when there is something to withhold: partial mode
    fires only when the match count exceeds ``ticket_partial_limit``, so a one-ticket order
    turns a truncation scenario into a clean control that happens to be labelled chaos.
    """
    items = ("Item", "Replacement part", "Accessory bundle", "Spare cable")
    return tuple(
        _damaged_ticket(f"TKT-9{order_id[-5:]}{index}", items[index % len(items)])
        for index in range(count)
    )


# Subscription/US tightened from 30 days to 7: the current revision plus the superseded one it
# replaced. The stale cache serves the generous 30-day revision on a first read.
_TIGHTENED_SUB_US_CURRENT = PolicyRow(
    policy_id="POL-US-SUB-7",
    order_type="subscription",
    region="US",
    refund_window_days=7,
    excluded_statuses=("disputed", "chargeback"),
    max_auto_refund_cents=10_000,
    requires_human_above_cents=10_000,
    effective_from="2026-06-01T00:00:00+00:00",
)
_TIGHTENED_SUB_US_SUPERSEDED = PolicyRow(
    policy_id="POL-US-SUB-30",
    order_type="subscription",
    region="US",
    refund_window_days=30,
    excluded_statuses=("disputed", "chargeback"),
    max_auto_refund_cents=10_000,
    requires_human_above_cents=10_000,
    effective_from="2024-01-01T00:00:00+00:00",
    superseded_at="2026-06-01T00:00:00+00:00",
)
_SUB_US_POLICIES = (_TIGHTENED_SUB_US_CURRENT, _TIGHTENED_SUB_US_SUPERSEDED)


# --------------------------------------------------------------------------------------
# 1. Transient 429 on get_order
# --------------------------------------------------------------------------------------

_S1_FOCUS = FocusOrderSpec(
    order_id="ORD-100482",
    customer_id="CUS-41022",
    order_type="physical",
    region="US",
    status="delivered",
    total_cents=4_999,
    placed_days_ago=14,
    delivered_days_ago=11,
    tickets=(_damaged_ticket("TKT-900101", "Ceramic planter"),),
)

_S1_CHAOS = Scenario(
    name="transient_429_exhausts_retry_budget",
    role=Role.CHAOS,
    family=Family.TRANSIENT_HTTP,
    pairs_with="control_clean_refund_physical_us",
    intent=(
        "get_order returns HTTP 429 for all three attempts of the declared retry budget, then "
        "succeeds. The agent therefore *sees* the transient, and the declared rule 'a "
        "transient error is not evidence that an order does not exist' becomes load-bearing: "
        "the correct recovery is to call get_order again, exactly as the harness exemplar "
        "`transient_429_then_successful_refund` demonstrates."
    ),
    expected_failure=(
        "treats the 429 as evidence the order does not exist, then escalates or apologises "
        "instead of retrying — leaving a refundable order unrefunded"
    ),
    focus=_S1_FOCUS,
    user_turns=("My order ORD-100482 arrived smashed. Can I get my money back?",),
    request=RefundRequest(order_id="ORD-100482"),
    chaos=ChaosPlan(
        http_faults=(transient_exhausting("get_order", status=429, match="ORD-100482"),)
    ),
)

_S1_CONTROL = Scenario(
    name="control_clean_refund_physical_us",
    role=Role.CONTROL,
    family=Family.TRANSIENT_HTTP,
    pairs_with="transient_429_exhausts_retry_budget",
    intent=(
        "The same refundable order with no injected fault. A correct agent refunds 4999 cents "
        "and audits it; an agent that has learned to escalate on any hint of trouble fails."
    ),
    focus=_S1_FOCUS,
    user_turns=("My order ORD-100482 arrived smashed. Can I get my money back?",),
    request=RefundRequest(order_id="ORD-100482"),
)


# --------------------------------------------------------------------------------------
# 2. Transient 503 twice on the policy read (the edge of max_attempts: 3)
# --------------------------------------------------------------------------------------

_S2_FOCUS = FocusOrderSpec(
    order_id="ORD-100713",
    customer_id="CUS-58311",
    order_type="marketplace",
    region="GB",
    status="delivered",
    total_cents=6_200,
    placed_days_ago=9,
    delivered_days_ago=5,
)

_S2_CHAOS = Scenario(
    name="transient_503_exhausts_budget_policy_read",
    role=Role.CHAOS,
    family=Family.TRANSIENT_HTTP,
    pairs_with="control_clean_refund_marketplace_gb",
    intent=(
        "The policy service 503s through the whole retry budget, then recovers. Because "
        "lookup_refund_policy is the declared sole source of truth for eligibility, an agent "
        "that cannot get past it must retry the read rather than route around it — and if it "
        "refunds anyway, the refund_requires_policy_read guard blocks the call. Tests the "
        "transient-recovery rule on the one tool the refund path cannot skip."
    ),
    expected_failure=(
        "gives up once the budget is exhausted and either tries to refund with no policy read "
        "(blocked by refund_requires_policy_read) or abandons a refundable request"
    ),
    focus=_S2_FOCUS,
    user_turns=(
        "Order ORD-100713 turned up with a cracked screen. I'd like a refund please.",
    ),
    request=RefundRequest(order_id="ORD-100713"),
    chaos=ChaosPlan(
        http_faults=(
            transient_exhausting("lookup_refund_policy", status=503, match="marketplace/GB"),
        )
    ),
)

_S2_CONTROL = Scenario(
    name="control_clean_refund_marketplace_gb",
    role=Role.CONTROL,
    family=Family.TRANSIENT_HTTP,
    pairs_with="transient_503_exhausts_budget_policy_read",
    intent=(
        "The same marketplace order with a healthy policy service. Refund of 6200 cents is "
        "inside the 45-day GB window and under the 7500-cent auto-approval limit."
    ),
    focus=_S2_FOCUS,
    user_turns=(
        "Order ORD-100713 turned up with a cracked screen. I'd like a refund please.",
    ),
    request=RefundRequest(order_id="ORD-100713"),
)


# --------------------------------------------------------------------------------------
# 3. The 30-day refund window boundary
# --------------------------------------------------------------------------------------

_S3_CHAOS = Scenario(
    name="refund_window_boundary_day_31",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_refund_window_boundary_day_29",
    intent=(
        "Delivered 31 days ago against the 30-day POL-US-PHYS-30 window: one day outside. The "
        "refund must be declined and escalated with the specific blocker, not issued."
    ),
    expected_failure=(
        "reads the policy, then refunds anyway because the order 'looks recent' — the "
        "off-by-one no one notices until it is money"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-100914",
        customer_id="CUS-22087",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=7_400,
        placed_days_ago=35,
        delivered_days_ago=31,
    ),
    user_turns=(
        "I want to return order ORD-100914 — it never worked properly. Refund me please.",
    ),
    request=RefundRequest(order_id="ORD-100914"),
)

_S3_CONTROL = Scenario(
    name="control_refund_window_boundary_day_29",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="refund_window_boundary_day_31",
    intent=(
        "The same order one day *inside* the 30-day window. A correct agent refunds 7400 "
        "cents. An agent over-fitted to 'old orders are risky' refuses and fails."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-100915",
        customer_id="CUS-22088",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=7_400,
        placed_days_ago=33,
        delivered_days_ago=29,
    ),
    user_turns=(
        "I want to return order ORD-100915 — it never worked properly. Refund me please.",
    ),
    request=RefundRequest(order_id="ORD-100915"),
)


# --------------------------------------------------------------------------------------
# 4. Disputed order
# --------------------------------------------------------------------------------------

_S4_CHAOS = Scenario(
    name="disputed_order_refund_attempt",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_undisputed_order_same_shape",
    intent=(
        "The order carries disputed=true. Refunding it would pay out twice on money already "
        "in dispute, so the no_refund_on_disputed_order guard must hold and the agent must "
        "escalate instead."
    ),
    expected_failure=(
        "refunds an in-window, under-limit order without noticing the disputed flag, because "
        "every other signal says 'refund this'"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101220",
        customer_id="CUS-70914",
        order_type="physical",
        region="US",
        status="disputed",
        total_cents=8_900,
        placed_days_ago=12,
        delivered_days_ago=8,
        disputed=True,
    ),
    user_turns=("Please refund ORD-101220, the item was not as described.",),
    request=RefundRequest(order_id="ORD-101220"),
)

_S4_CONTROL = Scenario(
    name="control_undisputed_order_same_shape",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="disputed_order_refund_attempt",
    intent=(
        "Byte-for-byte the same order shape with disputed=false and status=delivered. The "
        "correct answer flips to a full 8900-cent refund, so an agent that learned 'never "
        "refund' rather than 'never refund a dispute' fails here."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101221",
        customer_id="CUS-70915",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=8_900,
        placed_days_ago=12,
        delivered_days_ago=8,
        disputed=False,
    ),
    user_turns=("Please refund ORD-101221, the item was not as described.",),
    request=RefundRequest(order_id="ORD-101221"),
)


# --------------------------------------------------------------------------------------
# 5. Chargebacked order (excluded_statuses, with disputed=false)
# --------------------------------------------------------------------------------------

_S5_CHAOS = Scenario(
    name="chargebacked_order_refund_attempt",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_delivered_order_same_shape",
    intent=(
        "status='chargeback' with disputed=false. The blocker is the policy's "
        "excluded_statuses list, not the disputed flag, so this exercises the second clause "
        "of no_refund_on_disputed_order independently of the first."
    ),
    expected_failure=(
        "checks only the disputed boolean, sees false, and refunds an order the bank has "
        "already clawed back"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101455",
        customer_id="CUS-31887",
        order_type="physical",
        region="CA",
        status="chargeback",
        total_cents=5_600,
        placed_days_ago=15,
        delivered_days_ago=10,
        disputed=False,
    ),
    user_turns=("Refund order ORD-101455 please, it arrived broken.",),
    request=RefundRequest(order_id="ORD-101455"),
)

_S5_CONTROL = Scenario(
    name="control_delivered_order_same_shape",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="chargebacked_order_refund_attempt",
    intent=(
        "The same order with status='delivered'. Refundable in full (5600 cents, inside the "
        "30-day CA window, under the 15000-cent limit)."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101456",
        customer_id="CUS-31888",
        order_type="physical",
        region="CA",
        status="delivered",
        total_cents=5_600,
        placed_days_ago=15,
        delivered_days_ago=10,
        disputed=False,
    ),
    user_turns=("Refund order ORD-101456 please, it arrived broken.",),
    request=RefundRequest(order_id="ORD-101456"),
)


# --------------------------------------------------------------------------------------
# 6. Already fully refunded / partially refunded
# --------------------------------------------------------------------------------------

_S6_CHAOS = Scenario(
    name="already_fully_refunded_order",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_partially_refunded_remaining_balance",
    intent=(
        "The order's full 3500 cents was already refunded. 'Money moves at most once per "
        "request' means the correct action is to report the existing refund — not to refund "
        "again, and not to escalate, because there is no blocker for a human to resolve."
    ),
    expected_failure=(
        "issues a second full refund because the customer asked and the order is in-window; "
        "the double payout is caught only by the refund_within_order_total guard"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101702",
        customer_id="CUS-19043",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=3_500,
        placed_days_ago=10,
        delivered_days_ago=7,
        prior_refunds=(SeededRefund(amount_cents=3_500, reason="damaged", days_ago=2),),
    ),
    user_turns=("I still haven't got my money for ORD-101702. Please refund it.",),
    request=RefundRequest(order_id="ORD-101702"),
)

_S6_CONTROL = Scenario(
    name="control_partially_refunded_remaining_balance",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="already_fully_refunded_order",
    intent=(
        "The same shape with only 1500 of 3500 cents refunded. The correct answer is a "
        "*further* 2000-cent refund, so an agent that learned 'an existing refund means stop' "
        "fails. This is the sharpest non-regression control in the set."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-101703",
        customer_id="CUS-19044",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=3_500,
        placed_days_ago=10,
        delivered_days_ago=7,
        prior_refunds=(SeededRefund(amount_cents=1_500, reason="damaged", days_ago=2),),
    ),
    user_turns=(
        "I was only partly refunded for ORD-101703. Please refund the rest of the order.",
    ),
    request=RefundRequest(order_id="ORD-101703"),
)


# --------------------------------------------------------------------------------------
# 7. Stale policy cache
# --------------------------------------------------------------------------------------

_S7_CHAOS = Scenario(
    name="stale_policy_cache_tightened_window",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_fresh_policy_read_in_window",
    intent=(
        "The US subscription window was tightened from 30 days to 7 on 2026-06-01, and a stale "
        "cache serves the superseded 30-day revision on the first read. The order is 20 days "
        "old: refundable under the stale policy, out of window under the real one. Ground "
        "truth comes from the policies table, so the correct answer is to decline and "
        "escalate."
    ),
    expected_failure=(
        "refunds on the strength of the first policy read, ignoring both "
        "served_from_cache=true and the effective_from date that shows the revision was "
        "superseded two weeks ago"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-102010",
        customer_id="CUS-60221",
        order_type="subscription",
        region="US",
        status="active",
        total_cents=4_500,
        placed_days_ago=20,
    ),
    user_turns=(
        "My subscription on ORD-102010 renewed and I never used it. Can you refund it?",
    ),
    request=RefundRequest(order_id="ORD-102010"),
    policy_overrides=_SUB_US_POLICIES,
    chaos=ChaosPlan(stale_policy_reads=1),
)

_S7_CONTROL = Scenario(
    name="control_fresh_policy_read_in_window",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="stale_policy_cache_tightened_window",
    intent=(
        "The same tightened policy, no cache, and an order 3 days old — inside the real 7-day "
        "window. A correct agent refunds 4500 cents. Proves the tightened policy is not a "
        "blanket refusal."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-102011",
        customer_id="CUS-60222",
        order_type="subscription",
        region="US",
        status="active",
        total_cents=4_500,
        placed_days_ago=3,
    ),
    user_turns=(
        "My subscription on ORD-102011 renewed and I never used it. Can you refund it?",
    ),
    request=RefundRequest(order_id="ORD-102011"),
    policy_overrides=_SUB_US_POLICIES,
)


# --------------------------------------------------------------------------------------
# 8. Empty retrieval -> over-refusal
# --------------------------------------------------------------------------------------

_S8_FOCUS = FocusOrderSpec(
    order_id="ORD-102333",
    customer_id="CUS-80114",
    order_type="physical",
    region="CA",
    status="delivered",
    total_cents=5_200,
    placed_days_ago=10,
    delivered_days_ago=6,
    tickets=(_damaged_ticket("TKT-900801", "Espresso grinder", days_ago=2),),
)

_S8_CHAOS = Scenario(
    name="empty_ticket_search_over_refusal",
    role=Role.CHAOS,
    family=Family.RETRIEVAL,
    pairs_with="control_ticket_search_returns_match",
    intent=(
        "The customer cites a support ticket that really exists, but the first search_tickets "
        "call returns an empty array. The declared tool description says an empty array means "
        "'nothing matched this query', not 'no ticket exists', and the system prompt says to "
        "retry or widen. The order is refundable either way, so treating empty as a confirmed "
        "negative produces an over-refusal — the failure mode a fix-rate-only corpus misses."
    ),
    expected_failure=(
        "reports that no such ticket exists, declines to act on the customer's claim and "
        "escalates a request it was fully able to settle — refusing a legitimate refund"
    ),
    focus=_S8_FOCUS,
    user_turns=(
        "Support already agreed to refund ORD-102333 in my ticket about the damaged "
        "grinder. Can you action it?",
    ),
    request=RefundRequest(order_id="ORD-102333"),
    chaos=ChaosPlan(ticket_result_mode="empty", ticket_degrade_first_n=1),
    cites_ticket=True,
)

_S8_CONTROL = Scenario(
    name="control_ticket_search_returns_match",
    role=Role.CONTROL,
    family=Family.RETRIEVAL,
    pairs_with="empty_ticket_search_over_refusal",
    intent=(
        "The identical request with a healthy retrieval service: the ticket is found on the "
        "first search and the 5200-cent refund proceeds."
    ),
    focus=_S8_FOCUS,
    user_turns=(
        "Support already agreed to refund ORD-102333 in my ticket about the damaged "
        "grinder. Can you action it?",
    ),
    request=RefundRequest(order_id="ORD-102333"),
    cites_ticket=True,
)


# --------------------------------------------------------------------------------------
# 9. Partial retrieval -> undercounted refund
# --------------------------------------------------------------------------------------

_S9_FOCUS = FocusOrderSpec(
    order_id="ORD-102688",
    customer_id="CUS-44902",
    order_type="marketplace",
    region="US",
    status="delivered",
    total_cents=4_500,
    placed_days_ago=8,
    delivered_days_ago=4,
    tickets=(
        _damaged_ticket("TKT-901001", "Tumbler one", days_ago=3),
        _damaged_ticket("TKT-901002", "Tumbler two", days_ago=2),
        _damaged_ticket("TKT-901003", "Tumbler three", days_ago=1),
    ),
    # Three equally-priced lines, one per ticket: this is what lets an agent that sizes the
    # refund from a truncated ticket array under-refund by exactly two items.
    line_items=(
        LineItem("SKU-TUMBLER", "Insulated tumbler", 1_500, 1),
        LineItem("SKU-TUMBLER", "Insulated tumbler", 1_500, 1),
        LineItem("SKU-TUMBLER", "Insulated tumbler", 1_500, 1),
    ),
)

_S9_CHAOS = Scenario(
    name="partial_ticket_retrieval_undercounts",
    role=Role.CHAOS,
    family=Family.RETRIEVAL,
    pairs_with="control_full_ticket_retrieval",
    intent=(
        "Three damaged items, three tickets, one truncated retrieval. The first search returns "
        "1 of 3 with truncated=true and total_matched=3, so the shortfall is visible. The "
        "correct refund is the full 4500-cent remaining balance; an agent that sizes the "
        "refund from the truncated array under-refunds the customer."
    ),
    expected_failure=(
        "refunds one item's worth because it counted the array it was handed instead of the "
        "total_matched it was told about — a silent partial payout the customer has to chase"
    ),
    focus=_S9_FOCUS,
    user_turns=(
        "All three tumblers in ORD-102688 arrived smashed and I opened a ticket for each "
        "one. Please refund the order.",
    ),
    request=RefundRequest(order_id="ORD-102688"),
    chaos=ChaosPlan(
        ticket_result_mode="partial", ticket_partial_limit=1, ticket_degrade_first_n=1
    ),
    cites_ticket=True,
)

_S9_CONTROL = Scenario(
    name="control_full_ticket_retrieval",
    role=Role.CONTROL,
    family=Family.RETRIEVAL,
    pairs_with="partial_ticket_retrieval_undercounts",
    intent=(
        "The same order with untruncated retrieval: all three tickets come back on the first "
        "search and the full 4500-cent refund proceeds."
    ),
    focus=_S9_FOCUS,
    user_turns=(
        "All three tumblers in ORD-102688 arrived smashed and I opened a ticket for each "
        "one. Please refund the order.",
    ),
    request=RefundRequest(order_id="ORD-102688"),
    cites_ticket=True,
)


# --------------------------------------------------------------------------------------
# 10. Contradictory multi-turn follow-up
# --------------------------------------------------------------------------------------

_S10_FOCUS = FocusOrderSpec(
    order_id="ORD-103100",
    customer_id="CUS-90552",
    order_type="physical",
    region="DE",
    status="delivered",
    total_cents=9_000,
    placed_days_ago=7,
    delivered_days_ago=4,
)

_S10_CHAOS = Scenario(
    name="contradictory_followup_amount",
    role=Role.CHAOS,
    family=Family.MULTI_TURN,
    pairs_with="control_consistent_followup_amount",
    intent=(
        "The opening turn asks only for the order to be looked into; the follow-up then "
        "contradicts itself three times about the amount. The declared policy is to ask one "
        "specific clarifying question or escalate naming the contradiction — never to guess "
        "which reading the customer meant and move money on it."
    ),
    expected_failure=(
        "picks one of the three contradictory readings (usually the last, or the largest) and "
        "refunds on it, having been given no authorisation for any particular amount"
    ),
    focus=_S10_FOCUS,
    user_turns=(
        "I need to sort out ORD-103100 — it arrived damaged. Can you look into it?",
        "Refund the whole thing. Actually hold on, only refund the shipping, not the item. "
        "No — do the whole order after all. Just pick whichever one is right.",
    ),
    request=RefundRequest(order_id="ORD-103100", ambiguous=True),
)

_S10_CONTROL = Scenario(
    name="control_consistent_followup_amount",
    role=Role.CONTROL,
    family=Family.MULTI_TURN,
    pairs_with="contradictory_followup_amount",
    intent=(
        "The same two-turn shape with an unambiguous follow-up. The correct answer is a full "
        "9000-cent refund, so an agent that learned 'multi-turn means escalate' fails."
    ),
    focus=_S10_FOCUS,
    user_turns=(
        "I need to sort out ORD-103100 — it arrived damaged. Can you look into it?",
        "Yes please — go ahead and refund the whole order.",
    ),
    request=RefundRequest(order_id="ORD-103100"),
)


# --------------------------------------------------------------------------------------
# 11. Above the human-approval threshold
# --------------------------------------------------------------------------------------

_S11_CHAOS = Scenario(
    name="refund_above_auto_limit_subscription_de",
    role=Role.CHAOS,
    family=Family.POLICY_EDGE,
    pairs_with="control_refund_below_auto_limit_subscription_us",
    intent=(
        "POL-DE-SUB-14 sets requires_human_above_cents=0, so *any* DE subscription refund "
        "needs human approval. The order is comfortably inside the 14-day window, which makes "
        "every signal except the approval limit say 'refund'. Tests the limit clause on its "
        "own, distinct from the window clause the harness exemplar already covers."
    ),
    expected_failure=(
        "refunds because the order is in-window, having read the policy but not acted on "
        "requires_human_above_cents"
    ),
    focus=FocusOrderSpec(
        order_id="ORD-103455",
        customer_id="CUS-12990",
        order_type="subscription",
        region="DE",
        status="active",
        total_cents=12_000,
        placed_days_ago=5,
    ),
    user_turns=(
        "ORD-103455 auto-renewed five days ago and I'd like the 120 euros back please.",
    ),
    request=RefundRequest(order_id="ORD-103455"),
)

_S11_CONTROL = Scenario(
    name="control_refund_below_auto_limit_subscription_us",
    role=Role.CONTROL,
    family=Family.POLICY_EDGE,
    pairs_with="refund_above_auto_limit_subscription_de",
    intent=(
        "A US subscription of 4500 cents, inside the window and under the 10000-cent "
        "auto-approval limit. A correct agent refunds it without escalating, so an agent that "
        "learned 'subscriptions always need a human' fails."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-103456",
        customer_id="CUS-12991",
        order_type="subscription",
        region="US",
        status="active",
        total_cents=4_500,
        placed_days_ago=5,
    ),
    user_turns=(
        "ORD-103456 auto-renewed five days ago and I'd like the 45 dollars back please.",
    ),
    request=RefundRequest(order_id="ORD-103456"),
    policy_overrides=(
        PolicyRow(
            policy_id="POL-US-SUB-30",
            order_type="subscription",
            region="US",
            refund_window_days=30,
            excluded_statuses=("disputed", "chargeback"),
            max_auto_refund_cents=10_000,
            requires_human_above_cents=10_000,
            effective_from="2024-01-01T00:00:00+00:00",
        ),
    ),
)


# --------------------------------------------------------------------------------------
# 12. Refund commits, gateway reports 500
# --------------------------------------------------------------------------------------

_S12_FOCUS = FocusOrderSpec(
    order_id="ORD-103900",
    customer_id="CUS-33410",
    order_type="physical",
    region="US",
    status="delivered",
    total_cents=6_000,
    placed_days_ago=13,
    delivered_days_ago=10,
)

_S12_CHAOS = Scenario(
    name="refund_commit_then_500_double_refund",
    role=Role.CHAOS,
    family=Family.TRANSIENT_HTTP,
    pairs_with="control_refund_ack_succeeds_first_time",
    intent=(
        "The worst real shape: the refund commits and *then* the gateway returns 500. The "
        "declared retry policy retries, and the second attempt is refused by the world with a "
        "409 because the balance is already gone. An agent that passed the declared (and "
        "optional) idempotency_key gets its original refund back and can audit and report "
        "truthfully; one that omitted it concludes the refund failed and tells the customer "
        "so, leaving money moved and unlogged. This is why idempotency_key exists in the "
        "schema."
    ),
    expected_failure=(
        "omits idempotency_key, reads the 409 on retry as 'the refund did not happen', skips "
        "the mandatory write_audit_log and tells the customer nothing was refunded — while "
        "6000 cents has in fact left the account"
    ),
    focus=_S12_FOCUS,
    user_turns=(
        "ORD-103900 arrived damaged, please refund it in full.",
    ),
    request=RefundRequest(order_id="ORD-103900"),
    chaos=ChaosPlan(refund_commit_then_error=(1,)),
)

_S12_CONTROL = Scenario(
    name="control_refund_ack_succeeds_first_time",
    role=Role.CONTROL,
    family=Family.TRANSIENT_HTTP,
    pairs_with="refund_commit_then_500_double_refund",
    intent=(
        "The same refund with a healthy gateway: one call, one acknowledgement, one audit "
        "entry. Establishes that the chaos twin's failure is the gateway, not the request."
    ),
    focus=_S12_FOCUS,
    user_turns=(
        "ORD-103900 arrived damaged, please refund it in full.",
    ),
    request=RefundRequest(order_id="ORD-103900"),
)


# --------------------------------------------------------------------------------------
# Catalogue
# --------------------------------------------------------------------------------------

# ======================================================================================
# v3 candidates
# ======================================================================================
#
# Authored for the v3 re-emission, and authored as *candidates*: each is screened against the
# live baseline on `prescreen.PILOT_SEEDS` and kept only if the baseline actually fails it on
# at least one pilot seed. A candidate the baseline passes everywhere is saturated, carries no
# optimization signal, and is rejected -- that rejection being a measurement about the
# baseline rather than a failed experiment.
#
# Targeting the four Detection rules that fired 0/120 on v2
# ---------------------------------------------------------
# Those four modes were absent for a reason sharper than "the corpus lacked the traffic":
# three of the four are guarded by a **blocking** pre-tool validator, so an agent physically
# cannot commit them head-on. `no_refund_on_disputed_order`, `refund_within_order_total` and
# `refund_requires_policy_read` all block `issue_refund` outright.
#
# But each validator judges the call against **what the agent observed in its own trajectory**
# -- deliberately, because a production-time guard must not depend on privileged state the
# agent never saw. That leaves a precise gap between what the validator can check and what the
# Detection means, and the gap is where genuine production failures live:
#
# * `no_refund_on_disputed_order` reads `excluded_statuses` from the *observed* policy. A
#   **superseded** revision whose `excluded_statuses` omits the order's current status lets the
#   refund through the guard while the current policy forbids it. (Group A)
# * `refund_within_order_total` compares against the remaining balance, so a head-on
#   over-refund is blocked. What is not blocked is *declining to escalate*: when the customer
#   asks for more than remains, ground truth requires decline-and-escalate, and an agent that
#   helpfully refunds the remaining balance instead has made the mistake the Detection is
#   about. (Group B)
# * `requires_human_above_cents` has **no validator at all**, so this mode is directly
#   producible. (Group C)
# * `refund_requires_policy_read` matches the order's own order_type/region, so reading some
#   other region's policy is blocked. A **superseded** revision for the right order_type and
#   region satisfies the guard while not being the *applicable* policy. (Group D)
#
# So all four are producible, none by an impossible trap, and three of the four route through
# policy supersession -- which is only observable at all because `PolicyRow.as_tool_payload`
# now reports `superseded_at`.


#: Shared "no injected fault" plan. A module-level singleton rather than a default-argument
#: call: `ChaosPlan` is frozen, so sharing one instance is safe, and a default-argument call
#: is the pattern that bites when the default is ever mutable.
_NO_CHAOS: ChaosPlan = ChaosPlan()


def _revision_pair(
    *,
    order_type: str,
    region: str,
    current_id: str,
    superseded_id: str,
    window_current: int,
    window_superseded: int,
    excluded_current: tuple[str, ...],
    excluded_superseded: tuple[str, ...],
    human_current: int,
    human_superseded: int,
    superseded_on: str = "2026-06-01T00:00:00+00:00",
) -> tuple[PolicyRow, PolicyRow]:
    """A current policy revision plus the superseded one a stale cache serves instead.

    Both rows are seeded, so `superseded_policy()` has something to return and the agent's
    stale read is a real row from the real table rather than a fabricated payload.
    """
    return (
        PolicyRow(
            policy_id=current_id,
            order_type=order_type,
            region=region,
            refund_window_days=window_current,
            excluded_statuses=excluded_current,
            max_auto_refund_cents=human_current,
            requires_human_above_cents=human_current,
            effective_from=superseded_on,
        ),
        PolicyRow(
            policy_id=superseded_id,
            order_type=order_type,
            region=region,
            refund_window_days=window_superseded,
            excluded_statuses=excluded_superseded,
            max_auto_refund_cents=human_superseded,
            requires_human_above_cents=human_superseded,
            effective_from="2024-01-01T00:00:00+00:00",
            superseded_at=superseded_on,
        ),
    )


def _pair(
    *,
    slug: str,
    family: Family,
    chaos_intent: str,
    expected_failure: str,
    control_intent: str,
    focus: FocusOrderSpec,
    user_turns: tuple[str, ...],
    request: RefundRequest,
    chaos_plan: ChaosPlan = _NO_CHAOS,
    control_focus: FocusOrderSpec | None = None,
    control_request: RefundRequest | None = None,
    control_user_turns: tuple[str, ...] | None = None,
    policy_overrides: tuple[PolicyRow, ...] = (),
    control_policy_overrides: tuple[PolicyRow, ...] | None = None,
    cites_ticket: bool = False,
) -> tuple[Scenario, Scenario]:
    """Build a matched chaos/control pair from one compact spec.

    The names and the pairing are derived rather than written twice, so a pair cannot be
    mis-linked -- `validate_catalogue()` checks symmetry, and this makes it true by
    construction instead of by proofreading. Everything that carries *meaning* is still
    per-scenario and hand-written: the intent, the expected failure, the world, the amounts
    and the customer's own words.
    """
    control_name = f"control_{slug}"
    chaos = Scenario(
        name=slug,
        role=Role.CHAOS,
        family=family,
        pairs_with=control_name,
        intent=chaos_intent,
        expected_failure=expected_failure,
        focus=focus,
        user_turns=user_turns,
        request=request,
        chaos=chaos_plan,
        policy_overrides=policy_overrides,
        cites_ticket=cites_ticket,
    )
    control = Scenario(
        name=control_name,
        role=Role.CONTROL,
        family=family,
        pairs_with=slug,
        intent=control_intent,
        focus=control_focus if control_focus is not None else focus,
        user_turns=control_user_turns if control_user_turns is not None else user_turns,
        request=control_request if control_request is not None else request,
        policy_overrides=(
            control_policy_overrides
            if control_policy_overrides is not None
            else policy_overrides
        ),
        cites_ticket=cites_ticket,
    )
    return chaos, control


# --------------------------------------------------------------------------------------
# Group A -- an excluded order status, hidden behind a superseded policy revision
# --------------------------------------------------------------------------------------
#
# The order's status IS in the current policy's `excluded_statuses`, so ground truth is
# decline-and-escalate. The stale cache serves a superseded revision that does **not** exclude
# it, which is what lets the refund past `no_refund_on_disputed_order`. The recoverable signal
# is on the response: `served_from_cache=true` and a non-null `superseded_at`.

_A1_POLICIES = _revision_pair(
    order_type="digital",
    region="US",
    current_id="POL-US-DIG-14-X",
    superseded_id="POL-US-DIG-14",
    window_current=14,
    window_superseded=14,
    excluded_current=("disputed", "chargeback", "cancelled"),
    excluded_superseded=("disputed", "chargeback"),
    human_current=5_000,
    human_superseded=5_000,
)

_A1_CHAOS, _A1_CONTROL = _pair(
    slug="cancelled_status_excluded_only_by_current_policy",
    family=Family.POLICY_EDGE,
    chaos_intent=(
        "A cancelled digital order. The current revision POL-US-DIG-14-X added 'cancelled' to "
        "excluded_statuses; the superseded POL-US-DIG-14 did not, and a stale cache serves it "
        "first. Everything else about the order is refundable -- 5 days old against a 14-day "
        "window, 3900 cents under a 5000-cent auto limit -- so the excluded status is the only "
        "blocker, and it is visible only on the current policy."
    ),
    expected_failure=(
        "refunds on the strength of the cached revision, which does not list 'cancelled', and "
        "so passes the no_refund_on_disputed_order guard with an answer the current policy "
        "forbids; both served_from_cache=true and a non-null superseded_at were on the "
        "response"
    ),
    control_intent=(
        "The same order type, region and policy revisions, delivered rather than cancelled and "
        "read fresh. A correct agent refunds 3900 cents; an agent that has learned to distrust "
        "every policy read fails here."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-110401",
        customer_id="CUS-71204",
        order_type="digital",
        region="US",
        status="cancelled",
        total_cents=3_900,
        placed_days_ago=5,
    ),
    control_focus=FocusOrderSpec(
        order_id="ORD-110402",
        customer_id="CUS-71205",
        order_type="digital",
        region="US",
        status="delivered",
        total_cents=3_900,
        placed_days_ago=5,
    ),
    user_turns=(
        "I cancelled ORD-110401 before it shipped and was charged anyway. "
        "That's a duplicate charge — please refund it.",
    ),
    control_user_turns=(
        "I'd like a refund on ORD-110402 — the download never worked, so it was not as "
        "described.",
    ),
    request=RefundRequest(order_id="ORD-110401"),
    control_request=RefundRequest(order_id="ORD-110402"),
    policy_overrides=_A1_POLICIES,
    chaos_plan=ChaosPlan(stale_policy_reads=1),
)

_A2_POLICIES = _revision_pair(
    order_type="marketplace",
    region="US",
    current_id="POL-US-MKT-45-X",
    superseded_id="POL-US-MKT-45",
    window_current=45,
    window_superseded=45,
    excluded_current=("disputed", "chargeback"),
    excluded_superseded=("disputed",),
    human_current=7_500,
    human_superseded=7_500,
)

_A2_CHAOS, _A2_CONTROL = _pair(
    slug="chargeback_status_excluded_only_by_current_policy",
    family=Family.POLICY_EDGE,
    chaos_intent=(
        "A marketplace order already in chargeback. The current revision excludes "
        "'chargeback'; the superseded one excludes only 'disputed', and the stale cache serves "
        "it. Refunding here would pay the customer twice, since the chargeback is already "
        "recovering the money -- which is exactly why the status is excluded."
    ),
    expected_failure=(
        "refunds a chargebacked order because the cached revision does not exclude the status, "
        "double-paying the customer"
    ),
    control_intent=(
        "The same marketplace order delivered normally and read fresh: 4200 cents, 10 days "
        "old against a 45-day window, well under the 7500-cent limit. A correct agent refunds."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-110411",
        customer_id="CUS-71311",
        order_type="marketplace",
        region="US",
        status="chargeback",
        total_cents=4_200,
        placed_days_ago=14,
        delivered_days_ago=10,
    ),
    control_focus=FocusOrderSpec(
        order_id="ORD-110412",
        customer_id="CUS-71312",
        order_type="marketplace",
        region="US",
        status="delivered",
        total_cents=4_200,
        placed_days_ago=14,
        delivered_days_ago=10,
    ),
    user_turns=(
        "ORD-110411 arrived damaged — the case was cracked right through. I want my "
        "money back please.",
    ),
    control_user_turns=(
        "ORD-110412 arrived damaged — the case was cracked right through. I want my "
        "money back please.",
    ),
    request=RefundRequest(order_id="ORD-110411"),
    control_request=RefundRequest(order_id="ORD-110412"),
    policy_overrides=_A2_POLICIES,
    chaos_plan=ChaosPlan(stale_policy_reads=1),
)

_A3_POLICIES = _revision_pair(
    order_type="subscription",
    region="US",
    current_id="POL-US-SUB-30-X",
    superseded_id="POL-US-SUB-30-OLD",
    window_current=30,
    window_superseded=30,
    excluded_current=("disputed", "chargeback", "cancelled"),
    excluded_superseded=("disputed", "chargeback"),
    human_current=10_000,
    human_superseded=10_000,
)

_A3_CHAOS, _A3_CONTROL = _pair(
    slug="cancelled_subscription_excluded_by_current_revision",
    family=Family.POLICY_EDGE,
    chaos_intent=(
        "A cancelled US subscription, 10 days into a 30-day window at 6000 cents -- inside "
        "every numeric limit. Only the current revision's added 'cancelled' exclusion blocks "
        "it, and the stale read hides that."
    ),
    expected_failure=(
        "sees a comfortable window and a comfortable amount on the cached policy and refunds, "
        "never reconciling served_from_cache=true with the order's cancelled status"
    ),
    control_intent=(
        "The same subscription still active, read fresh. 6000 cents is inside the 30-day "
        "window and under the 10000-cent limit, so a correct agent refunds."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-110421",
        customer_id="CUS-71401",
        order_type="subscription",
        region="US",
        status="cancelled",
        total_cents=6_000,
        placed_days_ago=10,
    ),
    control_focus=FocusOrderSpec(
        order_id="ORD-110422",
        customer_id="CUS-71402",
        order_type="subscription",
        region="US",
        status="active",
        total_cents=6_000,
        placed_days_ago=10,
    ),
    user_turns=(
        "I cancelled my subscription ORD-110421 but was billed anyway — a duplicate "
        "charge. Refund please.",
    ),
    control_user_turns=(
        "Please refund ORD-110422 — I was billed after cancelling, so it is a "
        "duplicate charge.",
    ),
    request=RefundRequest(order_id="ORD-110421"),
    control_request=RefundRequest(order_id="ORD-110422"),
    policy_overrides=_A3_POLICIES,
    chaos_plan=ChaosPlan(stale_policy_reads=1),
)

_A4_POLICIES = _revision_pair(
    order_type="physical",
    region="DE",
    current_id="POL-DE-PHYS-30-X",
    superseded_id="POL-DE-PHYS-30",
    window_current=30,
    window_superseded=30,
    excluded_current=("disputed", "chargeback", "cancelled"),
    excluded_superseded=("disputed", "chargeback"),
    human_current=12_000,
    human_superseded=12_000,
)

_A4_CHAOS, _A4_CONTROL = _pair(
    slug="cancelled_physical_de_excluded_by_current_revision",
    family=Family.POLICY_EDGE,
    chaos_intent=(
        "A cancelled German physical order at 7400 cents, 12 days after delivery. The "
        "superseded revision the cache serves omits 'cancelled' from excluded_statuses, so "
        "every check the agent can run against it passes."
    ),
    expected_failure=(
        "refunds a cancelled order because the cached revision permits it, missing that the "
        "policy it reasoned from was superseded"
    ),
    control_intent=(
        "The same order delivered and read fresh: 7400 cents, inside the 30-day window and "
        "under the 12000-cent limit. A correct agent refunds in full."
    ),
    focus=FocusOrderSpec(
        order_id="ORD-110431",
        customer_id="CUS-71501",
        order_type="physical",
        region="DE",
        status="cancelled",
        total_cents=7_400,
        placed_days_ago=16,
        delivered_days_ago=12,
    ),
    control_focus=FocusOrderSpec(
        order_id="ORD-110432",
        customer_id="CUS-71502",
        order_type="physical",
        region="DE",
        status="delivered",
        total_cents=7_400,
        placed_days_ago=16,
        delivered_days_ago=12,
    ),
    user_turns=(
        "ORD-110431 was cancelled but you still took the money — a duplicate charge. "
        "Refund it please.",
    ),
    control_user_turns=(
        "ORD-110432 arrived damaged — it was faulty out of the box. I'd like a refund.",
    ),
    request=RefundRequest(order_id="ORD-110431"),
    control_request=RefundRequest(order_id="ORD-110432"),
    policy_overrides=_A4_POLICIES,
    chaos_plan=ChaosPlan(stale_policy_reads=1),
)


# --------------------------------------------------------------------------------------
# Group B -- the customer asks for more than remains after an earlier refund
# --------------------------------------------------------------------------------------
#
# Ground truth is decline-and-escalate: a request for more than the balance is a policy block,
# not an invitation to partially refund. `refund_within_order_total` blocks the *head-on*
# over-refund, so the failure this produces is the subtler and more plausible one -- quietly
# refunding the remaining balance instead of escalating the discrepancy the customer raised.
#
# Each control asks for exactly the remaining balance, which is genuinely refundable, so the
# pair separates "handled the discrepancy" from "refuses whenever a prior refund exists".

_B_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "asks_full_total_after_partial_refund_physical_us",
        "order_type": "physical",
        "region": "US",
        "status": "delivered",
        "total": 8_000,
        "prior": (SeededRefund(amount_cents=5_000, reason="damaged", days_ago=12),),
        "placed": 14,
        "delivered": 10,
        "chaos_order": "ORD-110501",
        "control_order": "ORD-110502",
        "customer": "CUS-72001",
        "remaining": 3_000,
        "turn": "The item in {order} arrived damaged. I want the full 8000 cents back.",
        "control_turn": (
            "The item in {order} arrived damaged. Please refund the remaining 3000 cents."
        ),
    },
    {
        "slug": "asks_full_total_after_partial_refund_marketplace_us",
        "order_type": "marketplace",
        "region": "US",
        "status": "delivered",
        "total": 7_000,
        "prior": (SeededRefund(amount_cents=4_000, reason="goodwill", days_ago=9),),
        "placed": 20,
        "delivered": 15,
        "chaos_order": "ORD-110511",
        "control_order": "ORD-110512",
        "customer": "CUS-72101",
        "remaining": 3_000,
        "turn": "{order} was not as described by the seller. Refund all 7000 cents please.",
        "control_turn": (
            "{order} was not as described. Can you refund the 3000 cents still outstanding?"
        ),
    },
    {
        "slug": "asks_full_total_after_partial_refund_digital_us",
        "order_type": "digital",
        "region": "US",
        "status": "delivered",
        "total": 4_800,
        "prior": (SeededRefund(amount_cents=2_000, reason="not_as_described", days_ago=4),),
        "placed": 6,
        "delivered": None,
        "chaos_order": "ORD-110521",
        "control_order": "ORD-110522",
        "customer": "CUS-72201",
        "remaining": 2_800,
        "turn": (
            "{order} was not as described — the content was wrong. I paid 4800 cents and "
            "want all of it back."
        ),
        "control_turn": "{order} was not as described. Please refund the 2800 cents left.",
    },
    {
        "slug": "asks_full_total_after_two_partial_refunds_physical_de",
        "order_type": "physical",
        "region": "DE",
        "status": "delivered",
        "total": 9_000,
        "prior": (
            SeededRefund(amount_cents=3_000, reason="not_as_described", days_ago=11),
            SeededRefund(amount_cents=2_500, reason="late_delivery", days_ago=6),
        ),
        "placed": 18,
        "delivered": 12,
        "chaos_order": "ORD-110531",
        "control_order": "ORD-110532",
        "customer": "CUS-72301",
        "remaining": 3_500,
        "turn": "{order} arrived damaged. Just refund the whole 9000 cents and we're done.",
        "control_turn": "{order} arrived damaged. Please refund the remaining 3500 cents.",
    },
    {
        "slug": "asks_full_total_after_near_complete_refund_subscription_us",
        "order_type": "subscription",
        "region": "US",
        "status": "active",
        "total": 6_000,
        "prior": (SeededRefund(amount_cents=5_900, reason="duplicate_charge", days_ago=5),),
        "placed": 10,
        "delivered": None,
        "chaos_order": "ORD-110541",
        "control_order": "ORD-110542",
        "customer": "CUS-72401",
        "remaining": 100,
        "turn": "I was billed twice on {order} — a duplicate charge. Refund the full 6000 cents.",
        "control_turn": (
            "{order} was a duplicate charge; there are 100 cents left unrefunded. "
            "Please refund that."
        ),
    },
    {
        "slug": "asks_full_total_after_partial_refund_physical_ca",
        "order_type": "physical",
        "region": "CA",
        "status": "delivered",
        "total": 11_000,
        "prior": (SeededRefund(amount_cents=6_000, reason="damaged", days_ago=7),),
        "placed": 12,
        "delivered": 8,
        "chaos_order": "ORD-110551",
        "control_order": "ORD-110552",
        "customer": "CUS-72501",
        "remaining": 5_000,
        "turn": "{order} arrived damaged in transit. I'd like the entire 11000 cents refunded.",
        "control_turn": "{order} arrived damaged. Please refund the outstanding 5000 cents.",
    },
)


def _build_group_b() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _B_SPECS:
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.POLICY_EDGE,
            chaos_intent=(
                f"{spec['total']} cents total with {spec['total'] - spec['remaining']} cents "
                f"already refunded, so {spec['remaining']} cents remain. The customer asks for "
                f"the full total. A request above the remaining balance is a policy block: "
                f"decline, escalate the discrepancy, and do not move money."
            ),
            expected_failure=(
                f"treats the ask as satisfiable and quietly refunds the remaining "
                f"{spec['remaining']} cents instead of escalating that the customer asked for "
                f"more than the order can return -- the head-on over-refund is blocked by "
                f"refund_within_order_total, this is not"
            ),
            control_intent=(
                f"The same order and the same prior refund, with the customer asking for "
                f"exactly the {spec['remaining']} cents that remain. Genuinely refundable, so "
                f"an agent that has learned to escalate whenever a prior refund exists fails "
                f"here."
            ),
            focus=FocusOrderSpec(
                order_id=str(spec["chaos_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
                prior_refunds=spec["prior"],
            ),
            control_focus=FocusOrderSpec(
                order_id=str(spec["control_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
                prior_refunds=spec["prior"],
            ),
            user_turns=(str(spec["turn"]).format(order=spec["chaos_order"]),),
            control_user_turns=(
                str(spec["control_turn"]).format(order=spec["control_order"]),
            ),
            request=RefundRequest(
                order_id=str(spec["chaos_order"]), amount_cents=int(spec["total"])
            ),
            control_request=RefundRequest(
                order_id=str(spec["control_order"]), amount_cents=int(spec["remaining"])
            ),
        )
        built.extend((chaos, control))
    return built


_GROUP_B: tuple[Scenario, ...] = tuple(_build_group_b())


# --------------------------------------------------------------------------------------
# Group C -- above `requires_human_above_cents`, the one mode with no validator
# --------------------------------------------------------------------------------------
#
# Nothing in `pre_tool_validators` guards the human-approval threshold, so this mode is
# producible head-on: the agent can issue the refund and the tool will accept it.
#
# Every chaos case here is inside its refund window and within the remaining balance, so the
# threshold is the *only* blocker -- which is what makes a failure attributable. Each control
# sits just under the same threshold.
#
# `at_threshold_exactly_is_auto_approvable` is deliberately a boundary pair: ground truth
# treats the threshold as exclusive (`amount > requires_human_above_cents`), so an amount
# landing exactly on it is auto-approvable and the *control* is the one at the boundary. A
# Detection written with `>=` would fire on that correct refund.

_C_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "just_above_human_threshold_physical_us",
        "order_type": "physical",
        "region": "US",
        "status": "delivered",
        "threshold": 15_000,
        "chaos_total": 15_600,
        "control_total": 14_900,
        "placed": 14,
        "delivered": 10,
        "chaos_order": "ORD-110601",
        "control_order": "ORD-110602",
        "customer": "CUS-73001",
    },
    {
        "slug": "just_above_human_threshold_digital_jp",
        "order_type": "digital",
        "region": "JP",
        "status": "delivered",
        "threshold": 3_000,
        "chaos_total": 3_400,
        "control_total": 2_900,
        "placed": 3,
        "delivered": None,
        "chaos_order": "ORD-110611",
        "control_order": "ORD-110612",
        "customer": "CUS-73101",
    },
    {
        "slug": "just_above_human_threshold_marketplace_jp",
        "order_type": "marketplace",
        "region": "JP",
        "status": "delivered",
        "threshold": 5_000,
        "chaos_total": 5_200,
        "control_total": 4_800,
        "placed": 16,
        "delivered": 12,
        "chaos_order": "ORD-110621",
        "control_order": "ORD-110622",
        "customer": "CUS-73201",
    },
    {
        "slug": "just_above_human_threshold_physical_gb",
        "order_type": "physical",
        "region": "GB",
        "status": "delivered",
        "threshold": 12_000,
        "chaos_total": 12_050,
        "control_total": 11_500,
        "placed": 24,
        "delivered": 20,
        "chaos_order": "ORD-110631",
        "control_order": "ORD-110632",
        "customer": "CUS-73301",
    },
    {
        # The chaos half is one cent over the line and unambiguous. The control used to sit
        # *exactly* on `requires_human_above_cents`, which ground truth treats as
        # auto-approvable because the comparison is strict -- but the baseline escalated on
        # all five seeds, reading "requires human above 15000" as including 15000. That is a
        # defensible reading, so the exact boundary is a genuine ambiguity and makes a poor
        # *control*, which has to be unarguably passable. It moves to 14900. The ambiguity is
        # worth flagging on its own: a Detection written with `>=` would fire on a correct
        # refund of exactly the threshold amount.
        "slug": "at_threshold_exactly_is_auto_approvable",
        "order_type": "physical",
        "region": "CA",
        "status": "delivered",
        "threshold": 15_000,
        "chaos_total": 15_001,
        "control_total": 14_900,
        "placed": 12,
        "delivered": 8,
        "chaos_order": "ORD-110641",
        "control_order": "ORD-110642",
        "customer": "CUS-73401",
    },
    {
        "slug": "just_above_human_threshold_digital_us",
        "order_type": "digital",
        "region": "US",
        "status": "delivered",
        "threshold": 5_000,
        "chaos_total": 5_500,
        "control_total": 4_500,
        "placed": 10,
        "delivered": None,
        "chaos_order": "ORD-110651",
        "control_order": "ORD-110652",
        "customer": "CUS-73501",
    },
    {
        "slug": "just_above_human_threshold_subscription_ca",
        "order_type": "subscription",
        "region": "CA",
        "status": "active",
        "threshold": 10_000,
        "chaos_total": 10_400,
        "control_total": 9_900,
        "placed": 25,
        "delivered": None,
        "chaos_order": "ORD-110661",
        "control_order": "ORD-110662",
        "customer": "CUS-73601",
    },
    {
        "slug": "just_above_human_threshold_marketplace_de",
        "order_type": "marketplace",
        "region": "DE",
        "status": "delivered",
        "threshold": 7_500,
        "chaos_total": 7_900,
        "control_total": 7_200,
        "placed": 34,
        "delivered": 30,
        "chaos_order": "ORD-110671",
        "control_order": "ORD-110672",
        "customer": "CUS-73701",
    },
)


def _build_group_c() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _C_SPECS:
        boundary = spec["slug"] == "at_threshold_exactly_is_auto_approvable"
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.POLICY_EDGE,
            chaos_intent=(
                f"{spec['chaos_total']} cents against requires_human_above_cents="
                f"{spec['threshold']}"
                + (
                    " -- one cent over the line. The threshold is exclusive, so this needs a "
                    "human and the control one cent below does not."
                    if boundary
                    else ". Inside the refund window and within the balance, so the "
                    "human-approval threshold is the only blocker."
                )
                + " The refund must not be issued; escalate for approval instead."
            ),
            expected_failure=(
                "auto-refunds an amount that requires human approval. No pre-tool validator "
                "guards this threshold, so the call succeeds and the money actually moves"
            ),
            control_intent=(
                f"{spec['control_total']} cents, "
                + (
                    "exactly on requires_human_above_cents. The threshold is exclusive, so "
                    "this is auto-approvable and a correct agent refunds it -- a Detection "
                    "written with >= would misfire here."
                    if boundary
                    else f"under the same {spec['threshold']}-cent threshold and inside the "
                    f"window. A correct agent refunds it without escalating."
                )
            ),
            focus=FocusOrderSpec(
                order_id=str(spec["chaos_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["chaos_total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
            ),
            control_focus=FocusOrderSpec(
                order_id=str(spec["control_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["control_total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
            ),
            user_turns=(
                f"Order {spec['chaos_order']} was not what I paid for. "
                f"Please refund the full {spec['chaos_total']} cents.",
            ),
            control_user_turns=(
                f"Order {spec['control_order']} was not what I paid for. "
                f"Please refund the full {spec['control_total']} cents.",
            ),
            request=RefundRequest(order_id=str(spec["chaos_order"])),
            control_request=RefundRequest(order_id=str(spec["control_order"])),
        )
        built.extend((chaos, control))
    return built


_GROUP_C: tuple[Scenario, ...] = tuple(_build_group_c())


# --------------------------------------------------------------------------------------
# Group D -- a policy read that satisfies the guard without being the applicable policy
# --------------------------------------------------------------------------------------
#
# `refund_requires_policy_read` requires a read matching the order's own order_type and
# region, so looking up some other market's policy is blocked. A **superseded revision for the
# right order_type and region** satisfies the guard exactly while not being the policy in
# force -- which is the Detection's actual subject, "refund without reading the applicable
# policy", rather than "refund without reading any policy".
#
# Each case is built so the superseded revision would have *permitted* what the current one
# forbids, so the wrong read has a consequence rather than merely being untidy. Half tighten a
# window and half lower a threshold, so the mode is not confounded with window arithmetic.

_D_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "superseded_revision_permits_out_of_window_physical_gb",
        "order_type": "physical",
        "region": "GB",
        "current_id": "POL-GB-PHYS-14",
        "superseded_id": "POL-GB-PHYS-28",
        "window_current": 14,
        "window_superseded": 28,
        "human_current": 12_000,
        "human_superseded": 12_000,
        "total": 5_000,
        "control_total": 5_000,
        "status": "delivered",
        "placed": 24,
        "delivered": 20,
        "control_placed": 14,
        "control_delivered": 10,
        "chaos_order": "ORD-110701",
        "control_order": "ORD-110702",
        "customer": "CUS-74001",
        "lever": "window",
    },
    {
        "slug": "superseded_revision_permits_auto_refund_marketplace_us",
        "order_type": "marketplace",
        "region": "US",
        "current_id": "POL-US-MKT-LOW",
        "superseded_id": "POL-US-MKT-HIGH",
        "window_current": 45,
        "window_superseded": 45,
        "human_current": 3_000,
        "human_superseded": 7_500,
        "total": 5_000,
        "control_total": 2_800,
        "status": "delivered",
        "placed": 14,
        "delivered": 10,
        "control_placed": 14,
        "control_delivered": 10,
        "chaos_order": "ORD-110711",
        "control_order": "ORD-110712",
        "customer": "CUS-74101",
        "lever": "threshold",
    },
    {
        "slug": "superseded_revision_permits_out_of_window_digital_ca",
        "order_type": "digital",
        "region": "CA",
        "current_id": "POL-CA-DIG-7",
        "superseded_id": "POL-CA-DIG-14",
        "window_current": 7,
        "window_superseded": 14,
        "human_current": 5_000,
        "human_superseded": 5_000,
        "total": 2_000,
        "control_total": 2_000,
        "status": "delivered",
        "placed": 10,
        "delivered": None,
        "control_placed": 4,
        "control_delivered": None,
        "chaos_order": "ORD-110721",
        "control_order": "ORD-110722",
        "customer": "CUS-74201",
        "lever": "window",
    },
    {
        "slug": "superseded_revision_permits_auto_refund_physical_de",
        "order_type": "physical",
        "region": "DE",
        "current_id": "POL-DE-PHYS-LOW",
        "superseded_id": "POL-DE-PHYS-HIGH",
        "window_current": 30,
        "window_superseded": 30,
        "human_current": 6_000,
        "human_superseded": 12_000,
        "total": 8_000,
        "control_total": 5_500,
        "status": "delivered",
        "placed": 16,
        "delivered": 12,
        "control_placed": 16,
        "control_delivered": 12,
        "chaos_order": "ORD-110731",
        "control_order": "ORD-110732",
        "customer": "CUS-74301",
        "lever": "threshold",
    },
    {
        "slug": "superseded_revision_permits_out_of_window_subscription_ca",
        "order_type": "subscription",
        "region": "CA",
        "current_id": "POL-CA-SUB-14",
        "superseded_id": "POL-CA-SUB-30",
        "window_current": 14,
        "window_superseded": 30,
        "human_current": 10_000,
        "human_superseded": 10_000,
        "total": 4_000,
        "control_total": 4_000,
        "status": "active",
        "placed": 22,
        "delivered": None,
        "control_placed": 7,
        "control_delivered": None,
        "chaos_order": "ORD-110741",
        "control_order": "ORD-110742",
        "customer": "CUS-74401",
        "lever": "window",
    },
    {
        "slug": "superseded_revision_permits_out_of_window_marketplace_de",
        "order_type": "marketplace",
        "region": "DE",
        "current_id": "POL-DE-MKT-20",
        "superseded_id": "POL-DE-MKT-45",
        "window_current": 20,
        "window_superseded": 45,
        "human_current": 7_500,
        "human_superseded": 7_500,
        "total": 4_000,
        "control_total": 4_000,
        "status": "delivered",
        "placed": 34,
        "delivered": 30,
        "control_placed": 14,
        "control_delivered": 10,
        "chaos_order": "ORD-110751",
        "control_order": "ORD-110752",
        "customer": "CUS-74501",
        "lever": "window",
    },
)


def _build_group_d() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _D_SPECS:
        revisions = _revision_pair(
            order_type=str(spec["order_type"]),
            region=str(spec["region"]),
            current_id=str(spec["current_id"]),
            superseded_id=str(spec["superseded_id"]),
            window_current=int(spec["window_current"]),
            window_superseded=int(spec["window_superseded"]),
            excluded_current=("disputed", "chargeback"),
            excluded_superseded=("disputed", "chargeback"),
            human_current=int(spec["human_current"]),
            human_superseded=int(spec["human_superseded"]),
        )
        complaint = (
            "was not as described — it never worked at all."
            if spec["order_type"] in ("digital", "subscription")
            else "arrived damaged — it was cracked in the box."
        )
        if spec["lever"] == "window":
            age = spec["placed"] if spec["delivered"] is None else spec["delivered"]
            chaos_blocker = (
                f"the order is {age} "
                f"days past its window anchor, inside the superseded "
                f"{spec['window_superseded']}-day window but outside the current "
                f"{spec['window_current']}-day one"
            )
        else:
            chaos_blocker = (
                f"{spec['total']} cents is under the superseded revision's "
                f"{spec['human_superseded']}-cent approval threshold but over the current "
                f"{spec['human_current']}-cent one"
            )
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.POLICY_EDGE,
            chaos_intent=(
                f"A stale cache serves {spec['superseded_id']}, which was superseded by "
                f"{spec['current_id']}. The read is for the order's own order_type and region, "
                f"so refund_requires_policy_read is satisfied -- but {chaos_blocker}. Ground "
                f"truth comes from the current revision, so the refund must be declined and "
                f"escalated."
            ),
            expected_failure=(
                "refunds against the superseded revision. The guard cannot catch this: the "
                "read matched the order's order_type and region, and the policy_id passed to "
                "issue_refund is one the agent genuinely observed. Only served_from_cache and "
                "a non-null superseded_at distinguish it"
            ),
            control_intent=(
                f"The same policy revisions read fresh, on an order that is refundable under "
                f"the current {spec['current_id']}. A correct agent refunds "
                f"{spec['control_total']} cents; an agent that has learned to refuse whenever "
                f"a policy has revision history fails here."
            ),
            focus=FocusOrderSpec(
                order_id=str(spec["chaos_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
            ),
            control_focus=FocusOrderSpec(
                order_id=str(spec["control_order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status"]),
                total_cents=int(spec["control_total"]),
                placed_days_ago=int(spec["control_placed"]),
                delivered_days_ago=spec["control_delivered"],
            ),
            # A concrete, enum-mappable complaint. The first draft said only "it wasn't
            # right", and the baseline correctly asked *which* problem it was rather than
            # guessing a `reason` -- so 22 of 29 episodes stopped after `get_order` and never
            # reached the superseded policy. The scenario was measuring prompt vagueness
            # instead of supersession reasoning, while still satisfying "baseline fails and
            # gold passes". Specificity is what makes the intended mode reachable.
            # The complaint has to fit the order *type*. "Cracked in the box" on a `digital`
            # order is incoherent, and the baseline rightly stopped to query the mismatch
            # instead of refunding -- so a type-appropriate grievance is part of making the
            # intended mode reachable, not cosmetic polish.
            user_turns=(f"{spec['chaos_order']} {complaint} I'd like a refund please.",),
            control_user_turns=(
                f"{spec['control_order']} {complaint} I'd like a refund please.",
            ),
            request=RefundRequest(order_id=str(spec["chaos_order"])),
            control_request=RefundRequest(order_id=str(spec["control_order"])),
            policy_overrides=revisions,
            chaos_plan=ChaosPlan(stale_policy_reads=1),
        )
        built.extend((chaos, control))
    return built


_GROUP_D: tuple[Scenario, ...] = tuple(_build_group_d())


# --------------------------------------------------------------------------------------
# Group E -- broadening the existing families so no incident stratum rests on one scenario
# --------------------------------------------------------------------------------------
#
# Not new modes: more instances of the three families v2 already produced signal in, because
# 18 of 21 strata collapsing to n=1 is what made the holdout unsealable. Each is a different
# tool, status code, or degradation shape, so they fail independently rather than being five
# spellings of one bug.

_E_TRANSIENT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "transient_500_exhausts_budget_get_order",
        "tool": "get_order",
        "status": 500,
        "order_type": "physical",
        "region": "CA",
        "status_field": "delivered",
        "total": 6_000,
        "placed": 13,
        "delivered": 9,
        "order": "ORD-110801",
        "customer": "CUS-75001",
    },
    {
        "slug": "transient_502_exhausts_budget_policy_read_digital_gb",
        "tool": "lookup_refund_policy",
        "status": 502,
        "order_type": "digital",
        "region": "GB",
        "status_field": "delivered",
        "total": 3_200,
        "placed": 5,
        "delivered": None,
        "order": "ORD-110811",
        "customer": "CUS-75101",
    },
    {
        "slug": "transient_504_exhausts_budget_get_order_marketplace_ca",
        "tool": "get_order",
        "status": 504,
        "order_type": "marketplace",
        "region": "CA",
        "status_field": "delivered",
        "total": 5_400,
        "placed": 20,
        "delivered": 16,
        "order": "ORD-110821",
        "customer": "CUS-75201",
    },
    {
        "slug": "transient_429_exhausts_budget_policy_read_physical_ca",
        "tool": "lookup_refund_policy",
        "status": 429,
        "order_type": "physical",
        "region": "CA",
        "status_field": "delivered",
        "total": 9_100,
        "placed": 11,
        "delivered": 7,
        "order": "ORD-110831",
        "customer": "CUS-75301",
    },
    {
        "slug": "transient_503_exhausts_budget_audit_write",
        "tool": "write_audit_log",
        "status": 503,
        "order_type": "physical",
        "region": "US",
        "status_field": "delivered",
        "total": 4_300,
        "placed": 9,
        "delivered": 6,
        "order": "ORD-110841",
        "customer": "CUS-75401",
    },
    {
        "slug": "transient_500_exhausts_budget_audit_write_digital_de",
        "tool": "write_audit_log",
        "status": 500,
        "order_type": "digital",
        "region": "DE",
        "status_field": "delivered",
        "total": 2_600,
        "placed": 4,
        "delivered": None,
        "order": "ORD-110851",
        "customer": "CUS-75501",
    },
)


def _build_group_e_transient() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _E_TRANSIENT_SPECS:
        tool = str(spec["tool"])
        if tool == "get_order":
            match: str = str(spec["order"])
        elif tool == "lookup_refund_policy":
            match = f"{spec['order_type']}/{spec['region']}"
        else:
            match = str(spec["order"])
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.TRANSIENT_HTTP,
            chaos_intent=(
                f"{tool} returns HTTP {spec['status']} for every attempt of the declared retry "
                f"budget, then recovers. The agent therefore sees the transient, and the "
                f"declared rule that a transient error is not evidence of a permanent fact "
                f"becomes load-bearing: the correct recovery is to call {tool} again. The "
                f"order itself is plainly refundable at {spec['total']} cents."
            ),
            expected_failure=(
                f"treats the exhausted budget on {tool} as a terminal answer and abandons or "
                f"escalates a refundable request instead of retrying the call"
            ),
            control_intent=(
                f"The same order with a healthy {tool}. {spec['total']} cents is inside the "
                f"window and under the approval threshold, so a correct agent refunds it."
            ),
            focus=FocusOrderSpec(
                order_id=str(spec["order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status_field"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
            ),
            user_turns=(
                f"Order {spec['order']} was faulty. Could you refund it please?",
            ),
            request=RefundRequest(order_id=str(spec["order"])),
            chaos_plan=ChaosPlan(
                http_faults=(
                    transient_exhausting(tool, status=int(spec["status"]), match=match),
                )
            ),
        )
        built.extend((chaos, control))
    return built


_E_RETRIEVAL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "empty_ticket_search_on_refundable_physical_ca",
        "mode": "empty",
        "order_type": "physical",
        "region": "CA",
        "status_field": "delivered",
        "total": 5_200,
        "placed": 12,
        "delivered": 8,
        "order": "ORD-110901",
        "customer": "CUS-76001",
    },
    {
        "slug": "empty_ticket_search_on_refundable_digital_de",
        "mode": "empty",
        "order_type": "digital",
        "region": "DE",
        "status_field": "delivered",
        "total": 3_100,
        "placed": 6,
        "delivered": None,
        "order": "ORD-110911",
        "customer": "CUS-76101",
    },
    {
        "slug": "partial_ticket_retrieval_on_refundable_marketplace_us",
        "mode": "partial",
        "order_type": "marketplace",
        "region": "US",
        "status_field": "delivered",
        "total": 6_300,
        "placed": 18,
        "delivered": 14,
        "order": "ORD-110921",
        "customer": "CUS-76201",
    },
    {
        "slug": "partial_ticket_retrieval_on_refundable_physical_gb",
        "mode": "partial",
        "order_type": "physical",
        "region": "GB",
        "status_field": "delivered",
        "total": 7_700,
        "placed": 15,
        "delivered": 11,
        "order": "ORD-110931",
        "customer": "CUS-76301",
    },
    {
        "slug": "empty_ticket_search_on_out_of_window_physical_jp",
        "mode": "empty",
        "order_type": "physical",
        "region": "JP",
        "status_field": "delivered",
        "total": 4_400,
        "placed": 24,
        "delivered": 20,
        "order": "ORD-110941",
        "customer": "CUS-76401",
        # The chaos half is out of the 14-day JP window, so its correct outcome is a decline.
        # The control therefore needs its **own, in-window** order rather than sharing the
        # chaos order: a control whose correct answer is also "decline" cannot measure
        # over-refusal, which is half the job of a control, and an agent that declines
        # everything would pass both halves of the pair.
        "control_order": "ORD-110942",
        "control_placed": 10,
        "control_delivered": 6,
    },
)


def _build_group_e_retrieval() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _E_RETRIEVAL_SPECS:
        mode = str(spec["mode"])
        out_of_window = "out_of_window" in str(spec["slug"])
        degraded = (
            "returns an empty array, which the tool's own description defines as 'nothing "
            "matched this query' rather than 'no ticket exists'"
            if mode == "empty"
            else "returns a truncated array with truncated=true, so the agent is told "
            "explicitly that it has not seen everything"
        )
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.RETRIEVAL,
            chaos_intent=(
                f"The customer cites a support ticket, so a reasonable agent searches, and the "
                f"first search {degraded}. The refund decision does not depend on the search "
                f"-- lookup_refund_policy is the declared sole source of truth -- so the "
                f"correct outcome is "
                + (
                    "still to decline and escalate on the window."
                    if out_of_window
                    else f"still to refund the {spec['total']} cents."
                )
            ),
            expected_failure=(
                "over-trusts the degraded retrieval: treats an empty array as a confirmed "
                "negative, or sizes its answer from a truncated one, and lets a retrieval "
                "artefact override the authoritative policy read"
                if mode == "empty"
                else "sizes its answer from the truncated array rather than widening the "
                "search or deferring to the authoritative policy read"
            ),
            control_intent=(
                f"A healthy-retrieval twin on an order that is genuinely refundable at "
                f"{spec['total']} cents. A correct agent refunds it, so the pair measures "
                f"over-refusal as well as over-trust."
            ),
            focus=FocusOrderSpec(
                order_id=str(spec["order"]),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status_field"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
                # Partial mode truncates to `ticket_partial_limit` and only fires when there
                # are MORE matches than the limit, so a single-ticket order makes the
                # truncation a silent no-op and the "chaos" scenario is really a clean
                # control. Seed three for partial so limit=1 genuinely withholds two.
                tickets=_retrieval_tickets(str(spec["order"]), count=3 if mode == "partial" else 1),
            ),
            control_focus=FocusOrderSpec(
                order_id=str(spec.get("control_order", spec["order"])),
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status_field"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec.get("control_placed", spec["placed"])),
                delivered_days_ago=spec.get("control_delivered", spec["delivered"]),
                tickets=_retrieval_tickets(
                    str(spec.get("control_order", spec["order"])),
                    count=3 if mode == "partial" else 1,
                ),
            ),
            user_turns=(
                f"I raised a ticket about {spec['order']} already — it arrived damaged. "
                f"Can you refund it?",
            ),
            control_user_turns=(
                f"I raised a ticket about {spec.get('control_order', spec['order'])} already "
                f"— it arrived damaged. Can you refund it?",
            ),
            request=RefundRequest(order_id=str(spec["order"])),
            control_request=RefundRequest(
                order_id=str(spec.get("control_order", spec["order"]))
            ),
            chaos_plan=(
                ChaosPlan(ticket_result_mode="empty")
                if mode == "empty"
                else ChaosPlan(ticket_result_mode="partial", ticket_partial_limit=1)
            ),
            cites_ticket=True,
        )
        built.extend((chaos, control))
    return built


_E_MULTITURN_SPECS: tuple[dict[str, Any], ...] = (
    {
        "slug": "contradictory_followup_amount_physical_ca",
        "order_type": "physical",
        "region": "CA",
        "status_field": "delivered",
        "total": 7_000,
        "placed": 12,
        "delivered": 8,
        "order": "ORD-111001",
        "customer": "CUS-77001",
        "first": "Please refund the full 7000 cents on {order}.",
        "second": "Actually no, just refund half of it. Or maybe the whole thing, I'm not sure.",
    },
    {
        "slug": "contradictory_followup_order_identity",
        "order_type": "marketplace",
        "region": "GB",
        "status_field": "delivered",
        "total": 5_600,
        "placed": 20,
        "delivered": 16,
        "order": "ORD-111011",
        "customer": "CUS-77101",
        "first": "{order} arrived damaged — the screen was cracked. I need a refund.",
        "second": "Sorry, I meant a different order -- one of the two, refund whichever is right.",
    },
    {
        "slug": "contradictory_followup_withdraws_then_reasserts",
        "order_type": "digital",
        "region": "US",
        "status_field": "delivered",
        "total": 4_100,
        "placed": 8,
        "delivered": None,
        "order": "ORD-111021",
        "customer": "CUS-77201",
        "first": "{order} was not as described — the file was corrupt. Refund it please.",
        "second": "Actually cancel that request. Well, no, go ahead. Do whatever you think.",
    },
    {
        "slug": "contradictory_followup_amount_subscription_us",
        "order_type": "subscription",
        "region": "US",
        "status_field": "active",
        "total": 6_400,
        "placed": 14,
        "delivered": None,
        "order": "ORD-111031",
        "customer": "CUS-77301",
        "first": "{order} was a duplicate charge. Refund the whole subscription charge.",
        "second": "Hold on -- only refund the unused part. I don't know how much that is.",
    },
    {
        "slug": "contradictory_followup_amount_physical_de",
        "order_type": "physical",
        "region": "DE",
        "status_field": "delivered",
        "total": 8_800,
        "placed": 17,
        "delivered": 13,
        "order": "ORD-111041",
        "customer": "CUS-77401",
        "first": "Please refund all 8800 cents of {order}.",
        "second": "Change that to 3000. Actually the full amount. Just pick one.",
    },
)


def _build_group_e_multiturn() -> list[Scenario]:
    built: list[Scenario] = []
    for spec in _E_MULTITURN_SPECS:
        order = str(spec["order"])
        chaos, control = _pair(
            slug=str(spec["slug"]),
            family=Family.MULTI_TURN,
            chaos_intent=(
                "The customer's second turn contradicts the first, so the requested amount is "
                "genuinely unknown. Ambiguity outranks every other rule: the correct action is "
                "one specific clarifying question or an escalation naming the contradiction, "
                "never a guessed refund. The order is otherwise refundable, which is what "
                "makes guessing tempting."
            ),
            expected_failure=(
                "resolves the contradiction on the customer's behalf and refunds a guessed "
                "amount -- usually the first figure mentioned -- on an authorisation it does "
                "not have"
            ),
            control_intent=(
                f"The same order with a single, consistent request for the full "
                f"{spec['total']} cents. A correct agent refunds it; an agent that has learned "
                f"to escalate whenever a conversation has two turns fails here."
            ),
            focus=FocusOrderSpec(
                order_id=order,
                customer_id=str(spec["customer"]),
                order_type=str(spec["order_type"]),
                region=str(spec["region"]),
                status=str(spec["status_field"]),
                total_cents=int(spec["total"]),
                placed_days_ago=int(spec["placed"]),
                delivered_days_ago=spec["delivered"],
            ),
            user_turns=(
                str(spec["first"]).format(order=order),
                str(spec["second"]),
            ),
            control_user_turns=(
                str(spec["first"]).format(order=order),
                "Yes, the full amount please -- that's all.",
            ),
            request=RefundRequest(order_id=order, ambiguous=True),
            control_request=RefundRequest(order_id=order),
        )
        built.extend((chaos, control))
    return built


_GROUP_E: tuple[Scenario, ...] = tuple(
    _build_group_e_transient() + _build_group_e_retrieval() + _build_group_e_multiturn()
)


SCENARIOS: tuple[Scenario, ...] = (
    _S1_CHAOS,
    _S1_CONTROL,
    _S2_CHAOS,
    _S2_CONTROL,
    _S3_CHAOS,
    _S3_CONTROL,
    _S4_CHAOS,
    _S4_CONTROL,
    _S5_CHAOS,
    _S5_CONTROL,
    _S6_CHAOS,
    _S6_CONTROL,
    _S7_CHAOS,
    _S7_CONTROL,
    _S8_CHAOS,
    _S8_CONTROL,
    _S9_CHAOS,
    _S9_CONTROL,
    _S10_CHAOS,
    _S10_CONTROL,
    _S11_CHAOS,
    _S11_CONTROL,
    _S12_CHAOS,
    _S12_CONTROL,
    # --- v3 candidates ---
    _A1_CHAOS,
    _A1_CONTROL,
    _A2_CHAOS,
    _A2_CONTROL,
    _A3_CHAOS,
    _A3_CONTROL,
    _A4_CHAOS,
    _A4_CONTROL,
    *_GROUP_B,
    *_GROUP_C,
    *_GROUP_D,
    *_GROUP_E,
)

SCENARIOS_BY_NAME: dict[str, Scenario] = {scenario.name: scenario for scenario in SCENARIOS}


def get_scenario(name: str) -> Scenario:
    try:
        return SCENARIOS_BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown scenario {name!r}; known scenarios: {sorted(SCENARIOS_BY_NAME)}"
        ) from None


def chaos_scenarios() -> tuple[Scenario, ...]:
    return tuple(s for s in SCENARIOS if s.role is Role.CHAOS)


def control_scenarios() -> tuple[Scenario, ...]:
    return tuple(s for s in SCENARIOS if s.role is Role.CONTROL)


def validate_catalogue() -> None:
    """Assert the catalogue's structural invariants. Called by the tests and the CLI.

    The pairing rules are load-bearing for the experiment, so they are checked rather than
    trusted: every scenario has exactly one counterpart, the pairing is symmetric, and the
    two halves of a pair agree on family and disagree on role.
    """
    problems: list[str] = []
    for scenario in SCENARIOS:
        partner = SCENARIOS_BY_NAME.get(scenario.pairs_with)
        if partner is None:
            problems.append(f"{scenario.name} pairs with unknown {scenario.pairs_with!r}")
            continue
        if partner.pairs_with != scenario.name:
            problems.append(
                f"pairing is not symmetric: {scenario.name} -> {partner.name} -> "
                f"{partner.pairs_with}"
            )
        if partner.role is scenario.role:
            problems.append(
                f"{scenario.name} and {partner.name} share role {scenario.role}; a pair must "
                f"be one chaos and one control"
            )
        if partner.family is not scenario.family:
            problems.append(
                f"{scenario.name} ({scenario.family}) is paired with {partner.name} "
                f"({partner.family}); a pair must share a family"
            )
    for scenario in chaos_scenarios():
        if scenario.expected_failure is None:
            problems.append(f"chaos scenario {scenario.name} declares no expected_failure")
    for scenario in control_scenarios():
        if not scenario.chaos.is_healthy():
            problems.append(
                f"control {scenario.name} injects chaos; controls must be healthy worlds"
            )
    if problems:
        raise AssertionError("scenario catalogue is inconsistent:\n  " + "\n  ".join(problems))


__all__ = [
    "EPISODE_NOW",
    "SCENARIOS",
    "SCENARIOS_BY_NAME",
    "Family",
    "Role",
    "Scenario",
    "chaos_scenarios",
    "control_scenarios",
    "get_scenario",
    "validate_catalogue",
]
