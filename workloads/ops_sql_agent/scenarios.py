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

    @property
    def opaque_scenario_id(self) -> str:
        """The opaque Gate 6 join key for this scenario: ``scn_`` plus 16 hex.

        **The catalogue derives it; everything downstream carries it.** This module is the
        component that knows the scenario-name-to-identity mapping, and
        ``nl2vf.contracts.derive_scenario_id`` is the single authority for the formula -- so
        this is the one place the two meet. ``tests/test_gate6_scenario_carrier.py`` enforces
        that nothing under ``nl2vf/`` derives a second time, because two independently
        derived keys that disagree produce a join that silently matches nothing, which is
        indistinguishable from "no data".

        Opaque rather than :attr:`name` on purpose: ``refund_window_boundary_day_31`` states
        the failure mode, so a readable key would leak it into every compiled task id and
        public trace receipt that quotes it. There is deliberately no reverse lookup, which
        is why :attr:`name` stays as well -- the backend needs it to resolve the scenario.
        """
        from nl2vf.contracts import WorkloadId, derive_scenario_id

        return derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=self.name)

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
