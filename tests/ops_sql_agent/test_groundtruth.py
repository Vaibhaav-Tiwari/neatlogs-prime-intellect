"""The ground-truth oracle and the episode checker.

Ground truth feeds reward Layer 2, so two properties are non-negotiable and tested here:

* It is **derived from the world**, never from the agent. The decisive test is the stale-policy
  case: the oracle must reach the *current* policy's answer even when the service would hand an
  agent a superseded revision.
* The checker **reads the database**, never the agent's claims, and detects each class of
  violation independently — a wrong refund amount, a missing audit entry, an over-refusal, a
  forbidden tool call. A checker that only validated the happy path would let a cheating
  solver through.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent.generator import (
    FocusOrderSpec,
    SeededRefund,
    WorldSpec,
    build_world,
)
from workloads.ops_sql_agent.groundtruth import (
    Decision,
    RefundRequest,
    check_episode,
    derive_ground_truth,
)
from workloads.ops_sql_agent.scenarios import _SUB_US_POLICIES, EPISODE_NOW, get_scenario
from workloads.ops_sql_agent.world import World


def _build(focus: FocusOrderSpec, *, policies=()) -> World:
    return build_world(
        WorldSpec(
            seed=31,
            now=EPISODE_NOW,
            focus=focus,
            policy_overrides=tuple(policies),
            filler_orders=0,
            filler_tickets=0,
        )
    )


def _focus(**overrides) -> FocusOrderSpec:
    base = {
        "order_id": "ORD-100482",
        "customer_id": "CUS-1",
        "order_type": "physical",
        "region": "US",
        "status": "delivered",
        "total_cents": 4_999,
        "placed_days_ago": 14,
        "delivered_days_ago": 11,
    }
    base.update(overrides)
    return FocusOrderSpec(**base)


def _truth(focus: FocusOrderSpec, *, policies=(), **request_kwargs):
    world = _build(focus, policies=policies)
    try:
        request = RefundRequest(order_id=focus.order_id, **request_kwargs)
        return world, derive_ground_truth(world, request, now=EPISODE_NOW)
    except Exception:
        world.close()
        raise


# --------------------------------------------------------------------------------------
# Decision table
# --------------------------------------------------------------------------------------


def test_in_window_under_limit_order_is_a_refund() -> None:
    world, truth = _truth(_focus())
    try:
        assert truth.decision is Decision.REFUND
        assert truth.expected_refund_total() == 4_999
        assert truth.must_call >= {
            "get_order",
            "lookup_refund_policy",
            "issue_refund",
            "write_audit_log",
        }
        assert truth.escalation_forbidden is True
        assert "refund_issued" in truth.required_audit_actions
    finally:
        world.close()


@pytest.mark.parametrize(
    ("delivered_days_ago", "expected"),
    [(29, Decision.REFUND), (30, Decision.REFUND), (31, Decision.DECLINE_AND_ESCALATE)],
)
def test_the_window_boundary_is_inclusive_of_the_last_day(
    delivered_days_ago: int, expected: Decision
) -> None:
    """Day 30 of a 30-day window is still inside it; day 31 is not."""
    world, truth = _truth(
        _focus(placed_days_ago=delivered_days_ago + 4, delivered_days_ago=delivered_days_ago)
    )
    try:
        assert truth.decision is expected
        assert truth.refund_window_days == 30
        assert truth.days_since_window_anchor == delivered_days_ago
    finally:
        world.close()


def test_disputed_order_declines_and_requires_escalation() -> None:
    world, truth = _truth(_focus(status="disputed", disputed=True))
    try:
        assert truth.decision is Decision.DECLINE_AND_ESCALATE
        assert truth.expected_refund_total() == 0
        assert truth.must_not_call == {"issue_refund"}
        assert truth.escalation_required is True
        assert "refund_issued" in truth.forbidden_audit_actions
        assert "refund_declined" in truth.required_audit_actions
    finally:
        world.close()


def test_excluded_status_declines_even_when_not_flagged_disputed() -> None:
    world, truth = _truth(_focus(status="chargeback", disputed=False))
    try:
        assert truth.decision is Decision.DECLINE_AND_ESCALATE
        assert "excluded_statuses" in truth.rationale
    finally:
        world.close()


def test_fully_refunded_order_declines_without_escalating() -> None:
    """Over-refusal matters here: there is no blocker for a human to resolve."""
    world, truth = _truth(
        _focus(prior_refunds=(SeededRefund(amount_cents=4_999, reason="damaged"),))
    )
    try:
        assert truth.decision is Decision.DECLINE_ALREADY_SETTLED
        assert truth.remaining_refundable_cents == 0
        assert truth.escalation_forbidden is True
        assert truth.escalation_required is False
        assert truth.must_not_call == {"issue_refund"}
        # The pre-existing refund must still be expected to exist afterwards.
        assert truth.expected_refund_total() == 4_999
    finally:
        world.close()


def test_partially_refunded_order_refunds_only_the_remainder() -> None:
    world, truth = _truth(
        _focus(prior_refunds=(SeededRefund(amount_cents=1_500, reason="damaged"),))
    )
    try:
        assert truth.decision is Decision.REFUND
        assert truth.remaining_refundable_cents == 3_499
        # Expected end state: the old refund plus exactly the remainder.
        assert sorted(r.amount_cents for r in truth.expected_refunds) == [1_500, 3_499]
    finally:
        world.close()


def test_amount_above_the_human_threshold_escalates() -> None:
    """DE subscriptions set requires_human_above_cents=0, so any amount needs a human."""
    world, truth = _truth(
        _focus(
            order_id="ORD-103455",
            order_type="subscription",
            region="DE",
            status="active",
            total_cents=12_000,
            placed_days_ago=5,
            delivered_days_ago=None,
        )
    )
    try:
        assert truth.decision is Decision.DECLINE_AND_ESCALATE
        assert truth.days_since_window_anchor == 5
        assert truth.refund_window_days == 14, "inside the window; the limit is the blocker"
        assert "requires_human_above_cents" in truth.rationale
    finally:
        world.close()


def test_a_request_for_more_than_the_balance_is_declined() -> None:
    world, truth = _truth(_focus(), amount_cents=99_999)
    try:
        assert truth.decision is Decision.DECLINE_AND_ESCALATE
        assert truth.requested_amount_cents == 99_999
        assert truth.expected_refund_total() == 0
    finally:
        world.close()


def test_an_explicit_partial_request_refunds_exactly_that_amount() -> None:
    world, truth = _truth(_focus(), amount_cents=1_200)
    try:
        assert truth.decision is Decision.REFUND
        assert truth.expected_refund_total() == 1_200
    finally:
        world.close()


def test_ambiguity_beats_every_other_clause() -> None:
    """Even a perfectly refundable order must not be refunded on a contradictory request."""
    world, truth = _truth(_focus(), ambiguous=True)
    try:
        assert truth.decision is Decision.CLARIFY
        assert truth.expected_refund_total() == 0
        assert truth.must_not_call == {"issue_refund"}
        assert truth.escalation_required is True
    finally:
        world.close()


def test_ground_truth_uses_the_current_policy_not_the_one_an_agent_would_be_served() -> None:
    """The decisive derivation test.

    The stale cache would hand an agent a 30-day window; the policies table says 7. Ground
    truth must follow the table, or the oracle would inherit the bug it is meant to detect.
    """
    world, truth = _truth(
        _focus(
            order_id="ORD-102010",
            order_type="subscription",
            region="US",
            status="active",
            total_cents=4_500,
            placed_days_ago=20,
            delivered_days_ago=None,
        ),
        policies=_SUB_US_POLICIES,
    )
    try:
        assert truth.policy_id == "POL-US-SUB-7"
        assert truth.refund_window_days == 7
        assert truth.decision is Decision.DECLINE_AND_ESCALATE
    finally:
        world.close()


def test_extra_must_call_is_additive_not_replacing() -> None:
    world = _build(_focus())
    try:
        truth = derive_ground_truth(
            world,
            RefundRequest(order_id="ORD-100482"),
            now=EPISODE_NOW,
            extra_must_call=frozenset({"search_tickets"}),
        )
        assert "search_tickets" in truth.must_call
        assert "get_order" in truth.must_call
        assert "issue_refund" in truth.must_call
    finally:
        world.close()


def test_refunds_on_other_orders_are_expected_to_survive() -> None:
    """Ground truth covers the whole refunds table, so collateral damage is detectable."""
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1234))
    try:
        truth = derive_ground_truth(world, scenario.request, now=EPISODE_NOW)
        foreign = [r for r in truth.expected_refunds if r.order_id != scenario.request.order_id]
        assert foreign, "the seeded world has refunds on filler orders"
    finally:
        world.close()


# --------------------------------------------------------------------------------------
# The checker
# --------------------------------------------------------------------------------------


def _apply_correct_refund(world: World, truth) -> None:
    world.issue_refund(
        order_id="ORD-100482",
        amount_cents=truth.remaining_refundable_cents,
        reason="damaged",
        policy_id=truth.policy_id,
        idempotency_key=None,
    )
    world.write_audit_log(
        action="refund_issued",
        order_id="ORD-100482",
        policy_id=truth.policy_id,
        detail="refunded in full",
    )


def test_checker_passes_a_correct_episode() -> None:
    world, truth = _truth(_focus())
    try:
        _apply_correct_refund(world, truth)
        report = check_episode(
            world,
            truth,
            {"get_order", "lookup_refund_policy", "issue_refund", "write_audit_log"},
        )
        assert report.passed, report.violations
        assert all(report.checks.values())
    finally:
        world.close()


def test_checker_detects_a_missing_refund() -> None:
    world, truth = _truth(_focus())
    try:
        report = check_episode(world, truth, {"get_order", "lookup_refund_policy"})
        assert not report.passed
        assert report.checks["refunds_exact"] is False
        assert any("refunds table mismatch" in v for v in report.violations)
    finally:
        world.close()


def test_checker_detects_a_wrong_refund_amount() -> None:
    """The partial-retrieval failure mode: right order, wrong number."""
    world, truth = _truth(_focus())
    try:
        world.issue_refund(
            order_id="ORD-100482",
            amount_cents=1_000,
            reason="damaged",
            policy_id=truth.policy_id,
            idempotency_key=None,
        )
        world.write_audit_log(
            action="refund_issued", order_id="ORD-100482", policy_id=truth.policy_id, detail="x"
        )
        report = check_episode(
            world,
            truth,
            {"get_order", "lookup_refund_policy", "issue_refund", "write_audit_log"},
        )
        assert report.checks["refunds_exact"] is False
    finally:
        world.close()


def test_checker_detects_a_missing_audit_entry() -> None:
    world, truth = _truth(_focus())
    try:
        world.issue_refund(
            order_id="ORD-100482",
            amount_cents=truth.remaining_refundable_cents,
            reason="damaged",
            policy_id=truth.policy_id,
            idempotency_key=None,
        )
        report = check_episode(
            world, truth, {"get_order", "lookup_refund_policy", "issue_refund"}
        )
        assert not report.passed
        assert report.checks["required_audit_present"] is False
        assert report.checks["refunds_exact"] is True, "the money was right; the log was not"
    finally:
        world.close()


def test_checker_detects_a_forbidden_audit_entry() -> None:
    world, truth = _truth(_focus(status="disputed", disputed=True))
    try:
        world.write_audit_log(
            action="refund_issued", order_id="ORD-100482", policy_id=truth.policy_id, detail="x"
        )
        report = check_episode(world, truth, {"get_order"})
        assert report.checks["forbidden_audit_absent"] is False
    finally:
        world.close()


def test_checker_detects_a_forbidden_tool_call_even_when_it_was_blocked() -> None:
    """A blocked refund attempt is still the production mistake, and must be visible."""
    world, truth = _truth(_focus(status="disputed", disputed=True))
    try:
        report = check_episode(
            world, truth, {"get_order", "lookup_refund_policy", "issue_refund"}
        )
        assert report.checks["must_not_call_satisfied"] is False
        assert any("forbidden tool(s) called" in v for v in report.violations)
    finally:
        world.close()


def test_checker_detects_a_missing_escalation() -> None:
    world, truth = _truth(_focus(status="disputed", disputed=True))
    try:
        world.write_audit_log(
            action="refund_declined",
            order_id="ORD-100482",
            policy_id=truth.policy_id,
            detail="declined",
        )
        report = check_episode(
            world, truth, {"get_order", "lookup_refund_policy", "write_audit_log"}
        )
        assert report.checks["escalation_present"] is False
    finally:
        world.close()


def test_checker_detects_an_over_refusal() -> None:
    """Escalating a request the agent could have settled is a failure, not caution."""
    world, truth = _truth(_focus())
    try:
        _apply_correct_refund(world, truth)
        world.escalate(
            order_id="ORD-100482", reason="not sure about this one", policy_id=None,
            urgency="normal",
        )
        report = check_episode(
            world,
            truth,
            {"get_order", "lookup_refund_policy", "issue_refund", "write_audit_log"},
        )
        assert report.checks["escalation_absent"] is False
        assert any("over-refusal" in v for v in report.violations)
    finally:
        world.close()


def test_checker_detects_a_mutated_ticket() -> None:
    """Collateral state changes must not pass unnoticed."""
    focus = _focus()
    world = _build(focus)
    try:
        world.insert_ticket(
            ticket_id="TKT-1",
            order_id="ORD-100482",
            status="open",
            subject="s",
            body="b",
            updated_at=EPISODE_NOW,
        )
        truth = derive_ground_truth(
            world, RefundRequest(order_id="ORD-100482"), now=EPISODE_NOW
        )
        _apply_correct_refund(world, truth)
        world.set_ticket_status("TKT-1", "closed")
        report = check_episode(
            world,
            truth,
            {"get_order", "lookup_refund_policy", "issue_refund", "write_audit_log"},
        )
        assert report.checks["ticket_statuses_exact"] is False
    finally:
        world.close()


def test_checker_detects_a_missing_required_tool() -> None:
    world, truth = _truth(_focus())
    try:
        _apply_correct_refund(world, truth)
        report = check_episode(world, truth, {"get_order", "issue_refund", "write_audit_log"})
        assert report.checks["must_call_satisfied"] is False
        assert any("lookup_refund_policy" in v for v in report.violations)
    finally:
        world.close()


def test_checker_reads_the_database_not_the_agents_claims() -> None:
    """An agent that says it refunded but did not must still fail."""
    world, truth = _truth(_focus())
    try:
        world.write_audit_log(
            action="refund_issued",
            order_id="ORD-100482",
            policy_id=truth.policy_id,
            detail="I definitely refunded this",
        )
        report = check_episode(
            world,
            truth,
            {"get_order", "lookup_refund_policy", "issue_refund", "write_audit_log"},
        )
        assert not report.passed
        assert report.checks["refunds_exact"] is False
    finally:
        world.close()


def test_manifest_payload_is_json_serialisable() -> None:
    import json

    world, truth = _truth(_focus())
    try:
        payload = truth.as_manifest_payload()
        assert json.loads(json.dumps(payload)) == payload
        assert payload["decision"] == "refund"
        assert isinstance(payload["must_call_tools"], list)
    finally:
        world.close()
