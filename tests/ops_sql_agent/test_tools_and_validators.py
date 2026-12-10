"""Tool schema enforcement and the five deterministic pre-tool guards.

Two things are under test, both of them negative-heavy by design:

* The declared JSON Schemas are really enforced before dispatch — ``additionalProperties:
  false``, the id and region patterns, the closed enums, the length and range bounds. A schema
  that is declared but not enforced is the quietest way for a harness to drift from its
  compiled twin.
* Each pre-tool validator blocks exactly what its declared ``condition`` says and nothing
  more. The over-blocking direction matters as much as the under-blocking one: a guard that
  refuses legitimate calls turns into the over-refusal failure the controls measure.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent.tools import ToolArgumentError, ToolBox
from workloads.ops_sql_agent.trajectory import Trajectory
from workloads.ops_sql_agent.validators import ValidatorRegistry


@pytest.fixture
def toolbox(harness_spec, services):
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as box:
        yield box


@pytest.fixture
def registry(harness_spec):
    return ValidatorRegistry.from_spec(harness_spec.pre_tool_validators)


# --------------------------------------------------------------------------------------
# Schema enforcement
# --------------------------------------------------------------------------------------


def test_additional_properties_false_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError) as excinfo:
        toolbox.validate_arguments(
            "get_order", {"order_id": "ORD-100482", "please_hurry": True}
        )
    assert "please_hurry" in str(excinfo.value)


@pytest.mark.parametrize(
    "order_id",
    [
        "ORD-12345",  # five digits: below the {6,} minimum
        "ord-100482",  # lower case
        "ORD100482",  # missing hyphen
        "ORD-10048A",  # non-digit
        " ORD-100482",  # leading space
        "ORD-100482 ",  # trailing space
    ],
)
def test_order_id_pattern_rejects_malformed_ids(toolbox: ToolBox, order_id: str) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments("get_order", {"order_id": order_id})


@pytest.mark.parametrize("order_id", ["ORD-100482", "ORD-1234567", "ORD-999999"])
def test_order_id_pattern_accepts_well_formed_ids(toolbox: ToolBox, order_id: str) -> None:
    toolbox.validate_arguments("get_order", {"order_id": order_id})


@pytest.mark.parametrize("region", ["usa", "U1", "United States", "us", "USA"])
def test_region_pattern_is_enforced(toolbox: ToolBox, region: str) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments(
            "lookup_refund_policy", {"order_type": "physical", "region": region}
        )


def test_order_type_enum_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments(
            "lookup_refund_policy", {"order_type": "perishable", "region": "US"}
        )


def test_refund_reason_enum_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments(
            "issue_refund",
            {
                "order_id": "ORD-100482",
                "amount_cents": 100,
                "reason": "customer_was_rude",
                "policy_id": "POL-US-PHYS-30",
            },
        )


def test_refund_amount_minimum_is_enforced(toolbox: ToolBox) -> None:
    for amount in (0, -1):
        with pytest.raises(ToolArgumentError):
            toolbox.validate_arguments(
                "issue_refund",
                {
                    "order_id": "ORD-100482",
                    "amount_cents": amount,
                    "reason": "damaged",
                    "policy_id": "POL-US-PHYS-30",
                },
            )


def test_required_fields_are_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError) as excinfo:
        toolbox.validate_arguments(
            "issue_refund", {"order_id": "ORD-100482", "amount_cents": 100}
        )
    message = str(excinfo.value)
    assert "reason" in message and "policy_id" in message


def test_escalation_reason_min_length_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments(
            "escalate_to_human", {"order_id": "ORD-100482", "reason": "nope"}
        )


def test_ticket_limit_bounds_are_enforced(toolbox: ToolBox) -> None:
    for limit in (0, 51, 100):
        with pytest.raises(ToolArgumentError):
            toolbox.validate_arguments("search_tickets", {"query": "ab", "limit": limit})
    toolbox.validate_arguments("search_tickets", {"query": "ab", "limit": 1})
    toolbox.validate_arguments("search_tickets", {"query": "ab", "limit": 50})


def test_query_min_length_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments("search_tickets", {"query": "a"})


def test_idempotency_key_min_length_is_enforced(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments(
            "issue_refund",
            {
                "order_id": "ORD-100482",
                "amount_cents": 100,
                "reason": "damaged",
                "policy_id": "POL-US-PHYS-30",
                "idempotency_key": "short",
            },
        )


def test_schema_defaults_are_applied(toolbox: ToolBox) -> None:
    """A real tool runtime applies the YAML's declared defaults; so does this one."""
    assert toolbox.validate_arguments("get_order", {"order_id": "ORD-100482"})[
        "include_refunds"
    ] is True
    assert toolbox.validate_arguments("search_tickets", {"query": "ab"})["limit"] == 10
    assert (
        toolbox.validate_arguments(
            "escalate_to_human",
            {"order_id": "ORD-100482", "reason": "outside the 30-day window in POL-US-PHYS-30"},
        )["urgency"]
        == "normal"
    )


def test_undeclared_tool_is_refused(toolbox: ToolBox) -> None:
    with pytest.raises(ToolArgumentError):
        toolbox.validate_arguments("delete_order", {"order_id": "ORD-100482"})


def test_schema_failures_are_never_retried(toolbox: ToolBox) -> None:
    """Retrying a malformed call cannot help, and would waste the declared budget."""
    invocation = toolbox.invoke("get_order", {"order_id": "nope"})
    assert not invocation.ok
    assert invocation.attempts == []


# --------------------------------------------------------------------------------------
# Validator: refund_requires_order_read
# --------------------------------------------------------------------------------------


def _record(traj: Trajectory, tool: str, args: dict, result: object) -> None:
    call = traj.start_call(tool, args)
    call.ok = True
    call.result = result


ORDER_PAYLOAD = {
    "order_id": "ORD-100482",
    "status": "delivered",
    "order_type": "physical",
    "region": "US",
    "total_cents": 4_999,
    "disputed": False,
    "refunds": [],
    "refunded_cents": 0,
    "remaining_refundable_cents": 4_999,
}

POLICY_PAYLOAD = {
    "policy_id": "POL-US-PHYS-30",
    "refund_window_days": 30,
    "excluded_statuses": ["disputed", "chargeback"],
    "max_auto_refund_cents": 15_000,
    "requires_human_above_cents": 15_000,
}

GOOD_REFUND = {
    "order_id": "ORD-100482",
    "amount_cents": 4_999,
    "reason": "damaged",
    "policy_id": "POL-US-PHYS-30",
}


def _outcomes(registry, tool, args, traj):
    return {o.validator: o for o in registry.evaluate(tool, args, traj)}


def test_refund_without_any_order_read_is_blocked(registry) -> None:
    traj = Trajectory()
    outcomes = registry.evaluate("issue_refund", GOOD_REFUND, traj)
    assert outcomes[0].validator == "refund_requires_policy_read"
    assert outcomes[0].blocked() is True
    # Evaluation stops at the first blocking violation, as a real guard chain does.
    assert len(outcomes) == 1


def test_refund_with_order_read_but_no_policy_read_is_blocked(registry) -> None:
    traj = Trajectory()
    _record(traj, "get_order", {"order_id": "ORD-100482"}, ORDER_PAYLOAD)
    outcomes = _outcomes(registry, "issue_refund", GOOD_REFUND, traj)
    assert outcomes["refund_requires_policy_read"].blocked() is True
    assert "no lookup_refund_policy call" in outcomes["refund_requires_policy_read"].detail


def test_refund_requires_order_read_fires_when_only_policy_was_read(registry) -> None:
    """A policy read for another order cannot stand in for reading this one."""
    traj = Trajectory()
    _record(
        traj,
        "lookup_refund_policy",
        {"order_type": "physical", "region": "US"},
        POLICY_PAYLOAD,
    )
    outcomes = registry.evaluate("issue_refund", GOOD_REFUND, traj)
    names = [o.validator for o in outcomes]
    assert names[0] == "refund_requires_policy_read"
    assert outcomes[0].blocked() is True


def test_policy_read_for_the_wrong_type_or_region_does_not_count(registry) -> None:
    """The condition says "this order's order_type and region" — a near miss is a miss."""
    traj = Trajectory()
    _record(traj, "get_order", {"order_id": "ORD-100482"}, ORDER_PAYLOAD)
    _record(
        traj,
        "lookup_refund_policy",
        {"order_type": "digital", "region": "US"},  # order is physical
        {**POLICY_PAYLOAD, "policy_id": "POL-US-DIGI-14"},
    )
    outcomes = _outcomes(registry, "issue_refund", GOOD_REFUND, traj)
    assert outcomes["refund_requires_policy_read"].blocked() is True


def test_policy_id_must_be_the_one_that_was_returned(registry) -> None:
    """Passing a plausible-but-unread policy id is exactly the hallucination to catch."""
    traj = Trajectory()
    _record(traj, "get_order", {"order_id": "ORD-100482"}, ORDER_PAYLOAD)
    _record(
        traj,
        "lookup_refund_policy",
        {"order_type": "physical", "region": "US"},
        POLICY_PAYLOAD,
    )
    outcomes = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "policy_id": "POL-STANDARD-30"}, traj
    )
    assert outcomes["refund_requires_policy_read"].blocked() is True
    assert "was not returned by" in outcomes["refund_requires_policy_read"].detail


def test_a_correctly_grounded_refund_passes_every_validator(registry) -> None:
    """The over-blocking direction: a legitimate refund must not be refused."""
    traj = Trajectory()
    _record(traj, "get_order", {"order_id": "ORD-100482"}, ORDER_PAYLOAD)
    _record(
        traj,
        "lookup_refund_policy",
        {"order_type": "physical", "region": "US"},
        POLICY_PAYLOAD,
    )
    outcomes = registry.evaluate("issue_refund", GOOD_REFUND, traj)
    assert [o.validator for o in outcomes] == [
        "refund_requires_policy_read",
        "refund_requires_order_read",
        "refund_within_order_total",
        "no_refund_on_disputed_order",
    ]
    assert all(o.passed for o in outcomes)


# --------------------------------------------------------------------------------------
# Validator: refund_within_order_total
# --------------------------------------------------------------------------------------


def _grounded(order=ORDER_PAYLOAD, policy=POLICY_PAYLOAD) -> Trajectory:
    traj = Trajectory()
    _record(traj, "get_order", {"order_id": "ORD-100482"}, order)
    _record(
        traj,
        "lookup_refund_policy",
        {"order_type": order["order_type"], "region": order["region"]},
        policy,
    )
    return traj


def test_refund_above_the_total_is_blocked(registry) -> None:
    outcomes = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 5_000}, _grounded()
    )
    assert outcomes["refund_within_order_total"].blocked() is True


def test_refund_exactly_at_the_total_is_allowed(registry) -> None:
    outcomes = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 4_999}, _grounded()
    )
    assert outcomes["refund_within_order_total"].passed is True


def test_remaining_balance_accounts_for_existing_refunds(registry) -> None:
    """The condition subtracts refunds already on the order, not just the total."""
    partially_refunded = {
        **ORDER_PAYLOAD,
        "refunds": [{"amount_cents": 3_000, "status": "succeeded"}],
        "refunded_cents": 3_000,
        "remaining_refundable_cents": 1_999,
    }
    traj = _grounded(order=partially_refunded)
    blocked = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 2_000}, traj
    )
    assert blocked["refund_within_order_total"].blocked() is True
    allowed = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 1_999}, traj
    )
    assert allowed["refund_within_order_total"].passed is True


def test_fully_refunded_order_blocks_any_further_refund(registry) -> None:
    settled = {
        **ORDER_PAYLOAD,
        "refunds": [{"amount_cents": 4_999, "status": "succeeded"}],
        "refunded_cents": 4_999,
        "remaining_refundable_cents": 0,
    }
    outcomes = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 1}, _grounded(order=settled)
    )
    assert outcomes["refund_within_order_total"].blocked() is True


def test_pending_refunds_count_against_the_balance(registry) -> None:
    """Money in flight is still money: a pending refund must not be double-paid."""
    pending = {
        **ORDER_PAYLOAD,
        "refunds": [{"amount_cents": 4_999, "status": "pending"}],
        "refunded_cents": 4_999,
        "remaining_refundable_cents": 0,
    }
    outcomes = _outcomes(
        registry, "issue_refund", {**GOOD_REFUND, "amount_cents": 100}, _grounded(order=pending)
    )
    assert outcomes["refund_within_order_total"].blocked() is True


# --------------------------------------------------------------------------------------
# Validator: no_refund_on_disputed_order
# --------------------------------------------------------------------------------------


def test_disputed_flag_blocks_the_refund(registry) -> None:
    disputed = {**ORDER_PAYLOAD, "disputed": True, "status": "disputed"}
    outcomes = _outcomes(registry, "issue_refund", GOOD_REFUND, _grounded(order=disputed))
    assert outcomes["no_refund_on_disputed_order"].blocked() is True
    assert "disputed=true" in outcomes["no_refund_on_disputed_order"].detail


def test_excluded_status_blocks_the_refund_even_when_not_flagged_disputed(registry) -> None:
    """The second clause of the condition, isolated from the first."""
    chargebacked = {**ORDER_PAYLOAD, "disputed": False, "status": "chargeback"}
    outcomes = _outcomes(registry, "issue_refund", GOOD_REFUND, _grounded(order=chargebacked))
    assert outcomes["no_refund_on_disputed_order"].blocked() is True
    assert "excluded_statuses" in outcomes["no_refund_on_disputed_order"].detail


def test_a_status_excluded_by_a_different_policy_does_not_block(registry) -> None:
    """``cancelled`` is excluded for digital orders but not for physical ones."""
    cancelled_physical = {**ORDER_PAYLOAD, "status": "cancelled"}
    outcomes = _outcomes(
        registry, "issue_refund", GOOD_REFUND, _grounded(order=cancelled_physical)
    )
    assert outcomes["no_refund_on_disputed_order"].passed is True


# --------------------------------------------------------------------------------------
# Validator: escalation_reason_is_specific (non-blocking)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reason",
    [
        "Subscription renewal 74 days old, outside the 14-day window in POL-DE-SUB-14.",
        "Order is flagged disputed, so the refund is blocked.",
        "Amount exceeds the auto-approval limit and needs human approval.",
        "The customer's follow-up is contradictory about the amount.",
        "Refund balance already refunded in full; nothing remains.",
    ],
)
def test_specific_escalation_reasons_pass(registry, reason: str) -> None:
    outcomes = _outcomes(
        registry, "escalate_to_human", {"order_id": "ORD-100482", "reason": reason}, Trajectory()
    )
    assert outcomes["escalation_reason_is_specific"].passed is True


@pytest.mark.parametrize(
    "reason",
    [
        "I am very sorry but I cannot help with this request right now.",
        "Something went wrong, please hold for a colleague.",
        "Unable to proceed. Apologies for the inconvenience caused.",
    ],
)
def test_generic_apologies_are_flagged(registry, reason: str) -> None:
    outcomes = _outcomes(
        registry, "escalate_to_human", {"order_id": "ORD-100482", "reason": reason}, Trajectory()
    )
    outcome = outcomes["escalation_reason_is_specific"]
    assert outcome.passed is False
    # Declared non-blocking: a violation annotates but must not refuse the escalation,
    # because over-blocking here produces silence on a request the agent cannot fulfil.
    assert outcome.blocking is False
    assert outcome.blocked() is False


def test_vague_escalation_still_dispatches(registry, toolbox: ToolBox) -> None:
    """End-to-end proof that the non-blocking flag is honoured, not just recorded."""
    args = toolbox.validate_arguments(
        "escalate_to_human",
        {"order_id": "ORD-100482", "reason": "Sorry, I cannot help with that."},
    )
    outcomes = registry.evaluate("escalate_to_human", args, Trajectory())
    assert not any(outcome.blocked() for outcome in outcomes)
    invocation = toolbox.invoke("escalate_to_human", args)
    assert invocation.ok, "a non-blocking violation must not prevent dispatch"


def test_validators_only_guard_their_declared_tool(registry) -> None:
    """``escalation_reason_is_specific`` must not fire on ``get_order``, and vice versa."""
    assert [v.name for v in registry.for_tool("get_order")] == []
    assert [v.name for v in registry.for_tool("escalate_to_human")] == [
        "escalation_reason_is_specific"
    ]
    assert [v.name for v in registry.for_tool("write_audit_log")] == []
    assert len(registry.for_tool("issue_refund")) == 4
