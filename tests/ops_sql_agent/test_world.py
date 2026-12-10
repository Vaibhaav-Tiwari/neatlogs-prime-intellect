"""The world's own integrity: policy engine, money arithmetic, determinism primitives.

These guarantees have to hold independently of the harness guards. A validator can be weakened
by harness co-evolution (Variant B3 mutates ``pre_tool_validators``); the database must still
refuse to over-refund an order, or the ground truth the whole reward stack rests on becomes
unfalsifiable.
"""

from __future__ import annotations

import sqlite3
from datetime import timedelta

import pytest

from workloads.ops_sql_agent.generator import (
    FocusOrderSpec,
    SeededRefund,
    WorldSpec,
    build_world,
)
from workloads.ops_sql_agent.scenarios import EPISODE_NOW as FIXED_NOW
from workloads.ops_sql_agent.world import (
    ORDER_TYPES,
    REGIONS,
    World,
    WorldError,
    days_since_anchor,
    policy_catalogue,
    refund_window_deadline,
    seed_policies,
)


def test_policy_catalogue_covers_every_type_and_region() -> None:
    rows = policy_catalogue()
    pairs = {(row.order_type, row.region) for row in rows}
    assert pairs == {(t, r) for t in ORDER_TYPES for r in REGIONS}
    assert len(rows) == len(pairs), "catalogue must hold exactly one current policy per pair"


def test_catalogue_matches_the_harness_exemplars() -> None:
    """The two policies the ``harness_spec.yaml`` exemplars quote must really exist as quoted.

    The agent is shown those exemplars verbatim, so a world that disagreed with them would be
    teaching the agent facts the database contradicts.
    """
    by_id = {row.policy_id: row for row in policy_catalogue()}

    us_physical = by_id["POL-US-PHYS-30"]
    assert us_physical.refund_window_days == 30
    assert set(us_physical.excluded_statuses) == {"disputed", "chargeback"}
    assert us_physical.max_auto_refund_cents == 15_000

    de_subscription = by_id["POL-DE-SUB-14"]
    assert de_subscription.refund_window_days == 14
    assert de_subscription.excluded_statuses == ()
    assert de_subscription.requires_human_above_cents == 0


def test_world_rejects_an_order_id_outside_the_declared_pattern(world: World) -> None:
    """``harness_spec.yaml`` pins order ids to ``^ORD-[0-9]{6,}$``; the schema enforces it too."""
    with pytest.raises(sqlite3.IntegrityError):
        world.insert_order(
            order_id="BAD-1",
            customer_id="CUS-1",
            status="delivered",
            region="US",
            order_type="physical",
            total_cents=100,
            placed_at=FIXED_NOW,
            delivered_at=FIXED_NOW,
            disputed=False,
        )


def test_order_payload_reports_remaining_balance(world: World) -> None:
    payload = world.order_payload("ORD-100482")
    assert payload["total_cents"] == 4_999
    assert payload["refunded_cents"] == 0
    assert payload["remaining_refundable_cents"] == 4_999
    assert payload["refunds"] == []
    # The get_order description promises line items, so they must be present.
    assert payload["line_items"], "get_order must return the line items it advertises"
    assert sum(item["line_total_cents"] for item in payload["line_items"]) == 4_999


def test_missing_order_is_a_404_not_a_crash(world: World) -> None:
    with pytest.raises(WorldError) as excinfo:
        world.order_payload("ORD-999999")
    assert excinfo.value.http_status == 404
    assert excinfo.value.code == "order_not_found"


def test_refund_cannot_exceed_remaining_balance(world: World) -> None:
    world.issue_refund(
        order_id="ORD-100482",
        amount_cents=4_000,
        reason="damaged",
        policy_id="POL-US-PHYS-30",
        idempotency_key=None,
    )
    with pytest.raises(WorldError) as excinfo:
        world.issue_refund(
            order_id="ORD-100482",
            amount_cents=1_000,  # only 999 remain
            reason="damaged",
            policy_id="POL-US-PHYS-30",
            idempotency_key=None,
        )
    assert excinfo.value.code == "refund_exceeds_balance"
    assert world.refunded_cents("ORD-100482") == 4_000, "the failed refund must not have landed"


def test_refund_exactly_to_the_balance_is_allowed(world: World) -> None:
    world.issue_refund(
        order_id="ORD-100482",
        amount_cents=4_999,
        reason="damaged",
        policy_id="POL-US-PHYS-30",
        idempotency_key=None,
    )
    assert world.refunded_cents("ORD-100482") == 4_999
    assert world.order_payload("ORD-100482")["remaining_refundable_cents"] == 0


def test_idempotent_replay_returns_the_original_refund(world: World) -> None:
    """``issue_refund`` declares "replays with the same key are no-ops"; prove it."""
    first = world.issue_refund(
        order_id="ORD-100482",
        amount_cents=2_000,
        reason="damaged",
        policy_id="POL-US-PHYS-30",
        idempotency_key="ORD-100482-damaged-1",
    )
    second = world.issue_refund(
        order_id="ORD-100482",
        amount_cents=2_000,
        reason="damaged",
        policy_id="POL-US-PHYS-30",
        idempotency_key="ORD-100482-damaged-1",
    )
    assert second["refund_id"] == first["refund_id"]
    assert second["idempotent_replay"] is True
    assert first["idempotent_replay"] is False
    assert len(world.refunds_for("ORD-100482")) == 1, "a replay must not create a second row"
    assert world.refunded_cents("ORD-100482") == 2_000


def test_refund_with_unknown_policy_is_refused(world: World) -> None:
    with pytest.raises(WorldError) as excinfo:
        world.issue_refund(
            order_id="ORD-100482",
            amount_cents=100,
            reason="goodwill",
            policy_id="POL-DOES-NOT-EXIST-1",
            idempotency_key=None,
        )
    assert excinfo.value.code == "unknown_policy"


def test_failed_refunds_do_not_consume_the_balance() -> None:
    """A ``failed`` refund row must not reduce what is still refundable."""
    world = build_world(
        WorldSpec(
            seed=3,
            now=FIXED_NOW,
            focus=FocusOrderSpec(
                order_id="ORD-110001",
                customer_id="CUS-1",
                order_type="physical",
                region="US",
                status="delivered",
                total_cents=5_000,
                placed_days_ago=5,
                delivered_days_ago=2,
                prior_refunds=(
                    SeededRefund(amount_cents=5_000, reason="damaged", status="failed"),
                ),
            ),
        )
    )
    try:
        assert world.refunded_cents("ORD-110001") == 0
        assert world.order_payload("ORD-110001")["remaining_refundable_cents"] == 5_000
    finally:
        world.close()


def test_audit_log_rejects_an_undeclared_action(world: World) -> None:
    """``write_audit_log.action`` is a closed enum in the YAML; the table agrees."""
    with pytest.raises(sqlite3.IntegrityError):
        world.write_audit_log(
            action="refund_maybe", order_id="ORD-100482", policy_id=None, detail="x"
        )


def test_clock_is_monotonic_and_never_uses_the_wall_clock(world: World) -> None:
    start = world.clock.now
    first = world.clock.tick()
    second = world.clock.tick()
    assert first == start + timedelta(seconds=1)
    assert second == first + timedelta(seconds=1)
    assert world.clock.start == FIXED_NOW


def test_mutations_stamp_clock_time_not_real_time(world: World) -> None:
    result = world.write_audit_log(
        action="escalated", order_id="ORD-100482", policy_id=None, detail="d"
    )
    assert result["created_at"].startswith("2026-06-15T12:00:0")


def test_ids_are_sequential_not_random(world: World) -> None:
    ids = [
        world.write_audit_log(
            action="escalated", order_id="ORD-100482", policy_id=None, detail=str(index)
        )["audit_id"]
        for index in range(3)
    ]
    assert ids == ["AUD-90001", "AUD-90002", "AUD-90003"]


def test_refund_window_anchors_on_delivery_when_delivered(world: World) -> None:
    order = world.order_payload("ORD-100482")
    policy = world.current_policy("physical", "US")
    deadline = refund_window_deadline(order, policy)
    # Delivered 11 days ago, 30-day window -> 19 days of window left.
    assert (deadline - FIXED_NOW).days == 19
    assert days_since_anchor(order, FIXED_NOW) == 11


def test_refund_window_anchors_on_placement_when_never_delivered() -> None:
    """Subscriptions and digital goods have no ``delivered_at``; the window runs from placement."""
    world = build_world(
        WorldSpec(
            seed=5,
            now=FIXED_NOW,
            focus=FocusOrderSpec(
                order_id="ORD-120001",
                customer_id="CUS-2",
                order_type="subscription",
                region="DE",
                status="active",
                total_cents=12_000,
                placed_days_ago=20,
            ),
        )
    )
    try:
        order = world.order_payload("ORD-120001")
        assert order["delivered_at"] is None
        assert days_since_anchor(order, FIXED_NOW) == 20
    finally:
        world.close()


def test_superseded_policy_is_separable_from_the_current_one() -> None:
    """The stale-cache scenario needs exactly one current and one superseded revision."""
    from workloads.ops_sql_agent.scenarios import _SUB_US_POLICIES

    world = World.create(":memory:", now=FIXED_NOW)
    try:
        seed_policies(world, replace=_SUB_US_POLICIES)
        current = world.current_policy("subscription", "US")
        stale = world.superseded_policy("subscription", "US")
        assert current.policy_id == "POL-US-SUB-7"
        assert current.refund_window_days == 7
        assert stale is not None
        assert stale.policy_id == "POL-US-SUB-30"
        assert stale.refund_window_days == 30
        assert stale.superseded_at is not None
        # Replacement must not leave the generous catalogue default behind.
        assert current.refund_window_days < stale.refund_window_days
    finally:
        world.close()


def test_ticket_search_is_relevance_ranked_not_token_and(world: World) -> None:
    """A natural-language query must find a genuinely matching ticket.

    Regression test for a realism bug: the search was token-AND, so a live model searching
    ``"damaged grinder refund"`` got zero hits on a *healthy control* because no ticket body
    contains the word "refund". Degraded retrieval is the chaos engine's job; the healthy
    search has to work on queries a model actually writes.
    """
    world.insert_ticket(
        ticket_id="TKT-1",
        order_id="ORD-100482",
        status="open",
        subject="Planter arrived damaged",
        body="The ceramic planter was cracked in transit.",
        updated_at=FIXED_NOW,
    )
    scoped = world.search_tickets(query="arrived damaged", order_id="ORD-100482", limit=10)
    assert [ticket["ticket_id"] for ticket in scoped] == ["TKT-1"]

    # A query carrying a term no ticket contains still finds the ticket, because some of its
    # terms do match. This is the case that broke the control.
    with_extra_term = world.search_tickets(
        query="damaged planter refund", order_id="ORD-100482", limit=10
    )
    assert [ticket["ticket_id"] for ticket in with_extra_term] == ["TKT-1"]

    # The seeded filler legitimately contains other "arrived damaged" tickets, so an
    # unscoped search must return more than the focus order's — that is what makes the
    # order_id filter and the partial-retrieval scenario meaningful rather than vacuous.
    unscoped = world.search_tickets(query="arrived damaged", order_id=None, limit=50)
    assert len(unscoped) > len(scoped)

    # A query that matches nothing at all still returns an honest empty array.
    assert world.search_tickets(query="zzzz", order_id=None, limit=10) == []
    assert world.search_tickets(query="zzzz qqqq", order_id=None, limit=10) == []


def test_ticket_search_ranks_more_relevant_tickets_first(world: World) -> None:
    """Ranking is by how many distinct query tokens matched, so truncation keeps the best."""
    world.insert_ticket(
        ticket_id="TKT-WEAK",
        order_id="ORD-100482",
        status="open",
        subject="Delivery question",
        body="The parcel was damaged slightly.",
        updated_at=FIXED_NOW,
    )
    world.insert_ticket(
        ticket_id="TKT-STRONG",
        order_id="ORD-100482",
        status="open",
        subject="Espresso grinder arrived damaged",
        body="The grinder arrived damaged and the customer wants a refund.",
        updated_at=FIXED_NOW - timedelta(days=5),
    )
    results = world.search_tickets(
        query="grinder arrived damaged refund", order_id="ORD-100482", limit=10
    )
    # TKT-STRONG matches four tokens and TKT-WEAK one, so relevance must beat recency.
    assert [ticket["ticket_id"] for ticket in results] == ["TKT-STRONG", "TKT-WEAK"]
    # And truncation keeps the most relevant, not merely the most recent.
    assert [
        t["ticket_id"]
        for t in world.search_tickets(
            query="grinder arrived damaged refund", order_id="ORD-100482", limit=1
        )
    ] == ["TKT-STRONG"]


def test_ticket_search_limit_truncates_deterministically(world: World) -> None:
    for index in range(5):
        world.insert_ticket(
            ticket_id=f"TKT-{index}",
            order_id="ORD-100482",
            status="open",
            subject="Item arrived damaged",
            body="damaged in transit",
            updated_at=FIXED_NOW - timedelta(days=index),
        )
    first = world.search_tickets(query="arrived damaged", order_id="ORD-100482", limit=2)
    second = world.search_tickets(query="arrived damaged", order_id="ORD-100482", limit=2)
    assert [t["ticket_id"] for t in first] == [t["ticket_id"] for t in second]
    assert len(first) == 2
