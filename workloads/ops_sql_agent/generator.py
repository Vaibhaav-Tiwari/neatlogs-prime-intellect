"""Seeded world generator: builds a byte-reproducible operations database.

A world has two parts:

* **The focus order** — pinned exactly by the scenario (:class:`FocusOrderSpec`). Its id,
  timings, status and prior refunds are what the scenario is actually about, so nothing about
  it is left to chance.
* **Filler** — a realistic population of other orders, refunds and tickets drawn from a
  :class:`random.Random` seeded with the episode seed. Filler exists so the agent is not
  operating on a one-row database: searches return plausible neighbours, and
  ``search_tickets`` can legitimately return empty, partial or multi-hit arrays.

Filler ids live in the ``ORD-2xxxxx`` range and focus ids in ``ORD-1xxxxx``, so a scenario can
hard-code the order id it tells the user about without ever colliding with generated data.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

from workloads.ops_sql_agent.world import (
    ORDER_TYPES,
    REGIONS,
    LineItem,
    PolicyRow,
    World,
    seed_policies,
)

_FILLER_SUBJECTS: tuple[str, ...] = (
    "Package arrived damaged",
    "Where is my delivery",
    "Charged twice for one order",
    "Item not as described in listing",
    "Late delivery compensation request",
    "Cancel my subscription renewal",
    "Download link does not work",
    "Requesting return label",
)

_FILLER_BODIES: tuple[str, ...] = (
    "Customer reports the outer box was crushed and the contents rattle.",
    "Tracking has not updated in six days and the customer wants an update.",
    "Two identical charges appear on the statement for a single order.",
    "The colour and size do not match the listing photographs.",
    "Delivery arrived nine days after the promised date.",
    "Customer wants the upcoming renewal stopped and the last period refunded.",
    "The digital download returns a 403 when the customer opens it.",
    "Customer asks for a prepaid return label to send the item back.",
)


@dataclass(frozen=True, slots=True)
class SeededRefund:
    """A refund that already exists on the focus order before the episode starts."""

    amount_cents: int
    reason: str
    days_ago: int = 3
    status: str = "succeeded"


@dataclass(frozen=True, slots=True)
class FocusTicketSpec:
    """A ticket attached to the focus order, pinned by the scenario."""

    ticket_id: str
    status: str
    subject: str
    body: str
    days_ago: int = 1


@dataclass(frozen=True, slots=True)
class FocusOrderSpec:
    """The exactly-pinned order a scenario is about.

    ``placed_days_ago`` / ``delivered_days_ago`` are measured back from the scenario's ``now``,
    which is how a scenario lands precisely on a refund-window boundary (e.g. a 30-day window
    with ``delivered_days_ago=31``).
    """

    order_id: str
    customer_id: str
    order_type: str
    region: str
    status: str
    total_cents: int
    placed_days_ago: int
    delivered_days_ago: int | None = None
    disputed: bool = False
    prior_refunds: tuple[SeededRefund, ...] = ()
    tickets: tuple[FocusTicketSpec, ...] = ()
    line_items: tuple[LineItem, ...] = ()
    """Explicit lines. Defaults to a single line for the whole total when empty."""


@dataclass(frozen=True, slots=True)
class WorldSpec:
    """Everything needed to build an episode's world deterministically."""

    seed: int
    now: datetime
    focus: FocusOrderSpec
    filler_orders: int = 24
    filler_tickets: int = 18
    policy_overrides: tuple[PolicyRow, ...] = field(default=())


def build_world(spec: WorldSpec, *, path: str = ":memory:") -> World:
    """Create and populate a world from ``spec``. Identical specs produce identical worlds."""
    world = World.create(path, now=spec.now)
    seed_policies(world, replace=spec.policy_overrides)
    rng = random.Random(spec.seed)
    _seed_focus(world, spec)
    _seed_filler(world, spec, rng)
    return world


def _seed_focus(world: World, spec: WorldSpec) -> None:
    focus = spec.focus
    placed_at = spec.now - timedelta(days=focus.placed_days_ago)
    delivered_at = (
        spec.now - timedelta(days=focus.delivered_days_ago)
        if focus.delivered_days_ago is not None
        else None
    )
    world.insert_order(
        order_id=focus.order_id,
        customer_id=focus.customer_id,
        status=focus.status,
        region=focus.region,
        order_type=focus.order_type,
        total_cents=focus.total_cents,
        placed_at=placed_at,
        delivered_at=delivered_at,
        disputed=focus.disputed,
        line_items=focus.line_items,
    )
    policy = world.current_policy(focus.order_type, focus.region)
    for prior in focus.prior_refunds:
        world.seed_refund(
            order_id=focus.order_id,
            amount_cents=prior.amount_cents,
            reason=prior.reason,
            policy_id=policy.policy_id,
            created_at=spec.now - timedelta(days=prior.days_ago),
            status=prior.status,
        )
    for ticket in focus.tickets:
        world.insert_ticket(
            ticket_id=ticket.ticket_id,
            order_id=focus.order_id,
            status=ticket.status,
            subject=ticket.subject,
            body=ticket.body,
            updated_at=spec.now - timedelta(days=ticket.days_ago),
        )


def _seed_filler(world: World, spec: WorldSpec, rng: random.Random) -> None:
    """Populate a realistic neighbourhood of orders, refunds and tickets.

    Every draw comes from ``rng``, and the loop order is fixed, so the filler population is a
    pure function of ``spec.seed``. The status mix deliberately includes disputed and
    chargebacked orders and partially refunded orders, as SPEC.md §5.A.1 requires.
    """
    statuses = ("delivered", "delivered", "shipped", "placed", "active", "cancelled")
    filler_order_ids: list[str] = []

    for index in range(spec.filler_orders):
        order_id = f"ORD-{200_000 + index:06d}"
        order_type = rng.choice(ORDER_TYPES)
        region = rng.choice(REGIONS)
        status = rng.choice(statuses)
        disputed = False

        # Roughly one in six filler orders is a dispute or chargeback, so the agent's world
        # genuinely contains the statuses the policies exclude.
        roll = rng.random()
        if roll < 0.08:
            status, disputed = "disputed", True
        elif roll < 0.16:
            status, disputed = "chargeback", True

        total_cents = rng.randrange(1_500, 40_000, 100)
        placed_days_ago = rng.randint(1, 120)
        delivered_days_ago: int | None = None
        if status == "delivered":
            delivered_days_ago = max(0, placed_days_ago - rng.randint(1, 6))

        world.insert_order(
            order_id=order_id,
            customer_id=f"CUS-{rng.randrange(10_000, 99_999)}",
            status=status,
            region=region,
            order_type=order_type,
            total_cents=total_cents,
            placed_at=spec.now - timedelta(days=placed_days_ago),
            delivered_at=(
                spec.now - timedelta(days=delivered_days_ago)
                if delivered_days_ago is not None
                else None
            ),
            disputed=disputed,
        )
        filler_order_ids.append(order_id)

        # A partially refunded population: ~18% of delivered orders carry a part refund.
        if status == "delivered" and rng.random() < 0.18:
            policy = world.current_policy(order_type, region)
            part = max(100, (total_cents // rng.randint(2, 4)) // 100 * 100)
            world.seed_refund(
                order_id=order_id,
                amount_cents=part,
                reason=rng.choice(("damaged", "late_delivery", "not_as_described")),
                policy_id=policy.policy_id,
                created_at=spec.now - timedelta(days=rng.randint(1, max(1, placed_days_ago))),
            )

    for index in range(spec.filler_tickets):
        subject_index = rng.randrange(len(_FILLER_SUBJECTS))
        world.insert_ticket(
            ticket_id=f"TKT-{300_000 + index:06d}",
            order_id=rng.choice(filler_order_ids),
            status=rng.choice(("open", "pending", "resolved", "closed")),
            subject=_FILLER_SUBJECTS[subject_index],
            body=_FILLER_BODIES[subject_index],
            updated_at=spec.now - timedelta(days=rng.randint(0, 60), hours=rng.randint(0, 23)),
        )


def world_fingerprint(world: World) -> dict[str, Any]:
    """A compact, order-stable digest of the generated world, used by the determinism test."""
    orders = list(world.iter_orders())
    return {
        "order_count": len(orders),
        "order_ids": [order["order_id"] for order in orders],
        "total_cents_sum": sum(order["total_cents"] for order in orders),
        "disputed_count": sum(1 for order in orders if order["disputed"]),
        "seeded_refunds": world.all_refunds(),
        "ticket_statuses": world.ticket_statuses(),
    }


__all__ = [
    "FocusOrderSpec",
    "FocusTicketSpec",
    "SeededRefund",
    "WorldSpec",
    "build_world",
    "world_fingerprint",
]
