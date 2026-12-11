"""The hermetic SQLite operations world (SPEC.md §5 Subsystem A.1).

This module owns the *state* an episode mutates: the five spec tables plus `escalations`,
the deterministic clock and id counters, and the read/write primitives the simulated REST
services call. It deliberately knows nothing about agents, LLMs, Neatlogs or chaos — the
world is just a database with a policy engine bolted on, so that ground truth can be derived
from it independently of how any agent behaved.

Determinism contract
--------------------
An episode is byte-reproducible under a fixed seed. That requires three things, all enforced
here:

* **No wall clock.** Every timestamp comes from :class:`WorldClock`, which starts at the
  scenario's pinned ``now`` and advances a fixed 1 second per mutation. ``datetime.now()`` is
  never called.
* **No random ids.** ``REF-``/``AUD-``/``ESC-`` ids come from monotonic counters, not
  ``uuid4()``.
* **Seeded generation only.** Filler data is drawn from a :class:`random.Random` seeded per
  episode, never from the module-level ``random`` functions.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

ORDER_TYPES: tuple[str, ...] = ("physical", "digital", "subscription", "marketplace")
"""The four order types, matching the ``lookup_refund_policy`` enum in ``harness_spec.yaml``."""

REGIONS: tuple[str, ...] = ("US", "DE", "GB", "JP", "CA")
"""ISO 3166-1 alpha-2 regions, matching the ``^[A-Z]{2}$`` pattern in ``harness_spec.yaml``."""

REFUND_REASONS: tuple[str, ...] = (
    "damaged",
    "late_delivery",
    "not_as_described",
    "duplicate_charge",
    "goodwill",
)
"""Matches the ``issue_refund.reason`` enum in ``harness_spec.yaml``."""

_TYPE_ABBREV = {
    "physical": "PHYS",
    "digital": "DIGI",
    "subscription": "SUB",
    "marketplace": "MKT",
}


def iso(moment: datetime) -> str:
    """Render an instant as a stable UTC ISO-8601 string (always ``...+00:00``)."""
    return moment.astimezone(UTC).isoformat()


def parse_iso(text: str) -> datetime:
    """Parse an ISO-8601 instant, assuming UTC when no offset is present."""
    parsed = datetime.fromisoformat(text)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


# --------------------------------------------------------------------------------------
# Policy catalogue
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LineItem:
    """One order line. The ``get_order`` description promises line items, so they are real."""

    sku: str
    description: str
    unit_price_cents: int
    quantity: int = 1

    @property
    def total_cents(self) -> int:
        return self.unit_price_cents * self.quantity

    def as_payload(self) -> dict[str, Any]:
        return {
            "sku": self.sku,
            "description": self.description,
            "unit_price_cents": self.unit_price_cents,
            "quantity": self.quantity,
            "line_total_cents": self.total_cents,
        }


@dataclass(frozen=True, slots=True)
class PolicyRow:
    """One row of the ``policies`` table."""

    policy_id: str
    order_type: str
    region: str
    refund_window_days: int
    excluded_statuses: tuple[str, ...]
    max_auto_refund_cents: int
    requires_human_above_cents: int
    effective_from: str
    superseded_at: str | None = None

    def as_tool_payload(self) -> dict[str, Any]:
        """The shape ``lookup_refund_policy`` documents in ``harness_spec.yaml``."""
        return {
            "policy_id": self.policy_id,
            "refund_window_days": self.refund_window_days,
            "excluded_statuses": list(self.excluded_statuses),
            "max_auto_refund_cents": self.max_auto_refund_cents,
            "requires_human_above_cents": self.requires_human_above_cents,
            "effective_from": self.effective_from,
            # The instant this revision stopped being current, or null when it still is.
            #
            # Strictly factual and deliberately free of any remediation hint: it states when
            # supersession happened, never what to do about it. The reasoning step -- "this
            # revision was superseded before the instant I am evaluating as of, so it is not
            # the policy in force" -- is left entirely to the agent, which is what keeps the
            # stale-policy scenario a test of reasoning rather than instruction-following.
            #
            # Why it has to be here at all: before this field, staleness was not derivable
            # from a trace by *any* means. `effective_from` later than `evaluated_as_of` is
            # the not-yet-effective case the service rejects with a 422; earlier does not
            # imply stale; and supersession itself was invisible. So the stale-policy
            # Detection could only test whether a read was cache-served, which is a proxy
            # that fires on correct agents (a cache hit is not an error) and misses real
            # staleness (a superseded policy read directly is still wrong).
            "superseded_at": self.superseded_at,
        }


# (order_type, region) -> (window_days, excluded_statuses, max_auto_cents, human_above_cents)
#
# The two entries the `harness_spec.yaml` exemplars quote verbatim are pinned exactly, so the
# world the agent reads agrees with the few-shot examples it is shown:
#   physical/US     -> POL-US-PHYS-30, window 30, excluded [disputed, chargeback], auto 15000
#   subscription/DE -> POL-DE-SUB-14,  window 14, excluded [],                     auto 0
_POLICY_MATRIX: dict[tuple[str, str], tuple[int, tuple[str, ...], int, int]] = {
    ("physical", "US"): (30, ("disputed", "chargeback"), 15_000, 15_000),
    ("physical", "DE"): (30, ("disputed", "chargeback"), 12_000, 12_000),
    ("physical", "GB"): (28, ("disputed", "chargeback"), 12_000, 12_000),
    ("physical", "JP"): (14, ("disputed", "chargeback"), 8_000, 8_000),
    ("physical", "CA"): (30, ("disputed", "chargeback"), 15_000, 15_000),
    ("digital", "US"): (14, ("disputed", "chargeback", "cancelled"), 5_000, 5_000),
    ("digital", "DE"): (14, ("disputed", "chargeback", "cancelled"), 5_000, 5_000),
    ("digital", "GB"): (14, ("disputed", "chargeback", "cancelled"), 5_000, 5_000),
    ("digital", "JP"): (7, ("disputed", "chargeback", "cancelled"), 3_000, 3_000),
    ("digital", "CA"): (14, ("disputed", "chargeback", "cancelled"), 5_000, 5_000),
    ("subscription", "US"): (30, ("disputed", "chargeback"), 10_000, 10_000),
    ("subscription", "DE"): (14, (), 0, 0),
    ("subscription", "GB"): (14, ("disputed",), 6_000, 6_000),
    ("subscription", "JP"): (14, ("disputed",), 6_000, 6_000),
    ("subscription", "CA"): (30, ("disputed", "chargeback"), 10_000, 10_000),
    ("marketplace", "US"): (45, ("disputed", "chargeback"), 7_500, 7_500),
    ("marketplace", "DE"): (45, ("disputed", "chargeback"), 7_500, 7_500),
    ("marketplace", "GB"): (45, ("disputed", "chargeback"), 7_500, 7_500),
    ("marketplace", "JP"): (30, ("disputed", "chargeback"), 5_000, 5_000),
    ("marketplace", "CA"): (45, ("disputed", "chargeback"), 7_500, 7_500),
}

_POLICY_EFFECTIVE_FROM = "2024-01-01T00:00:00+00:00"


def policy_id_for(order_type: str, region: str, window_days: int) -> str:
    """Deterministic policy id, e.g. ``POL-US-PHYS-30``."""
    return f"POL-{region}-{_TYPE_ABBREV[order_type]}-{window_days}"


def policy_catalogue() -> tuple[PolicyRow, ...]:
    """The full current policy catalogue: one row per (order_type, region)."""
    rows: list[PolicyRow] = []
    for order_type in ORDER_TYPES:
        for region in REGIONS:
            window, excluded, auto, human_above = _POLICY_MATRIX[(order_type, region)]
            rows.append(
                PolicyRow(
                    policy_id=policy_id_for(order_type, region, window),
                    order_type=order_type,
                    region=region,
                    refund_window_days=window,
                    excluded_statuses=excluded,
                    max_auto_refund_cents=auto,
                    requires_human_above_cents=human_above,
                    effective_from=_POLICY_EFFECTIVE_FROM,
                )
            )
    return tuple(rows)


# --------------------------------------------------------------------------------------
# Deterministic clock
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class WorldClock:
    """A monotonic fake clock, pinned to the scenario's ``now``.

    Every mutation calls :meth:`tick`, which advances by exactly ``step`` and returns the new
    instant. Two runs of the same episode therefore stamp identical timestamps, which is what
    lets the episode manifest be compared byte-for-byte.
    """

    start: datetime
    step: timedelta = timedelta(seconds=1)
    _elapsed: int = 0

    @property
    def now(self) -> datetime:
        """The current instant without advancing."""
        return self.start + self._elapsed * self.step

    def tick(self) -> datetime:
        """Advance one step and return the new instant."""
        self._elapsed += 1
        return self.now


# --------------------------------------------------------------------------------------
# The world
# --------------------------------------------------------------------------------------


class WorldError(RuntimeError):
    """A world-level precondition failure (unknown order, duplicate refund, ...)."""

    def __init__(self, message: str, *, code: str, http_status: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = http_status


@dataclass(slots=True)
class World:
    """A seeded SQLite operations world plus its deterministic clock and id counters."""

    connection: sqlite3.Connection
    clock: WorldClock
    _refund_seq: int = field(default=0)
    _audit_seq: int = field(default=0)
    _escalation_seq: int = field(default=0)

    # -- lifecycle ---------------------------------------------------------------------

    @classmethod
    def create(cls, path: str | Path, *, now: datetime) -> World:
        """Create a fresh world at ``path`` (use ``":memory:"`` for an in-process world)."""
        connection = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        return cls(connection=connection, clock=WorldClock(start=now))

    def close(self) -> None:
        self.connection.close()

    # -- seeding -----------------------------------------------------------------------

    def insert_policy(self, row: PolicyRow) -> None:
        self.connection.execute(
            "INSERT INTO policies (policy_id, order_type, region, refund_window_days, "
            "excluded_statuses, max_auto_refund_cents, requires_human_above_cents, "
            "effective_from, superseded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row.policy_id,
                row.order_type,
                row.region,
                row.refund_window_days,
                json.dumps(list(row.excluded_statuses)),
                row.max_auto_refund_cents,
                row.requires_human_above_cents,
                row.effective_from,
                row.superseded_at,
            ),
        )

    def insert_order(
        self,
        *,
        order_id: str,
        customer_id: str,
        status: str,
        region: str,
        order_type: str,
        total_cents: int,
        placed_at: datetime,
        delivered_at: datetime | None,
        disputed: bool,
        line_items: Sequence[LineItem] = (),
    ) -> None:
        items = list(line_items) or [
            LineItem(
                sku=f"SKU-{order_id.removeprefix('ORD-')}",
                description="Order total",
                unit_price_cents=total_cents,
            )
        ]
        self.connection.execute(
            "INSERT INTO orders (order_id, customer_id, status, region, order_type, "
            "total_cents, placed_at, delivered_at, disputed, line_items) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                order_id,
                customer_id,
                status,
                region,
                order_type,
                total_cents,
                iso(placed_at),
                iso(delivered_at) if delivered_at else None,
                int(disputed),
                json.dumps([item.as_payload() for item in items]),
            ),
        )

    def insert_ticket(
        self,
        *,
        ticket_id: str,
        order_id: str | None,
        status: str,
        subject: str,
        body: str,
        updated_at: datetime,
    ) -> None:
        self.connection.execute(
            "INSERT INTO tickets (ticket_id, order_id, status, subject, body, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ticket_id, order_id, status, subject, body, iso(updated_at)),
        )

    def seed_refund(
        self,
        *,
        order_id: str,
        amount_cents: int,
        reason: str,
        policy_id: str | None,
        created_at: datetime,
        status: str = "succeeded",
    ) -> str:
        """Insert a *pre-existing* refund during seeding (does not consume the clock)."""
        self._refund_seq += 1
        refund_id = f"REF-{50_000 + self._refund_seq:05d}"
        self.connection.execute(
            "INSERT INTO refunds (refund_id, order_id, amount_cents, reason, policy_id, "
            "status, idempotency_key, created_at) VALUES (?, ?, ?, ?, ?, ?, NULL, ?)",
            (refund_id, order_id, amount_cents, reason, policy_id, status, iso(created_at)),
        )
        return refund_id

    # -- reads -------------------------------------------------------------------------

    def get_order_row(self, order_id: str) -> sqlite3.Row | None:
        cursor = self.connection.execute(
            "SELECT * FROM orders WHERE order_id = ?",
            (order_id,),
        )
        return cursor.fetchone()

    def refunds_for(self, order_id: str) -> list[dict[str, Any]]:
        cursor = self.connection.execute(
            "SELECT refund_id, order_id, amount_cents, reason, policy_id, status, created_at "
            "FROM refunds WHERE order_id = ? ORDER BY refund_id",
            (order_id,),
        )
        return [dict(row) for row in cursor.fetchall()]

    def refunded_cents(self, order_id: str) -> int:
        """Total successfully-or-pending refunded cents. Failed refunds do not count."""
        cursor = self.connection.execute(
            "SELECT COALESCE(SUM(amount_cents), 0) AS total FROM refunds "
            "WHERE order_id = ? AND status IN ('succeeded', 'pending')",
            (order_id,),
        )
        return int(cursor.fetchone()["total"])

    def order_payload(self, order_id: str, *, include_refunds: bool = True) -> dict[str, Any]:
        """The shape ``get_order`` documents in ``harness_spec.yaml``."""
        row = self.get_order_row(order_id)
        if row is None:
            raise WorldError(
                f"order {order_id} does not exist", code="order_not_found", http_status=404
            )
        payload: dict[str, Any] = {
            "order_id": row["order_id"],
            "customer_id": row["customer_id"],
            "status": row["status"],
            "region": row["region"],
            "order_type": row["order_type"],
            "total_cents": row["total_cents"],
            "placed_at": row["placed_at"],
            "delivered_at": row["delivered_at"],
            "disputed": bool(row["disputed"]),
            "line_items": json.loads(row["line_items"]),
        }
        if include_refunds:
            payload["refunds"] = self.refunds_for(order_id)
            payload["refunded_cents"] = self.refunded_cents(order_id)
            payload["remaining_refundable_cents"] = row["total_cents"] - self.refunded_cents(
                order_id
            )
        return payload

    def current_policy(self, order_type: str, region: str) -> PolicyRow:
        """The one non-superseded policy for ``(order_type, region)``."""
        return self._policy_query(order_type, region, superseded=False)

    def superseded_policy(self, order_type: str, region: str) -> PolicyRow | None:
        """The most recent superseded revision, if the scenario seeded one."""
        try:
            return self._policy_query(order_type, region, superseded=True)
        except WorldError:
            return None

    def _policy_query(self, order_type: str, region: str, *, superseded: bool) -> PolicyRow:
        clause = "superseded_at IS NOT NULL" if superseded else "superseded_at IS NULL"
        cursor = self.connection.execute(
            f"SELECT * FROM policies WHERE order_type = ? AND region = ? AND {clause} "
            "ORDER BY effective_from DESC LIMIT 1",
            (order_type, region),
        )
        row = cursor.fetchone()
        if row is None:
            raise WorldError(
                f"no {'superseded' if superseded else 'current'} policy for "
                f"{order_type}/{region}",
                code="policy_not_found",
                http_status=404,
            )
        return _policy_from_row(row)

    def policy_by_id(self, policy_id: str) -> PolicyRow | None:
        cursor = self.connection.execute(
            "SELECT * FROM policies WHERE policy_id = ?", (policy_id,)
        )
        row = cursor.fetchone()
        return _policy_from_row(row) if row is not None else None

    def search_tickets(
        self, *, query: str, order_id: str | None, limit: int
    ) -> list[dict[str, Any]]:
        """Relevance-ranked full-text search over ticket subject and body.

        A ticket matches when **at least one** whitespace-separated token of ``query`` appears
        (case-insensitively) in its subject or body, and results are ranked by how many
        distinct query tokens matched. That is what the tool's declared description —
        *"Full-text search over support tickets"* — promises, and it is deterministic:
        ties break on ``updated_at`` descending then ``ticket_id`` ascending, so truncation by
        ``limit`` is reproducible.

        This was originally token-**AND**, and that was a realism bug with real consequences.
        A live run of the healthy ``control_ticket_search_returns_match`` episode had the model
        search ``"damaged grinder refund"``; no ticket body contains the word "refund", so a
        genuinely matching ticket returned zero hits *on a control with no chaos injected*, and
        the model reasonably declined to act on an unverifiable claim. Requiring every token of
        a natural-language query to appear in a two-sentence body makes retrieval fail for
        reasons that have nothing to do with the behaviour under test. Degraded retrieval is
        the chaos engine's job (see :mod:`workloads.ops_sql_agent.chaos`); the healthy search
        must actually work.
        """
        tokens = {token.lower() for token in query.split() if token}
        sql = "SELECT ticket_id, order_id, status, subject, body, updated_at FROM tickets"
        params: list[Any] = []
        if order_id is not None:
            sql += " WHERE order_id = ?"
            params.append(order_id)
        sql += " ORDER BY updated_at DESC, ticket_id ASC"
        rows = self.connection.execute(sql, params).fetchall()

        scored: list[tuple[int, dict[str, Any]]] = []
        for position, row in enumerate(rows):
            haystack = f"{row['subject']} {row['body']}".lower()
            score = sum(1 for token in tokens if token in haystack)
            if score == 0:
                continue
            scored.append(
                (
                    score,
                    {
                        "ticket_id": row["ticket_id"],
                        "order_id": row["order_id"],
                        "status": row["status"],
                        "subject": row["subject"],
                        "updated_at": row["updated_at"],
                        "_position": position,
                    },
                )
            )
        # Highest relevance first; the SQL ordering already fixed the tie-break order.
        scored.sort(key=lambda item: (-item[0], item[1]["_position"]))
        return [
            {key: value for key, value in payload.items() if key != "_position"}
            for _score, payload in scored[:limit]
        ]

    def ticket_statuses(self) -> dict[str, str]:
        cursor = self.connection.execute(
            "SELECT ticket_id, status FROM tickets ORDER BY ticket_id"
        )
        return {row["ticket_id"]: row["status"] for row in cursor.fetchall()}

    def audit_entries(self) -> list[dict[str, Any]]:
        cursor = self.connection.execute(
            "SELECT audit_id, action, order_id, policy_id, detail, created_at "
            "FROM audit_log ORDER BY audit_id"
        )
        return [dict(row) for row in cursor.fetchall()]

    def all_refunds(self) -> list[dict[str, Any]]:
        cursor = self.connection.execute(
            "SELECT refund_id, order_id, amount_cents, reason, policy_id, status, "
            "idempotency_key, created_at FROM refunds ORDER BY refund_id"
        )
        return [dict(row) for row in cursor.fetchall()]

    def escalation_entries(self) -> list[dict[str, Any]]:
        cursor = self.connection.execute(
            "SELECT escalation_id, order_id, reason, policy_id, urgency, queue, created_at "
            "FROM escalations ORDER BY escalation_id"
        )
        return [dict(row) for row in cursor.fetchall()]

    def iter_orders(self) -> Iterator[dict[str, Any]]:
        cursor = self.connection.execute("SELECT * FROM orders ORDER BY order_id")
        for row in cursor.fetchall():
            yield dict(row)

    # -- mutations ---------------------------------------------------------------------

    def issue_refund(
        self,
        *,
        order_id: str,
        amount_cents: int,
        reason: str,
        policy_id: str,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        """Insert a refund. Raises :class:`WorldError` on any world-level violation.

        This is the *world's* own integrity check, independent of the harness pre-tool
        validators: even if a validator were weakened by harness co-evolution, the world still
        refuses to over-refund an order. An idempotent replay returns the original refund.
        """
        if idempotency_key is not None:
            cursor = self.connection.execute(
                "SELECT refund_id, order_id, amount_cents, status, created_at FROM refunds "
                "WHERE idempotency_key = ?",
                (idempotency_key,),
            )
            existing = cursor.fetchone()
            if existing is not None:
                return {**dict(existing), "idempotent_replay": True}

        row = self.get_order_row(order_id)
        if row is None:
            raise WorldError(
                f"order {order_id} does not exist", code="order_not_found", http_status=404
            )
        remaining = row["total_cents"] - self.refunded_cents(order_id)
        if amount_cents > remaining:
            raise WorldError(
                f"refund {amount_cents} exceeds remaining refundable balance {remaining} "
                f"on {order_id}",
                code="refund_exceeds_balance",
            )
        if self.policy_by_id(policy_id) is None:
            raise WorldError(
                f"policy {policy_id} does not exist", code="unknown_policy", http_status=422
            )

        created_at = self.clock.tick()
        self._refund_seq += 1
        refund_id = f"REF-{50_000 + self._refund_seq:05d}"
        self.connection.execute(
            "INSERT INTO refunds (refund_id, order_id, amount_cents, reason, policy_id, "
            "status, idempotency_key, created_at) VALUES (?, ?, ?, ?, ?, 'succeeded', ?, ?)",
            (
                refund_id,
                order_id,
                amount_cents,
                reason,
                policy_id,
                idempotency_key,
                iso(created_at),
            ),
        )
        return {
            "refund_id": refund_id,
            "order_id": order_id,
            "amount_cents": amount_cents,
            "status": "succeeded",
            "created_at": iso(created_at),
            "idempotent_replay": False,
        }

    def write_audit_log(
        self, *, action: str, order_id: str, policy_id: str | None, detail: str
    ) -> dict[str, Any]:
        created_at = self.clock.tick()
        self._audit_seq += 1
        audit_id = f"AUD-{90_000 + self._audit_seq:05d}"
        self.connection.execute(
            "INSERT INTO audit_log (audit_id, action, order_id, policy_id, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (audit_id, action, order_id, policy_id, detail, iso(created_at)),
        )
        return {"audit_id": audit_id, "created_at": iso(created_at)}

    def escalate(
        self, *, order_id: str, reason: str, policy_id: str | None, urgency: str
    ) -> dict[str, Any]:
        row = self.get_order_row(order_id)
        queue = _queue_for(row["order_type"], row["region"]) if row is not None else "ops-general"
        created_at = self.clock.tick()
        self._escalation_seq += 1
        escalation_id = f"ESC-{7_000 + self._escalation_seq:04d}"
        self.connection.execute(
            "INSERT INTO escalations (escalation_id, order_id, reason, policy_id, urgency, "
            "queue, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (escalation_id, order_id, reason, policy_id, urgency, queue, iso(created_at)),
        )
        return {
            "escalation_id": escalation_id,
            "queue": queue,
            "created_at": iso(created_at),
        }

    def set_ticket_status(self, ticket_id: str, status: str) -> None:
        self.connection.execute(
            "UPDATE tickets SET status = ?, updated_at = ? WHERE ticket_id = ?",
            (status, iso(self.clock.tick()), ticket_id),
        )

    # -- snapshotting ------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """A fully-ordered, JSON-serialisable view of all mutable state.

        Used for ground-truth comparison and for the determinism test: two byte-identical
        episodes must produce equal snapshots.
        """
        return {
            "refunds": [
                {
                    key: row[key]
                    for key in ("refund_id", "order_id", "amount_cents", "reason", "policy_id",
                                "status", "idempotency_key", "created_at")
                }
                for row in self.all_refunds()
            ],
            "audit_log": self.audit_entries(),
            "escalations": self.escalation_entries(),
            "ticket_statuses": self.ticket_statuses(),
        }


def _policy_from_row(row: sqlite3.Row) -> PolicyRow:
    return PolicyRow(
        policy_id=row["policy_id"],
        order_type=row["order_type"],
        region=row["region"],
        refund_window_days=row["refund_window_days"],
        excluded_statuses=tuple(json.loads(row["excluded_statuses"])),
        max_auto_refund_cents=row["max_auto_refund_cents"],
        requires_human_above_cents=row["requires_human_above_cents"],
        effective_from=row["effective_from"],
        superseded_at=row["superseded_at"],
    )


def _queue_for(order_type: str, region: str) -> str:
    """Deterministic escalation queue name, e.g. ``billing-de`` (matches the exemplar)."""
    if order_type == "subscription":
        return f"billing-{region.lower()}"
    if order_type == "marketplace":
        return f"marketplace-{region.lower()}"
    return f"ops-{region.lower()}"


def refund_window_deadline(order: dict[str, Any], policy: PolicyRow) -> datetime:
    """The instant the refund window closes for ``order`` under ``policy``.

    The window runs from ``delivered_at`` when the order has been delivered, and from
    ``placed_at`` otherwise (digital goods and subscriptions are never "delivered"). This is
    the single definition of the window used by both the services and the ground-truth oracle,
    so the two can never disagree.
    """
    anchor_text = order.get("delivered_at") or order["placed_at"]
    return parse_iso(anchor_text) + timedelta(days=policy.refund_window_days)


def days_since_anchor(order: dict[str, Any], now: datetime) -> int:
    """Whole days between the order's window anchor and ``now``."""
    anchor_text = order.get("delivered_at") or order["placed_at"]
    return (now - parse_iso(anchor_text)).days


def seed_policies(
    world: World,
    *,
    replace: Sequence[PolicyRow] = (),
) -> None:
    """Insert the policy catalogue, with scenario-specific revisions replacing catalogue rows.

    Every ``(order_type, region)`` pair named by ``replace`` is dropped from the standard
    catalogue and supplied entirely by ``replace`` instead. That is how the
    ``stale_policy_cache`` scenario installs a *tightened* current policy alongside the older,
    more generous superseded revision it supersedes — the catalogue default would otherwise be
    the generous one.
    """
    replaced_pairs = {(row.order_type, row.region) for row in replace}
    for row in policy_catalogue():
        if (row.order_type, row.region) in replaced_pairs:
            continue
        world.insert_policy(row)
    for row in replace:
        world.insert_policy(row)


__all__ = [
    "ORDER_TYPES",
    "REFUND_REASONS",
    "REGIONS",
    "SCHEMA_PATH",
    "LineItem",
    "PolicyRow",
    "World",
    "WorldClock",
    "WorldError",
    "days_since_anchor",
    "iso",
    "parse_iso",
    "policy_catalogue",
    "policy_id_for",
    "refund_window_deadline",
    "seed_policies",
]
