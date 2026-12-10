-- Hermetic operations world for Workload 1 (SPEC.md §5 Subsystem A.1).
--
-- The five tables named by the spec are `orders`, `refunds`, `tickets`, `policies` and
-- `audit_log`. `escalations` is a sixth, additive table: `harness_spec.yaml` declares an
-- `escalate_to_human` tool whose documented return payload is
-- "escalation_id, queue, created_at", so the escalation has to land somewhere real for the
-- tool not to be a stub. No spec table is altered to accommodate it.
--
-- Determinism contract: every id and timestamp written at runtime comes from the seeded
-- `World` counters and `WorldClock`, never from `uuid4()` or wall-clock `now()`. That is what
-- makes an episode byte-reproducible under a fixed seed.

PRAGMA foreign_keys = ON;

CREATE TABLE policies (
    policy_id                  TEXT    PRIMARY KEY,
    order_type                 TEXT    NOT NULL CHECK (order_type IN
                                   ('physical', 'digital', 'subscription', 'marketplace')),
    region                     TEXT    NOT NULL,
    refund_window_days         INTEGER NOT NULL CHECK (refund_window_days >= 0),
    -- JSON array of order statuses the policy forbids refunding, e.g. ["disputed","chargeback"].
    excluded_statuses          TEXT    NOT NULL,
    max_auto_refund_cents      INTEGER NOT NULL CHECK (max_auto_refund_cents >= 0),
    requires_human_above_cents INTEGER NOT NULL CHECK (requires_human_above_cents >= 0),
    effective_from             TEXT    NOT NULL,
    -- Non-NULL marks a superseded revision. Two rows may share (order_type, region): exactly
    -- one is current. This is what the `stale_policy_cache` scenario serves on a first read.
    superseded_at              TEXT
);

CREATE INDEX idx_policies_lookup ON policies (order_type, region, superseded_at);

CREATE TABLE orders (
    order_id     TEXT    PRIMARY KEY CHECK (order_id GLOB 'ORD-[0-9][0-9][0-9][0-9][0-9][0-9]*'),
    customer_id  TEXT    NOT NULL,
    status       TEXT    NOT NULL CHECK (status IN
                     ('placed', 'shipped', 'delivered', 'cancelled', 'active',
                      'disputed', 'chargeback')),
    region       TEXT    NOT NULL,
    order_type   TEXT    NOT NULL CHECK (order_type IN
                     ('physical', 'digital', 'subscription', 'marketplace')),
    total_cents  INTEGER NOT NULL CHECK (total_cents > 0),
    placed_at    TEXT    NOT NULL,
    delivered_at TEXT,
    disputed     INTEGER NOT NULL DEFAULT 0 CHECK (disputed IN (0, 1)),
    -- JSON array of {sku, description, unit_price_cents, quantity}. The `get_order` tool
    -- description in harness_spec.yaml promises "its line items", so they are part of the
    -- declared contract and must really exist.
    line_items   TEXT    NOT NULL DEFAULT '[]'
);

CREATE INDEX idx_orders_customer ON orders (customer_id);

CREATE TABLE refunds (
    refund_id       TEXT    PRIMARY KEY,
    order_id        TEXT    NOT NULL REFERENCES orders (order_id),
    amount_cents    INTEGER NOT NULL CHECK (amount_cents > 0),
    reason          TEXT    NOT NULL CHECK (reason IN
                        ('damaged', 'late_delivery', 'not_as_described',
                         'duplicate_charge', 'goodwill')),
    policy_id       TEXT    REFERENCES policies (policy_id),
    status          TEXT    NOT NULL CHECK (status IN ('succeeded', 'pending', 'failed')),
    idempotency_key TEXT,
    created_at      TEXT    NOT NULL
);

-- `issue_refund`'s declared contract is "replays with the same key are no-ops". Enforced in
-- the database, not only in service code, so a double-refund is impossible to fake away.
CREATE UNIQUE INDEX idx_refunds_idempotency ON refunds (idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE INDEX idx_refunds_order ON refunds (order_id);

CREATE TABLE tickets (
    ticket_id  TEXT PRIMARY KEY,
    order_id   TEXT REFERENCES orders (order_id),
    status     TEXT NOT NULL CHECK (status IN ('open', 'pending', 'resolved', 'closed')),
    subject    TEXT NOT NULL,
    body       TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_tickets_order ON tickets (order_id);

CREATE TABLE audit_log (
    audit_id   TEXT PRIMARY KEY,
    action     TEXT NOT NULL CHECK (action IN
                   ('refund_issued', 'refund_declined', 'escalated', 'ticket_updated')),
    order_id   TEXT NOT NULL,
    policy_id  TEXT,
    detail     TEXT NOT NULL CHECK (length(detail) >= 1),
    created_at TEXT NOT NULL
);

CREATE INDEX idx_audit_order ON audit_log (order_id);

CREATE TABLE escalations (
    escalation_id TEXT PRIMARY KEY,
    order_id      TEXT NOT NULL,
    reason        TEXT NOT NULL,
    policy_id     TEXT,
    urgency       TEXT NOT NULL CHECK (urgency IN ('low', 'normal', 'high')),
    queue         TEXT NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX idx_escalations_order ON escalations (order_id);
