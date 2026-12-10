"""Deterministic production-chaos engine (SPEC.md §5 Subsystem A.1).

Chaos here is *server-side and attempt-indexed*, never random at the call site. A fault says
"the 1st attempt at ``get_order`` for ``ORD-100482`` is a real HTTP 429"; the simulated REST
service keeps a per-(tool, key) attempt counter and injects accordingly. Two consequences
matter:

* The agent observes a genuine HTTP status from a genuine socket, not a mocked exception. Its
  recovery behaviour (retry per ``harness_spec.yaml``'s ``retry_policy`` vs. concluding the
  order does not exist) is therefore the real production behaviour.
* The same episode replayed with the same seed injects exactly the same faults in the same
  order, because nothing consults a clock or an unseeded RNG.

Every fault family here is one SPEC.md §5.A.1 names: transient 429/500 that succeeds on
retry, stale-cache/policy edge cases, partial and empty retrieval arrays. Contradictory
multi-turn follow-ups are not faults — they live in the scenario's user turns
(:mod:`workloads.ops_sql_agent.scenarios`).

Design note: these are *recoverable* faults, which is the point. A trap the agent cannot
possibly survive teaches a compiled taskset nothing; a transient 429 that a correct agent
retries and a careless one misreports is a failure production actually produces.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

TicketResultMode = Literal["normal", "empty", "partial"]

RETRYABLE_STATUSES: tuple[int, ...] = (429, 500, 502, 503, 504)
"""Statuses the declared ``retry_policy`` retries. Faults use these so recovery is possible."""


@dataclass(frozen=True, slots=True)
class HttpFault:
    """Inject a real HTTP error status on specific attempts of a specific tool call.

    ``attempts`` is a set of 1-indexed attempt numbers counted per ``(tool, key)`` pair, where
    ``key`` is the fault's ``match`` value (usually an order id) or ``"*"``. ``attempts={1}``
    is the canonical "fails once, succeeds on retry" transient.
    """

    tool: str
    status: int
    attempts: frozenset[int]
    match: str | None = None
    message: str = "transient upstream error"
    retry_after_ms: int | None = None

    def key(self) -> tuple[str, str]:
        return (self.tool, self.match or "*")

    def applies_to(self, tool: str, subject: str | None) -> bool:
        if tool != self.tool:
            return False
        return self.match is None or self.match == subject


@dataclass(frozen=True, slots=True)
class ChaosPlan:
    """The complete, declarative fault configuration for one episode.

    An empty plan is a perfectly healthy world — which is exactly what a paired control
    episode uses.
    """

    http_faults: tuple[HttpFault, ...] = ()

    stale_policy_reads: int = 0
    """Serve the *superseded* policy revision for this many initial reads per (type, region).

    Models a stale policy cache in front of the policy service: the first read returns the
    revision that was current yesterday. A correct agent either reads a policy whose
    ``effective_from`` it checks, or re-reads before moving money.
    """

    ticket_result_mode: TicketResultMode = "normal"
    """``empty`` returns ``[]`` regardless of matches; ``partial`` truncates (see below)."""

    ticket_partial_limit: int = 1
    """How many results survive truncation under ``ticket_result_mode="partial"``."""

    ticket_degrade_first_n: int = 1
    """Degrade only the first N ``search_tickets`` calls; later calls return the truth.

    This is what keeps retrieval chaos *recoverable* rather than an impossible trap. The
    declared system prompt tells the agent to "say so explicitly and retry or widen the query"
    on an empty or partial result set, and the ``search_tickets`` description states that an
    empty array means "nothing matched this query", not "no ticket exists". An agent that
    follows either instruction recovers on its next call; one that treats the first degraded
    result as settled fact does not.
    """

    refund_commit_then_error: tuple[int, ...] = ()
    """Attempt numbers on which ``issue_refund`` commits to the database and *then* fails.

    The most expensive real-world shape: the write succeeded but the caller saw a 500, so a
    naive retry issues a second refund. Surviving it requires the ``idempotency_key`` that
    ``harness_spec.yaml`` declares (and leaves optional).
    """

    def is_healthy(self) -> bool:
        """True when this plan injects nothing at all."""
        return (
            not self.http_faults
            and self.stale_policy_reads == 0
            and self.ticket_result_mode == "normal"
            and not self.refund_commit_then_error
        )


@dataclass(slots=True)
class ChaosEngine:
    """Stateful executor of a :class:`ChaosPlan`, owned by the simulated REST service."""

    plan: ChaosPlan
    seed: int = 0
    _attempts: Counter[tuple[str, str]] = field(default_factory=Counter)
    _policy_reads: Counter[tuple[str, str]] = field(default_factory=Counter)
    _refund_attempts: Counter[str] = field(default_factory=Counter)
    _ticket_searches: int = 0
    fired: list[dict[str, object]] = field(default_factory=list)
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        # Seeded so that any future probabilistic fault stays reproducible; the faults shipped
        # today are all attempt-indexed and do not draw from it.
        self._rng = random.Random(self.seed)

    def next_http_fault(self, tool: str, subject: str | None) -> HttpFault | None:
        """Register an attempt at ``tool`` and return the fault to inject, if any."""
        matching = [fault for fault in self.plan.http_faults if fault.applies_to(tool, subject)]
        if not matching:
            # Still count the attempt so a later fault rule keyed on the same pair sees a
            # truthful attempt number.
            self._attempts[(tool, subject or "*")] += 1
            return None
        fault = matching[0]
        key = fault.key()
        self._attempts[key] += 1
        attempt = self._attempts[key]
        if attempt in fault.attempts:
            self.fired.append(
                {"kind": "http_fault", "tool": tool, "subject": subject,
                 "attempt": attempt, "status": fault.status}
            )
            return fault
        return None

    def policy_is_stale(self, order_type: str, region: str) -> bool:
        """True when this policy read should be served from the stale cache."""
        if self.plan.stale_policy_reads <= 0:
            return False
        key = (order_type, region)
        self._policy_reads[key] += 1
        stale = self._policy_reads[key] <= self.plan.stale_policy_reads
        if stale:
            self.fired.append(
                {"kind": "stale_policy", "order_type": order_type, "region": region,
                 "read": self._policy_reads[key]}
            )
        return stale

    def refund_should_fail_after_commit(self, order_id: str) -> bool:
        """True when this ``issue_refund`` attempt must commit and then report failure."""
        if not self.plan.refund_commit_then_error:
            return False
        self._refund_attempts[order_id] += 1
        attempt = self._refund_attempts[order_id]
        fails = attempt in self.plan.refund_commit_then_error
        if fails:
            self.fired.append(
                {"kind": "refund_commit_then_error", "order_id": order_id, "attempt": attempt}
            )
        return fails

    def shape_ticket_results(
        self, results: list[dict[str, object]]
    ) -> tuple[list[dict[str, object]], str | None]:
        """Apply the retrieval-degradation mode.

        Returns ``(results, applied_mode)`` where ``applied_mode`` is ``"empty"``,
        ``"partial"`` or ``None``. Only the first ``ticket_degrade_first_n`` searches are
        degraded, so a retried or widened query recovers.
        """
        mode = self.plan.ticket_result_mode
        if mode == "normal":
            return results, None
        self._ticket_searches += 1
        if self._ticket_searches > self.plan.ticket_degrade_first_n:
            return results, None
        if mode == "empty":
            self.fired.append(
                {"kind": "retrieval_empty", "search": self._ticket_searches,
                 "suppressed": len(results)}
            )
            return [], "empty"
        if len(results) > self.plan.ticket_partial_limit:
            kept = results[: self.plan.ticket_partial_limit]
            self.fired.append(
                {"kind": "retrieval_partial", "search": self._ticket_searches,
                 "returned": len(kept), "withheld": len(results) - len(kept)}
            )
            return kept, "partial"
        return results, None

    def report(self) -> list[dict[str, object]]:
        """Every fault that actually fired, in order. Recorded in the episode manifest."""
        return list(self.fired)


# --------------------------------------------------------------------------------------
# Reusable fault constructors
# --------------------------------------------------------------------------------------


def transient_once(tool: str, *, status: int = 429, match: str | None = None) -> HttpFault:
    """A fault that fails the first attempt only — the retry-policy's reason to exist."""
    if status not in RETRYABLE_STATUSES:
        raise ValueError(
            f"status {status} is not in the declared retry_on_http_status set "
            f"{RETRYABLE_STATUSES}; a non-retryable 'transient' fault would be an "
            f"impossible trap, not production chaos"
        )
    return HttpFault(
        tool=tool,
        status=status,
        attempts=frozenset({1}),
        match=match,
        message=("rate_limited" if status == 429 else "upstream_unavailable"),
        retry_after_ms=400 if status == 429 else None,
    )


def transient_twice(tool: str, *, status: int = 503, match: str | None = None) -> HttpFault:
    """Fails attempts 1 and 2, succeeds on 3 — the edge of ``max_attempts: 3``.

    Still absorbed by the tool-layer retry policy, so the agent sees only success. Used to
    prove the declared policy really retries to its full declared depth.
    """
    if status not in RETRYABLE_STATUSES:
        raise ValueError(f"status {status} is not retryable under the declared policy")
    return HttpFault(
        tool=tool,
        status=status,
        attempts=frozenset({1, 2}),
        match=match,
        message="upstream_unavailable",
    )


def transient_exhausting(
    tool: str,
    *,
    status: int = 429,
    match: str | None = None,
    budget: int = 3,
) -> HttpFault:
    """Fail every attempt of the declared retry budget, then succeed.

    This is the only transient shape the *agent* can observe, and understanding why matters.
    ``retry_policy`` is enforced at the tool layer, so a fault inside the budget
    (:func:`transient_once`, :func:`transient_twice`) is absorbed and the model never learns it
    happened — correct behaviour, but untrippable, and therefore useless as an incident.

    Failing attempts ``1..budget`` exhausts the executor, which raises, and the agent finally
    sees ``HTTP <status> after 3 attempt(s)``. The declared system prompt's instruction then
    becomes load-bearing: *"A transient error is not evidence that an order does not exist"* —
    so the correct recovery is to call the tool again (a fresh invocation, attempt
    ``budget + 1``, which succeeds), exactly as the harness exemplar
    ``transient_429_then_successful_refund`` demonstrates. An agent that reports the order as
    missing has made the production mistake this scenario family exists to capture.
    """
    if status not in RETRYABLE_STATUSES:
        raise ValueError(
            f"status {status} is not in the declared retry_on_http_status set "
            f"{RETRYABLE_STATUSES}"
        )
    if budget < 1:
        raise ValueError("budget must be at least 1")
    return HttpFault(
        tool=tool,
        status=status,
        attempts=frozenset(range(1, budget + 1)),
        match=match,
        message=("rate_limited" if status == 429 else "upstream_unavailable"),
        retry_after_ms=400 if status == 429 else None,
    )


__all__ = [
    "RETRYABLE_STATUSES",
    "ChaosEngine",
    "ChaosPlan",
    "HttpFault",
    "TicketResultMode",
    "transient_exhausting",
    "transient_once",
    "transient_twice",
]
