"""Neatlogs instrumentation plumbing and *loud* delivery verification (invariant 4).

SPEC.md §3 invariant 4 plus the corrections in ``docs/PREFLIGHT.md`` §6 define the rules this
module enforces:

* ``capture_logs=True``, and ``neatlogs.log()`` only inside an active span — outside one it is
  dropped **silently** (PREFLIGHT §6.2, reproduced). :func:`log` therefore refuses to log when
  no span is active instead of pretending to succeed.
* ``@neatlogs.span`` goes closest to ``def`` when stacked with a tool decorator.
* ``flush()`` and ``shutdown()`` on process exit — but ``flush()`` returns ``True`` even when
  delivery failed (PREFLIGHT §6.3, reproduced here against the ``nlw_`` key: HTTP 401 on
  ``/v1/traces`` with ``flush() == True`` and ``span_export_failures == 2``). So delivery is
  asserted on ``get_delivery_diagnostics()`` and then **confirmed by reading the trace back**
  over MCP. A trace the runner believes it sent but cannot retrieve raises
  :class:`TraceDeliveryError`.

Span kinds: what this workload uses, and why
--------------------------------------------
SPEC.md §9.7 (authoritative) permits seven ``kind`` values — ``WORKFLOW``, ``AGENT``,
``CHAIN``, ``TOOL``, ``RETRIEVER``, ``EMBEDDING``, ``MCP_TOOL`` — and states that ``LLM`` and
``GUARDRAIL`` are not valid. This workload uses only kinds from that list. In particular the
pre-tool validator gate is a ``CHAIN`` span ("generic sequential steps/processing"), **not** a
``GUARDRAIL`` one.

That choice is deliberate even though ``GUARDRAIL`` is, measured against the installed SDK,
actually accepted. On ``neatlogs`` 1.4.32 the runtime validator admits **twelve** kinds::

    ValueError: Invalid span kind: LLM. Must be one of {'RERANKER', 'GUARDRAIL', 'TOOL',
    'RETRIEVER', 'WORKFLOW', 'VECTOR_STORE', 'MCP_TOOL', 'MEMORY', 'CHAIN', 'AGENT',
    'EMBEDDING', 'EVALUATOR'}

and a probe trace emitting one span of each of the twelve exported with
``span_export_failures == 0`` and read back over MCP ``get_trace_context`` with all twelve
spans present and ``verification_ready: true``. So ``LLM`` is genuinely rejected (§9.7 is right
about that) but the ``GUARDRAIL`` half of the claim does not hold at runtime; the seven-value
list is the decorator's *docstring*, not its validated set.

This workload still stays inside the seven, because these traces are the project's primary
data and §9.8 says Agent 2's span normalizer models exactly the ``type`` values the seven
produce (``workflow``, ``tool_call``, ``retriever``, ``log``). Emitting a span type the
normalizer was not written against would break the consumer to make a point. The discrepancy
is reported upstream rather than acted on unilaterally.

:data:`SPAN_KINDS` is cross-checked against the SDK's own accepted set at import time, so a
kind this module uses can never silently become invalid, and
``tests/ops_sql_agent/test_instrumentation.py`` pins both halves of the finding.

Because ``LLM`` is not a valid kind, LLM calls are traced the only supported way: by handing
the provider SDK client to :func:`wrap_llm_client` (``neatlogs.wrap``). §9.7 confirms such
calls surface as ``llm_calls`` plus LLM-typed auto-instrumentation spans.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

WORKFLOW_BASE: Final[str] = "nl2vf_ops_sql_agent"
"""Stable, greppable workflow-name stem so Agent 2's extractor can mine traces by workflow."""

WORKFLOW_NAME: Final[str] = WORKFLOW_BASE
"""The unsuffixed (corpus v1) namespace. Retained for reading the legacy corpus only."""

DEFAULT_CORPUS: Final[str] = "v3"
"""The current corpus generation.

Corpus v1 (the unsuffixed namespace) is **quarantined**: 31 of its 55 traces predate the
observable-clock fix, so `evaluated_as_of` is absent from the policy read and the
refund-window arithmetic those tasks turn on is not computable from tool output. The cut is
clean in time but mid-namespace, so the namespace as a whole cannot be selected safely.

Re-emission therefore goes to a *new* namespace rather than adding to the old one. Nothing is
deleted from Neatlogs; v1 simply stops being selected.

Corpus **v2** is quarantined in turn, for three reasons that each independently rule it out:

* its `evaluated_as_of` fix was scoped to `lookup_refund_policy`, so a trace that never read
  the policy -- a failure mode v3 deliberately produces -- carries no observable instant at
  all, and its refund-window reasoning is not gradeable;
* its `episode_id` was ``ops_sql_agent:<scenario_name>:seed<n>`` and its root span logged
  `scenario=`, `role=` and `family=`, so every v2 trace names its own failure mode and its
  chaos/control arm. Those traces are the source of SPEC.md §8's *public* receipts, and a
  published receipt cannot be recalled;
* its five emission seeds are retired (see `prescreen.RETIRED_SEEDS`): prior evaluation on them
  is how the saturation verdicts are known, so reusing them would smuggle that knowledge into
  the evaluation set.

v3 fixes all three: the clock is on every read tool, ids and span payloads are opaque, and the
emission seeds are a fresh block held disjoint from the pilot seeds used for calibration.
"""


def workflow_name_for(corpus: str | None) -> str:
    """The workflow name for a corpus generation. ``None`` selects the legacy v1 namespace."""
    if corpus is None or not corpus.strip():
        return WORKFLOW_BASE
    suffix = corpus.strip()
    if not suffix.replace("_", "").isalnum():
        raise ValueError(
            f"corpus id {corpus!r} must be alphanumeric (plus underscores) so the workflow "
            f"name stays greppable"
        )
    return f"{WORKFLOW_BASE}_{suffix}"

INGEST_KEY_ENV: Final[str] = "NEATLOGS_PROJECT_AUTH_KEY"
"""The only credential accepted by the ingest surface (``docs/PREFLIGHT.md`` §8.5)."""


class SpanKinds:
    """The span kinds this workload uses. All are inside SPEC.md §9.7's authoritative seven."""

    WORKFLOW: Final[str] = "WORKFLOW"
    AGENT: Final[str] = "AGENT"
    CHAIN: Final[str] = "CHAIN"
    TOOL: Final[str] = "TOOL"
    RETRIEVER: Final[str] = "RETRIEVER"

    VALIDATOR_GATE: Final[str] = CHAIN
    """The pre-tool validator gate. ``CHAIN``, not ``GUARDRAIL`` — see the module docstring."""


SPEC_PERMITTED_SPAN_KINDS: Final[frozenset[str]] = frozenset(
    {"WORKFLOW", "AGENT", "CHAIN", "TOOL", "RETRIEVER", "EMBEDDING", "MCP_TOOL"}
)
"""The seven kinds SPEC.md §9.7 permits. This workload never emits anything outside this set."""

SPAN_KINDS: Final[frozenset[str]] = frozenset(
    {
        SpanKinds.WORKFLOW,
        SpanKinds.AGENT,
        SpanKinds.CHAIN,
        SpanKinds.TOOL,
        SpanKinds.RETRIEVER,
    }
)

#: Caps how many Neatlogs MCP calls may be in flight across the whole process.
#:
#: The provider inference endpoint does **not** throttle -- measured flat per-episode latency
#: to at least 24 concurrent. The MCP readback endpoint is a different service and it does: an
#: 8-worker emission exhausted all six readback polls against ``HTTP 429 Too Many Requests``
#: and aborted. Since inference costs ~9.3s per episode and a readback costs ~2s, serialising
#: *only* the readback leaves emission comfortably parallel while staying inside the rate
#: limit -- the alternative, reducing worker count, would throttle the expensive half to
#: protect the cheap one.
_MCP_GATE: Final[threading.Semaphore] = threading.Semaphore(1)

CLOCK_FIELD: Final[str] = "evaluated_as_of"

#: Every read tool whose response carries :data:`CLOCK_FIELD`.
#:
#: Was ``lookup_refund_policy`` alone, which made the observation check inconsistent with the
#: world once ``get_order`` and ``search_tickets`` began reporting the instant too. The
#: consequence was not cosmetic: a trace whose failure *is* the absent policy read would be
#: recorded ``clock_observable=False`` while the instant sat in its ``get_order`` response, and
#: a control in that position would be re-run by the clock gate -- spending trace budget to fix
#: a problem that no longer existed.
CLOCK_BEARING_READ_TOOLS: Final[frozenset[str]] = frozenset(
    {"get_order", "lookup_refund_policy", "search_tickets"}
)
"""The field a read tool must expose so an order's age against its window is computable."""

REJECTED_SPAN_KINDS: Final[frozenset[str]] = frozenset({"LLM"})
"""Kinds the SDK genuinely rejects. ``LLM`` calls are traced via ``neatlogs.wrap`` instead."""


class ClockNotObservableError(RuntimeError):
    """The clock requirement failed in a way that is *not* about agent behaviour.

    Raised for the three things that are genuinely faults:

    * the **world** does not expose ``evaluated_as_of`` through a read tool (offline
      pre-flight, before any spend);
    * a **control** episode never observed it, which makes the control flaky rather than
      interesting;
    * a **scenario pair** exposes it in neither half, so Tier 2 synthesis has no source for
      the instant.

    It is deliberately **not** raised when a single chaos episode lacks the field. Whether the
    agent read the policy is the behaviour under study: three chaos scenarios
    (``transient_429_exhausts_retry_budget``,
    ``transient_503_exhausts_budget_policy_read``, ``empty_ticket_search_over_refusal``) fail
    precisely *by* never obtaining a policy read, and in the second of those the failing read
    is the injected chaos itself. Gating on it and retrying would have kept only the episodes
    where the agent recovered — selecting on the agent's decisions while calling it a delivery
    check, and deleting a quarter of the failure corpus.
    """


class TraceDeliveryError(RuntimeError):
    """A trace was reported flushed but delivery could not be confirmed.

    This is the invariant-4 tripwire. It is raised when ``get_delivery_diagnostics()`` reports
    export failures, or when a trace id the runner emitted cannot be read back over MCP.
    """


# --------------------------------------------------------------------------------------
# SDK access
# --------------------------------------------------------------------------------------


def _import_neatlogs() -> Any:
    try:
        import neatlogs
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency is declared
        raise RuntimeError(
            "the `neatlogs` package is required for instrumentation; install the project's "
            "dependencies (`uv sync`)"
        ) from exc
    return neatlogs


def sdk_accepted_span_kinds() -> frozenset[str] | None:
    """The kind set the installed SDK's validator actually accepts, discovered by probing.

    Returns ``None`` when the SDK does not surface a parseable set, so callers degrade to
    trusting :data:`SPAN_KINDS` rather than failing on an SDK internals change.
    """
    neatlogs = _import_neatlogs()
    try:
        neatlogs.span(kind="__nl2vf_probe_invalid_kind__")
    except ValueError as exc:
        message = str(exc)
        if "{" in message and "}" in message:
            inner = message[message.index("{") + 1 : message.rindex("}")]
            kinds = {part.strip().strip("'\"") for part in inner.split(",")}
            return frozenset(kind for kind in kinds if kind)
    except Exception:  # noqa: BLE001 - probing an internal validator; never fatal
        return None
    return None


def _assert_span_kinds_supported() -> None:
    """Fail at import time if a kind this module uses is not accepted by the SDK or the spec."""
    outside_spec = sorted(SPAN_KINDS - SPEC_PERMITTED_SPAN_KINDS)
    if outside_spec:
        raise RuntimeError(
            f"workloads.ops_sql_agent would emit span kinds outside SPEC.md §9.7's permitted "
            f"seven: {outside_spec}. Permitted: {sorted(SPEC_PERMITTED_SPAN_KINDS)}."
        )
    accepted = sdk_accepted_span_kinds()
    if accepted is None:
        return
    unsupported = sorted(SPAN_KINDS - accepted)
    if unsupported:
        raise RuntimeError(
            f"workloads.ops_sql_agent uses span kinds the installed neatlogs SDK rejects: "
            f"{unsupported}. SDK accepts: {sorted(accepted)}. Invariant 4 requires only "
            f"kinds the SDK actually accepts."
        )


def span(kind: str, name: str | None = None, **kwargs: Any) -> Callable[..., Any]:
    """``neatlogs.span`` with a guard against kinds the SDK does not accept.

    Used exactly like ``@neatlogs.span(...)``, and must be placed closest to ``def`` when
    stacked with a tool decorator (invariant 4).
    """
    if kind in REJECTED_SPAN_KINDS:
        raise ValueError(
            f"span kind {kind!r} is rejected by the neatlogs SDK; "
            f"LLM calls are traced with neatlogs.wrap(), see wrap_llm_client()"
        )
    neatlogs = _import_neatlogs()
    return neatlogs.span(kind=kind, name=name, **kwargs)


def log(message: str, /, level: str = "info", **data: Any) -> bool:
    """``neatlogs.log`` that refuses to log outside an active span.

    PREFLIGHT §6.2 confirmed that a log emitted outside a span is dropped with no diagnostic
    and no counter increment. Returning ``False`` makes that visible to the caller instead of
    looking like a successful log.
    """
    neatlogs = _import_neatlogs()
    if neatlogs.current_trace_id() is None:
        return False
    neatlogs.log(message, level=level, **data)
    return True


def current_trace_id() -> str | None:
    """The active Neatlogs trace id, or ``None`` outside a span."""
    return _import_neatlogs().current_trace_id()


def wrap_llm_client(client: Any, **workflow_attributes: Any) -> Any:
    """Instrument a provider SDK client with ``neatlogs.wrap`` (invariant 4).

    This is how LLM calls get traced: ``kind="LLM"`` is rejected by the SDK, so there is no
    decorator path for them.
    """
    return _import_neatlogs().wrap(client, **workflow_attributes)


# --------------------------------------------------------------------------------------
# .env loading
# --------------------------------------------------------------------------------------


def load_dotenv(path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load ``KEY=VALUE`` pairs from a gitignored ``.env`` into ``os.environ``.

    Deliberately tiny and dependency-free. Credentials live only in ``.env`` (gitignored) or
    the process environment; nothing in this repository ever contains one.
    """
    target = Path(path) if path is not None else _find_dotenv()
    if target is None or not target.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if not key:
            continue
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def _find_dotenv() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / ".env"
        if candidate.is_file():
            return candidate
        if (parent / ".git").exists():
            break
    return None


# --------------------------------------------------------------------------------------
# Session lifecycle
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class TraceDelivery:
    """The verification record for one emitted trace."""

    trace_id: str
    span_export_failures: int
    log_export_failures: int
    retrievable: bool
    span_count: int | None = None
    verification_ready: bool | None = None
    span_tree_complete: bool | None = None
    span_payload_complete: bool | None = None
    verified_over: str | None = None
    note: str | None = None

    clock_observable: bool | None = None
    """Did a read tool in this trace expose ``evaluated_as_of``? ``None`` = not checked."""

    clock_evidence: str | None = None
    """Which span proved it, or why no span did."""

    def ok(self) -> bool:
        return (
            self.span_export_failures == 0 and self.log_export_failures == 0 and self.retrievable
        )

    def as_manifest_payload(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_export_failures": self.span_export_failures,
            "log_export_failures": self.log_export_failures,
            "retrievable": self.retrievable,
            "span_count": self.span_count,
            "verification_ready": self.verification_ready,
            "span_tree_complete": self.span_tree_complete,
            "span_payload_complete": self.span_payload_complete,
            "verified_over": self.verified_over,
            "note": self.note,
            "clock_observable": self.clock_observable,
            "clock_evidence": self.clock_evidence,
        }


@dataclass(slots=True)
class NeatlogsSession:
    """Owns ``neatlogs.init`` / ``flush`` / ``shutdown`` and verifies delivery loudly.

    When ``enabled`` is ``False`` (no credential, or ``--no-trace``) the session is inert: the
    workload still runs and still creates spans locally, but nothing is exported and no
    delivery claim is made. It never *pretends* a trace was delivered.
    """

    api_key: str | None = None
    workflow_name: str = WORKFLOW_NAME
    environment: str | None = None
    tags: tuple[str, ...] = ()
    debug: bool = False
    verify_readback: bool = True
    enabled: bool = True
    readback_attempts: int = 9
    """Bounded polls for trace finalization. Ingest is eventually consistent (see below).

    Raised from 6 because concurrent emission deepens the exporter queue: at 8 workers a trace
    was still ``not_found`` after the 42s six-poll budget, which is ingest lag rather than loss.
    Nine linear polls give ~90s. The budget is deliberately bounded and still fails loudly --
    the point is never to *assume* delivery, not to wait forever.
    """

    readback_backoff_seconds: float = 2.0
    """Base backoff between readback polls: 2s, 4s, 6s, ... — about 42s of budget at 6."""

    readback_throttle_backoff_seconds: float = 5.0
    """Base backoff after an HTTP 429, grown **exponentially** rather than linearly.

    A rate limit is not eventual consistency and does not want the same curve: linear 2s/4s/6s
    polling against a throttled endpoint spends the whole budget still being refused, which is
    exactly how an 8-worker emission died. 5s/10s/20s/40s/80s backs off fast enough to let the
    window clear.
    """

    readback_sleeper: Callable[[float], None] = time.sleep
    """Test seam, so the polling path is covered without the suite waiting."""

    diagnostics_hook: Callable[[], dict[str, int]] | None = None
    """Test seam: supplies the delivery counters instead of calling the SDK.

    Mirrors the injected ``sleeper`` used by the retry executor — it lets the suite assert the
    loud-failure paths (export failures, queue drops, incomplete readback) without a network
    call, so those branches are covered rather than taken on trust.
    """

    deliveries: list[TraceDelivery] = field(default_factory=list)
    _started: bool = field(default=False, init=False)
    _reader_local: Any = field(default_factory=threading.local, init=False)
    """Per-thread MCP reader storage. **Not** a single shared reader.

    One reader shared across threads is a real bug, and a nasty one: concurrent
    ``get_trace_context`` calls interleave on the same HTTP session and a request can be
    answered with another thread's trace. Measured directly -- four traced episodes at four
    workers produced ``MCP get_trace_context returned trace 'a69b959b...' when asked for
    '6a01b910...'``. The identity check caught it rather than silently attributing one
    episode's spans to another episode's manifest row, which is exactly the failure that check
    exists for; without it the corpus would have been quietly cross-wired.

    Giving each thread its own reader makes traced emission safely concurrent, which turns a
    ~108-minute sequential emission into a ~15-minute one.
    """

    @property
    def _reader(self) -> Any:
        """This thread's MCP reader, created on first use."""
        reader = getattr(self._reader_local, "reader", None)
        if reader is None:
            from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPReader

            reader = NeatlogsMCPReader()
            self._reader_local.reader = reader
        return reader

    def __post_init__(self) -> None:
        if self.api_key is None:
            load_dotenv()
            self.api_key = os.environ.get(INGEST_KEY_ENV) or None
        if not self.api_key:
            self.enabled = False

    @property
    def active(self) -> bool:
        return self.enabled and self._started

    def start(self) -> NeatlogsSession:
        """Initialise the SDK. A no-op when disabled."""
        if not self.enabled or self._started:
            return self
        neatlogs = _import_neatlogs()
        neatlogs.init(
            api_key=self.api_key,
            workflow_name=self.workflow_name,
            capture_logs=True,
            tags=list(self.tags),
            debug=self.debug,
            environment=self.environment,
            register_shutdown_handlers=True,
        )
        self._started = True
        return self

    def flush(self, *, timeout_millis: int = 30_000) -> dict[str, int]:
        """Flush, then return the delivery diagnostics counters.

        The boolean ``flush()`` returns is deliberately discarded: PREFLIGHT §6.3 proved it is
        ``True`` even when every batch was rejected with a 401.
        """
        if self.diagnostics_hook is not None:
            return self.diagnostics_hook()
        if not self.active:
            return {"span_export_failures": 0, "log_export_failures": 0}
        neatlogs = _import_neatlogs()
        neatlogs.flush(timeout_millis=timeout_millis)
        diagnostics = neatlogs.get_delivery_diagnostics() or {}
        return {
            "span_export_failures": int(diagnostics.get("span_export_failures", 0)),
            "log_export_failures": int(diagnostics.get("log_export_failures", 0)),
            "span_queue_drops": int(diagnostics.get("span_queue_drops", 0)),
            "log_queue_drops": int(diagnostics.get("log_queue_drops", 0)),
        }

    def verify_delivery(self, trace_id: str | None) -> TraceDelivery:
        """Flush and confirm ``trace_id`` is really retrievable. Raises on failure.

        Two independent checks, because neither alone is sufficient:

        1. ``get_delivery_diagnostics()`` must report zero export failures and zero queue
           drops — this catches rejected batches that ``flush()`` hides.
        2. ``get_trace_context`` over MCP must return the trace — this catches everything
           else, including a trace accepted by the socket but never finalised.
        """
        if not self.active:
            return TraceDelivery(
                trace_id=trace_id or "",
                span_export_failures=0,
                log_export_failures=0,
                retrievable=False,
                note="tracing disabled; no delivery claimed",
            )

        if not trace_id:
            raise TraceDeliveryError(
                "tracing is enabled but the episode produced no Neatlogs trace id. "
                "neatlogs.current_trace_id() returns None outside an active span — the "
                "episode root span did not open."
            )

        counters = self.flush()
        failures = counters["span_export_failures"] + counters["log_export_failures"]
        drops = counters.get("span_queue_drops", 0) + counters.get("log_queue_drops", 0)
        if failures or drops:
            delivery = TraceDelivery(
                trace_id=trace_id,
                span_export_failures=counters["span_export_failures"],
                log_export_failures=counters["log_export_failures"],
                retrievable=False,
                note="export failures reported by get_delivery_diagnostics()",
            )
            self.deliveries.append(delivery)
            raise TraceDeliveryError(
                f"trace {trace_id} was not delivered: span_export_failures="
                f"{counters['span_export_failures']}, log_export_failures="
                f"{counters['log_export_failures']}, queue_drops={drops}. "
                f"flush() returning True does not mean the spans were accepted "
                f"(docs/PREFLIGHT.md §6.3)."
            )

        delivery = TraceDelivery(
            trace_id=trace_id,
            span_export_failures=0,
            log_export_failures=0,
            retrievable=not self.verify_readback,
            note=None if self.verify_readback else "readback verification disabled",
        )
        if self.verify_readback:
            self._confirm_retrievable(delivery)
        self.deliveries.append(delivery)
        return delivery

    def _confirm_retrievable(self, delivery: TraceDelivery) -> None:
        from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError

        reader = self._reader
        if not reader.configured:
            raise TraceDeliveryError(
                f"trace {delivery.trace_id} cannot be verified: "
                f"{INGEST_KEY_ENV} is set for ingest but no MCP credential is available for "
                f"readback. The same project auth key serves both surfaces; set it in .env, "
                f"or pass --no-verify-readback to accept diagnostics-only verification."
            )
        # Ingest is eventually consistent: a trace is addressable before the backend has
        # finalized its span tree, and reads back as `span_count: 0` in that window. Measured
        # at roughly a few seconds. So poll for finalization within a bounded budget, and fail
        # loudly when it expires — the point is to never *assume* delivery, not to be patient
        # forever. A zero-span trace after the budget is a genuine failure, not a slow one.
        context: dict[str, Any] = {}
        deadline_attempts = max(1, self.readback_attempts)
        for attempt in range(1, deadline_attempts + 1):
            try:
                with _MCP_GATE:
                    context = reader.get_trace_context(delivery.trace_id)
            except NeatlogsMCPError as exc:
                if attempt == deadline_attempts:
                    raise TraceDeliveryError(
                        f"trace {delivery.trace_id} reported zero export failures but could "
                        f"not be read back over MCP after {attempt} attempt(s): {exc}"
                    ) from exc
                throttled = "429" in str(exc)
                self.readback_sleeper(
                    self.readback_throttle_backoff_seconds * (2 ** (attempt - 1))
                    if throttled
                    else self.readback_backoff_seconds * attempt
                )
                continue

            returned_id = str(context.get("trace_id") or "")
            if returned_id and returned_id != delivery.trace_id:
                raise TraceDeliveryError(
                    f"MCP get_trace_context returned trace {returned_id!r} when asked for "
                    f"{delivery.trace_id!r}"
                )
            if int(context.get("span_count") or 0) > 0 and context.get("span_tree_complete"):
                break
            if attempt < deadline_attempts:
                self.readback_sleeper(self.readback_backoff_seconds * attempt)

        span_count = context.get("span_count")
        delivery.span_count = int(span_count) if isinstance(span_count, int) else None
        delivery.verification_ready = bool(context.get("verification_ready"))
        delivery.span_tree_complete = bool(context.get("span_tree_complete"))
        delivery.span_payload_complete = bool(context.get("span_payload_complete"))
        delivery.verified_over = "mcp:get_trace_context"
        delivery.retrievable = True
        if not delivery.span_count:
            raise TraceDeliveryError(
                f"trace {delivery.trace_id} is addressable but still contains no spans after "
                f"{deadline_attempts} readback attempt(s) (span_count={span_count!r}); the "
                f"episode's instrumentation produced nothing that survived ingest"
            )
        # SPEC.md §9.8/§9.18: a truncated span tree reads back fine but compiles wrong, so
        # completeness is part of delivery, not a separate nicety.
        if not delivery.span_tree_complete or not delivery.span_payload_complete:
            raise TraceDeliveryError(
                f"trace {delivery.trace_id} read back incomplete: "
                f"span_tree_complete={delivery.span_tree_complete}, "
                f"span_payload_complete={delivery.span_payload_complete}. "
                f"Compiling a truncated span tree would silently corrupt the taskset "
                f"(SPEC.md §9.8)."
            )

    def observe_clock(self, delivery: TraceDelivery) -> TraceDelivery:
        """Record whether this trace exposes ``evaluated_as_of`` to a read tool.

        **Observational, not a gate.** Sets ``clock_observable`` / ``clock_evidence`` on
        ``delivery`` and returns it; a ``False`` result is a legitimate, recordable episode,
        because whether the agent read the policy is the behaviour under study (see
        :class:`ClockNotObservableError`).

        Checked against the trace **as the extractor reads it** — a paginated
        ``get_trace_context`` span scan — not against local state. Local state would prove only
        that this process computed the value; the corpus requirement is that the value survived
        ingest and is visible downstream, which is a different claim.

        Raises :class:`ClockNotObservableError` only when the check itself cannot run (no
        credential, unreadable trace). "I could not tell" must stay loud; "the agent did not
        do it" must not.
        """
        if not self.active or not delivery.trace_id:
            delivery.clock_observable = None
            delivery.clock_evidence = "tracing disabled; nothing to check"
            return delivery

        from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError

        if not self._reader.configured:
            raise ClockNotObservableError(
                f"trace {delivery.trace_id} cannot be checked for an observable clock: no MCP "
                f"credential. Set {INGEST_KEY_ENV} in .env."
            )
        # A rate limit is not an unrunnable check, and the difference matters here.
        #
        # `ClockNotObservableError` means "I could not tell", which is deliberately fatal: a
        # check that silently degrades to False would record an agent finding where there was
        # an infrastructure problem. But a 429 is transient, and treating it as unrunnable
        # aborted a 450-episode emission at 44 rows. So the scan retries on a transient MCP
        # error with the same exponential curve the readback uses, and only a genuinely
        # exhausted budget is loud.
        spans: list[dict[str, Any]] | None = None
        last_error: NeatlogsMCPError | None = None
        scan_attempts = max(1, self.readback_attempts)
        for attempt in range(1, scan_attempts + 1):
            try:
                with _MCP_GATE:
                    spans = self._reader.iter_all_spans(delivery.trace_id)
                break
            except NeatlogsMCPError as exc:
                last_error = exc
                if attempt == scan_attempts:
                    break
                throttled = "429" in str(exc)
                self.readback_sleeper(
                    self.readback_throttle_backoff_seconds * (2 ** (attempt - 1))
                    if throttled
                    else self.readback_backoff_seconds * attempt
                )
        if spans is None:
            raise ClockNotObservableError(
                f"could not scan spans of trace {delivery.trace_id} in {scan_attempts} "
                f"attempt(s): {last_error}"
            ) from last_error

        read_spans = [
            span
            for span in spans
            if span.get("name") in CLOCK_BEARING_READ_TOOLS
            and span.get("type") == "tool_call"
        ]
        for span in read_spans:
            if CLOCK_FIELD in str(span.get("output_value") or ""):
                delivery.clock_observable = True
                delivery.clock_evidence = (
                    f"{span.get('name')} span {span.get('span_id')} output carries "
                    f"{CLOCK_FIELD}"
                )
                return delivery

        delivery.clock_observable = False
        if not read_spans:
            delivery.clock_evidence = (
                f"no successful span for any of {sorted(CLOCK_BEARING_READ_TOOLS)} in the "
                f"trace, so the agent never observed the evaluation instant in this episode"
            )
        else:
            delivery.clock_evidence = (
                f"{len(read_spans)} read-tool span(s) present "
                f"({sorted({str(s.get('name')) for s in read_spans})}) but none carried "
                f"{CLOCK_FIELD}"
            )
        return delivery

    def shutdown(self, *, timeout_millis: int = 30_000) -> None:
        """Flush and shut the SDK down. Safe to call more than once."""
        if not self.active:
            return
        neatlogs = _import_neatlogs()
        neatlogs.flush(timeout_millis=timeout_millis)
        neatlogs.shutdown(timeout_millis=timeout_millis)
        self._started = False

    def __enter__(self) -> NeatlogsSession:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()


_assert_span_kinds_supported()


__all__ = [
    "CLOCK_BEARING_READ_TOOLS",
    "CLOCK_FIELD",
    "DEFAULT_CORPUS",
    "INGEST_KEY_ENV",
    "REJECTED_SPAN_KINDS",
    "SPAN_KINDS",
    "SPEC_PERMITTED_SPAN_KINDS",
    "WORKFLOW_BASE",
    "WORKFLOW_NAME",
    "ClockNotObservableError",
    "NeatlogsSession",
    "SpanKinds",
    "TraceDelivery",
    "TraceDeliveryError",
    "current_trace_id",
    "load_dotenv",
    "log",
    "sdk_accepted_span_kinds",
    "span",
    "workflow_name_for",
    "wrap_llm_client",
]
