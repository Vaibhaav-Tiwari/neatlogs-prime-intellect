"""Neatlogs instrumentation, and the delivery verification that makes it trustworthy.

Three traps this module exists to defend against, all measured on this box rather than
assumed (see ``docs/PREFLIGHT.md`` §6):

1. ``flush()`` returns ``True`` even when every span was rejected. With a credential the
   ingest endpoint refuses, ``flush() == True`` while
   ``get_delivery_diagnostics()["span_export_failures"] == 3``. So we assert on the
   diagnostics counters, and then *read the trace back* -- a trace we cannot retrieve was
   not recorded, whatever the SDK says.
2. ``neatlogs.log()`` outside an active span is **silently** dropped, with
   ``log_queue_drops`` still ``0``. :meth:`NeatlogsEmitter.log` therefore refuses to log
   when there is no active span instead of dropping the message.
3. ``neatlogs.init(instrumentations=["claude_agent_sdk"])`` patches
   ``claude_agent_sdk.query`` at module level. If that module was already imported and
   ``query`` bound to a local name, the patch misses and the run produces **zero spans**
   with no error at all. :func:`init_tracing` fails loudly on that ordering.

Emittable span kinds come from :data:`nl2vf.contracts.DECORATOR_ACCEPTED_KINDS` (twelve of
the fifteen receivable kinds). ``LLM`` is the one kind ``@neatlogs.span(kind=...)`` cannot
be given -- real ``llm`` spans are produced by auto-instrumentation.
:data:`VALID_SPAN_KINDS` enforces that at the emit boundary.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from nl2vf.contracts import DECORATOR_ACCEPTED_KINDS

WORKFLOW_NAME = "nl2vf_organic_code_agent"
"""Stable workflow name so the extractor can find these traces and mine matched controls."""

# Mirrors nl2vf.contracts.WorkloadId.ORGANIC_CODE_AGENT. Asserted in tests once PR #1 lands.
WORKLOAD_ID = "organic_code_agent"

VALID_SPAN_KINDS = frozenset(k.value for k in DECORATOR_ACCEPTED_KINDS)
"""The kinds ``@neatlogs.span(kind=...)`` accepts, from the shared contract.

Derived from :data:`nl2vf.contracts.DECORATOR_ACCEPTED_KINDS` rather than restated, so
this cannot drift from the project's table. **Twelve** kinds, not seven: an earlier
version of this module hard-coded seven, because that is what the SDK decorator's
*docstring* lists -- its ``valid_kinds`` set in
``neatlogs/decorators/orchestration.py:311-324`` actually accepts twelve, and
``GUARDRAIL`` is among them. That error of mine is retracted in SPEC.md §9.7/§9.21.
``LLM`` remains the one kind that cannot be passed: LLM spans come from
auto-instrumentation.
"""

NEATLOGS_MCP_URL = "https://ingest.neatlogs.com/mcp"
SESSION_RESET_STATUSES = frozenset({400, 404})
"""Statuses that mean "re-establish the MCP session and retry", not "the trace is gone".

A missing trace is reported in the payload (a 200 whose ``trace_id`` is null), never as an
HTTP status, so a 4xx here is always about the session or the request envelope.
"""

MIN_EPISODE_SPANS = 3
"""An episode trace must have at least the workflow root, the agent span and one child."""


class TracingError(RuntimeError):
    """Instrumentation is not in a state where we can trust what it records."""


class TraceNotRetrievableError(TracingError):
    """We believe we recorded an episode, but the trace cannot be read back.

    Raised loudly and never downgraded to a warning: a trace that Subsystem B cannot
    retrieve is, for every downstream purpose, a trace that does not exist.
    """


class TraceVerificationInconclusive(TracingError):
    """The *reader* failed, so the trace's status is unknown -- not known to be bad.

    Measured: the MCP endpoint returned ``429 Too Many Requests`` while reading an episode
    back, and the trace turned out to be perfectly complete (23 spans,
    ``span_tree_complete=true``) when read again later. Reporting that as "not retrievable"
    is a false negative -- the exact mirror of the ``flush()``-says-OK trap this module
    exists to catch. Both directions are wrong answers, so a reader-side failure is kept
    distinct from a verdict about the trace.
    """


class SpanEmitter(Protocol):
    """Span emission surface. Implemented for real by Neatlogs, in memory by the tests."""

    def span(
        self,
        kind: str,
        name: str,
        fn: Callable[..., Any],
        *,
        inputs: dict[str, Any] | None = None,
        **span_kwargs: Any,
    ) -> Any: ...

    def log(self, template: str, /, level: str = "info", **data: Any) -> None: ...

    def current_trace_id(self) -> str | None: ...


def _check_kind(kind: str) -> str:
    if kind not in VALID_SPAN_KINDS:
        raise TracingError(
            f"{kind!r} is not a valid neatlogs span kind; "
            f"valid kinds are {sorted(VALID_SPAN_KINDS)}. "
            f"(LLM spans come from auto-instrumentation, not from a kind you can pass.)"
        )
    return kind


def init_tracing(
    api_key: str,
    *,
    workflow_name: str = WORKFLOW_NAME,
    instrument_claude_agent_sdk: bool = True,
    debug: bool = False,
) -> None:
    """Initialise Neatlogs. **Call before importing ``claude_agent_sdk``.**

    ``capture_logs=True`` per SPEC.md §3 invariant 4.
    """
    if instrument_claude_agent_sdk and "claude_agent_sdk" in sys.modules:
        raise TracingError(
            "claude_agent_sdk was imported before init_tracing(). The Neatlogs "
            "instrumentation patches claude_agent_sdk.query at module level, so a "
            "pre-existing import silently produces ZERO spans. Call init_tracing() first."
        )
    if not api_key:
        raise TracingError(
            "no Neatlogs ingest key. Set NEATLOGS_PROJECT_AUTH_KEY in a gitignored .env. "
            "Note the nlw_ 'ingest key' is rejected by ingest (401) -- see PREFLIGHT §8.5."
        )

    import neatlogs

    neatlogs.init(
        api_key=api_key,
        workflow_name=workflow_name,
        capture_logs=True,
        instrumentations=["claude_agent_sdk"] if instrument_claude_agent_sdk else None,
        debug=debug,
    )


class NeatlogsEmitter:
    """Emits real Neatlogs spans."""

    def span(
        self,
        kind: str,
        name: str,
        fn: Callable[..., Any],
        *,
        inputs: dict[str, Any] | None = None,
        **span_kwargs: Any,
    ) -> Any:
        """Run ``fn(**inputs)`` inside a span of ``kind``.

        ``neatlogs.span`` is a decorator, not a context manager, so a dynamic span tree is
        built by nesting *calls*: the span lives exactly as long as ``fn`` runs, which is
        why the durations recorded for our own spans are real wall-clock.
        """
        import neatlogs

        # @neatlogs.span sits closest to `def` (SPEC.md §3 invariant 4): it is the only
        # decorator applied here, and it is applied directly to the undecorated callable.
        decorated = neatlogs.span(kind=_check_kind(kind), name=name, **span_kwargs)(fn)
        return decorated(**(inputs or {}))

    def log(self, template: str, /, level: str = "info", **data: Any) -> None:
        """Log inside the active span, refusing to emit when there is none.

        Logs outside a span are dropped silently with no diagnostic counter, so silence
        here would be indistinguishable from success.
        """
        import neatlogs

        if neatlogs.current_trace_id() is None:
            raise TracingError(
                f"neatlogs.log({template!r}) called with no active span; it would be "
                f"silently dropped. Emit logs from inside a span."
            )
        neatlogs.log(template, level=level, **data)

    def current_trace_id(self) -> str | None:
        import neatlogs

        return neatlogs.current_trace_id()

    def delivery_diagnostics(self) -> dict[str, Any]:
        import neatlogs

        return dict(neatlogs.get_delivery_diagnostics())

    def flush_and_check(self, *, timeout_millis: int = 30000) -> dict[str, Any]:
        """Flush, then assert on the counters rather than on ``flush()``'s return value."""
        import neatlogs

        flushed = neatlogs.flush(timeout_millis=timeout_millis)
        diagnostics = self.delivery_diagnostics()
        span_failures = int(diagnostics.get("span_export_failures") or 0)
        log_failures = int(diagnostics.get("log_export_failures") or 0)
        span_drops = int(diagnostics.get("span_queue_drops") or 0)
        if span_failures or log_failures or span_drops:
            raise TracingError(
                f"Neatlogs rejected telemetry despite flush()=={flushed}: "
                f"span_export_failures={span_failures}, log_export_failures={log_failures}, "
                f"span_queue_drops={span_drops}. Traces are NOT in the project."
            )
        return diagnostics

    def shutdown(self, *, timeout_millis: int = 30000) -> bool:
        import neatlogs

        return bool(neatlogs.shutdown(timeout_millis=timeout_millis))


@dataclass
class RecordedSpan:
    """An in-memory span, so tests can assert the tree shape with no network."""

    kind: str
    name: str
    children: list[RecordedSpan] = field(default_factory=list)
    logs: list[dict[str, Any]] = field(default_factory=list)
    inputs: dict[str, Any] = field(default_factory=dict)
    failed: bool = False

    def descendants(self) -> list[RecordedSpan]:
        out = []
        for child in self.children:
            out.append(child)
            out.extend(child.descendants())
        return out

    def outline(self, indent: int = 0) -> str:
        lines = [f"{'  ' * indent}[{self.kind}] {self.name}"]
        for child in self.children:
            lines.append(child.outline(indent + 1))
        return "\n".join(lines)


class RecordingEmitter:
    """Builds the span tree in memory. Validates kinds exactly as the real emitter does."""

    def __init__(self, trace_id: str = "0" * 32) -> None:
        self.roots: list[RecordedSpan] = []
        self._stack: list[RecordedSpan] = []
        self._trace_id = trace_id

    def span(
        self,
        kind: str,
        name: str,
        fn: Callable[..., Any],
        *,
        inputs: dict[str, Any] | None = None,
        **span_kwargs: Any,
    ) -> Any:
        node = RecordedSpan(kind=_check_kind(kind), name=name, inputs=dict(inputs or {}))
        (self._stack[-1].children if self._stack else self.roots).append(node)
        self._stack.append(node)
        try:
            return fn(**(inputs or {}))
        except BaseException:
            node.failed = True
            raise
        finally:
            self._stack.pop()

    def log(self, template: str, /, level: str = "info", **data: Any) -> None:
        if not self._stack:
            raise TracingError(
                f"neatlogs.log({template!r}) called with no active span; it would be "
                f"silently dropped."
            )
        self._stack[-1].logs.append({"template": template, "level": level, "data": data})

    def current_trace_id(self) -> str | None:
        return self._trace_id if self._stack else None

    def flush_and_check(self, *, timeout_millis: int = 30000) -> dict[str, Any]:
        return {"span_export_failures": 0, "log_export_failures": 0, "span_queue_drops": 0}

    def shutdown(self, *, timeout_millis: int = 30000) -> bool:
        return True


class NeatlogsReader:
    """Minimal Neatlogs MCP client, used to read traces back.

    MCP is the only read path we have: the Neatlogs **Public API** rejects every
    credential this project holds (PREFLIGHT §10.1), so nothing here may depend on it.
    Transport is streamable HTTP; responses arrive as SSE ``data:`` frames.
    """

    def __init__(
        self, project_auth_key: str, *, url: str = NEATLOGS_MCP_URL, timeout: float = 60.0
    ):
        if not project_auth_key:
            raise TracingError("NeatlogsReader needs the project auth key (MCP bearer token)")
        self._key = project_auth_key
        self._url = url
        self._timeout = timeout
        self._session_id: str | None = None
        self._client: httpx.Client | None = None
        self.reinitialized = 0
        """How many times a stale MCP session had to be re-established."""

    def __enter__(self) -> NeatlogsReader:
        self._client = httpx.Client(timeout=self._timeout)
        self._initialize()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
        self._session_id = None

    @property
    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._key}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        return headers

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        if self._client is None:
            raise TracingError("NeatlogsReader used outside its context manager")
        response = self._client.post(self._url, headers=self._headers, json=payload)
        response.raise_for_status()
        return response

    @staticmethod
    def _parse(response: httpx.Response) -> dict[str, Any]:
        body = response.text
        for line in body.splitlines():
            if line.startswith("data: "):
                return json.loads(line[len("data: ") :])
        return json.loads(body) if body.strip() else {}

    def _initialize(self) -> None:
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "nl2vf-organic-code-agent", "version": "0.1.0"},
                },
            }
        )
        self._session_id = response.headers.get("mcp-session-id")
        self._parse(response)
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        try:
            response = self._post(payload)
        except httpx.HTTPStatusError as exc:
            # A session-shaped 4xx means our `mcp-session-id` is no longer accepted, not
            # that anything is missing. Measured across a long run: first 404s, then 400s,
            # each time flagging traces that read back complete (29-31 spans) on a fresh
            # session. Re-initialize once and retry; the session is a transport detail.
            if exc.response.status_code not in SESSION_RESET_STATUSES:
                raise
            self.reinitialized += 1
            self._session_id = None
            self._initialize()
            response = self._post(payload)

        envelope = self._parse(response)
        result = envelope.get("result") or {}
        contents = result.get("content") or []
        text = contents[0].get("text", "") if contents else ""
        try:
            payload = json.loads(text) if text else {}
        except json.JSONDecodeError:
            payload = {"raw": text}
        if result.get("isError"):
            raise TracingError(f"MCP {name} failed: {payload}")
        return payload

    def get_trace_context(self, trace_id: str, *, limit: int = 200) -> dict[str, Any]:
        return self.call_tool("get_trace_context", {"trace_id": trace_id, "limit": limit})


def verify_trace_retrievable(
    reader: NeatlogsReader,
    trace_id: str,
    *,
    expected_workflow: str = WORKFLOW_NAME,
    min_spans: int = MIN_EPISODE_SPANS,
) -> dict[str, Any]:
    """Read an episode's trace back and insist it is actually usable downstream.

    Raises :class:`TraceNotRetrievableError` unless the trace exists, belongs to our
    workflow, has a complete span tree and carries at least ``min_spans`` spans. This is
    the check that ``flush()`` cannot give us.
    """
    try:
        context = reader.get_trace_context(trace_id)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        # A missing trace is reported by the MCP API *in the payload* (a 200 whose
        # `trace_id` is null, handled below), never as an HTTP error. So every HTTP status
        # here is a reader/transport problem, and 404 in particular means the session
        # expired -- it is not evidence about the trace. Only an auth failure is a
        # genuine, actionable verdict, because nothing can be read at all under it.
        if status in (401, 403):
            raise TraceNotRetrievableError(
                f"trace {trace_id} could not be read back over MCP -- the credential was "
                f"rejected (HTTP {status}): {exc}"
            ) from exc
        raise TraceVerificationInconclusive(
            f"trace {trace_id}: the MCP reader failed with HTTP {status}, so the trace's "
            f"status is unknown (this is a reader problem, not evidence that the trace is "
            f"missing): {exc}"
        ) from exc
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise TraceVerificationInconclusive(
            f"trace {trace_id}: the MCP reader could not complete the request "
            f"({type(exc).__name__}: {exc}), so the trace's status is unknown"
        ) from exc
    except TracingError as exc:
        raise TraceNotRetrievableError(
            f"trace {trace_id} could not be read back over MCP: {exc}"
        ) from exc

    if context.get("trace_id") != trace_id:
        raise TraceNotRetrievableError(
            f"trace {trace_id} not found in the project (got {context.get('trace_id')!r})"
        )

    problems = []
    workflow = context.get("workflow")
    if expected_workflow and workflow != expected_workflow:
        problems.append(f"workflow is {workflow!r}, expected {expected_workflow!r}")
    span_count = int(context.get("span_count") or 0)
    if span_count < min_spans:
        problems.append(f"span_count={span_count} < {min_spans}: the span tree is not informative")
    if context.get("span_tree_complete") is False:
        problems.append("span_tree_complete=false: the tree is truncated")
    if context.get("span_payload_complete") is False:
        problems.append("span_payload_complete=false: span payloads are truncated")
    if int(context.get("root_span_count") or 0) != 1:
        problems.append(f"root_span_count={context.get('root_span_count')}, expected exactly 1")

    if problems:
        raise TraceNotRetrievableError(f"trace {trace_id} is not usable: " + "; ".join(problems))
    return context
