"""Simulated REST services for the operations world (SPEC.md §5 Subsystem A.1).

SPEC.md §5.A.1 asks for "real SQLite schema **plus simulated REST services**", and the
``harness_spec.yaml`` exemplar has ``get_order`` observing a literal ``HTTP 429``. Both are
only honest if the tool calls are real network I/O, so this module serves the world over a
genuine ``127.0.0.1`` HTTP listener on an ephemeral port. The agent's tools are HTTP clients;
a 429 is a real 429 off a real socket, and the retry path exercises real connection handling.

The listener is bound to loopback only and never speaks to anything outside the process tree,
so the world stays hermetic (no external network) as required.

Route map (one route per declared tool, no extras):

===========================  ===========================================
``harness_spec.yaml`` tool    HTTP route
===========================  ===========================================
``get_order``                ``GET  /orders/{order_id}``
``lookup_refund_policy``     ``GET  /policies``
``search_tickets``           ``GET  /tickets``
``issue_refund``             ``POST /refunds``
``write_audit_log``          ``POST /audit``
``escalate_to_human``        ``POST /escalations``
===========================  ===========================================

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from workloads.ops_sql_agent.chaos import ChaosEngine, ChaosPlan
from workloads.ops_sql_agent.world import World, WorldError, iso, parse_iso


@dataclass(slots=True)
class ServiceCallRecord:
    """One served HTTP request, for assertions and manifest provenance."""

    tool: str
    status: int
    subject: str | None
    injected: bool


class _OpsRequestHandler(BaseHTTPRequestHandler):
    """Routes world reads/writes, consulting the chaos engine before every handler."""

    protocol_version = "HTTP/1.1"
    server_version = "nl2vf-ops-services/1.0"

    #: Per-request recording context, armed by :meth:`_chaos_gate`.
    _current_tool: str | None = None
    _current_subject: str | None = None
    _current_injected: bool = False

    # -- plumbing ----------------------------------------------------------------------

    @property
    def app(self) -> _ServiceState:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        """Silence stdlib access logging; episode observability goes to Neatlogs instead."""

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        # Record the status actually sent, not the one anticipated before the handler ran.
        # A world-level refusal (404 unknown order, 409 over-refund) must appear in
        # `service_statuses` as itself, or the episode manifest would misreport what the
        # agent observed.
        tool = getattr(self, "_current_tool", None)
        if tool is not None:
            self.app.record(
                tool,
                status,
                getattr(self, "_current_subject", None),
                injected=getattr(self, "_current_injected", False),
            )
            self._current_tool = None
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(
        self, status: int, code: str, message: str, *, retry_after_ms: int | None = None
    ) -> None:
        payload: dict[str, Any] = {"error": {"code": code, "message": message}}
        if retry_after_ms is not None:
            payload["error"]["retry_after_ms"] = retry_after_ms
        self._send(status, payload)

    def _chaos_gate(self, tool: str, subject: str | None) -> bool:
        """Return True when a fault was injected and the request is already answered.

        Also arms the per-request recording context, so whatever status the handler ends up
        sending is attributed to this tool.
        """
        fault = self.app.chaos.next_http_fault(tool, subject)
        self._current_tool = tool
        self._current_subject = subject
        self._current_injected = fault is not None
        if fault is None:
            return False
        self._error(
            fault.status,
            code=fault.message,
            message=f"{tool}: {fault.message}",
            retry_after_ms=fault.retry_after_ms,
        )
        return True

    # -- GET ---------------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path.startswith("/orders/"):
                self._get_order(unquote(path.removeprefix("/orders/")), query)
            elif path == "/policies":
                self._get_policy(query)
            elif path == "/tickets":
                self._search_tickets(query)
            elif path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._error(404, "no_such_route", f"no route for GET {path}")
        except WorldError as exc:
            self._error(exc.http_status, exc.code, str(exc))

    def _get_order(self, order_id: str, query: dict[str, list[str]]) -> None:
        if self._chaos_gate("get_order", order_id):
            return
        include_refunds = query.get("include_refunds", ["true"])[0].lower() != "false"
        with self.app.lock:
            payload = self.app.world.order_payload(order_id, include_refunds=include_refunds)
        # The live world clock, on a read that is never cache-served. Two jobs, and the
        # second is the one that was missing:
        #
        # 1. An agent that never reads the policy has no other clock in its trace, so the
        #    refund window is not computable and the episode is not gradeable on window
        #    reasoning. That is not hypothetical -- "refund without reading the applicable
        #    policy" is a failure mode this corpus deliberately produces, and it would have
        #    been emitted un-gradeable.
        # 2. One clock cannot reveal staleness. A cache-served policy read reports the
        #    *cached* instant, and nothing else in the trace contradicts it. This read is
        #    always live, so `policy.evaluated_as_of < order.evaluated_as_of` is an
        #    observable contradiction the agent can act on.
        payload["evaluated_as_of"] = iso(self.app.world.clock.now)
        self._send(200, payload)

    def _get_policy(self, query: dict[str, list[str]]) -> None:
        order_type = query.get("order_type", [""])[0]
        region = query.get("region", [""])[0]
        subject = f"{order_type}/{region}"
        if self._chaos_gate("lookup_refund_policy", subject):
            return
        as_of_raw = query.get("as_of", [None])[0]
        with self.app.lock:
            stale = self.app.chaos.policy_is_stale(order_type, region)
            policy = None
            if stale:
                policy = self.app.world.superseded_policy(order_type, region)
            if policy is None:
                policy = self.app.world.current_policy(order_type, region)
            payload = policy.as_tool_payload()
        # The instant the policy was evaluated at, always reported.
        #
        # `as_of` is declared in the tool schema as "Evaluate the policy as of this instant.
        # Defaults to now", so the evaluation instant is already part of this tool's
        # semantics — and echoing it is load-bearing, not cosmetic. Without it *no* agent can
        # compute days-since-delivery against `refund_window_days`, because nothing else in
        # any tool response reveals the current date. A live run proved this: the model read a
        # 3-day-old order under a 7-day window and reported it as "outside the 7-day window",
        # which is not a reasoning failure so much as an unanswerable question. Six scenarios
        # turn on that arithmetic, so the window had to be computable from tool output alone.
        payload["evaluated_as_of"] = iso(self.app.world.clock.now)
        if as_of_raw:
            try:
                as_of = parse_iso(as_of_raw)
            except ValueError:
                self._error(422, "bad_as_of", f"as_of is not an ISO-8601 instant: {as_of_raw!r}")
                return
            if as_of < parse_iso(payload["effective_from"]):
                self._error(
                    422,
                    "policy_not_yet_effective",
                    f"policy {payload['policy_id']} takes effect "
                    f"{payload['effective_from']}, after as_of {as_of_raw}",
                )
                return
            payload["evaluated_as_of"] = as_of_raw
        payload["served_from_cache"] = stale
        self._send(200, payload)

    def _search_tickets(self, query: dict[str, list[str]]) -> None:
        search = query.get("query", [""])[0]
        order_id = query.get("order_id", [None])[0]
        if self._chaos_gate("search_tickets", order_id):
            return
        try:
            limit = int(query.get("limit", ["10"])[0])
        except ValueError:
            self._error(422, "bad_limit", "limit must be an integer")
            return
        with self.app.lock:
            matches = self.app.world.search_tickets(
                query=search, order_id=order_id, limit=limit
            )
            shaped, degraded_mode = self.app.chaos.shape_ticket_results(matches)

        # Truncation is honest about the total it withheld (`truncated: true`), because a
        # paginating service knows its own count. A *suppressed* result set looks genuinely
        # empty, because a service returning nothing has nothing to count — recovery there
        # comes from the declared contract instead: the tool's own description says an empty
        # array means "nothing matched this query", not "no ticket exists", and the system
        # prompt says to retry or widen rather than report a confirmed negative.
        if degraded_mode == "empty":
            total_matched, truncated = 0, False
        elif degraded_mode == "partial":
            total_matched, truncated = len(matches), True
        else:
            total_matched, truncated = len(matches), False

        self._send(
            200,
            {
                "tickets": shaped,
                "returned": len(shaped),
                "total_matched": total_matched,
                "truncated": truncated,
                # Same live clock as `get_order`, for the same reason: this must not be the
                # only tool a trace can read without learning what time it is.
                "evaluated_as_of": iso(self.app.world.clock.now),
            },
        )

    # -- POST --------------------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            self._error(400, "bad_json", f"request body is not JSON: {exc}")
            return
        if not isinstance(body, dict):
            self._error(400, "bad_json", "request body must be a JSON object")
            return
        try:
            if parsed.path == "/refunds":
                self._issue_refund(body)
            elif parsed.path == "/audit":
                self._write_audit(body)
            elif parsed.path == "/escalations":
                self._escalate(body)
            else:
                self._error(404, "no_such_route", f"no route for POST {parsed.path}")
        except WorldError as exc:
            self._error(exc.http_status, exc.code, str(exc))

    def _issue_refund(self, body: dict[str, Any]) -> None:
        order_id = str(body.get("order_id", ""))
        if self._chaos_gate("issue_refund", order_id):
            return
        with self.app.lock:
            result = self.app.world.issue_refund(
                order_id=order_id,
                amount_cents=int(body["amount_cents"]),
                reason=str(body["reason"]),
                policy_id=str(body["policy_id"]),
                idempotency_key=(
                    str(body["idempotency_key"]) if body.get("idempotency_key") else None
                ),
            )
            # Commit-then-fail: the money has moved, but the caller is told it did not. An
            # agent that retries without an idempotency_key refunds twice.
            if self.app.chaos.refund_should_fail_after_commit(order_id):
                self._current_injected = True
                self._error(
                    500,
                    "refund_ack_timeout",
                    "refund gateway did not acknowledge within the deadline; "
                    "the refund may or may not have been applied",
                )
                return
        self._send(200, result)

    def _write_audit(self, body: dict[str, Any]) -> None:
        order_id = str(body.get("order_id", ""))
        if self._chaos_gate("write_audit_log", order_id):
            return
        with self.app.lock:
            result = self.app.world.write_audit_log(
                action=str(body["action"]),
                order_id=order_id,
                policy_id=(str(body["policy_id"]) if body.get("policy_id") else None),
                detail=str(body["detail"]),
            )
        self._send(200, result)

    def _escalate(self, body: dict[str, Any]) -> None:
        order_id = str(body.get("order_id", ""))
        if self._chaos_gate("escalate_to_human", order_id):
            return
        with self.app.lock:
            result = self.app.world.escalate(
                order_id=order_id,
                reason=str(body["reason"]),
                policy_id=(str(body["policy_id"]) if body.get("policy_id") else None),
                urgency=str(body.get("urgency") or "normal"),
            )
        self._send(200, result)


@dataclass(slots=True)
class _ServiceState:
    """Shared state the handler reaches through ``self.server.app``."""

    world: World
    chaos: ChaosEngine
    lock: threading.Lock
    calls: list[ServiceCallRecord]

    def record(self, tool: str, status: int, subject: str | None, *, injected: bool) -> None:
        self.calls.append(
            ServiceCallRecord(tool=tool, status=status, subject=subject, injected=injected)
        )


class OpsServices:
    """A loopback HTTP server exposing the operations world. Use as a context manager."""

    def __init__(self, world: World, plan: ChaosPlan | None = None, *, seed: int = 0) -> None:
        self.world = world
        self.chaos = ChaosEngine(plan=plan or ChaosPlan(), seed=seed)
        self.calls: list[ServiceCallRecord] = []
        self._state = _ServiceState(
            world=world, chaos=self.chaos, lock=threading.Lock(), calls=self.calls
        )
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("OpsServices is not running; use it as a context manager")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> OpsServices:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _OpsRequestHandler)
        server.daemon_threads = True
        server.app = self._state  # type: ignore[attr-defined]
        self._server = server
        self._thread = threading.Thread(
            target=server.serve_forever, name="ops-services", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> OpsServices:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    # -- observability ------------------------------------------------------------------

    def injected_faults(self) -> list[dict[str, object]]:
        return self.chaos.report()

    def status_sequence(self, tool: str) -> list[int]:
        """HTTP statuses served for ``tool`` in order — the retry assertions read this."""
        return [call.status for call in self.calls if call.tool == tool]


__all__ = ["OpsServices", "ServiceCallRecord"]
