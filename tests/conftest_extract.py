"""Offline fixtures and a fake MCP transport for the ``nl2vf.extract`` test suite.

Every test in this suite runs with **no network and no inference**. Live MCP responses were
recorded once (2026-12-10) into ``tests/fixtures/mcp/`` and are replayed through a real
``httpx.MockTransport``, so the client's JSON-RPC framing, SSE decoding, session handling,
pagination and retry paths are all exercised for real rather than mocked out.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "mcp"

OPS_WORKFLOW = "nl2vf_ops_sql_agent"


def load_fixture(name: str) -> Any:
    """Load a recorded MCP fixture by filename stem."""
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text(encoding="utf-8"))


def trace_fixture(label: str) -> dict[str, Any]:
    """A recorded ``get_trace_context`` response."""
    return load_fixture(f"get_trace_context__{label}")


class FakeMcpServer:
    """A scripted MCP endpoint behind ``httpx.MockTransport``.

    Handlers are plain callables ``(arguments) -> payload``, so a test can script pagination,
    rate limits, SSE framing or an outright tool error without touching the client's internals.
    """

    def __init__(
        self,
        handlers: Mapping[str, Callable[[Mapping[str, Any]], Any]] | None = None,
        *,
        sse: bool = False,
    ) -> None:
        self.handlers: dict[str, Callable[[Mapping[str, Any]], Any]] = dict(handlers or {})
        self.sse = sse
        self.requests: list[dict[str, Any]] = []
        self.session_id = "fixture-session"

    def handler(self, name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.handlers[name] = fn
            return fn

        return register

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._respond)

    def _envelope(self, request_id: Any, payload: Any) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": request_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload)}],
                "isError": False,
            },
        }

    def _render(self, body: dict[str, Any]) -> httpx.Response:
        headers = {"Mcp-Session-Id": self.session_id}
        if self.sse:
            text = f"event: message\ndata: {json.dumps(body)}\n\n"
            return httpx.Response(
                200, text=text, headers={**headers, "content-type": "text/event-stream"}
            )
        return httpx.Response(200, json=body, headers=headers)

    def _respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        method = body.get("method")
        if method == "initialize":
            return self._render(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-06-18",
                        "serverInfo": {"name": "neatlogs", "version": "1.0.0"},
                        "capabilities": {},
                    },
                }
            )
        if method == "notifications/initialized":
            return httpx.Response(202, text="")
        if method == "tools/call":
            params = body.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments") or {}
            handler = self.handlers.get(name)
            if handler is None:
                return self._render(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "error": {"code": -32601, "message": f"no handler for {name}"},
                    }
                )
            outcome = handler(arguments)
            if isinstance(outcome, httpx.Response):
                return outcome
            if isinstance(outcome, _RpcError):
                return self._render(
                    {
                        "jsonrpc": "2.0",
                        "id": body["id"],
                        "error": {"code": -32000, "message": outcome.message},
                    }
                )
            return self._render(self._envelope(body["id"], outcome))
        raise AssertionError(f"unexpected JSON-RPC method {method!r}")  # pragma: no cover

    def tool_calls(self, name: str | None = None) -> list[Mapping[str, Any]]:
        """Arguments of every ``tools/call`` issued, optionally filtered by tool name."""
        calls = [
            body["params"]
            for body in self.requests
            if body.get("method") == "tools/call" and body.get("params")
        ]
        if name is None:
            return calls
        return [c.get("arguments") or {} for c in calls if c.get("name") == name]


class _RpcError:
    """Marker returned by a handler to make the server answer with a JSON-RPC error."""

    def __init__(self, message: str) -> None:
        self.message = message


def rpc_error(message: str) -> _RpcError:
    return _RpcError(message)


def ops_search_results() -> list[dict[str, Any]]:
    """The recorded ``search_traces`` result page for the ops workflow (55 real traces)."""
    return list(load_fixture("search_traces__ops_sql_agent")["results"])


def make_search_handler(
    results: Sequence[Mapping[str, Any]],
    *,
    workflow_name: str = OPS_WORKFLOW,
    page_size_cap: int | None = None,
) -> Callable[[Mapping[str, Any]], Any]:
    """A ``search_traces`` handler that honours ``workflow_name``, ``limit`` and ``offset``.

    Mirrors the live server's behaviour, including that a non-matching ``workflow_name``
    filter yields zero results.
    """

    def handler(arguments: Mapping[str, Any]) -> Any:
        if arguments.get("workflow_name") not in (None, workflow_name):
            return {"total": 0, "totalRelation": "eq", "mode": "keyword", "results": []}
        limit = int(arguments.get("limit") or 20)
        if page_size_cap is not None:
            limit = min(limit, page_size_cap)
        offset = int(arguments.get("offset") or 0)
        page = list(results)[offset : offset + limit]
        return {
            "total": len(results),
            "totalRelation": "eq",
            "mode": "keyword",
            "ranking_id": "fixture-ranking",
            "results": page,
        }

    return handler


def make_trace_handler(
    traces: Mapping[str, Mapping[str, Any]],
    *,
    page_size_cap: int | None = None,
) -> Callable[[Mapping[str, Any]], Any]:
    """A ``get_trace_context`` handler that paginates spans the way the live server does."""

    def handler(arguments: Mapping[str, Any]) -> Any:
        trace_id = arguments.get("trace_id")
        payload = traces.get(str(trace_id))
        if payload is None:
            return rpc_error(f"trace {trace_id} not found")
        spans = list(payload.get("spans") or [])
        limit = int(arguments.get("limit") or 200)
        if page_size_cap is not None:
            limit = min(limit, page_size_cap)
        offset = int(arguments.get("offset") or 0)
        page = spans[offset : offset + limit]
        next_offset = offset + len(page)
        meta = {k: v for k, v in payload.items() if k != "spans"}
        return {
            **meta,
            "spans": page,
            "returned_span_count": len(page),
            "offset": offset,
            "next_offset": next_offset if next_offset < len(spans) else None,
        }

    return handler
