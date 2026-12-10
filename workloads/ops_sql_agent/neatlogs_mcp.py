"""Minimal read-only Neatlogs MCP client, used solely to verify trace delivery.

Why this exists here and not in ``nl2vf/extract/``: the full MCP client (``triage_*``,
``search_traces``, control mining) is Agent 2's subsystem. This workload needs exactly one
read — ``get_trace_context`` for a trace id it just emitted — to satisfy the rule that an
episode must fail loudly when a trace it believes it sent is not retrievable. Waiting on
Agent 2 would mean shipping an episode runner that trusts ``flush()``, which
``docs/PREFLIGHT.md`` §6.3 proves is unsafe. Scope is deliberately narrow so there is nothing
here for Agent 2's client to conflict with.

Transport facts (verified against the live server, not assumed):

* Endpoint ``https://ingest.neatlogs.com/mcp``, streamable HTTP.
* Auth ``Authorization: Bearer <NEATLOGS_PROJECT_AUTH_KEY>``. The 32-char project auth key is
  the only credential that works; the ``nlw_`` ingest key returns 401 on every surface
  (``docs/PREFLIGHT.md`` §8.5, reproduced).
* Responses may arrive as plain JSON or as SSE (``data:`` framed); both are handled.
* The Public API is unreachable with every credential available, so there is no REST
  fallback by design.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_MCP_URL = "https://ingest.neatlogs.com/mcp"
PROJECT_KEY_ENV = "NEATLOGS_PROJECT_AUTH_KEY"


class NeatlogsMCPError(RuntimeError):
    """The MCP server could not be reached, or returned an error for a read."""


@dataclass(slots=True)
class NeatlogsMCPReader:
    """A single-purpose MCP client: initialise, then read trace context by id."""

    api_key: str | None = None
    url: str = DEFAULT_MCP_URL
    timeout_seconds: float = 60.0
    _session_id: str | None = field(default=None, init=False)
    _initialised: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.api_key = self.api_key or os.environ.get(PROJECT_KEY_ENV) or None

    @property
    def configured(self) -> bool:
        """True when a credential is present. Callers skip verification when it is not."""
        return bool(self.api_key)

    # -- transport ----------------------------------------------------------------------

    def _rpc(self, method: str, params: dict[str, Any] | None = None, *, notify: bool = False):
        if not self.api_key:
            raise NeatlogsMCPError(
                f"{PROJECT_KEY_ENV} is not set; cannot verify trace delivery over MCP"
            )
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            body["id"] = 1
        if params is not None:
            body["params"] = params
        headers = {
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
            "authorization": f"Bearer {self.api_key}",
        }
        if self._session_id:
            headers["mcp-session-id"] = self._session_id
        request = urllib.request.Request(  # noqa: S310 - fixed https endpoint
            self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(  # noqa: S310 - fixed https endpoint
                request, timeout=self.timeout_seconds
            ) as response:
                session = response.headers.get("mcp-session-id")
                if session:
                    self._session_id = session
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise NeatlogsMCPError(
                f"MCP {method} failed: HTTP {exc.code} {exc.reason}"
            ) from exc
        except OSError as exc:
            raise NeatlogsMCPError(f"MCP {method} failed: {type(exc).__name__}: {exc}") from exc

        if notify:
            return None
        return _decode_rpc_payload(raw, method)

    def _ensure_initialised(self) -> None:
        if self._initialised:
            return
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "nl2vf-ops-sql-agent", "version": "1"},
            },
        )
        self._rpc("notifications/initialized", {}, notify=True)
        self._initialised = True

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        self._ensure_initialised()
        envelope = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if not isinstance(envelope, dict) or "result" not in envelope:
            raise NeatlogsMCPError(f"MCP tool {name} returned no result: {envelope!r}")
        result = envelope["result"]
        if result.get("isError"):
            raise NeatlogsMCPError(f"MCP tool {name} reported an error: {result!r}")
        content = result.get("content") or []
        if not content:
            raise NeatlogsMCPError(f"MCP tool {name} returned empty content")
        text = content[0].get("text", "")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"text": text}

    # -- reads --------------------------------------------------------------------------

    def get_trace_context(self, trace_id: str) -> dict[str, Any]:
        """Fetch the normalised span tree Neatlogs holds for ``trace_id``."""
        payload = self._call_tool("get_trace_context", {"trace_id": trace_id})
        if not isinstance(payload, dict):
            raise NeatlogsMCPError(f"get_trace_context returned a non-object: {payload!r}")
        return payload

    def iter_all_spans(
        self, trace_id: str, *, page_size: int = 200, max_pages: int = 50
    ) -> list[dict[str, Any]]:
        """Every span of ``trace_id``, following pagination to the end.

        ``get_trace_context`` is paginated (``limit`` / ``offset`` / ``next_offset``, SPEC.md
        §9.8). Scanning only the first page is the quiet way to conclude a span is absent when
        it is merely on page two — which, for the clock-observability gate, would reject a
        perfectly good trace. Bounded by ``max_pages`` so a server that always returns a
        ``next_offset`` cannot loop forever.
        """
        spans: list[dict[str, Any]] = []
        offset = 0
        for _page in range(max_pages):
            payload = self._call_tool(
                "get_trace_context",
                {"trace_id": trace_id, "limit": page_size, "offset": offset},
            )
            if not isinstance(payload, dict):
                raise NeatlogsMCPError(f"get_trace_context returned a non-object: {payload!r}")
            page = payload.get("spans") or []
            spans.extend(span for span in page if isinstance(span, dict))
            next_offset = payload.get("next_offset")
            if not next_offset or not page or next_offset == offset:
                return spans
            offset = int(next_offset)
        raise NeatlogsMCPError(
            f"get_trace_context for {trace_id} did not terminate within {max_pages} pages"
        )

    def whoami(self) -> dict[str, Any]:
        payload = self._call_tool("whoami", {})
        return payload if isinstance(payload, dict) else {"raw": payload}


def _decode_rpc_payload(raw: str, method: str) -> Any:
    """Decode a JSON-RPC response that may be plain JSON or SSE-framed."""
    for line in raw.splitlines():
        if line.startswith("data:"):
            return json.loads(line[len("data:") :].strip())
    if not raw.strip():
        raise NeatlogsMCPError(f"MCP {method} returned an empty body")
    return json.loads(raw)


__all__ = ["DEFAULT_MCP_URL", "PROJECT_KEY_ENV", "NeatlogsMCPError", "NeatlogsMCPReader"]
