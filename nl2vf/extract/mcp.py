"""Neatlogs MCP client: JSON-RPC 2.0 over streamable HTTP (SPEC.md §9.8).

There is no subprocess to spawn. ``npx @neatlogs/wizard@latest mcp`` is an *installer* that
writes ``.mcp.json``; the server itself is the remote HTTP endpoint
``https://ingest.neatlogs.com/mcp`` with ``Authorization: Bearer <project auth key>``,
transport streamable HTTP, protocol ``2025-06-18``. ``nl2vf`` therefore speaks JSON-RPC to
that URL directly and must not depend on the wizard at runtime.

Behaviours this client exists to handle, all measured live on 2026-12-10:

* **Responses may come back as SSE.** The endpoint answers ``POST`` with either
  ``application/json`` or ``text/event-stream`` depending on the call; the body has to be
  parsed accordingly or every response looks like malformed JSON.
* **Rate limiting is real.** ``get_trace_context`` in a tight loop returns the JSON-RPC error
  ``"Too many requests, please try again later"``. Unretried, that reads as "the trace has no
  spans" -- which is how a truncated corpus gets built. :class:`NeatlogsMcpClient` paces
  requests and retries with exponential backoff, and raises
  :class:`~nl2vf.extract.errors.McpRateLimitError` rather than returning empty.
* **``triage_list`` has no pagination parameters at all** and defaults to ``status="open"``.
  The live project has 11 incidents, *every one of them in ``draft``* -- so the default call
  returns ``{"total": 0, "triage_cards": []}`` and an extractor that trusts it concludes the
  project has no incidents. :meth:`triage_list_all` sweeps every status explicitly.
* **``get_trace_context`` paginates spans** via ``limit``/``offset``/``next_offset``, and
  exposes ``span_payload_complete`` / ``span_tree_complete`` / ``verification_ready``.
  :meth:`get_trace_context` follows ``next_offset`` to exhaustion and returns the merged
  page set, so a caller cannot accidentally compile page one.
* **``search_traces`` requires ``query``** and its keyword mode is fuzzy/tokenized, so a
  non-zero ``total`` is not an exact-match hit. It also pages with an opaque ``ranking_id``
  that must be echoed back to keep one stable ranking across pages.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from nl2vf.extract.errors import (
    McpProtocolError,
    McpRateLimitError,
    McpToolError,
    MissingCredentialError,
)

__all__ = [
    "DEFAULT_MCP_URL",
    "MCP_PROTOCOL_VERSION",
    "NeatlogsMcpClient",
    "TRIAGE_STATUSES",
    "credential_env_vars",
    "load_project_auth_key",
]

DEFAULT_MCP_URL = "https://ingest.neatlogs.com/mcp"
MCP_PROTOCOL_VERSION = "2025-06-18"

TRIAGE_STATUSES: tuple[str, ...] = ("open", "in_progress", "resolved", "archived", "draft")
"""Every ``triage_list`` status, from the tool's own JSON Schema enum.

Swept explicitly because the tool's default is ``open`` and omitting the parameter hides
every ``draft`` incident -- which, in this project, is all of them.
"""

_CREDENTIAL_ENV_VARS: tuple[str, ...] = (
    "NEATLOGS_PROJECT_AUTH_KEY",
    "NEATLOGS_API_KEY",
)
"""Where the project auth key may live, in precedence order.

``NEATLOGS_PROJECT_AUTH_KEY`` is the name SPEC.md §9.18 uses and the only credential that
works; ``NEATLOGS_API_KEY`` is accepted because ``.env.example`` ships that name. Deliberately
**not** accepted: ``NEATLOGS_INGEST_KEY`` (an ``nlw_`` key that 401s on every surface) and
``NEATLOGS_ORG_API_KEY`` (not a credential at all -- its value is the org *identifier*).
"""

_RATE_LIMIT_MARKERS = ("too many requests", "rate limit", "rate_limit", "429")


def credential_env_vars() -> tuple[str, ...]:
    """The environment variable names :func:`load_project_auth_key` consults, in order."""
    return _CREDENTIAL_ENV_VARS


def _parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal ``.env`` reader. No interpolation, no export, no multi-line values."""
    values: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return values
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_project_auth_key(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | str | None = Path(".env"),
) -> str:
    """Find the Neatlogs project auth key, preferring the real environment over ``.env``.

    Raises:
        MissingCredentialError: if no non-empty value is found. Deliberately fatal: incident
            reads are MCP-only, so there is nothing to degrade to.
    """
    environ = os.environ if env is None else env
    for name in _CREDENTIAL_ENV_VARS:
        value = (environ.get(name) or "").strip()
        if value:
            return value
    if dotenv_path is not None:
        dotenv = _parse_dotenv(Path(dotenv_path))
        for name in _CREDENTIAL_ENV_VARS:
            value = (dotenv.get(name) or "").strip()
            if value:
                return value
    raise MissingCredentialError(_CREDENTIAL_ENV_VARS)


class NeatlogsMcpClient:
    """A read-only Neatlogs MCP client.

    Only the seven tools Subsystem B owns are exposed as methods. Nothing here mutates project
    state: there is deliberately no wrapper for ``create_detection``, ``triage_accept``,
    ``triage_update`` or ``log_trace``, so an extraction run cannot alter the corpus it is
    measuring.

    Args:
        api_key: project auth key. Loaded from the environment / ``.env`` when omitted.
        url: MCP endpoint.
        transport: injectable ``httpx`` transport, for offline tests.
        min_interval_s: floor on the gap between requests, to stay under the rate limiter.
            Default measured, not guessed: a full 55-trace extraction at ``0.5`` lost 3 traces
            to an exhausted rate-limit retry budget and produced a split over 52 traces; at
            ``0.6`` it lost none. ``0.75`` leaves headroom, because the cost of being slow is
            seconds and the cost of being fast is a silently smaller corpus.
        max_attempts: attempts per call before a rate limit becomes fatal.
        sleeper: injectable sleep, so tests exercise the real backoff without waiting.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        url: str = DEFAULT_MCP_URL,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 90.0,
        min_interval_s: float = 0.75,
        max_attempts: int = 7,
        sleeper: Any = time.sleep,
        rng: random.Random | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self._api_key = api_key if api_key is not None else load_project_auth_key()
        self._min_interval_s = max(0.0, min_interval_s)
        self._max_attempts = max(1, max_attempts)
        self._sleep = sleeper
        self._rng = rng if rng is not None else random.Random(0)
        self._owns_client = client is None
        self._client = client or httpx.Client(
            transport=transport, timeout=timeout, follow_redirects=True
        )
        self._session_id: str | None = None
        self._next_id = 0
        self._last_request_at: float | None = None
        self._initialized = False
        self.call_log: list[tuple[str, Mapping[str, Any]]] = []
        """Every (tool, arguments) pair issued, in order. Makes a run auditable after the fact."""

    # -- lifecycle ---------------------------------------------------------------------

    def __enter__(self) -> NeatlogsMcpClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # -- transport ---------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            # The endpoint picks between these two per call, so both must be offered.
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _pace(self) -> None:
        """Sleep just enough to keep consecutive requests ``min_interval_s`` apart."""
        if self._min_interval_s <= 0:
            return
        now = time.monotonic()
        if self._last_request_at is not None:
            wait = self._min_interval_s - (now - self._last_request_at)
            if wait > 0:
                self._sleep(wait)
        self._last_request_at = time.monotonic()

    @staticmethod
    def _decode(response: httpx.Response) -> dict[str, Any]:
        """Decode a JSON or SSE response body into the JSON-RPC envelope."""
        content_type = response.headers.get("content-type", "")
        body = response.text
        if "text/event-stream" in content_type:
            envelope: dict[str, Any] | None = None
            for line in body.splitlines():
                if line.startswith("data:"):
                    chunk = line[5:].strip()
                    if not chunk or chunk == "[DONE]":
                        continue
                    try:
                        parsed = json.loads(chunk)
                    except json.JSONDecodeError as exc:
                        raise McpProtocolError(
                            f"SSE data frame is not JSON: {chunk[:200]!r} ({exc})"
                        ) from exc
                    if isinstance(parsed, dict):
                        envelope = parsed
            if envelope is None:
                raise McpProtocolError(
                    f"SSE response carried no JSON-RPC data frame: {body[:200]!r}"
                )
            return envelope
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise McpProtocolError(
                f"response is neither JSON nor SSE (content-type {content_type!r}): "
                f"{body[:200]!r} ({exc})"
            ) from exc
        if not isinstance(parsed, dict):
            raise McpProtocolError(f"JSON-RPC envelope must be an object, got {type(parsed)}")
        return parsed

    def _post(self, method: str, params: dict[str, Any] | None, *, notify: bool) -> Any:
        self._pace()
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notify:
            self._next_id += 1
            body["id"] = self._next_id
        if params is not None:
            body["params"] = params
        response = self._client.post(self.url, json=body, headers=self._headers())
        session = response.headers.get("Mcp-Session-Id") or response.headers.get(
            "mcp-session-id"
        )
        if session:
            self._session_id = session
        if notify:
            return None
        if response.status_code >= 400 and response.status_code != 429:
            raise McpProtocolError(
                f"{method} returned HTTP {response.status_code}: {response.text[:200]!r}"
            )
        if response.status_code == 429:
            return {"error": {"message": "Too many requests, please try again later"}}
        envelope = self._decode(response)
        if "error" in envelope and envelope["error"] is not None:
            return {"error": envelope["error"]}
        return envelope.get("result")

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        result = self._post(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "nl2vf-extract", "version": "1"},
            },
            notify=False,
        )
        if isinstance(result, dict) and "error" in result:
            raise McpProtocolError(f"initialize failed: {result['error']}")
        self._post("notifications/initialized", {}, notify=True)
        self._initialized = True

    @staticmethod
    def _error_text(error: object) -> str:
        if isinstance(error, Mapping):
            return str(error.get("message") or error)
        return str(error)

    def call_tool(self, tool: str, arguments: Mapping[str, Any] | None = None) -> Any:
        """Call one MCP tool and return its decoded JSON payload.

        Retries rate limits with exponential backoff plus jitter. Every other error is raised
        immediately: retrying a malformed request just burns the budget.
        """
        self._ensure_initialized()
        args = dict(arguments or {})
        self.call_log.append((tool, args))
        last_message = ""
        for attempt in range(1, self._max_attempts + 1):
            result = self._post("tools/call", {"name": tool, "arguments": args}, notify=False)
            if isinstance(result, dict) and "error" in result:
                last_message = self._error_text(result["error"])
                if any(marker in last_message.lower() for marker in _RATE_LIMIT_MARKERS):
                    if attempt < self._max_attempts:
                        backoff = (2 ** (attempt - 1)) * 1.0 + self._rng.uniform(0.0, 0.5)
                        self._sleep(backoff)
                        continue
                    raise McpRateLimitError(tool, attempt, last_message)
                raise McpToolError(tool, last_message, arguments=args)
            return self._decode_tool_result(tool, result)
        raise McpRateLimitError(tool, self._max_attempts, last_message)  # pragma: no cover

    @staticmethod
    def _decode_tool_result(tool: str, result: Any) -> Any:
        """Pull the JSON payload out of an MCP ``tools/call`` result envelope."""
        if not isinstance(result, Mapping):
            raise McpProtocolError(f"{tool}: result is not an object, got {type(result)}")
        content = result.get("content")
        if not isinstance(content, Sequence) or isinstance(content, str | bytes):
            raise McpProtocolError(f"{tool}: result.content is not a list")
        text = "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        )
        if result.get("isError"):
            raise McpToolError(tool, text or "isError with no text content")
        if not text.strip():
            raise McpProtocolError(f"{tool}: result carried no text content")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise McpProtocolError(
                f"{tool}: text content is not JSON: {text[:200]!r} ({exc})"
            ) from exc

    # -- the seven Subsystem B tools ---------------------------------------------------

    def triage_list(self, *, status: str | None = None, **filters: Any) -> dict[str, Any]:
        """One ``triage_list`` page. ``status`` defaults *server-side* to ``open``."""
        args = {k: v for k, v in filters.items() if v is not None}
        if status is not None:
            args["status"] = status
        payload = self.call_tool("triage_list", args)
        return payload if isinstance(payload, dict) else {"total": 0, "triage_cards": []}

    def triage_list_all(self, *, statuses: Sequence[str] = TRIAGE_STATUSES) -> list[dict[str, Any]]:
        """Every triage card across every status, deduplicated by ``triage_id``.

        ``triage_list`` exposes no ``limit``/``offset``, so a status is returned whole; the
        only axis to sweep is ``status``. Sweeping it is not optional -- see
        :data:`TRIAGE_STATUSES`.
        """
        cards: dict[str, dict[str, Any]] = {}
        for status in statuses:
            payload = self.triage_list(status=status)
            for card in payload.get("triage_cards") or []:
                if not isinstance(card, Mapping):
                    continue
                triage_id = card.get("triage_id") or card.get("id")
                if not triage_id:
                    continue
                merged = dict(card)
                merged.setdefault("status", status)
                cards.setdefault(str(triage_id), merged)
        return [cards[key] for key in sorted(cards)]

    def triage_get(self, triage_id: str) -> dict[str, Any]:
        payload = self.call_tool("triage_get", {"triage_id": triage_id})
        return payload if isinstance(payload, dict) else {}

    def triage_get_investigation(self, thread_id: str) -> dict[str, Any]:
        """Fetch an investigation thread. Takes ``thread_id``, **not** ``triage_id`` (§9.8)."""
        payload = self.call_tool("triage_get_investigation", {"thread_id": thread_id})
        return payload if isinstance(payload, dict) else {}

    def triage_list_steps(self, triage_id: str) -> list[dict[str, Any]]:
        payload = self.call_tool("triage_list_steps", {"triage_id": triage_id})
        if isinstance(payload, Mapping):
            steps = payload.get("steps")
            return [s for s in steps if isinstance(s, Mapping)] if isinstance(steps, list) else []
        return []

    def list_detections(self, *, group_id: str | None = None) -> list[dict[str, Any]]:
        args = {} if group_id is None else {"group_id": group_id}
        payload = self.call_tool("list_detections", args)
        if isinstance(payload, Mapping):
            detections = payload.get("detections")
            if isinstance(detections, list):
                return [d for d in detections if isinstance(d, Mapping)]
        return []

    def search_traces(
        self,
        query: str,
        *,
        workflow_name: str | None = None,
        limit: int = 100,
        offset: int = 0,
        mode: str | None = None,
        preview_chars: int | None = None,
        ranking_id: str | None = None,
        **filters: Any,
    ) -> dict[str, Any]:
        """One ``search_traces`` page. ``query`` is required by the tool's schema."""
        args: dict[str, Any] = {"query": query, "limit": limit, "offset": offset}
        if workflow_name is not None:
            args["workflow_name"] = workflow_name
        if mode is not None:
            args["mode"] = mode
        if preview_chars is not None:
            args["preview_chars"] = preview_chars
        if ranking_id is not None:
            args["ranking_id"] = ranking_id
        args.update({k: v for k, v in filters.items() if v is not None})
        payload = self.call_tool("search_traces", args)
        return payload if isinstance(payload, dict) else {"total": 0, "results": []}

    def iter_search_traces(
        self,
        query: str,
        *,
        workflow_name: str | None = None,
        page_size: int = 100,
        max_results: int | None = None,
        **filters: Any,
    ) -> Iterator[dict[str, Any]]:
        """Page through ``search_traces``, echoing ``ranking_id`` to hold one stable ranking.

        Stops on an empty page, on ``total``, or at ``max_results`` -- never loops forever on a
        server that keeps returning the same page.
        """
        offset = 0
        ranking_id: str | None = None
        yielded = 0
        seen_offsets: set[int] = set()
        while True:
            if offset in seen_offsets:
                return
            seen_offsets.add(offset)
            page = self.search_traces(
                query,
                workflow_name=workflow_name,
                limit=page_size,
                offset=offset,
                ranking_id=ranking_id,
                **filters,
            )
            ranking_id = page.get("ranking_id") or ranking_id
            results = page.get("results")
            if not isinstance(results, list) or not results:
                return
            for result in results:
                if not isinstance(result, Mapping):
                    continue
                yield dict(result)
                yielded += 1
                if max_results is not None and yielded >= max_results:
                    return
            total = page.get("total")
            offset += len(results)
            if isinstance(total, int) and offset >= total:
                return

    def get_trace_context(
        self,
        trace_id: str,
        *,
        page_size: int = 200,
        include_evaluations: bool = False,
        max_pages: int = 200,
    ) -> dict[str, Any]:
        """Fetch a trace with **every** span page merged, following ``next_offset``.

        Returns the first page's metadata with ``spans`` replaced by the concatenation of all
        pages, plus ``nl2vf_pages_fetched``. Callers must still check
        ``span_tree_complete`` / ``span_payload_complete`` before compiling (SPEC.md §9.8) --
        :func:`nl2vf.extract.normalize.normalize_trace` does.

        ``include_evaluations`` defaults to ``False`` even though the server defaults it to
        ``True``: evaluations are a separate, separately-paginated concern
        (``get_trace_evaluations``) and pulling a bounded first page of them into every span
        request just inflates the response.
        """
        merged: dict[str, Any] | None = None
        spans: list[Any] = []
        offset = 0
        pages = 0
        seen_offsets: set[int] = set()
        while pages < max_pages:
            if offset in seen_offsets:
                break
            seen_offsets.add(offset)
            payload = self.call_tool(
                "get_trace_context",
                {
                    "trace_id": trace_id,
                    "limit": page_size,
                    "offset": offset,
                    "include_evaluations": include_evaluations,
                },
            )
            if not isinstance(payload, Mapping):
                raise McpProtocolError(f"get_trace_context({trace_id}): payload is not an object")
            pages += 1
            page_spans = payload.get("spans")
            if isinstance(page_spans, list):
                spans.extend(page_spans)
            if merged is None:
                merged = {k: v for k, v in payload.items() if k != "spans"}
            next_offset = payload.get("next_offset")
            if next_offset is None or not isinstance(next_offset, int):
                break
            offset = next_offset
        if merged is None:  # pragma: no cover - defensive
            raise McpProtocolError(f"get_trace_context({trace_id}) returned no pages")
        merged["spans"] = spans
        merged["nl2vf_pages_fetched"] = pages
        return merged
