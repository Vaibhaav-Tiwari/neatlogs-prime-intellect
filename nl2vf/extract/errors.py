"""Exceptions raised by ``nl2vf.extract``.

Extraction fails *loudly and specifically*. The corpus every later number depends on is built
here, so a partial or mislabeled extraction that looks like a success is the worst available
outcome -- worse than no corpus at all.
"""

from __future__ import annotations

__all__ = [
    "ExtractionError",
    "IncompleteTraceError",
    "McpError",
    "McpProtocolError",
    "McpRateLimitError",
    "McpToolError",
    "MissingCredentialError",
    "SpanTreeError",
    "UnextractableIncidentError",
]


class ExtractionError(RuntimeError):
    """Base class for every ``nl2vf.extract`` failure."""


class MissingCredentialError(ExtractionError):
    """No Neatlogs project auth key was available.

    The 32-character ``NEATLOGS_PROJECT_AUTH_KEY`` is the *only* credential that authenticates
    the MCP server, and there is no Public API read path for Incidents to fall back to
    (SPEC.md §9.8, §9.18). So this is fatal, not degradable.
    """

    def __init__(self, env_vars: tuple[str, ...]) -> None:
        self.env_vars = env_vars
        super().__init__(
            f"no Neatlogs project auth key found in any of {list(env_vars)}. Put it in a "
            f"gitignored .env at the repo root. It is the only credential that authenticates "
            f"the MCP server, and incident reads are MCP-only (SPEC.md §9.8, §9.18)."
        )


class McpError(ExtractionError):
    """Base class for MCP transport and protocol failures."""


class McpProtocolError(McpError):
    """The MCP server returned something that is not a well-formed JSON-RPC response."""


class McpRateLimitError(McpError):
    """The MCP server rejected the call with a rate-limit error.

    Measured live: ``get_trace_context`` in a tight loop returns the JSON-RPC error
    ``"Too many requests, please try again later"``. The client retries with backoff; this
    escapes only once the retry budget is exhausted.
    """

    def __init__(self, tool: str, attempts: int, message: str) -> None:
        self.tool = tool
        self.attempts = attempts
        super().__init__(
            f"MCP rate limit on {tool!r} after {attempts} attempt(s): {message}. "
            f"Lower --rate-limit-rps or retry later; do not treat this as 'no data'."
        )


class McpToolError(McpError):
    """An MCP tool call returned an error result."""

    def __init__(self, tool: str, message: str, *, arguments: object = None) -> None:
        self.tool = tool
        self.arguments = arguments
        super().__init__(f"MCP tool {tool!r} failed: {message}")


class IncompleteTraceError(ExtractionError):
    """``get_trace_context`` reported that the span tree or payloads are not complete.

    Compiling a truncated span tree produces a task whose world is quietly missing steps
    (SPEC.md §9.8), so extraction refuses rather than emitting a plausible-looking partial.
    """

    def __init__(self, trace_id: str, flags: dict[str, object]) -> None:
        self.trace_id = trace_id
        self.flags = flags
        super().__init__(
            f"trace {trace_id} is not complete enough to compile: {flags}. "
            f"Refusing to normalize a truncated span tree (SPEC.md §9.8)."
        )


class SpanTreeError(ExtractionError):
    """The returned spans cannot form a tree (a cycle, or no usable root)."""

    def __init__(self, trace_id: str, reason: str) -> None:
        self.trace_id = trace_id
        super().__init__(f"span tree for trace {trace_id} is malformed: {reason}")


class UnextractableIncidentError(ExtractionError):
    """An incident could not be turned into a usable :class:`~nl2vf.contracts.IncidentBundle`.

    Carries the reason so the caller can record it in ``research_log/iterations.jsonl`` and in
    the extraction report instead of silently shrinking the corpus.
    """

    def __init__(self, incident_id: str, reason: str) -> None:
        self.incident_id = incident_id
        self.reason = reason
        super().__init__(f"incident {incident_id} is not extractable: {reason}")
