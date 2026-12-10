"""Tier 1: exact fault & latency replay (SPEC.md §5 Subsystem C Tier 1).

The recorded *failure frontier* is the boundary at which production went wrong: a tool call
that returned HTTP 429 on the first attempt and succeeded on the second, a truncated JSON
body, an empty retrieval array, a stale timestamp. Tier 1 replays that boundary
deterministically so the compiled task reproduces the incident's trigger -- and, crucially,
so the *recovery* is reachable: the retry that production never made does succeed here.

Attempt counting is per ``(tool, matched-arguments)`` and lives in the rollout's shared
state, so it survives the tool server being a separate process and is visible to reward
Layer 2 as evidence of what the agent actually tried.

Nothing in this module sleeps. Replayed latency is *recorded* on the response and on the
trace, never waited out: a 5-second production timeout is information about the incident,
not a reason to make every validation run 5 seconds slower, and Gate 5 wants determinism
rather than wall-clock fidelity.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from nl2vf.compiler.plan import FaultScript, FaultStep

__all__ = [
    "FaultOutcome",
    "FaultReplayer",
    "attempt_key",
]


def attempt_key(tool: str, matched: dict[str, Any]) -> str:
    """Stable key identifying one fault-matched call site, for attempt counting.

    Keyed on the *matched* argument subset rather than the full arguments, so an agent that
    adds a harmless extra argument on its retry is still recognized as retrying the same
    call -- penalizing that would be precisely the brittle exact-match grading Gate 4
    exists to catch.
    """
    canonical = json.dumps(matched, sort_keys=True, separators=(",", ":"), default=str)
    return f"{tool}|{canonical}"


class FaultOutcome(BaseModel):
    """What Tier 1 decided for one tool call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    applied: bool = Field(description="Whether a fault step other than 'ok' was applied.")
    attempt: int = Field(ge=1, description="1-based attempt number for this call site.")
    step: FaultStep | None = Field(default=None, description="The step applied, if any.")
    latency_ms: float = Field(default=0.0, ge=0.0, description="Recorded, never slept.")
    source_neatlogs_trace_id: str | None = None

    @property
    def is_error(self) -> bool:
        """Whether the agent should see an error rather than a (possibly mangled) result."""
        return self.step is not None and self.step.kind in {"http_error", "timeout"}

    def error_payload(self) -> dict[str, JsonValue]:
        """The typed error body for an error-kind step.

        Shaped like a real service's error so a retry decision has something to act on:
        an HTTP status, a stable code, a ``retry_after_ms`` hint, and an explicit
        ``transient`` flag. The flag matters because the incident this tier replays *is*
        an agent mistaking a transient failure for a factual negative.
        """
        if self.step is None or not self.is_error:  # pragma: no cover - guarded by callers
            raise ValueError("error_payload() is only valid for an error-kind fault step")
        step = self.step
        if step.kind == "timeout":
            return {
                "error": {
                    "type": step.error_type or "TimeoutError",
                    "code": "upstream_timeout",
                    "message": step.message or "the upstream service did not respond in time",
                    "transient": True,
                    "retry_after_ms": step.retry_after_ms,
                    "attempt": self.attempt,
                }
            }
        status = step.http_status
        transient = status in {408, 425, 429, 500, 502, 503, 504}
        return {
            "error": {
                "type": step.error_type or "HTTPError",
                "code": _http_code(status),
                "http_status": status,
                "message": step.message
                or f"the upstream service returned HTTP {status}",
                "transient": transient,
                "retry_after_ms": step.retry_after_ms,
                "attempt": self.attempt,
            }
        }


class FaultReplayer:
    """Applies a task's :class:`FaultScript` list to each tool call, in order.

    ``attempts`` is the mutable per-rollout counter map; pass the rollout's shared-state
    dict so the count survives across tool-server calls and lands on the trace.
    """

    def __init__(self, scripts: list[FaultScript], attempts: dict[str, int]) -> None:
        self._scripts = list(scripts)
        self._attempts = attempts

    def match(self, tool: str, arguments: dict[str, Any]) -> FaultScript | None:
        """The first script whose tool and argument subset match this call, if any.

        Declaration order is the tie-break, so a narrow script declared before a broad one
        wins. The compiler emits narrow-first for exactly that reason.
        """
        for script in self._scripts:
            if script.tool != tool:
                continue
            if all(arguments.get(key) == value for key, value in script.match.items()):
                return script
        return None

    def peek_attempt(self, tool: str, arguments: dict[str, Any]) -> int:
        """How many times this call site has already been faulted, without consuming one."""
        script = self.match(tool, arguments)
        if script is None:
            return 0
        return self._attempts.get(attempt_key(tool, script.match), 0)

    def consume(self, tool: str, arguments: dict[str, Any]) -> FaultOutcome:
        """Advance this call site's attempt counter and return the decision for this call.

        Called exactly once per dispatched tool call, *after* Tier 3 argument validation:
        a call rejected by the boundary guard never reached the upstream service in
        production either, so it must not burn a fault attempt. Otherwise an agent could
        exhaust a 429 by sending malformed arguments and then get a clean first read.
        """
        script = self.match(tool, arguments)
        if script is None:
            return FaultOutcome(applied=False, attempt=1)
        key = attempt_key(tool, script.match)
        attempt = self._attempts.get(key, 0) + 1
        self._attempts[key] = attempt
        step = script.step_for_attempt(attempt)
        return FaultOutcome(
            applied=step.kind != "ok",
            attempt=attempt,
            step=step,
            latency_ms=step.latency_ms or 0.0,
            source_neatlogs_trace_id=script.source_neatlogs_trace_id,
        )


def apply_payload_fault(step: FaultStep, payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Mangle a successful response the way production mangled it.

    Handles the three non-error faults:

    * ``truncated_json`` returns the serialized body cut at :attr:`FaultStep.truncate_at`
      bytes, wrapped so the agent sees that it got a partial body rather than a dict with
      missing keys. A real truncated response is unparseable, and an agent that treats it
      as authoritative is the failure being reproduced.
    * ``empty_result`` empties every list-valued key and marks the response explicitly, so
      the typed payload distinguishes "nothing matched" from "nothing exists" -- the
      distinction the harness's own system prompt demands and the incident violates.
    * ``stale_timestamp`` shifts every ISO-8601-looking string value, so a policy window
      computed from the response is wrong in exactly the way production's was.
    """
    if step.kind == "truncated_json":
        body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        cut = body[: step.truncate_at]
        return {
            "partial_response": True,
            "reason": "the upstream response body was truncated in transit",
            "bytes_received": len(cut),
            "body_fragment": cut,
        }
    if step.kind == "empty_result":
        emptied: dict[str, JsonValue] = {}
        for key, value in payload.items():
            emptied[key] = [] if isinstance(value, list) else value
        emptied["result_is_empty"] = True
        emptied["result_is_empty_note"] = (
            "no records matched this query; this is not evidence that no such record exists"
        )
        return emptied
    if step.kind == "stale_timestamp":
        return _shift_timestamps(payload, days=step.stale_by_days or 0)
    return payload


def _shift_timestamps(value: Any, *, days: int) -> Any:
    from datetime import datetime, timedelta

    if isinstance(value, dict):
        return {key: _shift_timestamps(item, days=days) for key, item in value.items()}
    if isinstance(value, list):
        return [_shift_timestamps(item, days=days) for item in value]
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return value
        return (parsed + timedelta(days=days)).isoformat()
    return value


def _http_code(status: int | None) -> str:
    return {
        408: "request_timeout",
        425: "too_early",
        429: "rate_limited",
        500: "internal_error",
        502: "bad_gateway",
        503: "service_unavailable",
        504: "gateway_timeout",
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        409: "conflict",
        422: "unprocessable_entity",
    }.get(status or 0, "upstream_error")
