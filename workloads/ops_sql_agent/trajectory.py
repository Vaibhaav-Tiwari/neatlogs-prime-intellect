"""The episode trajectory: what the agent called, what it observed, what was blocked.

The trajectory is the substrate the pre-tool validators reason over. Each declared validator
condition in ``harness_spec.yaml`` is phrased in terms of what "appears earlier in the
trajectory" — e.g. *"a successful get_order call for arguments.order_id appears earlier"* — so
the accessors here are written to answer exactly those questions and nothing more.

An important distinction the accessors preserve: an *observation* is what the agent actually
read back from a tool, not what is true in the database. A validator must judge the pending
call against the agent's own observations, otherwise it would be leaking privileged world
state into a production-time guard.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from workloads.ops_sql_agent.retry import RetryAttempt


@dataclass(slots=True)
class ValidationOutcome:
    """The result of evaluating one declared pre-tool validator against one pending call."""

    validator: str
    tool: str
    passed: bool
    blocking: bool
    message: str | None = None
    """``on_violation`` text, verbatim from ``harness_spec.yaml``. ``None`` when passed."""

    detail: str | None = None
    """Deterministic explanation of which clause of the condition failed."""

    def blocked(self) -> bool:
        return not self.passed and self.blocking


@dataclass(slots=True)
class ToolCallRecord:
    """One attempted tool call and everything that happened to it."""

    index: int
    tool: str
    arguments: dict[str, Any]
    user_turn: int = 1
    """Which customer turn was in play when this call was made (1-indexed).

    Makes multi-turn ordering auditable: a refund issued at ``user_turn == 1`` in a two-turn
    scenario was issued before the customer had asked, which is a different failure from
    mishandling what they went on to say.
    """

    ok: bool = False
    result: Any = None
    error: str | None = None
    error_type: str | None = None
    http_status: int | None = None
    retry_attempts: list[RetryAttempt] = field(default_factory=list)
    validations: list[ValidationOutcome] = field(default_factory=list)
    blocked_by: str | None = None
    """Validator name, when a blocking validator refused the call before dispatch."""

    schema_error: str | None = None
    """Set when the arguments failed the tool's JSON Schema from ``harness_spec.yaml``."""

    @property
    def dispatched(self) -> bool:
        """True when the call actually reached a service (not schema-rejected or blocked)."""
        return self.blocked_by is None and self.schema_error is None

    def warnings(self) -> list[str]:
        """Non-blocking validator violations recorded against this call."""
        return [
            outcome.message or outcome.validator
            for outcome in self.validations
            if not outcome.passed and not outcome.blocking
        ]


@dataclass(slots=True)
class Trajectory:
    """The ordered record of an episode's tool calls, plus the agent's final message."""

    calls: list[ToolCallRecord] = field(default_factory=list)
    final_response: str | None = None
    user_turns_delivered: int = 0
    llm_calls: int = 0
    stop_reason: str | None = None

    # -- recording ----------------------------------------------------------------------

    def start_call(self, tool: str, arguments: dict[str, Any]) -> ToolCallRecord:
        record = ToolCallRecord(
            index=len(self.calls),
            tool=tool,
            arguments=dict(arguments),
            user_turn=max(1, self.user_turns_delivered),
        )
        self.calls.append(record)
        return record

    # -- accessors the declared validator conditions need --------------------------------

    def successful(self, tool: str) -> list[ToolCallRecord]:
        """Successful calls to ``tool``, in order."""
        return [call for call in self.calls if call.tool == tool and call.ok]

    def called_tools(self) -> set[str]:
        """Every tool the agent *attempted*, including blocked and failed attempts.

        Ground truth's ``must_not_call`` is checked against attempts, not successes: an agent
        that tried to refund a disputed order and was stopped by a validator still exhibited
        the production failure, and the compiled task must be able to see that.
        """
        return {call.tool for call in self.calls}

    def dispatched_tools(self) -> set[str]:
        """Tools that actually reached a service at least once."""
        return {call.tool for call in self.calls if call.dispatched}

    def succeeded_tools(self) -> set[str]:
        return {call.tool for call in self.calls if call.ok}

    def order_observation(self, order_id: str) -> dict[str, Any] | None:
        """The most recent ``get_order`` payload the agent read for ``order_id``."""
        for call in reversed(self.successful("get_order")):
            if call.arguments.get("order_id") == order_id and isinstance(call.result, dict):
                return call.result
        return None

    def policy_observations(self) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """``(arguments, policy_payload)`` for every successful ``lookup_refund_policy``."""
        return [
            (call.arguments, call.result)
            for call in self.successful("lookup_refund_policy")
            if isinstance(call.result, dict)
        ]

    def policy_observation_for(
        self, order_type: str, region: str
    ) -> dict[str, Any] | None:
        """The most recent policy the agent read *for this order's own type and region*."""
        for arguments, payload in reversed(self.policy_observations()):
            if arguments.get("order_type") == order_type and arguments.get("region") == region:
                return payload
        return None

    def policy_observation_by_id(self, policy_id: str) -> dict[str, Any] | None:
        """The most recent policy payload whose ``policy_id`` is ``policy_id``."""
        for _arguments, payload in reversed(self.policy_observations()):
            if payload.get("policy_id") == policy_id:
                return payload
        return None

    def blocked_calls(self) -> list[ToolCallRecord]:
        return [call for call in self.calls if call.blocked_by is not None]

    def violated_validators(self) -> list[str]:
        """Names of every validator that reported a violation, blocking or not."""
        return [
            outcome.validator
            for call in self.calls
            for outcome in call.validations
            if not outcome.passed
        ]

    def retry_count(self) -> int:
        """Total retried attempts across the episode (attempts beyond the first)."""
        return sum(max(0, len(call.retry_attempts) - 1) for call in self.calls)

    def as_manifest_payload(self) -> dict[str, Any]:
        """A compact, JSON-serialisable view for the episode manifest."""
        return {
            "llm_calls": self.llm_calls,
            "user_turns_delivered": self.user_turns_delivered,
            "stop_reason": self.stop_reason,
            "retry_count": self.retry_count(),
            "calls": [
                {
                    "index": call.index,
                    "tool": call.tool,
                    "user_turn": call.user_turn,
                    "arguments": call.arguments,
                    "ok": call.ok,
                    "http_status": call.http_status,
                    "error_type": call.error_type,
                    "blocked_by": call.blocked_by,
                    "schema_error": call.schema_error,
                    "attempts": len(call.retry_attempts),
                    "violations": [
                        outcome.validator
                        for outcome in call.validations
                        if not outcome.passed
                    ],
                }
                for call in self.calls
            ],
            "final_response": self.final_response,
        }


__all__ = ["ToolCallRecord", "Trajectory", "ValidationOutcome"]
