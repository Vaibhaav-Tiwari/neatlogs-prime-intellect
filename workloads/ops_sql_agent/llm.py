"""Provider-neutral LLM client interface, plus a real backend and a scripted fake.

The agent loop talks only to :class:`LLMClient`. Two implementations ship:

* :class:`AnthropicLLMClient` — the real backend. It reaches the Anthropic Messages API
  through ``ANTHROPIC_BASE_URL`` and needs **no API key** in this sandbox: the AO model proxy
  authenticates the call. Verified empirically — ``/v1/models`` and
  ``/v1/messages/count_tokens`` return 200, and ``claude-haiku-4-5-20251001`` returns real
  completions including ``stop_reason="tool_use"``. Current-generation model ids are
  rate-limited to 429 on completions through the same proxy, which is why the default model is
  the Haiku 4.5 snapshot. A cheap model is also what SPEC.md's zero-GPU premise wants.

* :class:`ScriptedLLMClient` — a deterministic fake that replays a fixed sequence of
  responses. The entire test suite runs on it, so tests need no inference and no network.

The message/content shapes here are deliberately small and provider-neutral so a second
backend is an adapter, not a rewrite.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
"""The model verified to return real completions (including tool use) through the AO proxy."""

DEFAULT_MAX_TOKENS = 2048

Role = Literal["user", "assistant"]


# --------------------------------------------------------------------------------------
# Neutral wire shapes
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str


@dataclass(frozen=True, slots=True)
class ToolUseBlock:
    """A tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    """The observation returned to the model for a previous :class:`ToolUseBlock`."""

    tool_use_id: str
    content: str
    is_error: bool = False


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    blocks: tuple[ContentBlock, ...]

    @classmethod
    def user_text(cls, text: str) -> Message:
        return cls(role="user", blocks=(TextBlock(text),))


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """A tool exposed to the model, built straight from ``harness_spec.yaml``."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolUseBlock, ...] = ()
    stop_reason: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""

    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


@runtime_checkable
class LLMClient(Protocol):
    """The only inference surface the agent loop depends on."""

    model: str

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------------------
# Scripted fake
# --------------------------------------------------------------------------------------


class ScriptExhaustedError(RuntimeError):
    """The scripted client was asked for more turns than the script provides.

    Raised rather than returning a filler response: a test whose agent loop ran longer than
    the script anticipated has diverged from the behaviour it meant to assert, and should fail
    loudly instead of quietly passing on an empty turn.
    """


ScriptStep = LLMResponse | Callable[[Sequence[Message]], LLMResponse]


@dataclass(slots=True)
class ScriptedLLMClient:
    """Replays a fixed sequence of responses. No network, no inference, fully deterministic.

    A step may be a literal :class:`LLMResponse`, or a callable receiving the conversation so
    far — useful for a fake that must echo an id it was just told about.
    """

    steps: list[ScriptStep]
    model: str = "scripted-fake"
    calls: list[tuple[str, tuple[Message, ...]]] = field(default_factory=list)
    _cursor: int = 0

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
    ) -> LLMResponse:
        self.calls.append((system, tuple(messages)))
        if self._cursor >= len(self.steps):
            raise ScriptExhaustedError(
                f"ScriptedLLMClient ran out of steps after {self._cursor} call(s); "
                f"the agent loop asked for another completion. Extend the script or fix the "
                f"loop's termination condition."
            )
        step = self.steps[self._cursor]
        self._cursor += 1
        response = step(messages) if callable(step) else step
        return response

    @property
    def consumed(self) -> int:
        return self._cursor


def say(text: str) -> LLMResponse:
    """Script helper: a final assistant message with no tool calls."""
    return LLMResponse(text=text, stop_reason="end_turn", model="scripted-fake")


def call_tool(name: str, arguments: dict[str, Any], *, text: str = "", uid: str | None = None):
    """Script helper: one tool call."""
    return LLMResponse(
        text=text,
        tool_calls=(ToolUseBlock(id=uid or f"call_{name}", name=name, arguments=arguments),),
        stop_reason="tool_use",
        model="scripted-fake",
    )


def call_tools(*calls: ToolUseBlock, text: str = "") -> LLMResponse:
    """Script helper: several tool calls in one assistant turn."""
    return LLMResponse(
        text=text, tool_calls=tuple(calls), stop_reason="tool_use", model="scripted-fake"
    )


# --------------------------------------------------------------------------------------
# Real backend
# --------------------------------------------------------------------------------------


class LLMTransportError(RuntimeError):
    """The provider could not be reached, or refused the request after transport retries."""


@dataclass(slots=True)
class AnthropicLLMClient:
    """Anthropic Messages API backend, routed through ``ANTHROPIC_BASE_URL``.

    ``api_key`` is a placeholder by default because the AO model proxy supplies the real
    credential; the SDK merely requires the field to be set. Pass an explicit key to talk to
    the public API directly.

    The bounded retry here is *transport-level* and intentionally separate from the harness
    ``retry_policy``, which governs the agent's own recovery from tool errors. Conflating them
    would let a provider hiccup masquerade as the tool-failure behaviour an episode is
    measuring.
    """

    model: str = DEFAULT_MODEL
    max_tokens: int = DEFAULT_MAX_TOKENS
    api_key: str | None = None
    base_url: str | None = None
    transport_attempts: int = 4
    transport_backoff_seconds: float = 2.0
    sleeper: Callable[[float], None] = time.sleep
    _client: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            import anthropic
        except ModuleNotFoundError as exc:  # pragma: no cover - dependency is declared
            raise LLMTransportError(
                "the `anthropic` package is required for AnthropicLLMClient; "
                "tests use ScriptedLLMClient and need neither it nor the network"
            ) from exc
        base_url = self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or None
        self._client = anthropic.Anthropic(
            api_key=self.api_key or os.environ.get("ANTHROPIC_API_KEY") or "proxy-managed",
            base_url=base_url,
            max_retries=0,  # retries are handled here so they are observable and bounded
        )

    @property
    def raw_client(self) -> Any:
        """The underlying SDK client, so instrumentation can ``neatlogs.wrap`` it."""
        return self._client

    def attach(self, wrapped: Any) -> None:
        """Adopt an instrumented client (see :mod:`instrumentation`).

        ``neatlogs.wrap`` patches the client in place and returns the same object, so this is
        normally a no-op reassignment. It stays explicit because that in-place behaviour is an
        implementation detail of the SDK, not a contract.
        """
        self._client = wrapped

    def build_payload(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
    ) -> dict[str, Any]:
        """The exact kwargs handed to ``messages.create``. Separated out so it is testable."""
        # Deliberately no `temperature`: the installed anthropic SDK (2.x) removed it from
        # `Messages.create()`, and passing it raises `TypeError` before the request is ever
        # sent. Found the hard way on the first live run; `build_payload` is now covered by a
        # test that checks every key against the installed SDK's own signature.
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [_to_anthropic_message(message) for message in messages],
        }
        if tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ]
        return payload

    def complete(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolDefinition],
    ) -> LLMResponse:
        payload = self.build_payload(system=system, messages=messages, tools=tools)
        last_error: Exception | None = None
        for attempt in range(1, self.transport_attempts + 1):
            try:
                raw = self._client.messages.create(**payload)
            except Exception as exc:  # noqa: BLE001 - classified below
                last_error = exc
                if attempt == self.transport_attempts or not _is_transient_transport(exc):
                    raise LLMTransportError(
                        f"provider call failed on attempt {attempt}/{self.transport_attempts}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                self.sleeper(self.transport_backoff_seconds * (2 ** (attempt - 1)))
                continue
            return _from_anthropic_response(raw)
        raise LLMTransportError("transport retry loop exited without a response") from last_error


def _is_transient_transport(exc: Exception) -> bool:
    """429/5xx and connection errors are worth another attempt; 4xx auth/shape errors are not."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    return type(exc).__name__ in {
        "APIConnectionError",
        "APITimeoutError",
        "ConnectionResetError",
        "TimeoutError",
    }


def _to_anthropic_message(message: Message) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            content.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolUseBlock):
            content.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.arguments,
                }
            )
        elif isinstance(block, ToolResultBlock):
            content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "content": block.content,
                    "is_error": block.is_error,
                }
            )
    return {"role": message.role, "content": content}


def _from_anthropic_response(raw: Any) -> LLMResponse:
    texts: list[str] = []
    tool_calls: list[ToolUseBlock] = []
    for block in getattr(raw, "content", []) or []:
        kind = getattr(block, "type", None)
        if kind == "text":
            texts.append(getattr(block, "text", ""))
        elif kind == "tool_use":
            arguments = getattr(block, "input", {}) or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {"__unparsed__": arguments}
            tool_calls.append(
                ToolUseBlock(
                    id=getattr(block, "id", "") or f"call_{len(tool_calls)}",
                    name=getattr(block, "name", ""),
                    arguments=dict(arguments),
                )
            )
    usage = getattr(raw, "usage", None)
    return LLMResponse(
        text="\n".join(part for part in texts if part).strip(),
        tool_calls=tuple(tool_calls),
        stop_reason=getattr(raw, "stop_reason", None),
        input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
        output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        model=str(getattr(raw, "model", "") or ""),
    )


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL",
    "AnthropicLLMClient",
    "LLMClient",
    "LLMResponse",
    "LLMTransportError",
    "Message",
    "ScriptExhaustedError",
    "ScriptedLLMClient",
    "TextBlock",
    "ToolDefinition",
    "ToolResultBlock",
    "ToolUseBlock",
    "call_tool",
    "call_tools",
    "say",
]
