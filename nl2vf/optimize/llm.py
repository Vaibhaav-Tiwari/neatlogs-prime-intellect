"""The optimizer-side inference surface: one text call, three consumers, two implementations.

Three parts of this subsystem need a model that is *not* the agent under evaluation:

* Variant B1's coding agent, which patches ``harness_spec.yaml`` from an incident brief;
* Variant B2's GEPA reflection LM, which proposes an improved system prompt;
* Variant B4's answer-blind judge, which ranks candidate trajectories.

All three want the same thing -- system prompt in, text out -- so they share
:class:`TextCompleter`. :class:`AnthropicTextCompleter` is the real one, through the official
``anthropic`` SDK Messages API with ``base_url`` taken from ``$ANTHROPIC_BASE_URL`` and a
placeholder key, because the relay supplies the credential (SPEC.md §9.17). The model is
``claude-haiku-4-5-20251001``: current-generation ids are 429-throttled on this relay, so this
is not a cost choice, it is the only id that works.

:class:`ScriptedCompleter` is the offline one, and it is what the whole test suite runs on --
no inference, no network, deterministic. It records every prompt it was given, which is how
``tests/test_optimize_b1.py`` asserts that Variant B1's prompt contains the incident brief and
**nothing from the compiled verifier**: B1's premise is that the coding agent sees only the
brief, and the only way to know that held is to inspect what was actually sent.

Every real call goes through a :class:`~nl2vf.optimize.budget.Budget` reservation *before* the
request, so a run stops under the ceiling rather than over it.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from nl2vf.contracts import TokenUsage
from nl2vf.optimize.budget import Budget, actual_cost, estimate_message_cost

__all__ = [
    "Completion",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL",
    "AnthropicTextCompleter",
    "CompleterError",
    "ScriptExhausted",
    "ScriptedCompleter",
    "TextCompleter",
    "load_scripted_completer",
    "save_transcript",
]

DEFAULT_MODEL = "claude-haiku-4-5-20251001"
"""SPEC.md §9.17: current-generation ids are 429-throttled on this relay. Not a cost choice."""

DEFAULT_MAX_TOKENS = 4096


class CompleterError(RuntimeError):
    """The provider could not be reached, or refused the request."""


class ScriptExhausted(RuntimeError):
    """A scripted completer was asked for more replies than it holds.

    Raised rather than returning filler: a test whose optimizer made more model calls than the
    script anticipated has diverged from the behaviour it meant to assert, and should fail
    loudly instead of quietly passing on an empty reply.
    """


@dataclass(frozen=True, slots=True)
class Completion:
    """One model reply, with whatever usage the provider reported."""

    text: str
    model: str
    usage: TokenUsage | None = None
    latency_ms: float = 0.0


@runtime_checkable
class TextCompleter(Protocol):
    """System prompt plus user prompt in, text out. The whole optimizer-side LLM surface."""

    model: str

    def complete(
        self, *, system: str, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> Completion: ...


@dataclass(slots=True)
class ScriptedCompleter:
    """Replays a fixed list of replies. No network, no inference, fully deterministic.

    :attr:`calls` records every ``(system, prompt)`` pair, so a test can assert on what was
    *sent* and not only on what came back. That is the only way to check a negative -- "the
    compiled verifier never appeared in Variant B1's prompt" is a property of the request.
    """

    replies: list[str]
    model: str = "scripted-completer"
    calls: list[tuple[str, str]] = field(default_factory=list)
    cursor: int = 0

    def complete(
        self, *, system: str, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> Completion:
        self.calls.append((system, prompt))
        if self.cursor >= len(self.replies):
            raise ScriptExhausted(
                f"ScriptedCompleter ran out of replies after {self.cursor} call(s); the "
                f"optimizer asked for another completion. Extend the script, or fix the loop's "
                f"termination condition."
            )
        reply = self.replies[self.cursor]
        self.cursor += 1
        return Completion(text=reply, model=self.model, usage=None)

    @property
    def prompts(self) -> tuple[str, ...]:
        return tuple(prompt for _, prompt in self.calls)


def load_scripted_completer(path: Path | str, *, model: str | None = None) -> ScriptedCompleter:
    """Build a :class:`ScriptedCompleter` from a recorded transcript on disk.

    The transcript is ``{"model": str, "replies": [str, ...]}`` -- the shape
    :func:`save_transcript` writes. Recorded replies let a test exercise the real parsing and
    acceptance path against real model output without the network.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return ScriptedCompleter(
        replies=list(payload["replies"]),
        model=model or payload.get("model", "recorded"),
    )


def save_transcript(path: Path | str, completions: Sequence[Completion]) -> Path:
    """Record completions as a replayable transcript, so a live run becomes an offline fixture."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "model": completions[0].model if completions else DEFAULT_MODEL,
                "replies": [completion.text for completion in completions],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return target


@dataclass(slots=True)
class AnthropicTextCompleter:
    """The real backend: ``anthropic`` SDK Messages API via ``$ANTHROPIC_BASE_URL``.

    ``api_key`` defaults to a placeholder because the relay supplies the real credential and
    the SDK only requires the field to be set (SPEC.md §9.17). No ``temperature`` is sent: the
    pinned SDK (2.x) removed it from ``Messages.create()`` and passing it raises ``TypeError``
    before the request leaves the process -- a trap Agent 1 already paid for once.

    Every call reserves from :attr:`budget` **before** the request and settles at the reported
    usage afterwards, so the ceiling binds in advance.
    """

    model: str = DEFAULT_MODEL
    budget: Budget | None = None
    api_key: str | None = None
    base_url: str | None = None
    attempts: int = 3
    backoff_seconds: float = 2.0
    sleeper: Callable[[float], None] = time.sleep
    completions: list[Completion] = field(default_factory=list)
    _client: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            import anthropic
        except ModuleNotFoundError as exc:  # pragma: no cover - declared dependency
            raise CompleterError(
                "the `anthropic` package is required for AnthropicTextCompleter; the offline "
                "test suite uses ScriptedCompleter and needs neither it nor the network"
            ) from exc
        self._client = anthropic.Anthropic(
            api_key=self.api_key or os.environ.get("ANTHROPIC_API_KEY") or "proxy-managed",
            base_url=self.base_url or os.environ.get("ANTHROPIC_BASE_URL") or None,
            max_retries=0,  # retried here, so the attempts are bounded and observable
        )

    def complete(
        self, *, system: str, prompt: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> Completion:
        token: int | None = None
        if self.budget is not None:
            self.budget.require_paid(f"one {self.model} completion")
            token = self.budget.reserve(
                estimate_message_cost(
                    self.model,
                    prompt_chars=len(system) + len(prompt),
                    max_output_tokens=max_tokens,
                )
            )

        started = time.perf_counter()
        last: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                raw = self._client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
            except Exception as exc:  # noqa: BLE001 - classified below
                last = exc
                if attempt == self.attempts or not _is_transient(exc):
                    if token is not None and self.budget is not None:
                        self.budget.settle(token, 0.0)
                    raise CompleterError(
                        f"{self.model} call failed on attempt {attempt}/{self.attempts}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                self.sleeper(self.backoff_seconds * (2 ** (attempt - 1)))
                continue

            usage = _usage_from(raw)
            completion = Completion(
                text=_text_from(raw),
                model=self.model,
                usage=usage,
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            if token is not None and self.budget is not None:
                self.budget.settle(token, actual_cost(self.model, usage))
            self.completions.append(completion)
            return completion

        if token is not None and self.budget is not None:  # pragma: no cover - loop always returns
            self.budget.settle(token, 0.0)
        raise CompleterError("retry loop exited without a response") from last


def _is_transient(exc: Exception) -> bool:
    """429/5xx and connection errors are worth another attempt; a 4xx shape error is not."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status == 429 or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError))


def _text_from(raw: Any) -> str:
    """Concatenate the response's text blocks. Non-text blocks are skipped, not stringified."""
    parts: list[str] = []
    for block in getattr(raw, "content", ()) or ():
        if getattr(block, "type", None) == "text":
            parts.append(str(getattr(block, "text", "")))
    return "".join(parts)


def _usage_from(raw: Any) -> TokenUsage | None:
    """Read usage, keeping the three input categories separate.

    Cache tokens are **additional to** ``input_tokens``, not included in it, so they are
    carried through as their own fields rather than folded in -- a cost axis that merged them
    would price cache reads at the full input rate (10x their real cost) or omit them entirely.
    """
    usage = getattr(raw, "usage", None)
    if usage is None:
        return None
    prompt = getattr(usage, "input_tokens", None)
    completion = getattr(usage, "output_tokens", None)
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    cache_write = getattr(usage, "cache_creation_input_tokens", None)
    cache_read = getattr(usage, "cache_read_input_tokens", None)
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cache_creation_input_tokens=cache_write if isinstance(cache_write, int) else None,
        cache_read_input_tokens=cache_read if isinstance(cache_read, int) else None,
    )
