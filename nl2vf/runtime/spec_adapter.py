"""Translate ``harness_spec.yaml`` into the concrete inputs an agent loop needs.

This module is the load-bearing half of SPEC.md §3 invariant 1. The production agent
and the ``verifiers`` ``Harness`` must be the *same* artifact, which in practice means
one rule:

    **The system prompt handed to the model is byte-identical to
    ``HarnessSpec.system_prompt``.**

Nothing is prepended, appended, templated or re-wrapped. :func:`system_prompt` is a
verbatim passthrough, and ``tests/test_spec_adapter.py`` asserts byte-equality against
the repo's real ``harness_spec.yaml`` so that any future framing fails CI loudly. This
matters because the failure mode it prevents is invisible: the built-in ``verifiers``
``bash`` harness silently prepends two sentences of its own
("You are a coding agent. You have access to a bash tool...") ahead of the task prompt,
and the real ``claude-code`` harness run outside a container inherits the *host's*
tool surface. See ``docs/PREFLIGHT.md`` §12.

Everything else here is derived from the spec too -- nothing about the agent's tools,
retries or few-shot examples is hardcoded:

* :func:`openai_tools` renders ``HarnessSpec.tools`` as OpenAI function-tool
  definitions, carrying each ``json_schema`` through unchanged so the Tier 3 boundary
  guard and the model see the same contract.
* :func:`exemplar_messages` renders ``HarnessSpec.exemplars`` as few-shot *messages*
  rather than prompt text, precisely so the system prompt stays byte-identical.
* :class:`RetryPlan` implements ``HarnessSpec.retry_policy``.
* :class:`BoundaryGuard` enforces the part of ``pre_tool_validators`` that is
  mechanically decidable from the spec (JSON Schema argument validation). The prose
  ``condition`` fields are *not* enforced here -- see :class:`BoundaryGuard` for why,
  and for the seam the compiler uses to bind real predicates.

This module imports nothing beyond the standard library and ``nl2vf.contracts``; in
particular it does not import ``verifiers``, so it is testable with no container, no
inference and no optional extras.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from nl2vf.contracts import Exemplar, HarnessSpec, PreToolValidator, RetryPolicy, ToolSpec

__all__ = [
    "BoundaryGuard",
    "GuardContext",
    "GuardOutcome",
    "RetryPlan",
    "ValidatorPredicate",
    "exemplar_messages",
    "initial_messages",
    "openai_tools",
    "system_prompt",
    "tool_names",
    "validators_for_tool",
]


# --------------------------------------------------------------------------- prompt


def system_prompt(spec: HarnessSpec) -> str:
    """The system prompt, verbatim.

    Deliberately trivial, and deliberately the only way this package obtains a system
    prompt. Invariant 1 holds exactly because there is no other code path: a harness
    that wants to add framing has to edit ``harness_spec.yaml``, where the change is
    versioned, provenance-stamped and visible in review.
    """
    return spec.system_prompt


# ---------------------------------------------------------------------------- tools


def _tool_description(tool: ToolSpec) -> str:
    """The model-facing description: the spec description, plus its documented return
    shape when one is declared.

    The ``returns`` field exists in the contract to tell the model what comes back, and
    OpenAI function definitions have nowhere else to put it. The join is a single blank
    line so the rendering is stable and diffable.
    """
    if tool.returns is None:
        return tool.description
    return f"{tool.description}\n\nReturns: {tool.returns}"


def openai_tools(spec: HarnessSpec) -> list[dict[str, Any]]:
    """Render ``spec.tools`` as OpenAI Chat Completions function tools.

    Each ``json_schema`` is passed through unchanged (a deep copy, so a caller mutating
    the result cannot corrupt the loaded spec). Tool order follows the spec, since
    ordering is part of the artifact an optimizer may evolve.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": _tool_description(tool),
                "parameters": json.loads(json.dumps(tool.json_schema)),
            },
        }
        for tool in spec.tools
    ]


def tool_names(spec: HarnessSpec) -> list[str]:
    """Declared tool names, in spec order."""
    return [tool.name for tool in spec.tools]


# ------------------------------------------------------------------------ exemplars


def _render_exemplar(exemplar: Exemplar) -> Iterator[dict[str, Any]]:
    """One exemplar as a user turn plus a single assistant turn.

    Few-shot exemplars are delivered as *messages*, not as prompt text, so that
    :func:`system_prompt` can stay a verbatim passthrough. They are rendered as plain
    text rather than synthetic ``tool_calls`` on purpose: fabricated tool-call ids in
    the history confuse strict providers and would pollute ``trace.nodes`` with calls
    that never happened, which Gate 2A would then have to filter back out.
    """
    yield {"role": "user", "content": exemplar.user_input}

    lines: list[str] = []
    if exemplar.situation:
        lines.append(f"[situation] {exemplar.situation}")
    for index, step in enumerate(exemplar.steps, start=1):
        if step.thought:
            lines.append(f"[{index}] thought: {step.thought}")
        if step.tool is not None:
            arguments = json.dumps(step.arguments, sort_keys=True, separators=(", ", ": "))
            lines.append(f"[{index}] call: {step.tool}({arguments})")
        if step.observation:
            lines.append(f"[{index}] observation: {step.observation}")
    lines.append(exemplar.final_response)
    yield {"role": "assistant", "content": "\n".join(lines)}


def exemplar_messages(spec: HarnessSpec) -> list[dict[str, Any]]:
    """All exemplars as alternating few-shot user/assistant messages, in spec order."""
    return [message for exemplar in spec.exemplars for message in _render_exemplar(exemplar)]


def initial_messages(spec: HarnessSpec, task_prompt: str) -> list[dict[str, Any]]:
    """The full opening conversation: system prompt, few-shot exemplars, task prompt.

    The system message content is ``spec.system_prompt`` with no modification; callers
    that need the prompt delivered by the framework instead (``verifiers`` harnesses set
    ``APPENDS_SYSTEM_PROMPT`` and emit it themselves) should use :func:`system_prompt`
    and :func:`exemplar_messages` separately.
    """
    return [
        {"role": "system", "content": system_prompt(spec)},
        *exemplar_messages(spec),
        {"role": "user", "content": task_prompt},
    ]


# -------------------------------------------------------------------------- retries


@dataclass(frozen=True)
class RetryPlan:
    """``HarnessSpec.retry_policy``, made executable.

    The same object drives the production agent and the compiled harness, so a B3
    mutation of the retry surface changes both. ``jitter`` is applied through an
    injectable ``rng`` so tests are deterministic.
    """

    policy: RetryPolicy
    rng: random.Random | None = None

    @property
    def max_attempts(self) -> int:
        return self.policy.max_attempts

    def should_retry(
        self, *, attempt: int, http_status: int | None = None, error_type: str | None = None
    ) -> bool:
        """Whether a failed attempt is worth repeating.

        ``attempt`` is 1-based: the first try is attempt 1, so the last attempt that may
        still retry is ``max_attempts - 1``.
        """
        if attempt >= self.policy.max_attempts:
            return False
        if http_status is not None and http_status in self.policy.retry_on_http_status:
            return True
        return error_type is not None and error_type in self.policy.retry_on_error_types

    def delay_for(self, attempt: int) -> float:
        """Seconds to wait after a failed 1-based ``attempt`` before the next one.

        Exponential backoff; with ``jitter`` the delay is scaled by a factor in
        ``[0.5, 1.0]`` ("full jitter" halved), which keeps it bounded by the
        un-jittered delay so a retry schedule can never exceed its nominal budget.
        """
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1, got {attempt}")
        base = self.policy.backoff_seconds * (self.policy.backoff_multiplier ** (attempt - 1))
        if not self.policy.jitter:
            return base
        rng = self.rng if self.rng is not None else random.Random()
        return base * (0.5 + 0.5 * rng.random())

    def schedule(self) -> list[float]:
        """The un-jittered delay after each attempt that may be retried."""
        return [self.delay_for(attempt) for attempt in range(1, self.policy.max_attempts)]


# ------------------------------------------------------------------ boundary guard


ValidatorPredicate = Callable[["GuardContext"], bool]
"""A real implementation of a ``PreToolValidator.condition``, bound by name.

Returns ``True`` when the condition HOLDS (the call is allowed to proceed).
"""


@dataclass(frozen=True)
class GuardContext:
    """What a bound validator predicate gets to inspect before a tool call runs."""

    tool: str
    arguments: Mapping[str, Any]
    history: Sequence[Mapping[str, Any]]
    """Messages so far, oldest first, in OpenAI wire shape."""


@dataclass(frozen=True)
class GuardOutcome:
    """The decision for one pending tool call."""

    allowed: bool
    message: str | None = None
    """The typed error to hand back to the model when ``allowed`` is False."""
    violated: str | None = None
    """Name of the validator (or ``"<schema>"``) that refused the call."""
    advisory: tuple[str, ...] = ()
    """Non-blocking validators that did not hold; recorded, not enforced."""
    unenforceable: tuple[str, ...] = ()
    """Validators with no bound predicate, so this guard could not decide them."""


class BoundaryGuard:
    """Tier 3 boundary guard: decide whether a pending tool call may run.

    Two very different kinds of check live in ``HarnessSpec.pre_tool_validators``, and
    conflating them would be a silent correctness hole, so this class keeps them apart:

    **Mechanically decidable.** The tool must exist, and its arguments must satisfy the
    tool's ``json_schema`` (required keys, declared ``enum`` values, ``type``,
    ``pattern``, ``minimum``/``maximum``, ``minLength``, ``additionalProperties``). That
    is enforced here from the spec, and a violation returns a typed error payload rather
    than free text -- SPEC.md §5 Subsystem C Tier 3.

    **Not decidable from the spec.** ``PreToolValidator.condition`` is prose, e.g.
    *"a lookup_refund_policy call for this order's order_type and region appears earlier
    in the trajectory"*. There is no expression language behind it, so this guard does
    **not** evaluate it and does not pretend to. Each such validator is reported in
    :attr:`GuardOutcome.unenforceable` until a caller binds a real predicate with
    :meth:`bind`. ``nl2vf/rewards`` owns those predicates (Layer 1); this is the seam.

    A non-blocking validator (``blocking=False``) never refuses a call; a bound
    predicate that fails is recorded in :attr:`GuardOutcome.advisory` instead.
    """

    def __init__(self, spec: HarnessSpec) -> None:
        self._spec = spec
        self._tools = {tool.name: tool for tool in spec.tools}
        self._predicates: dict[str, ValidatorPredicate] = {}

    def bind(self, validator_name: str, predicate: ValidatorPredicate) -> None:
        """Attach a real implementation for one named validator."""
        known = {validator.name for validator in self._spec.pre_tool_validators}
        if validator_name not in known:
            raise KeyError(
                f"harness spec declares no pre-tool validator named {validator_name!r}; "
                f"declared: {sorted(known)}"
            )
        self._predicates[validator_name] = predicate

    @property
    def unbound(self) -> list[str]:
        """Declared validators with no bound predicate, so they cannot be enforced."""
        return [
            validator.name
            for validator in self._spec.pre_tool_validators
            if validator.name not in self._predicates
        ]

    def check(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]] = (),
    ) -> GuardOutcome:
        spec_tool = self._tools.get(tool)
        if spec_tool is None:
            return GuardOutcome(
                allowed=False,
                violated="<unknown-tool>",
                message=_typed_error(
                    "UnknownToolError",
                    f"no tool named {tool!r} is declared in the harness spec",
                    {"tool": tool, "declared": sorted(self._tools)},
                ),
            )

        if problem := _schema_violation(spec_tool.json_schema, arguments):
            return GuardOutcome(
                allowed=False,
                violated="<schema>",
                message=_typed_error(
                    "ToolArgumentSchemaError",
                    f"arguments for {tool!r} violate its declared schema: {problem}",
                    {"tool": tool, "problem": problem},
                ),
            )

        context = GuardContext(tool=tool, arguments=dict(arguments), history=list(history))
        advisory: list[str] = []
        unenforceable: list[str] = []
        for validator in validators_for_tool(self._spec, tool):
            predicate = self._predicates.get(validator.name)
            if predicate is None:
                unenforceable.append(validator.name)
                continue
            if predicate(context):
                continue
            if validator.blocking:
                return GuardOutcome(
                    allowed=False,
                    violated=validator.name,
                    message=validator.on_violation,
                    unenforceable=tuple(unenforceable),
                )
            advisory.append(validator.name)
        return GuardOutcome(
            allowed=True,
            advisory=tuple(advisory),
            unenforceable=tuple(unenforceable),
        )


def validators_for_tool(spec: HarnessSpec, tool: str) -> list[PreToolValidator]:
    """Validators guarding ``tool``, including wildcard (``"*"``) validators."""
    return [v for v in spec.pre_tool_validators if v.tool in ("*", tool)]


def _typed_error(code: str, message: str, detail: Mapping[str, Any]) -> str:
    """A realistic typed error payload, never ungrounded prose (Tier 3)."""
    return json.dumps({"error": {"code": code, "message": message, **detail}}, sort_keys=True)


# ------------------------------------------------------- minimal JSON Schema subset

_TYPES: dict[str, type | tuple[type, ...]] = {
    "object": dict,
    "array": list,
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
}


def _schema_violation(schema: Mapping[str, Any], arguments: Mapping[str, Any]) -> str | None:
    """Return why ``arguments`` violate ``schema``, or ``None`` if they satisfy it.

    A deliberately small, dependency-free subset of JSON Schema: the keywords actually
    used by ``harness_spec.yaml`` tool schemas. It is a *guard*, not a validator library
    -- it must never pass something invalid, and when it meets a keyword it does not
    know it ignores that keyword rather than guessing. Keep the set below in sync with
    what the compiler emits; an unknown keyword is silently permissive, which is why
    this is paired with the schema being part of the reviewed harness artifact.
    """
    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    for name in required:
        if name not in arguments:
            return f"missing required property {name!r}"

    if schema.get("additionalProperties") is False:
        for name in arguments:
            if name not in properties:
                return f"unexpected property {name!r} (additionalProperties is false)"

    for name, value in arguments.items():
        field_schema = properties.get(name)
        if not isinstance(field_schema, Mapping):
            continue
        if problem := _value_violation(name, field_schema, value):
            return problem
    return None


def _value_violation(name: str, schema: Mapping[str, Any], value: Any) -> str | None:
    declared = schema.get("type")
    if isinstance(declared, str) and declared in _TYPES:
        expected = _TYPES[declared]
        # bool is an int subclass; a boolean is never an acceptable integer/number.
        if declared in ("integer", "number") and isinstance(value, bool):
            return f"property {name!r} must be {declared}, got boolean"
        if not isinstance(value, expected):
            return f"property {name!r} must be {declared}, got {type(value).__name__}"

    if (choices := schema.get("enum")) is not None:
        if isinstance(choices, Sequence) and not isinstance(choices, str | bytes):
            if value not in choices:
                return f"property {name!r} must be one of {list(choices)!r}, got {value!r}"

    if isinstance(value, str):
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and re.search(pattern, value) is None:
            return f"property {name!r} must match pattern {pattern!r}, got {value!r}"
        min_length = schema.get("minLength")
        if isinstance(min_length, int) and len(value) < min_length:
            return f"property {name!r} must be at least {min_length} characters"
        max_length = schema.get("maxLength")
        if isinstance(max_length, int) and len(value) > max_length:
            return f"property {name!r} must be at most {max_length} characters"

    if isinstance(value, int | float) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, int | float) and value < minimum:
            return f"property {name!r} must be >= {minimum}, got {value!r}"
        maximum = schema.get("maximum")
        if isinstance(maximum, int | float) and value > maximum:
            return f"property {name!r} must be <= {maximum}, got {value!r}"
    return None
