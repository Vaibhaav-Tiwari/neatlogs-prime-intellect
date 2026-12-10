"""The harness-driven ops agent loop.

Everything that shapes this agent's behaviour is read from ``harness_spec.yaml`` at runtime
(SPEC.md §3 invariant 1):

* ``system_prompt`` — used verbatim as the system message.
* ``exemplars`` — rendered into the system message as few-shot failure-recovery examples.
  Only the *layout* is code; every word is the YAML's.
* ``tools`` — names, descriptions and argument JSON Schemas handed straight to the model.
* ``pre_tool_validators`` — evaluated before every dispatch, honouring each declared
  ``blocking`` flag.
* ``retry_policy`` — applied inside :class:`~workloads.ops_sql_agent.tools.ToolBox`.

No prompt text, tool schema, guard message or backoff number is written in Python. Mutating
the YAML (by hand or via ``vf-gepa``/harness co-evolution) changes this agent with no code
change, which is the only way the production agent and a compiled verifier harness can stay
the same artifact.

Span structure (verified kinds only — see :mod:`instrumentation`)::

    WORKFLOW  episode                      (episode.py)
      AGENT   ops_agent_loop               (this module)
        CHAIN     pre_tool_validators      (one per gated call; see instrumentation)
        TOOL      get_order | issue_refund | write_audit_log | escalate_to_human
        RETRIEVER search_tickets

LLM calls are traced through ``neatlogs.wrap`` on the provider client, because ``kind="LLM"``
is rejected by the SDK.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nl2vf.contracts import Exemplar, HarnessSpec
from workloads.ops_sql_agent import instrumentation as instr
from workloads.ops_sql_agent.instrumentation import SpanKinds
from workloads.ops_sql_agent.llm import (
    LLMClient,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from workloads.ops_sql_agent.tools import (
    ToolArgumentError,
    ToolBox,
    render_tool_definitions,
)
from workloads.ops_sql_agent.trajectory import Trajectory
from workloads.ops_sql_agent.validators import ValidatorRegistry

DEFAULT_MAX_STEPS = 16
"""Upper bound on assistant turns per episode. Generous enough for the longest scenario
(two tool-heavy user turns plus recovery), tight enough that a looping agent terminates."""


def render_system_prompt(spec: HarnessSpec) -> str:
    """Build the system message from the harness artifact.

    The ``system_prompt`` is used verbatim; exemplars are appended in a fixed, readable layout.
    Nothing is paraphrased, so a prompt mutation lands in production exactly as written.
    """
    parts: list[str] = [spec.system_prompt.strip()]
    if spec.exemplars:
        parts.append("# Worked examples")
        parts.append(
            "The following trajectories are the expected handling of situations like these. "
            "Follow their shape: read before you reason, retry transient errors, and escalate "
            "with the specific blocking condition."
        )
        for exemplar in spec.exemplars:
            parts.append(_render_exemplar(exemplar))
    return "\n\n".join(parts)


def _render_exemplar(exemplar: Exemplar) -> str:
    lines: list[str] = [
        f"## Example: {exemplar.name}",
        f"Situation: {exemplar.situation}",
        f"User: {exemplar.user_input}",
    ]
    for position, step in enumerate(exemplar.steps, start=1):
        if step.thought:
            lines.append(f"  {position}. Thought: {step.thought}")
        if step.tool:
            arguments = json.dumps(step.arguments, sort_keys=True)
            lines.append(f"     Call: {step.tool}({arguments})")
        if step.observation:
            lines.append(f"     Observation: {step.observation}")
    lines.append(f"Final reply: {exemplar.final_response}")
    return "\n".join(lines)


def render_model_surface(spec: HarnessSpec) -> dict[str, Any]:
    """Everything the model is shown, rendered from the harness artifact. Pure; no I/O.

    This is the production definition of Variant A's inference-time surface, and the thing a
    compiled ``verifiers`` Harness must match byte-for-byte to satisfy SPEC.md §3 invariant 1.
    The compiled harness matches production, never the reverse: production is Variant A.

    Returns ``{"system": str, "tools": [{"name", "description", "input_schema"}, ...]}``, in
    the YAML's declared tool order, as plain JSON-able values so two renderings can be compared
    or hashed directly.

    Both halves come from the same single rendering paths the agent itself uses
    (:func:`render_system_prompt` and
    :func:`~workloads.ops_sql_agent.tools.render_tool_definitions`), so this cannot drift from
    what an episode actually sends. That is the point: a byte-identity test comparing against a
    *reconstruction* of the surface would pass while the real surface diverged.
    """
    return {
        "system": render_system_prompt(spec),
        "tools": [
            {
                "name": definition.name,
                "description": definition.description,
                "input_schema": definition.input_schema,
            }
            for definition in render_tool_definitions(spec)
        ],
    }


@dataclass(slots=True)
class OpsAgent:
    """Runs one episode's conversation against the world through the declared tool surface."""

    spec: HarnessSpec
    toolbox: ToolBox
    llm: LLMClient
    registry: ValidatorRegistry = field(init=False)
    max_steps: int = DEFAULT_MAX_STEPS
    idempotency_prefix: str = "ep"

    def __post_init__(self) -> None:
        # Built from the YAML, and refuses to start if a declared validator is unimplemented.
        self.registry = ValidatorRegistry.from_spec(self.spec.pre_tool_validators)

    # -- main loop ----------------------------------------------------------------------

    def run(self, user_turns: Sequence[str]) -> Trajectory:
        """Run the episode. ``user_turns`` are delivered one per assistant text reply.

        A multi-turn scenario (e.g. a contradictory follow-up) is expressed purely as more
        than one entry here: the next turn is handed over only once the agent has stopped
        calling tools and produced a reply, exactly as a real customer would.
        """
        if not user_turns:
            raise ValueError("an episode needs at least one user turn")
        return self._run_instrumented(list(user_turns))

    @instr.span(kind=SpanKinds.AGENT, name="ops_agent_loop")
    def _run_instrumented(self, user_turns: list[str]) -> Trajectory:
        traj = Trajectory()
        system = render_system_prompt(self.spec)
        definitions = self.toolbox.definitions()
        messages: list[Message] = [Message.user_text(user_turns[0])]
        traj.user_turns_delivered = 1
        pending_turns = user_turns[1:]

        instr.log(
            "episode opened with {turns} user turn(s), {tools} declared tool(s)",
            turns=len(user_turns),
            tools=len(definitions),
        )

        for _step in range(self.max_steps):
            response = self.llm.complete(system=system, messages=messages, tools=definitions)
            traj.llm_calls += 1

            if not response.wants_tools():
                if response.text:
                    messages.append(
                        Message(role="assistant", blocks=(TextBlock(response.text),))
                    )
                traj.final_response = response.text
                if pending_turns:
                    next_turn = pending_turns.pop(0)
                    messages.append(Message.user_text(next_turn))
                    traj.user_turns_delivered += 1
                    instr.log("delivered follow-up user turn {n}", n=traj.user_turns_delivered)
                    continue
                traj.stop_reason = response.stop_reason or "end_turn"
                return traj

            assistant_blocks: list[Any] = []
            if response.text:
                assistant_blocks.append(TextBlock(response.text))
            assistant_blocks.extend(response.tool_calls)
            messages.append(Message(role="assistant", blocks=tuple(assistant_blocks)))

            results: list[ToolResultBlock] = []
            for call in response.tool_calls:
                results.append(self._handle_tool_call(call, traj))
            messages.append(Message(role="user", blocks=tuple(results)))
        else:
            traj.stop_reason = "max_steps_exhausted"
            instr.log(
                "episode hit max_steps={max_steps}",
                max_steps=self.max_steps,
                level="warning",
            )
        return traj

    # -- one tool call ------------------------------------------------------------------

    def _handle_tool_call(self, call: ToolUseBlock, traj: Trajectory) -> ToolResultBlock:
        record = traj.start_call(call.name, call.arguments)

        if not self.toolbox.known(call.name):
            message = (
                f"UnknownToolError: {call.name!r} is not a declared tool. Declared tools: "
                f"{[tool.name for tool in self.spec.tools]}."
            )
            record.error = message
            record.error_type = "UnknownToolError"
            record.schema_error = message
            return ToolResultBlock(tool_use_id=call.id, content=message, is_error=True)

        # Schema validation first: a malformed call must never reach a validator that would
        # then reason about fields that are not there.
        try:
            resolved = self.toolbox.validate_arguments(call.name, call.arguments)
        except ToolArgumentError as exc:
            record.error = str(exc)
            record.error_type = "ToolArgumentError"
            record.schema_error = str(exc)
            instr.log(
                "schema rejection on {tool}: {error}",
                tool=call.name,
                error=str(exc),
                level="warning",
            )
            return ToolResultBlock(tool_use_id=call.id, content=str(exc), is_error=True)

        record.arguments = resolved
        gate_message = self._gate(call.name, resolved, traj, record)
        if gate_message is not None:
            return ToolResultBlock(tool_use_id=call.id, content=gate_message, is_error=True)

        invocation = self.toolbox.invoke(call.name, resolved)
        record.retry_attempts = list(invocation.attempts)
        record.ok = invocation.ok
        if invocation.ok:
            record.result = invocation.result
            return ToolResultBlock(
                tool_use_id=call.id,
                content=json.dumps(invocation.result, sort_keys=True),
                is_error=False,
            )

        error = invocation.error
        record.error = str(error)
        record.error_type = type(error).__name__ if error is not None else None
        record.http_status = invocation.http_status
        observation = _render_tool_error(invocation.tool, error, len(invocation.attempts))
        instr.log(
            "{tool} failed after {attempts} attempt(s): {error}",
            tool=call.name,
            attempts=len(invocation.attempts),
            error=str(error),
            level="warning",
        )
        return ToolResultBlock(tool_use_id=call.id, content=observation, is_error=True)

    @instr.span(kind=SpanKinds.VALIDATOR_GATE, name="pre_tool_validators")
    def _gate(
        self,
        tool: str,
        arguments: dict[str, Any],
        traj: Trajectory,
        record: Any,
    ) -> str | None:
        """Evaluate the declared pre-tool validators. Returns the refusal text, or ``None``.

        A non-blocking violation is recorded on the trajectory and the call proceeds, which is
        what ``blocking: false`` means in the YAML.
        """
        outcomes = self.registry.evaluate(tool, arguments, traj)
        record.validations = outcomes
        for outcome in outcomes:
            if outcome.passed:
                continue
            instr.log(
                "validator {validator} violated on {tool} (blocking={blocking}): {detail}",
                validator=outcome.validator,
                tool=tool,
                blocking=outcome.blocking,
                detail=outcome.detail,
                level="warning",
            )
            if outcome.blocking:
                record.blocked_by = outcome.validator
                # The agent is shown the YAML's own `on_violation` text plus a deterministic
                # statement of which clause failed, so recovery is possible rather than a
                # guessing game.
                return f"{outcome.message}\nDetail: {outcome.detail}"
        return None


def _render_tool_error(tool: str, error: BaseException | None, attempts: int) -> str:
    """The observation a failed tool returns to the model.

    Transient failures say so explicitly, and report how many attempts the declared retry
    policy already spent, so the agent can tell "this is still transient" from "this is
    settled". Misreading that distinction is the failure the ``transient_*`` scenarios test.
    """
    status = getattr(error, "status", None)
    detail = str(error) if error is not None else "unknown error"
    if isinstance(status, int):
        return (
            f"ToolError: {tool} returned HTTP {status} after {attempts} attempt(s) under the "
            f"harness retry policy. {detail}. A transient status is not evidence about "
            f"whether the underlying record exists."
        )
    return f"ToolError: {tool} failed after {attempts} attempt(s). {detail}"


__all__ = [
    "DEFAULT_MAX_STEPS",
    "OpsAgent",
    "render_model_surface",
    "render_system_prompt",
]
