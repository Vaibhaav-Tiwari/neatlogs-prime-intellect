"""The nl2vf in-house agent harness: a real agent that is exactly ``harness_spec.yaml``.

Registered as the harness id ``nl2vf-harness`` (see the top-level ``nl2vf_harness``
shim, which is what ``verifiers``' plugin loader imports)::

    uv run vf-run <taskset> \
      --env.agent.harness.id nl2vf-harness \
      --env.agent.runtime.type subprocess \
      -m claude-haiku-4-5-20251001 \
      --client.base_url "$ANTHROPIC_BASE_URL/v1"

Why this exists rather than using a built-in harness. SPEC.md §3 invariant 1 requires
the production agent and the evaluated harness to be the *same* artifact, with no
sim-to-real drift. Neither built-in option satisfies that:

* ``bash`` is a genuine tool-calling agent and runs container-free, but it sets
  ``APPENDS_SYSTEM_PROMPT`` and **prepends its own framing** ("You are a coding agent.
  You have access to a bash tool...") ahead of the task's system prompt. Small, but it
  means the evaluated prompt is not the artifact under test.
* The real third-party harnesses (``claude-code``, ``codex``, ``opencode``, ...) all set
  ``NEEDS_CONTAINER = True``. Lifting that flag *does* make them run on the subprocess
  runtime -- and silently contaminates the evaluation: in a measured run the evaluated
  Claude Code agent was handed 32 tools, 10 of them belonging to the *host's* session
  (``CronCreate``, ``Monitor``, ``SendMessage``, ...). Nothing in ``harness_spec.yaml``
  controls that surface, and it varies by machine. ``docs/PREFLIGHT.md`` §12.4 has the
  full tool list. **Do not lift ``NEEDS_CONTAINER`` on a third-party harness.**

So this harness keeps ``bash``'s proven chat-program loop -- real tool calls, results fed
back, streaming, context compaction, interception gating -- and removes the framing, so
the system prompt the model receives is byte-identical to ``HarnessSpec.system_prompt``.
``tests/test_harness_prompt_fidelity.py`` asserts that byte-equality and fails loudly if
any framing is ever reintroduced.

``NEEDS_CONTAINER = False`` is honest here for the reason the ``verifiers`` base class
gives: the flag protects against harnesses that *install and drive a third-party
program*, which leaks host state both ways. This harness drives an OpenAI-compatible
client directly, which is the "minimal in-house loop" category where ``bash`` and
``null`` also set it False.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from nl2vf.contracts import HarnessSpec
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH, load_harness_spec
from nl2vf.runtime.spec_adapter import exemplar_messages, openai_tools, system_prompt

if TYPE_CHECKING:  # pragma: no cover - typing only
    from verifiers.v1.clients import ModelContext
    from verifiers.v1.runtimes import ProgramResult, Runtime
    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import Trace

__all__ = ["Nl2vfHarness", "Nl2vfHarnessConfig"]


def _typed_messages(messages: list[dict[str, Any]]) -> list[Any]:
    """Turn ``spec_adapter``'s plain dicts into the typed messages the chat program wants."""
    roles = {"user": "UserMessage", "assistant": "AssistantMessage", "system": "SystemMessage"}
    typed: list[Any] = []
    for message in messages:
        role = str(message["role"])
        if role not in roles:
            raise ValueError(f"unsupported exemplar message role {role!r}")
        typed.append(getattr(vf_types, roles[role])(content=message.get("content") or ""))
    return typed


_MISSING_VERIFIERS = (
    "nl2vf.runtime.harness needs the `verifiers` extra: uv sync --extra verifiers "
    "(the rest of nl2vf does not depend on it)"
)

try:
    import verifiers.v1.types as vf_types
    from verifiers.v1.harness import Harness
    from verifiers.v1.harnesses.bash.harness import BashHarness, BashHarnessConfig
    from verifiers.v1.harnesses.utils.launch import (
        CHAT_PROGRAM_SOURCE,
        compaction_args,
        launch_chat_program,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the extra being absent
    raise ModuleNotFoundError(_MISSING_VERIFIERS) from exc


class Nl2vfHarnessConfig(BashHarnessConfig):
    """Config for :class:`Nl2vfHarness`.

    Inherits ``bash``'s compaction policy and tool switches, and adds the one thing this
    harness needs: where the shared harness artifact lives.
    """

    dialect: Literal["chat_completions"] = "chat_completions"
    """The chat program speaks OpenAI Chat Completions. ``$ANTHROPIC_BASE_URL`` is
    served by an OpenAI-compatible gateway, so Claude models are reached through it."""

    harness_spec_path: Path = DEFAULT_HARNESS_SPEC_PATH
    """Path to ``harness_spec.yaml``; every inference-time surface is read from it."""

    allow_task_prompt_override: bool = False
    """Let ``TaskData.system_prompt`` win over the artifact.

    Off by default: ``verifiers`` rewrites that field when a network policy is active
    (appending its network notice), so honouring it would break invariant 1 exactly when
    Tier 4 is switched on. Turn it on only to trial a candidate prompt."""

    local_tools: bool = False
    """Offer the chat program's built-in ``bash``/``edit`` tools *in addition* to the
    spec's tools. Off by default: with it on, the model sees tools that
    ``harness_spec.yaml`` does not declare, which is exactly the drift invariant 1
    forbids. Turn it on only for debugging, never for a holdout run."""


class Nl2vfHarness(BashHarness, Harness[Nl2vfHarnessConfig]):
    """A real tool-calling agent whose every inference-time surface is the shared spec.

    The explicit ``Harness[Nl2vfHarnessConfig]`` base is required, not stylistic:
    ``verifiers`` resolves a harness's config class by walking ``__orig_bases__``
    most-derived first, so inheriting ``BashHarness`` alone would silently hand this
    harness a ``BashHarnessConfig`` and ``harness_spec_path`` would not exist.
    """

    # Inherited from BashHarness: SUPPORTS_MCP, SUPPORTS_RESUME, SUPPORTS_MEMORY_RESTORE,
    # SUPPORTS_TOOL_INTERCEPTION.
    NEEDS_CONTAINER: ClassVar[bool] = False
    APPENDS_SYSTEM_PROMPT: ClassVar[bool] = True
    """Deliver the system prompt as its own message. With this False, ``verifiers`` folds
    it into the user turn, which would make the byte-equality assertion meaningless."""

    EXECUTES_CODE: ClassVar[bool] = True

    def spec(self) -> HarnessSpec:
        """The shared harness artifact. Loaded per call so a B2/B3 mutation written back
        to the file is picked up without reconstructing the harness."""
        return load_harness_spec(self.config.harness_spec_path)

    def resolve_prompt(self, task: TaskData) -> tuple[str | None, Any]:
        """Return ``(system_prompt, prompt)`` with the system prompt taken verbatim.

        This override is the single reason this class exists. ``BashHarness.launch``
        joins its own ``BASH_SYSTEM_PROMPT`` fragments ahead of whatever the task
        supplies; here the spec's prompt is returned unchanged.

        The spec wins over ``TaskData.system_prompt`` by default, which is not merely a
        preference -- it is load-bearing. ``verifiers`` *rewrites*
        ``TaskData.system_prompt`` before calling the harness when a network policy is
        active, appending its own notice ("External network access is disabled.", see
        ``rollout.py``). A harness that let the task value win would therefore silently
        ship a different prompt the moment Tier 4 was switched on, and the only visible
        symptom would be slightly different agent behaviour. Deferring to the artifact
        makes that impossible.

        Set ``allow_task_prompt_override`` to opt into the task value anyway (an
        optimizer trialling a candidate prompt without writing the shared file). That is
        an explicit, recorded choice -- see ``nl2vf_prompt_source`` on the trace.
        """
        spec_prompt = system_prompt(self.spec())
        task_prompt = getattr(task, "system_prompt", None)
        if self.config.allow_task_prompt_override and task_prompt is not None:
            return task_prompt, task.prompt
        return spec_prompt, task.prompt

    def prompt_contamination(self, task: TaskData) -> str | None:
        """Text the framework added to ``TaskData.system_prompt`` beyond the artifact.

        Returns the extra text when ``verifiers`` has appended something (today: the
        network notice), else ``None``. Recorded on the trace so the drift is visible in
        the run rather than only in agent behaviour.
        """
        task_prompt = getattr(task, "system_prompt", None)
        if not task_prompt:
            return None
        spec_prompt = system_prompt(self.spec())
        if task_prompt == spec_prompt:
            return None
        if task_prompt.startswith(spec_prompt):
            return task_prompt[len(spec_prompt) :].strip() or None
        return task_prompt

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        """Run one rollout: the spec's prompt, tools and exemplars, nothing else."""
        spec = self.spec()
        prompt_text, prompt = self.resolve_prompt(data)

        # Few-shot exemplars ride as messages, never as prompt text, so the system
        # prompt stays byte-identical to the artifact. `spec_adapter` speaks plain
        # dicts (it must not import verifiers); the chat program wants typed messages,
        # so the translation happens here, in the glue.
        opening: Any = _typed_messages(exemplar_messages(spec))
        if isinstance(prompt, str):
            opening.append(vf_types.UserMessage(content=prompt))
        elif prompt is not None:
            opening.extend(prompt)
        if not opening:
            opening = None

        args: list[str] = []
        if self.config.local_tools:
            args.append("--bash")
            if self.config.edit:
                args.append("--edit")
        if tool_interception_url:
            args.append(f"--tool-interception-url={tool_interception_url}")
        args += compaction_args(self.config.compaction)

        contamination = self.prompt_contamination(data)
        trace.info["nl2vf_prompt_source"] = (
            "task_override"
            if (self.config.allow_task_prompt_override and getattr(data, "system_prompt", None))
            else "harness_spec"
        )
        trace.info["nl2vf_prompt_is_artifact"] = prompt_text == system_prompt(spec)
        if contamination is not None:
            # Visible, not silent: the framework added text we deliberately dropped.
            trace.info["nl2vf_framework_prompt_addition"] = contamination
        trace.info["nl2vf_harness_spec_version"] = spec.version
        trace.info["nl2vf_declared_tools"] = [tool.name for tool in spec.tools]
        trace.info["nl2vf_local_tools"] = self.config.local_tools

        return await launch_chat_program(
            CHAT_PROGRAM_SOURCE,
            self.config,
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            prompt_text,
            opening,
            extra_args=args,
            env={**self.config.resolved_env},
            activate=False,
        )

    def declared_tools(self) -> list[dict[str, Any]]:
        """The spec's tools as OpenAI function definitions.

        The chat program receives the task's MCP tools from ``verifiers``; this is the
        same set rendered directly, for the production agent and for tests that check
        the model's tool surface against the artifact.
        """
        return openai_tools(self.spec())
