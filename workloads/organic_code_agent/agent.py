"""The coding agent under observation, plus an offline replay stand-in for tests.

**What actually runs.** Anthropic's ``claude_agent_sdk`` (0.2.x) driving the real Claude
Code binary (``/usr/bin/claude``, 2.1.x). It is a genuine, unscripted coding agent: it
chooses its own tools, reads and edits real files, and runs real commands. Nothing in this
module steers it toward or away from a solution -- the prompt is the benchmark's own task
statement plus the mechanical instruction of which file to edit.

**Why the SDK and not ``claude -p``.** Both work headlessly here, but the Neatlogs Python
SDK ships a first-class ``claude_agent_sdk`` instrumentation that emits the nested
``AGENT -> LLM / TOOL`` span subtree for us. Hand-parsing ``--output-format stream-json``
would reproduce that worse.

**Authentication.** Inference goes through ``$ANTHROPIC_BASE_URL`` (an AO model relay).
The relay injects the real credential, but the CLI refuses to start unless *some*
``ANTHROPIC_API_KEY`` is set, so :func:`ensure_relay_auth` sets a placeholder when the
variable is absent. No real provider key is present or needed.

**Ordering trap.** ``neatlogs.init(instrumentations=["claude_agent_sdk"])`` patches
``claude_agent_sdk.query`` at module level. Importing ``query`` into a local name *before*
``init`` runs silently keeps the unpatched function and produces **zero spans** with no
error. This module therefore imports the SDK lazily, inside :meth:`ClaudeCodeAgent.run`,
and calls it as a module attribute so the lookup happens after patching.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

AGENT_ID = "claude-code"
PLACEHOLDER_API_KEY = "relay-injected-credential"

# Deliberately narrow: the tools a coding agent needs, and nothing that reaches the
# network or spawns subagents. This is sandboxing, not difficulty tuning -- WebFetch /
# WebSearch would let the agent look up an Exercism solution, which would make a pass
# meaningless rather than organic.
DEFAULT_ALLOWED_TOOLS = ("Read", "Write", "Edit", "Glob", "Grep", "Bash")
DEFAULT_DISALLOWED_TOOLS = ("WebFetch", "WebSearch", "Task", "NotebookEdit")
DEFAULT_MAX_TURNS = 40
DEFAULT_MODEL = "claude-haiku-4-5-20251001"


class AgentError(RuntimeError):
    """The agent could not be run at all (missing binary, auth, SDK)."""


class ToolSchemaContaminationError(RuntimeError):
    """The agent's effective tool list is not the declared one.

    Measured on this infrastructure: with ``ClaudeAgentOptions`` defaults the agent came up
    with **24** tools rather than the intended 6 -- the 18 extra being the *host's* AO
    orchestration tools (``CronCreate``, ``Monitor``, ``SendMessage``, ``TaskCreate``,
    ``Workflow``, ``ToolSearch``, ...) -- plus the host's artifacts directory on
    ``additional_directories``. No host tool was ever invoked, but an episode recorded
    against that schema is not reproducible outside an AO sandbox and the contamination is
    invisible to anyone reading the trace. This is the same class of leak that made the
    ``verifiers`` ``claude-code`` harness unusable, arriving by a different route, so it is
    a hard error rather than a warning.
    """


@dataclass
class ToolCall:
    """One tool invocation, with wall-clock measured as the messages actually arrived."""

    tool_use_id: str
    name: str
    input: dict[str, Any]
    output: str | None = None
    is_error: bool = False
    started_s: float = 0.0
    ended_s: float | None = None

    @property
    def duration_s(self) -> float | None:
        return None if self.ended_s is None else self.ended_s - self.started_s


@dataclass
class AgentRun:
    """Everything observed about one unscripted agent run."""

    agent_id: str = AGENT_ID
    agent_version: str = "unknown"
    model: str = ""
    ok: bool = True
    error: str | None = None
    stop_reason: str | None = None
    num_turns: int = 0
    duration_s: float = 0.0
    duration_api_ms: int = 0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    tool_calls: list[ToolCall] = field(default_factory=list)
    final_text: str = ""
    permission_denials: int = 0
    message_count: int = 0

    # The environment the agent actually came up with, read from its own init message.
    # Recorded on every episode so a contaminated schema can never again be invisible.
    effective_tools: list[str] = field(default_factory=list)
    effective_mcp_servers: list[str] = field(default_factory=list)
    effective_slash_commands: int = 0
    effective_skills: int = 0
    effective_additional_directories: list[str] = field(default_factory=list)
    effective_agents: list[str] = field(default_factory=list)
    effective_plugins: list[str] = field(default_factory=list)
    cli_version: str = ""
    session_id: str = ""
    """Captured so a retry can ``resume`` this conversation, as upstream's shared coder does."""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def tool_schema_problems(self, declared: Sequence[str]) -> list[str]:
        """Why the agent's effective environment is not the declared one.

        Checks the tool list exactly (not as a subset), plus the surfaces that would let
        host configuration reach the agent. Builtin ``agents``/``plugins`` are reported for
        the record but are not failures: they are Claude Code's own, and unreachable
        because ``Task`` and ``Skill`` are not in the allowed tool list.
        """
        problems = []
        if not self.effective_tools:
            problems.append(
                "the agent never reported its tool list, so contamination cannot be ruled out"
            )
        elif sorted(self.effective_tools) != sorted(declared):
            extra = sorted(set(self.effective_tools) - set(declared))
            missing = sorted(set(declared) - set(self.effective_tools))
            detail = []
            if extra:
                detail.append(f"unexpected: {extra}")
            if missing:
                detail.append(f"absent: {missing}")
            problems.append("tool list is not the declared set (" + "; ".join(detail) + ")")
        if self.effective_mcp_servers:
            problems.append(f"MCP servers leaked in: {self.effective_mcp_servers}")
        if self.effective_additional_directories:
            problems.append(
                f"extra directories leaked in: {self.effective_additional_directories}"
            )
        if self.effective_slash_commands:
            problems.append(f"{self.effective_slash_commands} host slash command(s) present")
        if self.effective_skills:
            problems.append(f"{self.effective_skills} host skill(s) present")
        return problems

    def tool_name_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for call in self.tool_calls:
            counts[call.name] = counts.get(call.name, 0) + 1
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["total_tokens"] = self.total_tokens
        data["tool_name_counts"] = self.tool_name_counts()
        return data


class CodingAgent(Protocol):
    """What the runner needs from an agent. Implemented by the real agent and the replay."""

    agent_id: str

    def version(self) -> str: ...

    def run(
        self,
        *,
        prompt: str,
        workspace: Path,
        task_slug: str,
        resume_session: str | None = None,
    ) -> AgentRun: ...


def resolve_agent_executable(executable: str = "claude") -> tuple[str, str]:
    """Locate the Claude Code binary the SDK will actually run, and how we found it.

    ``claude_agent_sdk`` ships its **own bundled** CLI and prefers it over ``PATH``. These
    genuinely differ here -- bundled ``2.1.337`` vs ``/usr/bin/claude`` ``2.1.322`` -- so
    reading the version from ``PATH`` would record provenance for a binary that never ran.

    ``find_spec`` is used rather than an import: importing ``claude_agent_sdk`` before
    ``neatlogs.init()`` would silently disable the instrumentation (see
    :func:`organic_code_agent.tracing.init_tracing`). ``find_spec`` locates the package
    without executing it.
    """
    import importlib.util

    try:
        spec = importlib.util.find_spec("claude_agent_sdk")
    except (ImportError, ValueError):
        spec = None
    if spec is not None and spec.origin:
        bundled = Path(spec.origin).parent / "_bundled" / executable
        if bundled.is_file() and os.access(bundled, os.X_OK):
            return str(bundled), "bundled"

    found = shutil.which(executable)
    if found is None:
        raise AgentError(
            f"{executable!r} is neither bundled with claude_agent_sdk nor on PATH; "
            f"cannot run the coding agent"
        )
    return found, "path"


def claude_code_version(executable: str = "claude") -> str:
    """Report the real Claude Code version, for the manifest's provenance column."""
    path, source = resolve_agent_executable(executable)
    proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise AgentError(f"{path} --version failed: {proc.stderr.strip()[:200]}")
    # Parentheses, not brackets: rich would read "[bundled]" as a style tag and strip it.
    return f"{proc.stdout.strip()} ({source} CLI)"


def ensure_relay_auth() -> None:
    """Make the CLI start against the relay.

    The relay at ``$ANTHROPIC_BASE_URL`` supplies the real credential; the CLI only checks
    that an API key *variable* exists. If a real key is already set we leave it alone.
    """
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    if not os.environ.get("ANTHROPIC_BASE_URL"):
        raise AgentError(
            "neither ANTHROPIC_API_KEY nor ANTHROPIC_BASE_URL is set: there is no way to "
            "reach a model. Set ANTHROPIC_BASE_URL to a relay, or supply a real API key."
        )
    os.environ["ANTHROPIC_API_KEY"] = PLACEHOLDER_API_KEY


INSTRUCTIONS_ADDENDUM = """
####

Use the above instructions to modify the supplied files: {file_list}
Don't change the names of existing functions or classes, as they may be referenced from \
other code like unit tests, etc.
Only use standard libraries, don't suggest installing any packages.
"""
"""Verbatim from ``aider/benchmark/prompts.py`` (``instructions_addendum``).

Reproduced rather than reworded so the prompt is upstream's, not ours. The
"don't change the names" clause is load-bearing now that the tests are withheld: the agent
cannot see the suite, so the stub's signatures are the only statement of the contract.
"""


TEST_FAILURES_PROMPT = """
####

See the testing errors above.
The tests are correct, don't try and change them.
Fix the code in {file_list} to resolve the errors.
"""
"""Verbatim from ``aider/benchmark/prompts.py`` (``test_failures``).

Used for the retry attempt. Upstream builds the follow-up message as the test output
followed by this template (``aider/benchmark/benchmark.py:904-906``:
``instructions = errors`` then ``instructions += prompts.test_failures.format(...)``), so
the original task statement is **not** repeated -- the conversation carries it.
"""

DEFAULT_TRIES = 2
"""Attempts per exercise, matching upstream's ``--tries`` default of 2
(``aider/benchmark/benchmark.py:200``). Attempt 2 happens only if attempt 1 fails."""


def build_retry_prompt(test_output: str, solution_files: tuple[str, ...]) -> str:
    """The follow-up message for a retry: the test output, then upstream's template."""
    return test_output + TEST_FAILURES_PROMPT.format(file_list=" ".join(solution_files))


def build_prompt(instructions: str, solution_files: tuple[str, ...]) -> str:
    """The episode prompt: the benchmark's own task statement plus upstream's addendum.

    Contains no hints, no partial solutions, and nothing about what tends to go wrong.
    **The grading tests are not named or described** -- they are withheld from the agent
    entirely (see :func:`organic_code_agent.benchmark.materialize_workspace`).
    """
    return instructions + INSTRUCTIONS_ADDENDUM.format(file_list=" ".join(solution_files))


class ClaudeCodeAgent:
    """The real agent. One ``query()`` per episode; no harness-level retry loop."""

    agent_id = AGENT_ID
    self_instruments = True
    """Neatlogs' ``claude_agent_sdk`` instrumentation emits the AGENT subtree itself, so
    the runner must not wrap this in a second, redundant AGENT span."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        max_turns: int = DEFAULT_MAX_TURNS,
        allowed_tools: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS,
        disallowed_tools: tuple[str, ...] = DEFAULT_DISALLOWED_TOOLS,
        executable: str = "claude",
    ) -> None:
        self.model = model
        self.max_turns = max_turns
        self.allowed_tools = allowed_tools
        self.disallowed_tools = disallowed_tools
        self.executable = executable
        self._version: str | None = None

    def version(self) -> str:
        if self._version is None:
            self._version = claude_code_version(self.executable)
        return self._version

    def run(
        self,
        *,
        prompt: str,
        workspace: Path,
        task_slug: str,
        resume_session: str | None = None,
    ) -> AgentRun:
        import anyio

        return anyio.run(
            self._run_async, prompt, str(workspace), task_slug, resume_session
        )

    async def _run_async(
        self,
        prompt: str,
        workspace: str,
        task_slug: str,
        resume_session: str | None = None,
    ) -> AgentRun:
        # Imported here, after neatlogs.init() has patched the module. Called as a module
        # attribute below so the lookup also happens post-patch.
        import claude_agent_sdk

        run = AgentRun(agent_version=self.version(), model=self.model)
        options = claude_agent_sdk.ClaudeAgentOptions(
            model=self.model,
            cwd=workspace,
            permission_mode="acceptEdits",
            allowed_tools=list(self.allowed_tools),
            disallowed_tools=list(self.disallowed_tools),
            max_turns=self.max_turns,
            # Isolation from the host. Without these the agent inherits the host's tools,
            # settings and working directories (measured: 24 tools instead of 6, plus the
            # AO artifacts dir). `tools` pins the built-in set; `setting_sources=[]` drops
            # user/project/local settings; the extra args remove slash commands and any
            # ambient MCP config. Verified to yield exactly these six tools, no MCP
            # servers, no slash commands, no skills and no extra directories.
            tools=list(self.allowed_tools),
            setting_sources=[],
            agents={},
            plugins=[],
            extra_args={"disable-slash-commands": None, "strict-mcp-config": None},
            # Upstream's retry continues the same coder, so the model still sees its own
            # previous reasoning. Resuming the session is the equivalent here.
            resume=resume_session or None,
        )

        pending: dict[str, ToolCall] = {}
        started = time.monotonic()
        try:
            async for message in claude_agent_sdk.query(prompt=prompt, options=options):
                run.message_count += 1
                self._absorb(message, run, pending, started)
        except Exception as exc:  # noqa: BLE001 - recorded as an episode error, never hidden
            run.ok = False
            run.error = f"{type(exc).__name__}: {exc}"

        run.duration_s = time.monotonic() - started
        # Every tool_use was already appended by _absorb; `pending` only tracks which ones
        # are still awaiting a result, so it must NOT be drained into tool_calls again.
        # A call left in `pending` keeps ended_s=None, which is how "no result arrived" is
        # represented.
        run.tool_calls.sort(key=lambda c: c.started_s)
        return run

    def _absorb(
        self, message: Any, run: AgentRun, pending: dict[str, ToolCall], started: float
    ) -> None:
        name = type(message).__name__
        now = time.monotonic() - started

        if name == "SystemMessage":
            data = getattr(message, "data", None) or {}
            if data.get("subtype") != "init" and getattr(message, "subtype", None) != "init":
                return
            run.effective_tools = sorted(data.get("tools") or [])
            servers = data.get("mcp_servers") or []
            run.effective_mcp_servers = sorted(
                s.get("name", str(s)) if isinstance(s, dict) else str(s) for s in servers
            )
            run.effective_slash_commands = len(data.get("slash_commands") or [])
            run.effective_skills = len(data.get("skills") or [])
            run.effective_additional_directories = list(data.get("additional_directories") or [])
            run.effective_agents = sorted(data.get("agents") or [])
            run.effective_plugins = sorted(
                p.get("name", str(p)) if isinstance(p, dict) else str(p)
                for p in (data.get("plugins") or [])
            )
            run.cli_version = str(data.get("claude_code_version") or "")
            run.session_id = str(data.get("session_id") or "")

        elif name == "AssistantMessage":
            if getattr(message, "model", None):
                run.model = message.model
            self._add_usage(run, getattr(message, "usage", None))
            for block in getattr(message, "content", None) or []:
                kind = type(block).__name__
                if kind == "ToolUseBlock":
                    call = ToolCall(
                        tool_use_id=block.id,
                        name=block.name,
                        input=dict(block.input or {}),
                        started_s=now,
                    )
                    pending[block.id] = call
                    run.tool_calls.append(call)
                elif kind == "TextBlock" and block.text.strip():
                    run.final_text = block.text
            if getattr(message, "error", None):
                run.ok = False
                run.error = f"assistant_error: {message.error}"

        elif name == "UserMessage":
            content = getattr(message, "content", None)
            if isinstance(content, list):
                for block in content:
                    if type(block).__name__ != "ToolResultBlock":
                        continue
                    call = pending.pop(block.tool_use_id, None)
                    if call is None:
                        continue
                    call.ended_s = now
                    call.is_error = bool(block.is_error)
                    call.output = _stringify(block.content)

        elif name == "ResultMessage":
            if getattr(message, "session_id", None):
                run.session_id = str(message.session_id)
            run.num_turns = int(getattr(message, "num_turns", 0) or 0)
            run.duration_api_ms = int(getattr(message, "duration_api_ms", 0) or 0)
            run.stop_reason = getattr(message, "stop_reason", None) or getattr(
                message, "terminal_reason", None
            )
            cost = getattr(message, "total_cost_usd", None)
            if cost:
                run.cost_usd = float(cost)
            denials = getattr(message, "permission_denials", None) or []
            run.permission_denials = len(denials)
            # ResultMessage.usage is the authoritative total; it supersedes the per-turn sum.
            usage = getattr(message, "usage", None)
            if usage:
                run.input_tokens = run.output_tokens = 0
                run.cache_read_tokens = run.cache_creation_tokens = 0
                self._add_usage(run, usage)
            if getattr(message, "is_error", False):
                run.ok = False
                errors = getattr(message, "errors", None) or []
                run.error = "; ".join(str(e) for e in errors) or (
                    getattr(message, "result", None) or "agent reported is_error"
                )
            text = getattr(message, "result", None)
            if text and not run.final_text:
                run.final_text = text

    @staticmethod
    def _add_usage(run: AgentRun, usage: dict[str, Any] | None) -> None:
        if not usage:
            return
        run.input_tokens += int(usage.get("input_tokens") or 0)
        run.output_tokens += int(usage.get("output_tokens") or 0)
        run.cache_read_tokens += int(usage.get("cache_read_input_tokens") or 0)
        run.cache_creation_tokens += int(usage.get("cache_creation_input_tokens") or 0)


def _stringify(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or json.dumps(item, sort_keys=True)))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


class ReplayAgent:
    """Replays a recorded transcript. Used by the tests so CI needs no inference.

    A transcript is a JSON object with an ``agent`` provenance block, a ``run`` block of
    observed totals, a ``tool_calls`` list, and ``workspace_writes`` -- the file contents
    the recorded agent left behind, which are applied to the workspace so the *real*
    scorer and the *real* benchmark tests still decide the outcome.
    """

    agent_id = AGENT_ID
    self_instruments = False
    """No native instrumentation: the runner synthesizes the AGENT/TOOL spans instead."""

    def __init__(self, transcripts: dict[str, dict[str, Any]]) -> None:
        self._transcripts = transcripts
        self._calls: dict[str, int] = {}
        self.resumed: list[str | None] = []
        """Session id passed on each call, so tests can assert the retry resumed."""

    @classmethod
    def from_dir(cls, directory: Path) -> ReplayAgent:
        transcripts: dict[str, dict[str, Any]] = {}
        for path in sorted(Path(directory).glob("*.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            transcripts[data["task_slug"]] = data
        if not transcripts:
            raise AgentError(f"no recorded transcripts in {directory}")
        return cls(transcripts)

    def version(self) -> str:
        versions = {
            t.get("agent", {}).get("version", "unknown")
            for t in self._transcripts.values()
        }
        return f"replay({','.join(sorted(versions))})"

    def run(
        self,
        *,
        prompt: str,
        workspace: Path,
        task_slug: str,
        resume_session: str | None = None,
    ) -> AgentRun:
        transcript = self._transcripts.get(task_slug)
        if transcript is None:
            raise AgentError(f"no recorded transcript for task {task_slug!r}")

        # A transcript may record several attempts, so the retry protocol can be exercised
        # offline: attempt N is replayed on the Nth call for this task. A single-attempt
        # transcript (no "attempts" key) is used for every call, which keeps the older
        # fixtures valid.
        attempts = transcript.get("attempts")
        if attempts:
            index = min(self._calls.get(task_slug, 0), len(attempts) - 1)
            source = attempts[index]
        else:
            source = transcript
        self._calls[task_slug] = self._calls.get(task_slug, 0) + 1

        for name, text in (source.get("workspace_writes") or {}).items():
            target = Path(workspace) / Path(name).name
            target.write_text(text, encoding="utf-8")

        observed = dict(source.get("run") or {})
        run = AgentRun(
            agent_version=transcript.get("agent", {}).get("version", "unknown"),
            model=transcript.get("agent", {}).get("model", ""),
            **{k: v for k, v in observed.items() if k in AgentRun.__dataclass_fields__},
        )
        run.tool_calls = [ToolCall(**call) for call in source.get("tool_calls") or []]
        run.message_count = observed.get("message_count", len(run.tool_calls) * 2 + 2)
        run.session_id = run.session_id or f"replay-{task_slug}"
        self.resumed.append(resume_session)
        return run
