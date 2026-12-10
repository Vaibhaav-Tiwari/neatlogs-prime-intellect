"""Tests for the agent driver and the offline replay stand-in.

``ClaudeCodeAgent._absorb`` is the only place the real agent's message stream is
interpreted, so it is tested directly against stand-in message objects of the same shape.
That keeps the parsing honest (unmatched results, error results, usage supersession)
without needing inference in CI.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from workloads.organic_code_agent.agent import (
    DEFAULT_ALLOWED_TOOLS,
    DEFAULT_DISALLOWED_TOOLS,
    PLACEHOLDER_API_KEY,
    AgentError,
    AgentRun,
    ClaudeCodeAgent,
    ReplayAgent,
    ToolCall,
    _stringify,
    build_prompt,
    ensure_relay_auth,
)

# -- stand-ins matching the real claude_agent_sdk dataclass shapes -------------------


@dataclass
class TextBlock:
    text: str


@dataclass
class ThinkingBlock:
    thinking: str
    signature: str = ""


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: Any
    is_error: bool | None = False


@dataclass
class AssistantMessage:
    content: list[Any]
    model: str = "claude-haiku-4-5-20251001"
    usage: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class UserMessage:
    content: Any


@dataclass
class ResultMessage:
    subtype: str = "success"
    num_turns: int = 0
    duration_api_ms: int = 0
    total_cost_usd: float | None = None
    usage: dict[str, Any] | None = None
    is_error: bool = False
    errors: list[str] | None = None
    result: str | None = None
    stop_reason: str | None = None
    terminal_reason: str | None = None
    permission_denials: list[Any] = field(default_factory=list)


class TestToolSandboxing:
    def test_network_tools_are_not_allowed(self) -> None:
        """WebFetch/WebSearch would let the agent look up a published solution."""
        assert "WebFetch" not in DEFAULT_ALLOWED_TOOLS
        assert "WebSearch" not in DEFAULT_ALLOWED_TOOLS
        assert "WebFetch" in DEFAULT_DISALLOWED_TOOLS
        assert "WebSearch" in DEFAULT_DISALLOWED_TOOLS

    def test_the_coding_tools_are_allowed(self) -> None:
        assert {"Read", "Write", "Edit", "Bash"} <= set(DEFAULT_ALLOWED_TOOLS)


@dataclass
class SystemMessage:
    subtype: str
    data: dict[str, Any]


CLEAN_INIT = {
    "subtype": "init",
    "tools": ["Bash", "Edit", "Glob", "Grep", "Read", "Write"],
    "mcp_servers": [],
    "slash_commands": [],
    "skills": [],
    "additional_directories": [],
    "agents": ["claude", "Explore"],
    "plugins": [{"name": "cc-plugin-privacy"}],
    "claude_code_version": "2.1.337 (Claude Code)",
}

# What SDK defaults actually produced on this box, measured: 24 tools (18 of them the
# host's AO orchestration tools) plus the host artifacts directory.
CONTAMINATED_INIT = {
    **CLEAN_INIT,
    "tools": CLEAN_INIT["tools"]
    + [
        "CronCreate", "CronDelete", "CronList", "EnterWorktree", "ExitWorktree",
        "ListAgents", "Monitor", "ReportFindings", "ScheduleWakeup", "SendMessage",
        "Skill", "TaskCreate", "TaskGet", "TaskList", "TaskStop", "TaskUpdate",
        "ToolSearch", "Workflow",
    ],
    "slash_commands": ["doctor"] * 44,
    "skills": ["dataviz"] * 16,
    "additional_directories": ["/workspace/.ao/worker/artifacts/abc"],
}


class TestToolSchemaIsolation:
    """A contaminated tool schema is invisible in the trace, so it must be asserted."""

    def _absorbed(self, init: dict) -> AgentRun:
        agent = ClaudeCodeAgent()
        run = AgentRun()
        agent._absorb(SystemMessage("init", init), run, {}, started=0.0)
        return run

    def test_the_clean_environment_has_no_problems(self) -> None:
        run = self._absorbed(CLEAN_INIT)
        assert run.effective_tools == sorted(DEFAULT_ALLOWED_TOOLS)
        assert run.tool_schema_problems(DEFAULT_ALLOWED_TOOLS) == []
        assert run.cli_version == "2.1.337 (Claude Code)"

    def test_host_tools_are_detected(self) -> None:
        run = self._absorbed(CONTAMINATED_INIT)
        assert len(run.effective_tools) == 24
        problems = run.tool_schema_problems(DEFAULT_ALLOWED_TOOLS)
        joined = " ".join(problems)
        assert "not the declared set" in joined
        assert "Workflow" in joined and "CronCreate" in joined

    def test_host_directories_are_detected(self) -> None:
        run = self._absorbed({**CLEAN_INIT, "additional_directories": ["/workspace/.ao/x"]})
        assert any("extra directories leaked in" in p for p in run.tool_schema_problems(
            DEFAULT_ALLOWED_TOOLS
        ))

    def test_mcp_servers_are_detected(self) -> None:
        run = self._absorbed({**CLEAN_INIT, "mcp_servers": [{"name": "neatlogs"}]})
        assert run.effective_mcp_servers == ["neatlogs"]
        assert any("MCP servers leaked in" in p for p in run.tool_schema_problems(
            DEFAULT_ALLOWED_TOOLS
        ))

    def test_host_slash_commands_and_skills_are_detected(self) -> None:
        run = self._absorbed({**CLEAN_INIT, "slash_commands": ["a"], "skills": ["b"]})
        problems = " ".join(run.tool_schema_problems(DEFAULT_ALLOWED_TOOLS))
        assert "slash command" in problems
        assert "skill" in problems

    def test_a_missing_tool_is_also_a_problem(self) -> None:
        run = self._absorbed({**CLEAN_INIT, "tools": ["Read", "Write"]})
        assert "absent" in " ".join(run.tool_schema_problems(DEFAULT_ALLOWED_TOOLS))

    def test_no_init_message_at_all_is_a_problem(self) -> None:
        """Silence must not read as cleanliness."""
        run = AgentRun()
        assert any(
            "never reported its tool list" in p
            for p in run.tool_schema_problems(DEFAULT_ALLOWED_TOOLS)
        )

    def test_non_init_system_messages_are_ignored(self) -> None:
        agent = ClaudeCodeAgent()
        run = AgentRun()
        agent._absorb(
            SystemMessage("session_state_changed", {"subtype": "session_state_changed"}),
            run,
            {},
            started=0.0,
        )
        assert run.effective_tools == []

    def test_the_agent_requests_isolation_from_the_host(self) -> None:
        """The two options the fix turns on, plus the ambient-config suppressors."""
        import inspect

        source = inspect.getsource(ClaudeCodeAgent._run_async)
        assert "tools=list(self.allowed_tools)" in source
        assert "setting_sources=[]" in source
        assert "disable-slash-commands" in source
        assert "strict-mcp-config" in source


class TestBuildPrompt:
    """The prompt is the benchmark's statement plus upstream's verbatim addendum."""

    def test_contains_the_benchmarks_statement_and_the_solution_file(self) -> None:
        prompt = build_prompt("Implement add(a, b).", ("sol.py",))
        assert "Implement add(a, b)." in prompt
        assert "sol.py" in prompt

    def test_never_names_or_describes_the_grading_suite(self) -> None:
        """Tests are withheld, so the prompt must not leak their name either."""
        prompt = build_prompt("Implement add(a, b).", ("sol.py",))
        assert "sol_test.py" not in prompt
        lowered = prompt.lower()
        assert "test suite" not in lowered
        assert "will grade you" not in lowered

    def test_uses_upstreams_addendum_verbatim(self) -> None:
        from workloads.organic_code_agent.agent import INSTRUCTIONS_ADDENDUM

        prompt = build_prompt("Implement add.", ("a.py", "b.py"))
        assert prompt.endswith(INSTRUCTIONS_ADDENDUM.format(file_list="a.py b.py"))
        # The two clauses that matter once the suite is hidden.
        assert "Don't change the names of existing functions or classes" in prompt
        assert "Only use standard libraries" in prompt

    def test_carries_no_hint_about_how_to_solve_it(self) -> None:
        prompt = build_prompt("Implement add.", ("a.py",))
        lowered = prompt.lower()
        for banned in ("hint", "careful", "common mistake", "remember to", "watch out"):
            assert banned not in lowered


class TestEnsureRelayAuth:
    def test_sets_a_placeholder_when_only_the_relay_is_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1/s/anthropic")
        ensure_relay_auth()
        assert os.environ["ANTHROPIC_API_KEY"] == PLACEHOLDER_API_KEY

    def test_leaves_a_real_key_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:1/s/anthropic")
        ensure_relay_auth()
        assert os.environ["ANTHROPIC_API_KEY"] == "sk-real"

    def test_refuses_when_there_is_no_way_to_reach_a_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
        with pytest.raises(AgentError, match="no way to reach a model"):
            ensure_relay_auth()


class TestMessageAbsorption:
    def _agent(self) -> ClaudeCodeAgent:
        agent = ClaudeCodeAgent()
        agent._version = "2.1.322 (Claude Code)"
        return agent

    def _absorb(self, messages: list[Any]) -> AgentRun:
        agent = self._agent()
        run = AgentRun(agent_version=agent.version())
        pending: dict[str, ToolCall] = {}
        for message in messages:
            run.message_count += 1
            agent._absorb(message, run, pending, started=0.0)
        # Mirrors _run_async: `pending` is a matching index, never drained into tool_calls.
        self.pending = pending
        return run

    def test_pairs_tool_use_with_its_result(self) -> None:
        run = self._absorb(
            [
                AssistantMessage([ToolUseBlock("t1", "Read", {"file_path": "a.py"})]),
                UserMessage([ToolResultBlock("t1", "file contents")]),
            ]
        )
        assert len(run.tool_calls) == 1
        call = run.tool_calls[0]
        assert call.name == "Read"
        assert call.output == "file contents"
        assert not call.is_error
        assert call.ended_s is not None
        assert call.duration_s is not None

    def test_tool_with_no_result_is_recorded_exactly_once_with_no_end(self) -> None:
        """Regression: `pending` must not be drained into tool_calls (double counting)."""
        run = self._absorb([AssistantMessage([ToolUseBlock("t1", "Bash", {"command": "x"})])])
        assert len(run.tool_calls) == 1
        assert run.tool_calls[0].ended_s is None
        assert run.tool_calls[0].duration_s is None
        assert set(self.pending) == {"t1"}  # still awaiting a result, but not duplicated

    def test_error_results_are_flagged(self) -> None:
        run = self._absorb(
            [
                AssistantMessage([ToolUseBlock("t1", "Bash", {"command": "false"})]),
                UserMessage([ToolResultBlock("t1", "boom", is_error=True)]),
            ]
        )
        assert run.tool_calls[0].is_error

    def test_unmatched_result_is_ignored_rather_than_crashing(self) -> None:
        run = self._absorb([UserMessage([ToolResultBlock("unknown", "x")])])
        assert run.tool_calls == []

    def test_string_user_content_is_ignored(self) -> None:
        run = self._absorb([UserMessage("plain text turn")])
        assert run.tool_calls == []

    def test_tool_counts_are_aggregated(self) -> None:
        run = self._absorb(
            [
                AssistantMessage(
                    [
                        ToolUseBlock("t1", "Read", {}),
                        ToolUseBlock("t2", "Read", {}),
                        ToolUseBlock("t3", "Edit", {}),
                    ]
                )
            ]
        )
        assert run.tool_name_counts() == {"Edit": 1, "Read": 2}

    def test_thinking_blocks_do_not_become_final_text(self) -> None:
        run = self._absorb(
            [AssistantMessage([ThinkingBlock("internal"), TextBlock("the answer")])]
        )
        assert run.final_text == "the answer"

    def test_blank_text_does_not_overwrite_final_text(self) -> None:
        run = self._absorb(
            [AssistantMessage([TextBlock("real")]), AssistantMessage([TextBlock("   ")])]
        )
        assert run.final_text == "real"

    def test_result_usage_supersedes_the_per_turn_sum(self) -> None:
        """Otherwise per-turn usage would be double counted against the authoritative total."""
        run = self._absorb(
            [
                AssistantMessage([TextBlock("a")], usage={"input_tokens": 5, "output_tokens": 7}),
                AssistantMessage([TextBlock("b")], usage={"input_tokens": 5, "output_tokens": 7}),
                ResultMessage(
                    usage={
                        "input_tokens": 41,
                        "output_tokens": 288,
                        "cache_read_input_tokens": 18044,
                        "cache_creation_input_tokens": 21522,
                    },
                    num_turns=3,
                    total_cost_usd=0.0344,
                ),
            ]
        )
        assert run.input_tokens == 41
        assert run.output_tokens == 288
        assert run.cache_read_tokens == 18044
        assert run.cache_creation_tokens == 21522
        assert run.total_tokens == 329
        assert run.num_turns == 3
        assert run.cost_usd == pytest.approx(0.0344)

    def test_per_turn_usage_is_used_when_the_result_has_none(self) -> None:
        run = self._absorb(
            [
                AssistantMessage([TextBlock("a")], usage={"input_tokens": 5, "output_tokens": 7}),
                AssistantMessage([TextBlock("b")], usage={"input_tokens": 3, "output_tokens": 1}),
                ResultMessage(usage=None),
            ]
        )
        assert run.input_tokens == 8
        assert run.output_tokens == 8

    def test_errored_result_marks_the_run_not_ok(self) -> None:
        run = self._absorb([ResultMessage(is_error=True, errors=["rate limited"])])
        assert not run.ok
        assert run.error == "rate limited"

    def test_errored_result_without_errors_list_still_reports(self) -> None:
        run = self._absorb([ResultMessage(is_error=True, result="something went wrong")])
        assert not run.ok
        assert run.error == "something went wrong"

    def test_assistant_error_marks_the_run_not_ok(self) -> None:
        run = self._absorb([AssistantMessage([TextBlock("x")], error="authentication_error")])
        assert not run.ok
        assert "authentication_error" in (run.error or "")

    def test_permission_denials_are_counted(self) -> None:
        run = self._absorb([ResultMessage(permission_denials=[{"tool": "WebFetch"}])])
        assert run.permission_denials == 1

    def test_stop_reason_falls_back_to_terminal_reason(self) -> None:
        run = self._absorb([ResultMessage(stop_reason=None, terminal_reason="max_turns")])
        assert run.stop_reason == "max_turns"


class TestStringify:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, ""),
            ("plain", "plain"),
            ([{"text": "a"}, {"text": "b"}], "a\nb"),
            (["x", "y"], "x\ny"),
            (42, "42"),
        ],
    )
    def test_shapes(self, value: Any, expected: str) -> None:
        assert _stringify(value) == expected

    def test_dict_without_text_is_json_encoded(self) -> None:
        assert _stringify([{"type": "image"}]) == '{"type": "image"}'


class TestReplayAgent:
    def test_loads_transcripts_from_a_directory(self, transcripts_dir: Path) -> None:
        agent = ReplayAgent.from_dir(transcripts_dir)
        assert "replay(" in agent.version()
        assert not agent.self_instruments

    def test_empty_directory_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(AgentError, match="no recorded transcripts"):
            ReplayAgent.from_dir(tmp_path)

    def test_unknown_task_is_refused(self, transcripts_dir: Path, tmp_path: Path) -> None:
        agent = ReplayAgent.from_dir(transcripts_dir)
        with pytest.raises(AgentError, match="no recorded transcript"):
            agent.run(prompt="p", workspace=tmp_path, task_slug="not-a-task")

    def test_applies_workspace_writes_and_reports_recorded_totals(
        self, transcripts_dir: Path, tmp_path: Path
    ) -> None:
        agent = ReplayAgent.from_dir(transcripts_dir)
        run = agent.run(prompt="p", workspace=tmp_path, task_slug="tiny-adder")
        assert (tmp_path / "tiny_adder.py").read_text(encoding="utf-8").count("return a + b") == 1
        assert run.num_turns == 3
        assert run.cost_usd == pytest.approx(0.0344)
        assert run.input_tokens == 41
        assert [c.name for c in run.tool_calls] == ["Read", "Read", "Write", "Bash"]
        assert run.tool_calls[0].duration_s == pytest.approx(0.084)

    def test_the_failing_transcript_writes_a_wrong_answer(
        self, transcripts_dir: Path, tmp_path: Path
    ) -> None:
        agent = ReplayAgent.from_dir(transcripts_dir)
        agent.run(prompt="p", workspace=tmp_path, task_slug="tiny-multi")
        written = (tmp_path / "tiny_multi.py").read_text(encoding="utf-8")
        assert "for value in values)" in written  # a generator, not a list

    def test_transcripts_never_carry_a_benchmark_verdict(self, transcripts: dict) -> None:
        """The recorded transcript must not be able to assert pass/fail -- only tests can."""
        for name, data in transcripts.items():
            blob = json.dumps(data)
            assert "outcome" not in data, name
            assert '"passed"' not in blob, name


class TestExecutableResolution:
    """The SDK prefers its own bundled CLI, and the two versions really do differ here."""

    def test_prefers_the_bundled_cli_over_path(self) -> None:
        from workloads.organic_code_agent.agent import resolve_agent_executable

        path, source = resolve_agent_executable()
        assert source == "bundled"
        assert "_bundled" in path
        assert Path(path).is_file()

    def test_version_records_which_binary_it_came_from(self) -> None:
        from workloads.organic_code_agent.agent import claude_code_version

        version = claude_code_version()
        assert version.endswith("(bundled CLI)")
        assert "Claude Code" in version

    def test_the_recorded_version_is_the_bundled_one_not_the_path_one(self) -> None:
        """Regression: reading the version from PATH records a binary that never ran."""
        import subprocess as sp

        from workloads.organic_code_agent.agent import claude_code_version, resolve_agent_executable

        bundled_path, _ = resolve_agent_executable()
        bundled = sp.run([bundled_path, "--version"], capture_output=True, text=True).stdout.strip()
        assert claude_code_version().startswith(bundled)

    def test_missing_binary_is_reported(self) -> None:
        from workloads.organic_code_agent.agent import resolve_agent_executable

        with pytest.raises(AgentError, match="neither bundled .* nor on PATH"):
            resolve_agent_executable("definitely-not-a-real-binary-xyz")

    def test_the_real_agent_declares_self_instrumentation(self) -> None:
        """Neatlogs owns the AGENT subtree for this agent; the runner must not duplicate it."""
        assert ClaudeCodeAgent.self_instruments is True
