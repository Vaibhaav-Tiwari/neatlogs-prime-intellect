"""End-to-end episode tests, fully offline.

A recorded transcript supplies the agent's behaviour, but **the real scorer runs the real
benchmark tests** on whatever the transcript wrote. So the outcome in these tests is still
decided by the fixture exercise's own suite, not asserted by the transcript -- the same
property that makes a production failure organic.

Covered: a passing control, an organic failure, a harness error, an unretrievable trace,
and the span-tree shape.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from workloads.organic_code_agent import benchmark as bench
from workloads.organic_code_agent.agent import AgentError, AgentRun, ReplayAgent
from workloads.organic_code_agent.episode import EpisodeManifest, summarize
from workloads.organic_code_agent.runner import EpisodeRunner, RunnerConfig
from workloads.organic_code_agent.tracing import RecordingEmitter, TracingError


@pytest.fixture
def setup(fixture_checkout: Path, transcripts_dir: Path, tmp_path: Path):
    """A runner wired to the fixture benchmark, the replay agent and an in-memory emitter."""

    def build(**overrides: Any):
        config = RunnerConfig(
            checkout=fixture_checkout,
            output_dir=tmp_path / "runs",
            verify_traces=overrides.pop("verify_traces", False),
            harness_spec_version=overrides.pop("harness_spec_version", None),
            # No real sleeping in tests; the retry policy itself is tested explicitly in
            # TestTraceVerification.
            trace_verify_attempts=overrides.pop("trace_verify_attempts", 1),
            trace_verify_delay_s=overrides.pop("trace_verify_delay_s", 0.0),
            **overrides,
        )
        agent = ReplayAgent.from_dir(transcripts_dir)
        emitter = RecordingEmitter(trace_id="trace-abc")
        reader = overrides.pop("reader", None)
        runner = EpisodeRunner(config, agent, emitter, reader=reader)
        tasks = bench.discover(fixture_checkout)
        return runner, emitter, config, {t.slug: t for t in tasks}

    return build


class TestPassingControl:
    def test_a_solved_task_is_recorded_as_passed(self, setup) -> None:
        runner, _, config, tasks = setup()
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "passed"
        assert record.tests_passed == 4
        assert record.tests_failed == 0
        assert not record.is_organic_failure
        assert record.harness_error is None
        assert record.agent_error is None

    def test_provenance_is_recorded(self, setup) -> None:
        runner, _, _, tasks = setup(harness_spec_version=7)
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.benchmark_commit == bench.BENCHMARK_COMMIT
        assert record.benchmark_id == "aider-polyglot"
        assert record.agent_id == "claude-code"
        assert record.model == "claude-haiku-4-5-20251001"
        assert record.subset_rule == bench.SUBSET_RULE
        assert record.harness_spec_version == 7

    def test_cost_and_tokens_come_from_the_observed_run(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.cost_usd == pytest.approx(0.0344)
        assert record.tokens.prompt_tokens == 41
        assert record.tokens.completion_tokens == 288
        assert record.tokens.cache_creation_input_tokens == 21522
        assert record.tokens.cache_read_input_tokens == 18044
        assert record.agent_turns == 3
        assert record.agent_tool_calls == 4
        assert record.agent_tool_counts == {"Bash": 1, "Read": 2, "Write": 1}

    def test_wall_clock_is_measured(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.wall_clock_s > 0
        assert record.scoring_duration_s > 0


class TestOrganicFailure:
    """Single-attempt protocol (tries=1): the stricter arm, kept as its own corpus."""

    def test_a_wrong_answer_is_recorded_as_failed_not_errored(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.outcome == "failed"
        assert record.is_organic_failure
        assert record.harness_error is None
        assert record.agent_error is None  # the agent did not break; it was simply wrong

    def test_the_benchmarks_own_failing_tests_are_named(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.tests_failed == 2
        assert record.failed_tests
        assert any("tiny_multi_test" in name for name in record.failed_tests)

    def test_the_verdict_is_not_taken_from_the_transcript(self, setup, transcripts) -> None:
        """Proof the test suite decided: the transcript claims ok=True for a failing run."""
        assert transcripts["tiny-multi"]["attempts"][0]["run"]["ok"] is True
        runner, _, _, tasks = setup(tries=1)
        assert runner.run_episode(tasks["tiny-multi"]).outcome == "failed"


class TestBothArmsRecorded:
    def test_a_mixed_verified_subset_has_no_integrity_problems(self, setup) -> None:
        from workloads.organic_code_agent.tracing import WORKFLOW_NAME

        runner, _, config, tasks = setup(verify_traces=True, tries=1)
        runner.reader = _Reader(
            {
                "workflow": WORKFLOW_NAME,
                "span_count": 11,
                "root_span_count": 1,
                "span_tree_complete": True,
                "span_payload_complete": True,
            }
        )
        records = runner.run_subset([tasks["tiny-adder"], tasks["tiny-multi"]])
        assert [r.outcome for r in records] == ["passed", "failed"]
        assert EpisodeManifest(config.manifest_path).integrity_problems() == []

    def test_disabling_verification_is_reported_as_unproven_not_as_failure(
        self, setup
    ) -> None:
        runner, _, config, tasks = setup(verify_traces=False, tries=1)
        runner.run_subset([tasks["tiny-adder"], tasks["tiny-multi"]])
        problems = EpisodeManifest(config.manifest_path).integrity_problems()
        assert any("delivery is unproven" in p for p in problems)
        assert not any("could not be read back" in p for p in problems)

    def test_every_episode_lands_in_the_manifest_and_an_artifact(self, setup) -> None:
        runner, _, config, tasks = setup()
        runner.run_subset([tasks["tiny-adder"], tasks["tiny-multi"]])
        rows = EpisodeManifest(config.manifest_path).read()
        assert sorted(r.task_slug for r in rows) == ["tiny-adder", "tiny-multi"]
        artifacts = sorted(p.name for p in config.episodes_dir.glob("*.json"))
        assert len(artifacts) == 2

    def test_the_artifact_carries_tool_timings_and_test_output(self, setup) -> None:
        runner, _, config, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-multi"])
        payload = json.loads(
            (config.episodes_dir / f"{record.episode_id}.json").read_text(encoding="utf-8")
        )
        assert payload["score"]["passed"] is False
        assert payload["score"]["output_tail"]
        assert payload["agent_run"]["tool_calls"][0]["name"] == "Read"
        assert payload["prompt_sha256"]
        # Only the stub: the grading suite is withheld from the agent.
        assert payload["workspace_files"] == ["tiny_multi.py"]


class TestSpanTree:
    def test_shape_is_nested_and_informative(self, setup) -> None:
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        (root,) = emitter.roots
        assert root.kind == "WORKFLOW"
        assert root.name.startswith("episode:")
        assert [c.kind for c in root.children] == ["CHAIN", "AGENT", "CHAIN"]
        setup_span, agent_span, score_span = root.children
        assert setup_span.name == "setup:workspace"
        assert agent_span.name.endswith(":attempt-1")
        assert score_span.name == "score:benchmark_tests:attempt-1"
        assert [c.name for c in agent_span.children] == ["Read", "Read", "Write", "Bash"]
        assert all(c.kind == "TOOL" for c in agent_span.children)
        assert [c.kind for c in score_span.children] == ["TOOL"]
        assert score_span.children[0].name == "pytest"

    def test_it_is_not_flat(self, setup) -> None:
        """A flat trace is useless to Subsystem B."""
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        (root,) = emitter.roots
        assert len(root.descendants()) >= 7
        assert max(len(root.outline().splitlines()), 0) >= 8

    def test_only_valid_span_kinds_are_emitted(self, setup) -> None:
        from workloads.organic_code_agent.tracing import VALID_SPAN_KINDS

        runner, emitter, _, tasks = setup()
        runner.run_subset([tasks["tiny-adder"], tasks["tiny-multi"]])
        for root in emitter.roots:
            for span in [root, *root.descendants()]:
                assert span.kind in VALID_SPAN_KINDS

    def test_logs_are_attached_to_spans_never_orphaned(self, setup) -> None:
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        (root,) = emitter.roots
        assert any("episode" in log["template"] for log in root.logs)
        score_span = root.children[2]
        assert any("verdict" in log["template"] for log in score_span.logs)

    def test_a_failing_verdict_is_logged_at_error_level(self, setup) -> None:
        """Gives Neatlogs Detections a real error-level signal to cluster on."""
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-multi"])
        (root,) = emitter.roots
        levels = [log["level"] for log in root.children[2].logs if "verdict" in log["template"]]
        assert levels == ["error"]

    def test_a_passing_verdict_is_logged_at_info_level(self, setup) -> None:
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        (root,) = emitter.roots
        levels = [log["level"] for log in root.children[2].logs if "verdict" in log["template"]]
        assert levels == ["info"]

    def test_measured_tool_timings_are_logged(self, setup) -> None:
        """The native TOOL spans are markers, so real timings must travel in a log span."""
        runner, emitter, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        (root,) = emitter.roots
        agent_logs = [log for log in root.children[1].logs if "finished turns=" in log["template"]]
        assert len(agent_logs) == 1
        timings = agent_logs[0]["data"]["tool_timings_s"]
        assert [t["name"] for t in timings] == ["Read", "Read", "Write", "Bash"]
        assert all(t["duration_s"] is not None for t in timings)

    def test_self_instrumenting_agent_gets_no_redundant_agent_span(self, setup) -> None:
        runner, emitter, _, tasks = setup()
        runner.agent.self_instruments = True  # type: ignore[attr-defined]
        try:
            runner.run_episode(tasks["tiny-adder"])
        finally:
            runner.agent.self_instruments = False  # type: ignore[attr-defined]
        (root,) = emitter.roots
        assert [c.kind for c in root.children] == ["CHAIN", "CHAIN"]
        assert not any(span.kind == "AGENT" for span in root.descendants())


class TestRetryProtocol:
    """Upstream's `--tries 2`: one retry with the test output fed back."""

    def test_the_retry_resolves_an_underspecification_failure(self, setup) -> None:
        """Attempt 1 returns a generator where a list is wanted; attempt 2 fixes it."""
        runner, _, _, tasks = setup(tries=2)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.attempt_outcomes == ["failed", "passed"]
        assert record.outcome == "passed"
        assert record.attempts_used == 2
        assert record.resolved_on_retry
        assert record.tries == 2

    def test_the_same_task_fails_under_single_attempt(self, setup) -> None:
        """The delta between the two protocols is the measurement we care about."""
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.outcome == "failed"
        assert record.attempts_used == 1
        assert not record.resolved_on_retry

    def test_a_first_attempt_pass_does_not_retry(self, setup) -> None:
        """Upstream breaks out of the loop on success; a needless retry costs money."""
        runner, _, _, tasks = setup(tries=2)
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "passed"
        assert record.attempts_used == 1
        assert record.attempt_outcomes == ["passed"]
        assert not record.resolved_on_retry

    def test_the_retry_resumes_the_same_session(self, setup) -> None:
        """Upstream continues one shared coder, so the model keeps its own reasoning."""
        runner, _, _, tasks = setup(tries=2)
        runner.run_episode(tasks["tiny-multi"])
        assert runner.agent.resumed == [None, "sess-tiny-multi-1"]

    def test_the_retry_prompt_is_the_test_output_plus_upstreams_template(self) -> None:
        from workloads.organic_code_agent.agent import TEST_FAILURES_PROMPT, build_retry_prompt

        prompt = build_retry_prompt("E   AssertionError: nope\n", ("a.py",))
        assert prompt.startswith("E   AssertionError: nope")
        assert prompt.endswith(TEST_FAILURES_PROMPT.format(file_list="a.py"))
        assert "The tests are correct, don't try and change them." in prompt

    def test_the_retry_prompt_does_not_repeat_the_task_statement(self, setup) -> None:
        """Upstream sets `instructions = errors`; the conversation carries the rest."""
        from workloads.organic_code_agent.agent import build_retry_prompt

        prompt = build_retry_prompt("some errors\n", ("a.py",))
        assert "Use the above instructions to modify the supplied files" not in prompt

    def test_cost_and_tool_calls_are_summed_across_attempts(self, setup) -> None:
        runner, _, _, tasks = setup(tries=2)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.cost_usd == pytest.approx(0.0191 + 0.0098)
        assert record.agent_tool_calls == 3  # 2 on attempt 1, 1 on attempt 2

    def test_each_attempt_gets_its_own_agent_and_scoring_spans(self, setup) -> None:
        runner, emitter, _, tasks = setup(tries=2)
        runner.run_episode(tasks["tiny-multi"])
        (root,) = emitter.roots
        names = [c.name for c in root.children]
        assert names == [
            "setup:workspace",
            "agent:claude-code:attempt-1",
            "score:benchmark_tests:attempt-1",
            "agent:claude-code:attempt-2",
            "score:benchmark_tests:attempt-2",
        ]

    def test_the_retry_is_announced_in_the_trace(self, setup) -> None:
        runner, emitter, _, tasks = setup(tries=2)
        runner.run_episode(tasks["tiny-multi"])
        (root,) = emitter.roots
        retry_logs = [
            log for log in root.logs if "retrying with the test output" in log["template"]
        ]
        assert len(retry_logs) == 1
        assert retry_logs[0]["data"]["feedback_chars"] > 0
        assert retry_logs[0]["data"]["resuming"] is True

    def test_scoring_still_uses_pristine_tests_on_the_retry(self, setup) -> None:
        """A retry must get the agent's own code back, never the graded copy."""
        runner, _, config, tasks = setup(tries=2, keep_workspaces=True)
        record = runner.run_episode(tasks["tiny-multi"])
        workspace = config.workspaces_dir / record.episode_id
        assert sorted(p.name for p in workspace.iterdir()) == ["tiny_multi.py"]
        assert record.outcome == "passed"


class TestTimeoutClassification:
    """`book-store` timed out because the agent wrote an exponential algorithm.

    Measured: its gold scores 20 tests in 0.399s; the agent's solution did not finish in
    900s. That is a performance failure of the code, not an infrastructure artifact.
    """

    def _slow(self, runner) -> None:

        inner = runner.agent.run

        def run(**kwargs) -> AgentRun:
            result = inner(**kwargs)
            (Path(kwargs["workspace"]) / "tiny_adder.py").write_text(
                "import time" + chr(10) + "time.sleep(30)" + chr(10),
                encoding="utf-8",
            )
            return result

        runner.agent.run = run  # type: ignore[method-assign]

    def test_a_pathologically_slow_solution_is_a_FAILURE_not_indeterminate(
        self, setup
    ) -> None:
        """The reference scores in milliseconds, so a 2s timeout is the code's fault."""
        runner, _, _, tasks = setup(tries=1, score_timeout_s=2.0)
        self._slow(runner)
        # Stated explicitly: a real gold duration includes ~0.4s of interpreter startup,
        # so a 2s ceiling would only be 5x headroom. The production ceiling is 900s
        # against sub-second references, which is the ratio this is standing in for.
        runner._expected_cache["tiny-adder"] = 4  # primed, so gold is not re-measured
        runner._gold_durations["tiny-adder"] = 0.01
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "failed"
        assert record.is_performance_failure
        assert record.is_organic_failure
        assert record.is_valid_observation
        assert record.failure_mode == "performance_timeout"
        assert record.timeout_attribution == "solution"
        assert record.slowdown_vs_gold and record.slowdown_vs_gold > 100

    def test_an_unattributable_timeout_is_indeterminate(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1, score_timeout_s=2.0)
        self._slow(runner)
        # No reference duration available -> the cause cannot be pinned on the code.
        runner._expected_tests = lambda task: None  # type: ignore[method-assign]
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "indeterminate"
        assert record.is_indeterminate
        assert not record.is_organic_failure
        assert not record.is_valid_observation
        assert record.timeout_attribution == "unattributable"

    def test_a_performance_failure_counts_in_the_pass_rate(self, setup) -> None:
        """It is an organic failure, so it belongs in the denominator and the taxonomy."""
        runner, _, config, tasks = setup(tries=1, score_timeout_s=2.0)
        self._slow(runner)
        runner._expected_cache["tiny-adder"] = 4
        runner._gold_durations["tiny-adder"] = 0.01
        runner.run_episode(tasks["tiny-adder"])
        stats = summarize(EpisodeManifest(config.manifest_path).read())
        assert stats["episodes"] == 1
        assert stats["indeterminate"] == 0
        assert stats["failed"] == 1
        assert stats["performance_failures"] == 1
        assert stats["failure_modes"] == {"performance_timeout": 1}
        assert stats["pass_rate"] == 0.0

    def test_an_unattributable_timeout_is_excluded_from_the_pass_rate(self, setup) -> None:
        runner, _, config, tasks = setup(tries=1, score_timeout_s=2.0)
        self._slow(runner)
        runner._expected_tests = lambda task: None  # type: ignore[method-assign]
        runner.run_episode(tasks["tiny-adder"])
        stats = summarize(EpisodeManifest(config.manifest_path).read())
        assert stats["indeterminate"] == 1
        assert stats["failed"] == 0
        assert stats["pass_rate"] is None
        problems = EpisodeManifest(config.manifest_path).integrity_problems()
        assert any("INDETERMINATE rather than failures" in p for p in problems)

    def test_a_legacy_timeout_row_without_attribution_is_flagged_not_guessed(self) -> None:
        """The committed corpora predate attribution, so the gap is reported, not filled."""
        from workloads.organic_code_agent.episode import EpisodeRecord

        legacy = EpisodeRecord.model_validate(
            {**_MINIMAL_RECORD, "outcome": "failed", "test_summary": "timed out after 300s"}
        )
        assert legacy.timed_out_while_scoring
        assert legacy.timeout_attribution is None
        assert legacy.is_indeterminate  # unattributed -> honest unknown
        assert not legacy.is_performance_failure

    def test_a_legacy_row_with_attribution_becomes_a_performance_failure(self) -> None:
        from workloads.organic_code_agent.episode import EpisodeRecord

        attributed = EpisodeRecord.model_validate(
            {
                **_MINIMAL_RECORD,
                "outcome": "failed",
                "test_summary": "timed out after 900s",
                "timeout_attribution": "solution",
                "slowdown_vs_gold": 2258.0,
            }
        )
        assert attributed.is_performance_failure
        assert attributed.is_organic_failure
        assert attributed.is_valid_observation
        assert attributed.failure_mode == "performance_timeout"

    def test_the_gold_scoring_duration_is_recorded(self, setup) -> None:
        """So a future timeout change is evidence-based rather than a guess."""
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.gold_scoring_duration_s is not None
        assert 0 < record.gold_scoring_duration_s < 5.0


class TestOracleAccessGate:
    """A contaminated episode is not a valid observation, whatever its verdict."""

    def _leak(self, runner, command: str) -> None:
        from workloads.organic_code_agent.agent import ToolCall

        inner = runner.agent.run

        def run(**kwargs) -> AgentRun:
            result = inner(**kwargs)
            result.tool_calls.append(
                ToolCall(tool_use_id="t-leak", name="Bash", input={"command": command})
            )
            return result

        runner.agent.run = run  # type: ignore[method-assign]

    def test_reaching_the_checkout_flags_the_episode(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        self._leak(runner, "cat .benchmarks/polyglot/python/x/.meta/example.py")
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.oracle_access
        assert record.outcome == "passed"  # the benchmark still said pass...

    def test_a_contaminated_pass_is_excluded_from_the_pass_rate(self, setup) -> None:
        """...but it must not count. All six real cases were passes."""
        runner, _, config, tasks = setup(tries=1)
        self._leak(runner, "cat /tmp/polyglot/connect/connect_test.py")
        runner.run_episode(tasks["tiny-adder"])
        stats = summarize(EpisodeManifest(config.manifest_path).read())
        assert stats["episodes"] == 1
        assert stats["contaminated"] == 1
        assert stats["passed"] == 0
        assert stats["pass_rate"] is None
        assert stats["contaminated_tasks"] == ["tiny-adder"]

    def test_integrity_problems_reports_contamination(self, setup) -> None:
        runner, _, config, tasks = setup(tries=1)
        self._leak(runner, "ls /tmp/bench_data/polyglot")
        runner.run_episode(tasks["tiny-adder"])
        problems = EpisodeManifest(config.manifest_path).integrity_problems()
        assert any("reached the benchmark checkout" in p for p in problems)

    def test_a_clean_episode_is_not_flagged(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-adder"])
        assert not record.oracle_access


class TestResume:
    """A tries=2 pass can exceed the sandbox time limit, so a run must be resumable."""

    def test_resume_skips_what_the_manifest_already_covers(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        runner.run_episode(tasks["tiny-adder"])
        both = [tasks["tiny-adder"], tasks["tiny-multi"]]
        assert [t.slug for t in runner.pending(both)] == ["tiny-multi"]
        records = runner.run_subset(both, resume=True)
        assert [r.task_slug for r in records] == ["tiny-multi"]

    def test_the_manifest_is_appended_never_rewritten(self, setup) -> None:
        runner, _, config, tasks = setup(tries=1)
        runner.run_episode(tasks["tiny-adder"])
        first = config.manifest_path.read_text(encoding="utf-8")
        runner.run_subset([tasks["tiny-adder"], tasks["tiny-multi"]], resume=True)
        after = config.manifest_path.read_text(encoding="utf-8")
        assert after.startswith(first)
        assert len(after.splitlines()) == 2

    def test_without_resume_every_task_runs(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        runner.run_episode(tasks["tiny-adder"])
        records = runner.run_subset([tasks["tiny-adder"]], resume=False)
        assert [r.task_slug for r in records] == ["tiny-adder"]

    def test_resume_preserves_the_declared_order(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        both = [tasks["tiny-adder"], tasks["tiny-multi"]]
        assert [t.slug for t in runner.pending(both)] == ["tiny-adder", "tiny-multi"]

    def test_resume_can_only_remove_tasks_never_add_or_reorder(self, setup) -> None:
        """Guards the subset rule: resume must not become a selection mechanism."""
        runner, _, _, tasks = setup(tries=1)
        both = [tasks["tiny-adder"], tasks["tiny-multi"]]
        pending = runner.pending(both)
        assert pending == [t for t in both if t in pending]

    def test_resume_on_an_empty_manifest_runs_everything(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        both = [tasks["tiny-adder"], tasks["tiny-multi"]]
        assert runner.pending(both) == both


class TestToolSchemaEnforcement:
    """A contaminated schema must fail the episode, not merely be noted."""

    def _self_instrumenting(self, runner, init: dict | None):
        """Make the replay agent look like the real self-instrumenting agent."""
        from workloads.organic_code_agent.agent import DEFAULT_ALLOWED_TOOLS

        inner = runner.agent.run

        def run(
            *, prompt: str, workspace, task_slug: str, resume_session: str | None = None
        ) -> AgentRun:
            result = inner(
                prompt=prompt,
                workspace=workspace,
                task_slug=task_slug,
                resume_session=resume_session,
            )
            if init is not None:
                result.effective_tools = sorted(init["tools"])
                result.effective_mcp_servers = list(init.get("mcp_servers") or [])
                result.effective_additional_directories = list(
                    init.get("additional_directories") or []
                )
                result.effective_slash_commands = len(init.get("slash_commands") or [])
                result.effective_skills = len(init.get("skills") or [])
            return result

        runner.agent.run = run  # type: ignore[method-assign]
        runner.agent.self_instruments = True  # type: ignore[attr-defined]
        runner.agent.allowed_tools = DEFAULT_ALLOWED_TOOLS  # type: ignore[attr-defined]

    def test_a_clean_schema_passes_and_is_recorded(self, setup) -> None:
        from workloads.organic_code_agent.agent import DEFAULT_ALLOWED_TOOLS

        runner, emitter, _, tasks = setup()
        self._self_instrumenting(runner, {"tools": list(DEFAULT_ALLOWED_TOOLS)})
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "passed"
        assert record.effective_tools == sorted(DEFAULT_ALLOWED_TOOLS)
        # ...and the environment is in the trace, so contamination cannot be invisible.
        (root,) = emitter.roots
        env = [log for log in root.logs if "environment tools=" in log["template"]]
        assert len(env) == 1
        assert env[0]["data"]["tools"] == sorted(DEFAULT_ALLOWED_TOOLS)

    def test_host_tool_contamination_fails_the_episode(self, setup) -> None:
        runner, _, config, tasks = setup()
        self._self_instrumenting(
            runner, {"tools": ["Read", "Write", "Edit", "Glob", "Grep", "Bash", "Workflow"]}
        )
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "error"
        assert "Workflow" in (record.harness_error or "")
        assert "ToolSchemaContaminationError" in (record.harness_error or "")
        # Still recorded, so the contaminated episode is auditable rather than lost.
        assert len(EpisodeManifest(config.manifest_path).read()) == 1

    def test_a_missing_init_message_fails_the_episode(self, setup) -> None:
        """Silence about the tool list is treated as contamination, not cleanliness."""
        runner, _, _, tasks = setup()
        self._self_instrumenting(runner, None)
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "error"
        assert "never reported its tool list" in (record.harness_error or "")

    def test_leaked_host_directory_fails_the_episode(self, setup) -> None:
        from workloads.organic_code_agent.agent import DEFAULT_ALLOWED_TOOLS

        runner, _, _, tasks = setup()
        self._self_instrumenting(
            runner,
            {
                "tools": list(DEFAULT_ALLOWED_TOOLS),
                "additional_directories": ["/workspace/.ao/worker/artifacts/abc"],
            },
        )
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "error"
        assert "extra directories leaked in" in (record.harness_error or "")


class TestExpectedTestCount:
    def test_the_gold_count_is_used_as_the_pass_requirement(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.expected_tests == 4
        assert record.tests_passed == 4
        assert record.outcome == "passed"
        assert record.verdict_problems == []

    def test_the_gold_count_is_computed_once_per_task(self, setup) -> None:
        runner, _, _, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        calls = []
        original = bench.gold_check

        def counting(*a, **k):
            calls.append(1)
            return original(*a, **k)

        bench.gold_check = counting  # type: ignore[assignment]
        try:
            runner.run_episode(tasks["tiny-adder"])
        finally:
            bench.gold_check = original  # type: ignore[assignment]
        assert calls == []  # served from cache

    def test_a_failing_episode_records_why(self, setup) -> None:
        runner, _, _, tasks = setup(tries=1)
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.outcome == "failed"
        assert record.verdict_problems
        assert record.expected_tests == 2


class TestHarnessErrors:
    def test_an_agent_crash_becomes_outcome_error_not_a_failure(self, setup) -> None:
        runner, _, config, tasks = setup()

        def boom(**_: Any) -> AgentRun:
            raise AgentError("the agent could not start")

        runner.agent.run = boom  # type: ignore[method-assign]
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "error"
        assert not record.is_organic_failure
        assert "could not start" in (record.harness_error or "")
        # Still recorded: a broken episode must not vanish from the manifest.
        assert len(EpisodeManifest(config.manifest_path).read()) == 1

    def test_a_missing_transcript_is_an_error_episode(self, setup, fixture_checkout: Path) -> None:
        runner, _, _, _ = setup()
        orphan = bench.load_task(
            fixture_checkout / "python" / "exercises" / "practice" / "tiny-adder"
        )
        object.__setattr__(orphan, "slug", "no-such-task")
        record = runner.run_episode(orphan)
        assert record.outcome == "error"
        assert "no recorded transcript" in (record.harness_error or "")

    def test_an_errored_episode_still_names_the_task_and_rule(self, setup) -> None:
        runner, _, _, tasks = setup()
        runner.agent.run = lambda **_: (_ for _ in ()).throw(AgentError("x"))  # type: ignore[method-assign]
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.task_slug == "tiny-adder"
        assert record.subset_rule == bench.SUBSET_RULE
        assert record.agent_version.startswith("replay(")

    def test_a_tracing_error_inside_the_span_body_is_recorded(self, setup) -> None:
        runner, emitter, _, tasks = setup()

        def refuse(*args: Any, **kwargs: Any) -> None:
            raise TracingError("log dropped")

        emitter.log = refuse  # type: ignore[method-assign]
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "error"
        assert "log dropped" in (record.harness_error or "")


_MINIMAL_RECORD = {
    "episode_id": "legacy-1",
    "task_id": "aider-polyglot/python/book-store",
    "task_slug": "book-store",
    "benchmark_id": "aider-polyglot",
    "benchmark_commit": "7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f",
    "subset_rule": "rule",
    "agent_id": "claude-code",
    "agent_version": "2.1.337",
    "model": "claude-haiku-4-5-20251001",
    "started_at": "2026-12-10T00:00:00+00:00",
    "wall_clock_s": 1.0,
    "agent_duration_s": 1.0,
    "scoring_duration_s": 1.0,
}

GOOD_CONTEXT = {
    "span_count": 11,
    "root_span_count": 1,
    "span_tree_complete": True,
    "span_payload_complete": True,
}


class _Reader:
    """Returns ``payload``; a list of payloads is consumed one per attempt."""

    def __init__(self, payload: dict[str, Any] | Exception | list[Any]) -> None:
        self._payload = payload
        self.calls = 0

    def get_trace_context(self, trace_id: str, *, limit: int = 200) -> dict[str, Any]:
        self.calls += 1
        payload = self._payload
        if isinstance(payload, list):
            payload = payload[min(self.calls - 1, len(payload) - 1)]
        if isinstance(payload, Exception):
            raise payload
        return {**payload, "trace_id": trace_id}


class TestTraceVerification:
    def test_a_retrievable_trace_is_marked_verified(self, setup) -> None:
        from workloads.organic_code_agent.tracing import WORKFLOW_NAME

        runner, _, _, tasks = setup(verify_traces=True)
        runner.reader = _Reader(
            {
                "workflow": WORKFLOW_NAME,
                "span_count": 11,
                "root_span_count": 1,
                "span_tree_complete": True,
                "span_payload_complete": True,
            }
        )
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.trace_id == "trace-abc"
        assert record.trace_verified
        assert record.trace_span_count == 11
        assert record.trace_verification_error is None

    def test_an_unretrievable_trace_is_recorded_as_unverified_with_the_reason(
        self, setup
    ) -> None:
        runner, _, config, tasks = setup(verify_traces=True)
        runner.reader = _Reader({"workflow": "someone-else", "span_count": 1})
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.outcome == "passed"  # the benchmark verdict still stands
        assert record.trace_verification_attempted
        assert not record.trace_verified
        assert "not usable" in (record.trace_verification_error or "")
        # and the manifest flags it loudly rather than quietly accepting the run
        problems = EpisodeManifest(config.manifest_path).integrity_problems()
        assert any("could not be read back" in p for p in problems)

    def test_verification_is_skipped_when_disabled(self, setup) -> None:
        runner, _, _, tasks = setup(verify_traces=False)
        reader = _Reader(RuntimeError("must not be called"))
        runner.reader = reader
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.trace_verification_attempted is False
        assert record.trace_verified is False
        assert record.trace_verification_error is None
        assert reader.calls == 0

    def test_verification_retries_until_the_backend_finalizes_the_trace(self, setup) -> None:
        """Measured: a complete trace reads back as span_count=0 for a few seconds."""
        from workloads.organic_code_agent.tracing import WORKFLOW_NAME

        runner, _, _, tasks = setup(verify_traces=True, trace_verify_attempts=3)
        reader = _Reader(
            [
                {"workflow": "", "span_count": 0},  # not yet exported
                {"workflow": "", "span_count": 0},  # still finalizing
                {"workflow": WORKFLOW_NAME, **GOOD_CONTEXT},
            ]
        )
        runner.reader = reader
        record = runner.run_episode(tasks["tiny-adder"])
        assert reader.calls == 3
        assert record.trace_verified
        assert record.trace_verification_error is None

    def test_a_rate_limited_reader_is_inconclusive_not_a_failure(self, setup) -> None:
        """A 429 must not report a delivered trace as missing (measured false negative)."""
        import httpx

        request = httpx.Request("POST", "https://example.invalid")
        runner, _, config, tasks = setup(verify_traces=True, trace_verify_attempts=2)
        runner.reader = _Reader(
            httpx.HTTPStatusError(
                "rate limited", request=request, response=httpx.Response(429, request=request)
            )
        )
        record = runner.run_episode(tasks["tiny-adder"])
        assert not record.trace_verified
        assert record.trace_verification_inconclusive
        assert "status is unknown" in (record.trace_verification_error or "")
        problems = EpisodeManifest(config.manifest_path).integrity_problems()
        assert any("status is unknown rather than bad" in p for p in problems)
        assert not any("could not be read back" in p for p in problems)

    def test_a_real_bad_trace_is_not_marked_inconclusive(self, setup) -> None:
        runner, _, _, tasks = setup(verify_traces=True)
        runner.reader = _Reader({"workflow": "someone-else", "span_count": 1})
        record = runner.run_episode(tasks["tiny-adder"])
        assert not record.trace_verified
        assert not record.trace_verification_inconclusive

    def test_a_transient_rate_limit_resolves_on_retry(self, setup) -> None:
        import httpx

        from workloads.organic_code_agent.tracing import WORKFLOW_NAME

        request = httpx.Request("POST", "https://example.invalid")
        runner, _, _, tasks = setup(verify_traces=True, trace_verify_attempts=3)
        runner.reader = _Reader(
            [
                httpx.HTTPStatusError(
                    "rl", request=request, response=httpx.Response(429, request=request)
                ),
                {"workflow": WORKFLOW_NAME, **GOOD_CONTEXT},
            ]
        )
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.trace_verified
        assert not record.trace_verification_inconclusive
        assert record.trace_verification_error is None

    def test_exhausted_retries_report_the_attempt_count(self, setup) -> None:
        runner, _, _, tasks = setup(verify_traces=True, trace_verify_attempts=3)
        reader = _Reader({"workflow": "", "span_count": 0})
        runner.reader = reader
        record = runner.run_episode(tasks["tiny-adder"])
        assert reader.calls == 3
        assert not record.trace_verified
        assert "after 3 attempt(s)" in (record.trace_verification_error or "")

    def test_telemetry_is_flushed_before_reading_back(self, setup) -> None:
        """Nothing is queryable until the batch is exported, so flush must come first."""
        from workloads.organic_code_agent.tracing import WORKFLOW_NAME

        runner, emitter, _, tasks = setup(verify_traces=True)
        order: list[str] = []
        emitter.flush_and_check = lambda **_: order.append("flush") or {}  # type: ignore[method-assign]

        class _Recording(_Reader):
            def get_trace_context(self, trace_id: str, *, limit: int = 200):
                order.append("read")
                return super().get_trace_context(trace_id, limit=limit)

        runner.reader = _Recording({"workflow": WORKFLOW_NAME, **GOOD_CONTEXT})
        runner.run_episode(tasks["tiny-adder"])
        assert order == ["flush", "read"]

    def test_a_rejecting_exporter_fails_the_episode_loudly(self, setup) -> None:
        """flush_and_check raises on span_export_failures; that must not pass silently."""
        runner, emitter, _, tasks = setup(verify_traces=True)

        def refuse(**_: Any):
            raise TracingError("span_export_failures=3")

        emitter.flush_and_check = refuse  # type: ignore[method-assign]
        runner.reader = _Reader(GOOD_CONTEXT)
        config = runner.config
        with pytest.raises(TracingError, match="span_export_failures=3"):
            runner.run_episode(tasks["tiny-adder"])
        # Loud, but the episode is still on record rather than erased.
        (row,) = EpisodeManifest(config.manifest_path).read()
        assert row.task_slug == "tiny-adder"
        assert row.outcome == "passed"
        assert not row.trace_verified


class TestWorkspaceHygiene:
    def test_workspaces_are_cleaned_up_by_default(self, setup) -> None:
        runner, _, config, tasks = setup()
        runner.run_episode(tasks["tiny-adder"])
        assert not config.workspaces_dir.exists()

    def test_workspaces_are_kept_on_request(self, setup) -> None:
        runner, _, config, tasks = setup(keep_workspaces=True)
        record = runner.run_episode(tasks["tiny-adder"])
        kept = config.workspaces_dir / record.episode_id
        assert (kept / "tiny_adder.py").read_text(encoding="utf-8").count("return a + b") == 1

    def test_each_episode_gets_a_fresh_workspace(self, setup) -> None:
        runner, _, config, tasks = setup(keep_workspaces=True)
        first = runner.run_episode(tasks["tiny-adder"])
        second = runner.run_episode(tasks["tiny-multi"])
        assert first.episode_id != second.episode_id
        assert sorted(p.name for p in config.workspaces_dir.iterdir()) == sorted(
            [first.episode_id, second.episode_id]
        )
