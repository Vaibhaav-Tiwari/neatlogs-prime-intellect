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

from organic_code_agent import benchmark as bench
from organic_code_agent.agent import AgentError, AgentRun, ReplayAgent
from organic_code_agent.episode import EpisodeManifest
from organic_code_agent.runner import EpisodeRunner, RunnerConfig
from organic_code_agent.tracing import RecordingEmitter, TracingError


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
        assert record.cache_creation_tokens == 21522
        assert record.agent_turns == 3
        assert record.agent_tool_calls == 4
        assert record.agent_tool_counts == {"Bash": 1, "Read": 2, "Write": 1}

    def test_wall_clock_is_measured(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-adder"])
        assert record.wall_clock_s > 0
        assert record.scoring_duration_s > 0


class TestOrganicFailure:
    def test_a_wrong_answer_is_recorded_as_failed_not_errored(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.outcome == "failed"
        assert record.is_organic_failure
        assert record.harness_error is None
        assert record.agent_error is None  # the agent did not break; it was simply wrong

    def test_the_benchmarks_own_failing_tests_are_named(self, setup) -> None:
        runner, _, _, tasks = setup()
        record = runner.run_episode(tasks["tiny-multi"])
        assert record.tests_failed == 2
        assert record.failed_tests
        assert any("tiny_multi_test" in name for name in record.failed_tests)

    def test_the_verdict_is_not_taken_from_the_transcript(self, setup, transcripts) -> None:
        """Proof the test suite decided: the transcript claims ok=True for a failing run."""
        assert transcripts["tiny-multi"]["run"]["ok"] is True
        runner, _, _, tasks = setup()
        assert runner.run_episode(tasks["tiny-multi"]).outcome == "failed"


class TestBothArmsRecorded:
    def test_a_mixed_verified_subset_has_no_integrity_problems(self, setup) -> None:
        from organic_code_agent.tracing import WORKFLOW_NAME

        runner, _, config, tasks = setup(verify_traces=True)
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
        runner, _, config, tasks = setup(verify_traces=False)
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
        runner, _, config, tasks = setup()
        record = runner.run_episode(tasks["tiny-multi"])
        payload = json.loads(
            (config.episodes_dir / f"{record.episode_id}.json").read_text(encoding="utf-8")
        )
        assert payload["score"]["passed"] is False
        assert payload["score"]["output_tail"]
        assert payload["agent_run"]["tool_calls"][0]["name"] == "Read"
        assert payload["prompt_sha256"]
        assert sorted(payload["workspace_files"]) == [
            "test_helpers.py",
            "tiny_multi.py",
            "tiny_multi_test.py",
        ]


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
        assert score_span.name == "score:benchmark_tests"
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
        from organic_code_agent.tracing import VALID_SPAN_KINDS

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
        agent_logs = [log for log in root.children[1].logs if "agent finished" in log["template"]]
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
        from organic_code_agent.tracing import WORKFLOW_NAME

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
        from organic_code_agent.tracing import WORKFLOW_NAME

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
        from organic_code_agent.tracing import WORKFLOW_NAME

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
