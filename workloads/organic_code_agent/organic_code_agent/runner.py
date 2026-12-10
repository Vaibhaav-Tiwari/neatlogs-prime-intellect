"""Episode orchestration: one task, one fresh workspace, one unscripted run, one verdict.

The span tree a real episode produces (shape verified live against the Neatlogs project):

    WORKFLOW  episode:<episode_id>
      |- CHAIN   setup:workspace
      |- AGENT   claude_agent.query          <- emitted by Neatlogs' claude_agent_sdk
      |    |- TOOL  Read / Edit / Bash ...      instrumentation, not by us
      |    |- LLM   <model>
      |- CHAIN   score:benchmark_tests
           |- TOOL  pytest

Timing fidelity, stated plainly: the spans this module creates (``WORKFLOW``, both
``CHAIN``s, the scoring ``TOOL``) carry real wall-clock, because a ``@neatlogs.span``
lives exactly as long as the call it wraps. Inside the native agent subtree the ``AGENT``
duration is real, but its ``TOOL``/``LLM`` children are **event markers** (~0.1 ms): the
instrumentation reconstructs them from the SDK's message objects and cannot see when a
tool really started or finished. So we measure per-tool wall-clock ourselves as the
messages arrive and record it both in the episode artifact and in a structured log span,
giving downstream true timings regardless.

Every episode is recorded. A failing benchmark verdict is a *successful observation*, not
a harness error, and is never retried or reinterpreted.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf.contracts import TokenUsage

from . import benchmark as bench
from .agent import AgentRun, CodingAgent, ToolSchemaContaminationError, build_prompt
from .episode import EpisodeManifest, EpisodeRecord, new_episode_id, write_episode_artifact
from .tracing import (
    NeatlogsReader,
    SpanEmitter,
    TraceNotRetrievableError,
    TraceVerificationInconclusive,
    verify_trace_retrievable,
)


@dataclass
class RunnerConfig:
    """Everything the runner needs that is not the agent or the benchmark itself."""

    checkout: Path
    output_dir: Path
    limit: int | None = None
    score_timeout_s: float = 300.0
    python_executable: str = sys.executable
    keep_workspaces: bool = False
    verify_traces: bool = True
    trace_verify_attempts: int = 6
    trace_verify_delay_s: float = 5.0
    """Spans are batched in the SDK and finalized asynchronously by the backend.

    Measured: reading a trace back immediately after the episode returns
    ``span_count=0`` and an empty workflow, and the same trace reads back complete
    (22 spans, ``span_tree_complete=true``) moments later. So verification must flush
    first and then retry with a delay -- otherwise a perfectly recorded episode is
    reported as unretrievable.
    """
    harness_spec_version: int | None = None
    """Revision of the repo's shared ``harness_spec.yaml``, recorded as provenance only.

    Workload 2 deliberately does **not** consume ``harness_spec.yaml``. SPEC.md §3
    invariant 1 binds the *controlled* workload and the compiled ``verifiers`` Harness to
    one artifact; Workload 2's agent is Claude Code, whose system prompt is a vendor preset
    and whose tools are its own built-ins. ``HarnessSpec`` cannot express that (it requires
    a non-empty ``system_prompt`` and JSON-schema ``tools``), and forcing the ops-agent
    prompt onto a coding agent would both corrupt the harness and make this workload
    scripted -- destroying the one property it exists to provide. We therefore record which
    harness revision was current, so an episode can be correlated with the repo state,
    without pretending it configured the agent.
    """

    @property
    def manifest_path(self) -> Path:
        return Path(self.output_dir) / "episodes.jsonl"

    @property
    def episodes_dir(self) -> Path:
        return Path(self.output_dir) / "episodes"

    @property
    def workspaces_dir(self) -> Path:
        return Path(self.output_dir) / "workspaces"


@dataclass
class _EpisodeState:
    """What the WORKFLOW span body observed. Populated in place, read after the span closes."""

    trace_id: str | None = None
    prompt_sha256: str = ""
    workspace_files: list[str] = field(default_factory=list)
    agent_run: AgentRun | None = None
    score: bench.ScoreResult | None = None
    harness_error: str | None = None


class EpisodeRunner:
    """Runs episodes and records every one of them -- passes and failures alike."""

    def __init__(
        self,
        config: RunnerConfig,
        agent: CodingAgent,
        emitter: SpanEmitter,
        *,
        reader: NeatlogsReader | None = None,
    ) -> None:
        self.config = config
        self.agent = agent
        self.emitter = emitter
        self.reader = reader
        self.manifest = EpisodeManifest(config.manifest_path)
        self._expected_cache: dict[str, int | None] = {}

    def run_subset(self, tasks: list[bench.BenchmarkTask]) -> list[EpisodeRecord]:
        """Run the declared subset in its declared order."""
        return [self.run_episode(task) for task in tasks]

    def run_episode(self, task: bench.BenchmarkTask) -> EpisodeRecord:
        """Run one episode end to end; harness failures are recorded, never swallowed."""
        started_dt = datetime.now(UTC)
        episode_id = new_episode_id(task.slug, started_dt)
        subset_rule = bench.subset_rule(self.config.limit)
        state = _EpisodeState()
        started = time.monotonic()

        try:
            self.emitter.span(
                "WORKFLOW",
                f"episode:{episode_id}",
                self._make_episode_body(task, episode_id, subset_rule, state),
                inputs={
                    "episode_id": episode_id,
                    "task_id": task.task_id,
                    "subset_rule": subset_rule,
                    "agent": self.agent.agent_id,
                },
                tags=["nl2vf", "workload2", "organic", task.slug],
            )
        except Exception as exc:  # noqa: BLE001 - recorded as outcome="error"
            state.harness_error = f"{type(exc).__name__}: {exc}"

        wall_clock = time.monotonic() - started
        record = self._build_record(task, episode_id, subset_rule, state, started_dt, wall_clock)
        try:
            self._verify_trace(record)
        finally:
            # Persist whatever we learned even when verification raises (a rejecting
            # exporter must fail the run loudly, but it must not erase the episode).
            self._persist(record, state)
        return record

    # -- the WORKFLOW span body ---------------------------------------------------

    def _make_episode_body(
        self,
        task: bench.BenchmarkTask,
        episode_id: str,
        subset_rule: str,
        state: _EpisodeState,
    ) -> Any:
        def body(**_: Any) -> None:
            state.trace_id = self.emitter.current_trace_id()
            self.emitter.log(
                "episode {episode_id} task={task_id} agent={agent} model={model} rule={rule}",
                level="info",
                episode_id=episode_id,
                task_id=task.task_id,
                agent=self.agent.agent_id,
                model=getattr(self.agent, "model", ""),
                rule=subset_rule,
            )

            prompt = build_prompt(bench.read_instructions(task), task.solution_files)
            state.prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

            if self.config.keep_workspaces:
                parent = Path(self.config.workspaces_dir)
                parent.mkdir(parents=True, exist_ok=True)
                cleanup = False
            else:
                parent = Path(tempfile.mkdtemp(prefix="oca-ws-"))
                cleanup = True
            workspace = parent / episode_id

            try:
                self._setup(task, workspace, state)
                state.agent_run = self._run_agent(task, prompt, workspace)
                solution = bench.collect_solution(task, workspace)
                state.score = self._score(task, solution)
            finally:
                if cleanup:
                    shutil.rmtree(parent, ignore_errors=True)

        return body

    def _setup(self, task: bench.BenchmarkTask, workspace: Path, state: _EpisodeState) -> None:
        def body(**_: Any) -> dict[str, Any]:
            bench.materialize_workspace(task, workspace)
            state.workspace_files = sorted(p.name for p in workspace.iterdir())
            self.emitter.log(
                "materialized {n} file(s) for {slug}",
                level="info",
                n=len(state.workspace_files),
                slug=task.slug,
                files=state.workspace_files,
            )
            return {"files": state.workspace_files}

        self.emitter.span(
            "CHAIN",
            "setup:workspace",
            body,
            inputs={"task_slug": task.slug, "solution_files": list(task.solution_files)},
        )

    def _run_agent(self, task: bench.BenchmarkTask, prompt: str, workspace: Path) -> AgentRun:
        """Run the agent.

        When the agent carries its own Neatlogs instrumentation (the real
        ``claude_agent_sdk`` path) we let it own the ``AGENT`` subtree rather than wrapping
        it in a second, redundant ``AGENT`` span. The replay agent has no instrumentation,
        so we synthesize the equivalent shape to keep the tree a test inspects comparable
        to the tree production emits.
        """
        if getattr(self.agent, "self_instruments", False):
            run = self.agent.run(prompt=prompt, workspace=workspace, task_slug=task.slug)
            self._check_tool_schema(run)
            self._log_agent_summary(run)
            return run

        def body(**_: Any) -> AgentRun:
            run = self.agent.run(prompt=prompt, workspace=workspace, task_slug=task.slug)
            for call in run.tool_calls:
                # `output=call.output` binds the value now; a bare closure over `call`
                # would read whatever the loop variable happens to hold later.
                self.emitter.span(
                    "TOOL",
                    call.name,
                    lambda output=call.output, **__: output,
                    inputs={"tool_use_id": call.tool_use_id, "input": call.input},
                    tool_name=call.name,
                )
            self._log_agent_summary(run)
            return run

        return self.emitter.span(
            "AGENT",
            f"agent:{self.agent.agent_id}",
            body,
            inputs={"task_slug": task.slug},
            role="coding agent",
            goal=f"solve benchmark task {task.slug}",
        )

    def _check_tool_schema(self, run: AgentRun) -> None:
        """Record the agent's effective environment, and refuse a contaminated one.

        The measured failure this guards against is silent: with SDK defaults the agent
        came up with 24 tools (18 of them the host's AO orchestration tools) and the host's
        artifacts directory, while every episode still looked perfectly healthy. An episode
        recorded against a contaminated schema is not reproducible off this box, so it is
        not a usable corpus entry regardless of its verdict -- hence an exception rather
        than a flag.
        """
        declared = getattr(self.agent, "allowed_tools", None)
        if declared is None:
            return

        self.emitter.log(
            "agent environment tools={tools} mcp={mcp} dirs={dirs} slash={slash} skills={skills}",
            level="info",
            tools=run.effective_tools,
            mcp=run.effective_mcp_servers,
            dirs=run.effective_additional_directories,
            slash=run.effective_slash_commands,
            skills=run.effective_skills,
            agents=run.effective_agents,
            plugins=run.effective_plugins,
            cli_version=run.cli_version,
            declared_tools=sorted(declared),
        )

        problems = run.tool_schema_problems(declared)
        if problems:
            raise ToolSchemaContaminationError(
                "the agent did not run with the declared tool schema: " + "; ".join(problems)
            )

    def _log_agent_summary(self, run: AgentRun) -> None:
        """Record measured per-tool wall-clock, which the native TOOL spans cannot carry."""
        self.emitter.log(
            "agent finished turns={turns} tools={tools} cost_usd={cost} ok={ok}",
            level="info" if run.ok else "error",
            turns=run.num_turns,
            tools=len(run.tool_calls),
            cost=round(run.cost_usd, 6),
            ok=run.ok,
            stop_reason=run.stop_reason,
            error=run.error,
            tool_counts=run.tool_name_counts(),
            tool_timings_s=[
                {"name": c.name, "id": c.tool_use_id, "duration_s": c.duration_s}
                for c in run.tool_calls
            ],
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
        )

    def _expected_tests(self, task: bench.BenchmarkTask) -> int | None:
        """How many assertions the reference solution produces for this exercise.

        Computed by scoring the benchmark's own reference solution, which costs no
        inference and ~0.02 s. It turns "exit status was zero" into "exit status was zero
        and every test the exercise has actually ran", closing the os._exit(0) hole and
        anything else that silently drops tests. Cached per task.
        """
        if task.slug in self._expected_cache:
            return self._expected_cache[task.slug]
        expected: int | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="oca-expect-") as tmp:
                gold = bench.gold_check(
                    task,
                    Path(tmp),
                    python_executable=self.config.python_executable,
                    timeout_s=self.config.score_timeout_s,
                )
            if gold.passed and gold.tests_passed > 0:
                expected = gold.tests_passed
            else:
                # The harness cannot score this exercise correctly, so it must not claim a
                # verdict for the model either.
                raise bench.BenchmarkError(
                    f"{task.slug}: gold check did not pass "
                    f"({gold.summary or gold.verdict_problems}); the harness cannot grade "
                    f"this exercise, so no episode verdict would be trustworthy"
                )
        finally:
            self._expected_cache[task.slug] = expected
        return expected

    def _score(self, task: bench.BenchmarkTask, solution: dict[str, str]) -> bench.ScoreResult:
        """Score in a fresh sandbox with pristine, benchmark-owned tests."""

        def chain(**_: Any) -> bench.ScoreResult:
            with tempfile.TemporaryDirectory(prefix="oca-score-") as tmp:
                score_dir = bench.materialize_score_dir(
                    task, Path(tmp) / "score", solution=solution
                )

                def pytest_body(**__: Any) -> bench.ScoreResult:
                    return bench.run_benchmark_tests(
                        score_dir,
                        task,
                        python_executable=self.config.python_executable,
                        timeout_s=self.config.score_timeout_s,
                        expected_tests=self._expected_tests(task),
                    )

                result = self.emitter.span(
                    "TOOL",
                    "pytest",
                    pytest_body,
                    inputs={
                        "task_slug": task.slug,
                        "tests": list(task.test_entrypoints),
                    },
                    tool_name="pytest",
                )

            self.emitter.log(
                "benchmark verdict {verdict} for {slug}: {summary}",
                level="info" if result.passed else "error",
                verdict="passed" if result.passed else "failed",
                slug=task.slug,
                summary=result.summary,
                tests_passed=result.tests_passed,
                tests_failed=result.tests_failed,
                failed_tests=result.failed_tests,
            )
            return result

        return self.emitter.span(
            "CHAIN",
            "score:benchmark_tests",
            chain,
            inputs={"task_slug": task.slug},
            tags=["scoring", "benchmark-owned"],
        )

    # -- record assembly ----------------------------------------------------------

    def _build_record(
        self,
        task: bench.BenchmarkTask,
        episode_id: str,
        subset_rule: str,
        state: _EpisodeState,
        started_dt: datetime,
        wall_clock: float,
    ) -> EpisodeRecord:
        run, score = state.agent_run, state.score
        if state.harness_error is not None or score is None:
            outcome = "error"
        else:
            outcome = "passed" if score.passed else "failed"

        return EpisodeRecord(
            episode_id=episode_id,
            task_id=task.task_id,
            task_slug=task.slug,
            benchmark_id=bench.BENCHMARK_ID,
            benchmark_commit=bench.BENCHMARK_COMMIT,
            subset_rule=subset_rule,
            agent_id=self.agent.agent_id,
            agent_version=run.agent_version if run else self._safe_version(),
            model=run.model if run else "",
            outcome=outcome,
            tests_passed=score.tests_passed if score else 0,
            tests_failed=score.tests_failed if score else 0,
            tests_errored=score.tests_errored if score else 0,
            test_summary=score.summary if score else "",
            failed_tests=list(score.failed_tests) if score else [],
            trace_id=state.trace_id,
            started_at=started_dt.isoformat(),
            wall_clock_s=round(wall_clock, 3),
            agent_duration_s=round(run.duration_s, 3) if run else 0.0,
            scoring_duration_s=round(score.duration_s, 3) if score else 0.0,
            cost_usd=run.cost_usd if run else 0.0,
            tokens=TokenUsage(
                prompt_tokens=run.input_tokens if run else 0,
                completion_tokens=run.output_tokens if run else 0,
            ),
            cache_read_tokens=run.cache_read_tokens if run else 0,
            cache_creation_tokens=run.cache_creation_tokens if run else 0,
            harness_spec_version=self.config.harness_spec_version,
            agent_turns=run.num_turns if run else 0,
            agent_tool_calls=len(run.tool_calls) if run else 0,
            agent_tool_counts=run.tool_name_counts() if run else {},
            agent_stop_reason=run.stop_reason if run else None,
            agent_error=run.error if run else None,
            effective_tools=run.effective_tools if run else [],
            effective_mcp_servers=run.effective_mcp_servers if run else [],
            effective_additional_directories=(
                run.effective_additional_directories if run else []
            ),
            agent_cli_version=run.cli_version if run else "",
            expected_tests=score.expected_tests if score else None,
            verdict_problems=list(score.verdict_problems) if score else [],
            harness_error=state.harness_error,
        )

    def _verify_trace(self, record: EpisodeRecord) -> None:
        """Read the trace back. A trace we cannot retrieve was not recorded.

        Flush first (spans are batched, so nothing is queryable until they are exported),
        then retry: the backend finalizes a trace asynchronously.
        """
        if not (record.trace_id and self.config.verify_traces and self.reader is not None):
            return
        record.trace_verification_attempted = True

        flush = getattr(self.emitter, "flush_and_check", None)
        if flush is not None:
            # Raises if the exporter rejected anything -- a green flush() alone is not
            # evidence, so this asserts on the diagnostics counters.
            flush()

        attempts = max(1, self.config.trace_verify_attempts)
        last_error = "verification never ran"
        inconclusive = False
        for attempt in range(1, attempts + 1):
            try:
                context = verify_trace_retrievable(self.reader, record.trace_id)
            except TraceVerificationInconclusive as exc:
                # The reader failed, not the trace. Back off harder: this is usually a
                # rate limit, and hammering it at a fixed interval just burns the budget.
                last_error, inconclusive = str(exc), True
                if attempt < attempts:
                    time.sleep(self.config.trace_verify_delay_s * (2 ** (attempt - 1)))
                continue
            except TraceNotRetrievableError as exc:
                last_error, inconclusive = str(exc), False
                if attempt < attempts:
                    time.sleep(self.config.trace_verify_delay_s)
                continue
            record.trace_verified = True
            record.trace_verification_inconclusive = False
            record.trace_span_count = int(context.get("span_count") or 0)
            record.trace_verification_error = None
            return

        record.trace_verified = False
        record.trace_verification_inconclusive = inconclusive
        record.trace_verification_error = f"{last_error} (after {attempts} attempt(s))"

    def _persist(self, record: EpisodeRecord, state: _EpisodeState) -> None:
        score = state.score
        write_episode_artifact(
            self.config.episodes_dir,
            record,
            {
                "prompt_sha256": state.prompt_sha256,
                "workspace_files": state.workspace_files,
                "agent_run": state.agent_run.to_dict() if state.agent_run else None,
                "score": {
                    "passed": score.passed,
                    "returncode": score.returncode,
                    "summary": score.summary,
                    "timed_out": score.timed_out,
                    "output_tail": score.output_tail,
                    "failed_tests": score.failed_tests,
                }
                if score
                else None,
            },
        )
        self.manifest.append(record)

    def _safe_version(self) -> str:
        try:
            return self.agent.version()
        except Exception:  # noqa: BLE001 - provenance is best-effort on the error path
            return "unknown"
