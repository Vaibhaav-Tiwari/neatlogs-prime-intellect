"""CLI for Workload 2.

    organic-code-agent discover        # show the declared subset, in its declared order
    organic-code-agent gold-check      # harness self-test: score the benchmark's own answers
    organic-code-agent run             # run episodes and trace them
    organic-code-agent summary         # pass rate, failures, integrity problems
    organic-code-agent verify-trace    # read one trace back over MCP

``run`` initialises Neatlogs *before* anything imports ``claude_agent_sdk``, because the
instrumentation patches that module at import level and a pre-existing import silently
yields zero spans.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from . import benchmark as bench
from .agent import DEFAULT_TRIES
from .config import (
    DEFAULT_CHECKOUT,
    DEFAULT_OUTPUT_DIR,
    ConfigError,
    load_dotenv,
    neatlogs_ingest_key,
)
from .episode import (
    ORACLE_CONTENT_COVERAGE,
    EpisodeManifest,
    apply_timeout_attributions,
    apply_tool_count_corrections,
    audit_tool_call_evidence,
    summarize,
    tool_counts_from_evidence,
    write_tool_call_evidence,
)

app = typer.Typer(add_completion=False, help="Workload 2: organic, unscripted coding agent.")
console = Console()


def _harness_spec_version() -> int | None:
    """Read the shared harness revision for provenance only.

    Workload 2 does not consume ``harness_spec.yaml`` -- see ``RunnerConfig`` and the
    README. Recording its revision lets an episode be correlated with the repo state.
    A missing or unreadable file is not fatal here: it would be wrong to block an
    unscripted-agent episode on an artifact that episode never uses.
    """
    try:
        from nl2vf.harness import load_harness_spec

        return load_harness_spec().version
    except Exception as exc:  # noqa: BLE001 - provenance is strictly best-effort
        console.print(f"[dim]harness_spec.yaml not recorded as provenance: {exc}[/dim]")
        return None


def _checkout(path: Path, *, allow_clone: bool) -> Path:
    try:
        return bench.ensure_checkout(path, allow_clone=allow_clone)
    except bench.BenchmarkError as exc:
        console.print(f"[red]benchmark error:[/red] {exc}")
        raise typer.Exit(2) from exc


@app.command()
def discover(
    checkout: Annotated[
        Path,
        typer.Option(help="Benchmark checkout directory."),
    ] = DEFAULT_CHECKOUT,
    limit: Annotated[
        int | None,
        typer.Option(help="Take only the first N of the declared order."),
    ] = None,
    clone: Annotated[
        bool,
        typer.Option(help="Clone the benchmark if it is not present."),
    ] = True,
) -> None:
    """Print the declared subset. This is the full task list, before any episode runs."""
    root = _checkout(checkout, allow_clone=clone)
    tasks = bench.discover(root, limit=limit)
    table = Table(title=f"Declared subset ({len(tasks)} tasks)")
    table.add_column("#", justify="right")
    table.add_column("slug")
    table.add_column("solution")
    table.add_column("tests")
    console.print(f"[bold]subset rule:[/bold] {bench.subset_rule(limit)}")
    for index, task in enumerate(tasks, 1):
        table.add_row(
            str(index),
            task.slug,
            ", ".join(task.solution_files),
            ", ".join(task.test_entrypoints),
        )
    console.print(table)


@app.command("gold-check")
def gold_check(
    checkout: Annotated[
        Path,
        typer.Option(help="Benchmark checkout directory."),
    ] = DEFAULT_CHECKOUT,
    limit: Annotated[
        int | None,
        typer.Option(help="Take only the first N of the declared order."),
    ] = None,
    clone: Annotated[
        bool,
        typer.Option(help="Clone the benchmark if it is not present."),
    ] = True,
) -> None:
    """Score the benchmark's OWN reference solutions -- the harness's self-test.

    Every task must pass. A failure here means this harness materializes or scores that
    exercise wrongly, so any "organic failure" it reported would be the harness's fault
    rather than the model's.
    """
    import tempfile

    root = _checkout(checkout, allow_clone=clone)
    tasks = bench.discover(root, limit=limit)
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="oca-gold-") as tmp:
        for index, task in enumerate(tasks, 1):
            workdir = Path(tmp) / task.slug
            workdir.mkdir(parents=True)
            result = bench.gold_check(task, workdir, python_executable=sys.executable)
            mark = "[green]PASS[/green]" if result.passed else "[red]FAIL[/red]"
            console.print(f"{index:>3} {task.slug:<30} {mark}  {result.summary}")
            if not result.passed:
                failures.append(task.slug)
    if failures:
        console.print(f"[red]gold check FAILED for {len(failures)} task(s):[/red] {failures}")
        raise typer.Exit(1)
    console.print(f"[green]gold check passed for all {len(tasks)} task(s)[/green]")


@app.command()
def run(
    checkout: Annotated[
        Path,
        typer.Option(help="Benchmark checkout directory."),
    ] = DEFAULT_CHECKOUT,
    output: Annotated[
        Path,
        typer.Option(help="Where manifest and artifacts go."),
    ] = DEFAULT_OUTPUT_DIR,
    limit: Annotated[
        int | None,
        typer.Option(help="Take only the first N of the declared order."),
    ] = None,
    model: Annotated[
        str,
        typer.Option(help="Model for the coding agent."),
    ] = "claude-haiku-4-5-20251001",
    max_turns: Annotated[
        int,
        typer.Option(help="Agent turn cap (a runaway guard, not a hint)."),
    ] = 40,
    tries: Annotated[
        int,
        typer.Option(
            help="Attempts per exercise. 2 matches upstream aider (one retry with the "
            "test output fed back); 1 is the stricter single-attempt protocol."
        ),
    ] = DEFAULT_TRIES,
    clone: Annotated[
        bool,
        typer.Option(help="Clone the benchmark if it is not present."),
    ] = True,
    verify_traces: Annotated[
        bool,
        typer.Option(help="Read every trace back over MCP."),
    ] = True,
    keep_workspaces: Annotated[
        bool,
        typer.Option(help="Keep episode workspaces for inspection."),
    ] = False,
    fail_on_unverified: Annotated[
        bool,
        typer.Option(help="Exit non-zero if any episode's trace cannot be read back."),
    ] = True,
    resume: Annotated[
        bool,
        typer.Option(
            help="Skip tasks already present in the manifest and append the rest. A full "
            "tries=2 pass can exceed a two-hour sandbox limit; the manifest is "
            "append-only, so resuming never rewrites a row."
        ),
    ] = False,
) -> None:
    """Run the declared subset and trace every episode."""
    load_dotenv()
    try:
        api_key = neatlogs_ingest_key()
    except ConfigError as exc:
        console.print(f"[red]config error:[/red] {exc}")
        raise typer.Exit(2) from exc

    # Must happen before anything imports claude_agent_sdk.
    from .tracing import NeatlogsEmitter, NeatlogsReader, init_tracing

    init_tracing(api_key)

    from .agent import ClaudeCodeAgent, ensure_relay_auth
    from .runner import EpisodeRunner, RunnerConfig

    try:
        ensure_relay_auth()
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean CLI error
        console.print(f"[red]agent error:[/red] {exc}")
        raise typer.Exit(2) from exc

    root = _checkout(checkout, allow_clone=clone)
    tasks = bench.discover(root, limit=limit)
    config = RunnerConfig(
        checkout=root,
        output_dir=output,
        limit=limit,
        keep_workspaces=keep_workspaces,
        verify_traces=verify_traces,
        tries=tries,
        harness_spec_version=_harness_spec_version(),
    )
    agent = ClaudeCodeAgent(model=model, max_turns=max_turns)
    emitter = NeatlogsEmitter()

    console.print(f"[bold]subset rule:[/bold] {bench.subset_rule(limit)}")
    console.print(f"[bold]agent:[/bold] {agent.agent_id} {agent.version()} model={model}")
    console.print(
        f"[bold]episodes:[/bold] {len(tasks)}  tries={tries}"
        f"{' (upstream parity)' if tries == DEFAULT_TRIES else ' (single attempt)'}"
        f"  ->  {config.manifest_path}"
    )

    reader_cm = NeatlogsReader(api_key) if verify_traces else None
    reader = reader_cm.__enter__() if reader_cm is not None else None
    try:
        runner = EpisodeRunner(config, agent, emitter, reader=reader)
        if resume:
            done = runner.already_recorded()
            tasks = runner.pending(tasks)
            console.print(
                f"[bold]resuming:[/bold] {len(done)} already recorded, {len(tasks)} to go"
            )
        for index, task in enumerate(tasks, 1):
            record = runner.run_episode(task)
            colour = {"passed": "green", "failed": "yellow", "error": "red"}[record.outcome]
            console.print(
                f"{index:>3}/{len(tasks)} {task.slug:<30} "
                f"[{colour}]{record.outcome}[/{colour}]  "
                f"{record.test_summary or record.harness_error or ''}  "
                f"trace={record.trace_id or '-'} verified={record.trace_verified} "
                f"${record.cost_usd:.4f}"
            )
    finally:
        if reader_cm is not None:
            reader_cm.__exit__(None, None, None)
        # flush() returning True is not evidence of delivery; assert on the counters.
        try:
            emitter.flush_and_check()
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]telemetry delivery FAILED:[/red] {exc}")
            emitter.shutdown()
            raise typer.Exit(1) from exc
        emitter.shutdown()

    # Commit-able audit evidence: written from the artifacts so a third party can re-run
    # the reference-solution check without re-running the episodes.
    evidence = Path(output) / "tool_calls.jsonl"
    rows = write_tool_call_evidence(evidence, config.episodes_dir)
    console.print(f"tool-call evidence: {rows} call(s) -> {evidence}")
    audit_result = audit_tool_call_evidence(evidence, expected_episodes=len(tasks))
    if not audit_result.clean:
        console.print("[red]audit did not come back clean:[/red]")
        for problem in audit_result.evidence_problems + [str(f) for f in audit_result.findings]:
            console.print(f"  - {problem}")
    else:
        console.print(
            f"[green]audit clean:[/green] {audit_result.tool_calls_audited} tool call(s), "
            f"no reference-solution access"
        )

    _report(config.manifest_path, fail_on_unverified=fail_on_unverified)
    if not audit_result.clean:
        raise typer.Exit(1)


@app.command()
def summary(
    manifest: Annotated[
        Path,
        typer.Option(help="Manifest to summarize."),
    ] = DEFAULT_OUTPUT_DIR / "episodes.jsonl",
    fail_on_unverified: Annotated[
        bool,
        typer.Option(help="Exit non-zero on integrity problems."),
    ] = True,
) -> None:
    """Summarize an episode set: pass rate, which tasks failed, integrity problems."""
    _report(manifest, fail_on_unverified=fail_on_unverified)


@app.command()
def audit(
    evidence: Annotated[
        Path,
        typer.Option(help="Committed tool-call evidence to audit."),
    ] = DEFAULT_OUTPUT_DIR / "tool_calls.jsonl",
    expect_episodes: Annotated[
        int | None,
        typer.Option(help="Fail unless the evidence covers exactly this many episodes."),
    ] = None,
    rebuild_from: Annotated[
        Path | None,
        typer.Option(help="Regenerate the evidence from this per-episode artifact directory."),
    ] = None,
    checkout: Annotated[
        Path,
        typer.Option(help="Benchmark checkout, for the content detector's fingerprints."),
    ] = DEFAULT_CHECKOUT,
) -> None:
    """Audit recorded tool calls for any reach toward the benchmark's reference solutions.

    Exits **non-zero when there is no evidence to audit**, not just when a finding is
    raised. An audit that verified nothing is not a pass.
    """
    if rebuild_from is not None:
        rows = write_tool_call_evidence(evidence, rebuild_from)
        console.print(f"rebuilt {evidence} with {rows} tool call(s) from {rebuild_from}")

    fingerprints = _suite_fingerprints(checkout)
    result = audit_tool_call_evidence(
        evidence, expected_episodes=expect_episodes, fingerprints=fingerprints
    )

    # Written next to the evidence so the audit's verdict is part of the deliverable
    # rather than something a reader has to re-derive.
    report = Path(evidence).parent / "oracle_audit.json"
    report.write_text(
        json.dumps(
            {
                "evidence": str(evidence),
                "detectors": ["path", "content"] if fingerprints else ["path"],
                "content_coverage_threshold": ORACLE_CONTENT_COVERAGE,
                "episodes_audited": result.episodes_audited,
                "tool_calls_audited": result.tool_calls_audited,
                "clean": result.clean,
                "contaminated_episodes": sorted({f["episode"] for f in result.findings}),
                "evidence_problems": result.evidence_problems,
                "findings": result.findings,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    console.print(f"audit report -> {report}")

    if result.evidence_problems:
        console.print("[red]AUDIT INCONCLUSIVE -- the evidence is missing or incomplete:[/red]")
        for problem in result.evidence_problems:
            console.print(f"  - {problem}")
    if result.findings:
        console.print(
            f"[red]ORACLE ACCESS SUSPECTED in {len(result.findings)} tool call(s):[/red]"
        )
        for finding in result.findings:
            console.print(f"  {finding}")

    if not result.clean:
        raise typer.Exit(1)
    console.print(
        f"[green]clean:[/green] no reference-solution access across "
        f"{result.tool_calls_audited} tool call(s) in {result.episodes_audited} episode(s)"
    )


@app.command("attribute-timeouts")
def attribute_timeouts(
    manifest: Annotated[
        Path,
        typer.Option(help="Manifest whose timed-out episodes need attribution."),
    ] = DEFAULT_OUTPUT_DIR / "episodes.jsonl",
    checkout: Annotated[
        Path,
        typer.Option(help="Benchmark checkout directory."),
    ] = DEFAULT_CHECKOUT,
    timeout_s: Annotated[
        float,
        typer.Option(help="Ceiling to re-measure the submitted solution against."),
    ] = bench.DEFAULT_SCORE_TIMEOUT_S,
) -> None:
    """Decide, from measurement, whether a timed-out episode was the solution's fault.

    Re-scores the agent's own recorded solution against the exercise's reference
    duration on this machine. If the reference finishes in a small fraction of the ceiling
    and the submission cannot finish at all, the slowness is the submitted code's -- a real
    failure, not an indeterminate measurement. Costs no inference.

    Exists because the manifest is append-only: attribution for rows written before it
    existed is published alongside them, never patched into them.
    """
    import tempfile

    root = _checkout(checkout, allow_clone=False)
    tasks = {t.slug: t for t in bench.discover(root)}
    records = EpisodeManifest(manifest).read()
    targets = [r for r in records if r.timed_out_while_scoring and not r.timeout_attribution]
    if not targets:
        console.print("[green]no timed-out episodes need attribution[/green]")
        return

    artifacts = Path(manifest).parent / "episodes"
    results: dict[str, Any] = {}
    for record in targets:
        task = tasks.get(record.task_slug)
        artifact = artifacts / f"{record.episode_id}.json"
        if task is None or not artifact.is_file():
            results[record.episode_id] = {
                "attribution": "unattributable",
                "reason": "the recorded solution is no longer available to re-measure",
            }
            console.print(
                f"  {record.task_slug:<28} [yellow]unattributable[/yellow] (no artifact)"
            )
            continue

        solution = _recorded_solution(artifact, task, root)
        with tempfile.TemporaryDirectory(prefix="oca-attr-") as tmp:
            gold = bench.gold_check(
                task, Path(tmp) / "g", python_executable=sys.executable, timeout_s=timeout_s
            )
            score_dir = bench.materialize_score_dir(
                task, Path(tmp) / "s", solution=solution
            )
            res = bench.run_benchmark_tests(
                score_dir,
                task,
                python_executable=sys.executable,
                timeout_s=timeout_s,
                gold_duration_s=gold.duration_s if gold.passed else None,
            )
        results[record.episode_id] = {
            "task_slug": record.task_slug,
            "attribution": res.timeout_attribution or "unattributable",
            "timed_out": res.timed_out,
            "ceiling_s": timeout_s,
            "gold_duration_s": round(gold.duration_s, 3),
            "attempt_duration_s": round(res.duration_s, 1),
            "slowdown_vs_gold": (
                round(res.slowdown_vs_gold, 1) if res.slowdown_vs_gold else None
            ),
            "reason": res.verdict_problems[0] if res.verdict_problems else "",
        }
        colour = "red" if res.timeout_attribution == "solution" else "yellow"
        console.print(
            f"  {record.task_slug:<28} [{colour}]{res.timeout_attribution}[/{colour}]"
            f"  gold={gold.duration_s:.2f}s attempt>{res.duration_s:.0f}s"
        )

    out = Path(manifest).parent / "timeout_attribution.json"
    out.write_text(json.dumps({"results": results}, indent=2, sort_keys=True), encoding="utf-8")
    console.print(f"report -> {out}")


def _suite_fingerprints(checkout: Path) -> dict[str, frozenset[str]]:
    """Per-exercise grading-suite fingerprints, for path-independent detection."""
    try:
        root = bench.ensure_checkout(checkout, allow_clone=False)
    except bench.BenchmarkError as exc:
        console.print(f"[yellow]content detection unavailable:[/yellow] {exc}")
        return {}
    return {t.slug: bench.suite_fingerprint(t) for t in bench.discover(root)}


def _recorded_solution(artifact: Path, task: bench.BenchmarkTask, root: Path) -> dict[str, str]:
    """Rebuild the solution the agent left behind, from its recorded tool calls."""
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    attempts = payload.get("attempts") or [{"agent_run": payload.get("agent_run") or {}}]
    files = {
        name: (task.source_dir / name).read_text(encoding="utf-8")
        for name in task.solution_files
    }
    for attempt in attempts:
        for call in (attempt.get("agent_run") or {}).get("tool_calls") or []:
            data = call.get("input") or {}
            target = Path(str(data.get("file_path") or "")).name
            if target not in files:
                continue
            if call.get("name") == "Write" and data.get("content") is not None:
                files[target] = data["content"]
            elif call.get("name") == "Edit" and data.get("old_string") is not None:
                files[target] = files[target].replace(
                    data["old_string"], data.get("new_string") or ""
                )
    return files


@app.command()
def reverify(
    manifest: Annotated[
        Path,
        typer.Option(help="Manifest whose traces should be re-checked."),
    ] = DEFAULT_OUTPUT_DIR / "episodes.jsonl",
    only_unresolved: Annotated[
        bool,
        typer.Option(help="Re-check only rows that are unverified or inconclusive."),
    ] = True,
    attempts: Annotated[
        int,
        typer.Option(help="Read attempts per trace, with exponential backoff on 429/5xx."),
    ] = 5,
    pace_s: Annotated[
        float,
        typer.Option(help="Delay between traces. Reading 30+ back-to-back gets throttled."),
    ] = 2.0,
) -> None:
    """Re-read episode traces over MCP and write a verification report.

    Costs no inference. Exists because the manifest is append-only: when a transient
    reader failure (a 429) leaves a row inconclusive, the honest fix is a second read, not
    a rewritten history or a re-run of the episodes. The report is written alongside the
    manifest as ``trace_verification.json``.
    """
    load_dotenv()
    try:
        api_key = neatlogs_ingest_key()
    except ConfigError as exc:
        console.print(f"[red]config error:[/red] {exc}")
        raise typer.Exit(2) from exc

    from .tracing import (
        NeatlogsReader,
        TraceVerificationInconclusive,
        TracingError,
        verify_trace_retrievable,
    )

    records = EpisodeManifest(manifest).read()
    targets = [
        r
        for r in records
        if r.trace_id
        and (not only_unresolved or not r.trace_verified)
    ]
    if not targets:
        console.print("[green]nothing to re-verify[/green]")
        return

    report: dict[str, Any] = {"manifest": str(manifest), "results": {}}
    unresolved = 0
    with NeatlogsReader(api_key) as reader:
        for position, record in enumerate(targets):
            assert record.trace_id is not None
            if position and pace_s > 0:
                # Measured: reading 24 traces back-to-back earned HTTP 429 on ten of them.
                time.sleep(pace_s)

            state, detail, spans = "inconclusive", "never attempted", None
            for attempt in range(1, max(1, attempts) + 1):
                try:
                    context = verify_trace_retrievable(reader, record.trace_id)
                except TraceVerificationInconclusive as exc:
                    state, detail, spans = "inconclusive", str(exc), None
                    if attempt < attempts:
                        time.sleep(pace_s * (2**attempt))
                    continue
                except TracingError as exc:
                    state, detail, spans = "not_retrievable", str(exc), None
                    break
                state, detail = "verified", None
                spans = int(context.get("span_count") or 0)
                break
            if state != "verified":
                unresolved += 1
            report["results"][record.episode_id] = {
                "trace_id": record.trace_id,
                "state": state,
                "span_count": spans,
                "detail": detail,
            }
            colour = {"verified": "green", "inconclusive": "yellow"}.get(state, "red")
            console.print(
                f"  {record.task_slug:<28} [{colour}]{state}[/{colour}]"
                + (f"  spans={spans}" if spans is not None else "")
            )

    report["unresolved"] = unresolved
    out = Path(manifest).parent / "trace_verification.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    console.print(f"report -> {out}")
    if unresolved:
        console.print(f"[red]{unresolved} trace(s) still unresolved[/red]")
        raise typer.Exit(1)
    console.print(f"[green]all {len(targets)} re-checked trace(s) verified[/green]")


@app.command("verify-trace")
def verify_trace(
    trace_id: Annotated[str, typer.Argument(help="Neatlogs trace id to read back.")],
) -> None:
    """Read one trace back over MCP and print its span tree."""
    load_dotenv()
    try:
        api_key = neatlogs_ingest_key()
    except ConfigError as exc:
        console.print(f"[red]config error:[/red] {exc}")
        raise typer.Exit(2) from exc

    from .tracing import NeatlogsReader, TracingError, verify_trace_retrievable

    with NeatlogsReader(api_key) as reader:
        try:
            context = verify_trace_retrievable(reader, trace_id)
        except TracingError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        console.print(
            f"[green]retrievable[/green] workflow={context.get('workflow')} "
            f"spans={context.get('span_count')} "
            f"tool_calls={context.get('tool_calls')} llm_calls={context.get('llm_calls')} "
            f"latency_ms={context.get('latency_ms')}"
        )
        spans = context.get("spans") or []
        children: dict[str, list[dict]] = {}
        for span in spans:
            children.setdefault(span.get("parent_span_id") or "ROOT", []).append(span)

        def show(parent: str, depth: int = 0) -> None:
            for span in children.get(parent, []):
                console.print(
                    f"{'  ' * depth}[{span.get('type')}] {span.get('name')} "
                    f"({span.get('duration_ms')} ms)"
                )
                show(span.get("span_id", ""), depth + 1)

        show("ROOT")


def _load_records(manifest_path: Path) -> list:
    """Read a manifest, folding in the evidence published beside it."""
    records = EpisodeManifest(manifest_path).read()
    corrected = tool_counts_from_evidence(Path(manifest_path).parent / "tool_calls.jsonl")
    if corrected:
        records = apply_tool_count_corrections(records, corrected)
    for name, key in (("timeout_attribution.json", "results"), ("oracle_audit.json", None)):
        path = Path(manifest_path).parent / name
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if key:
            records = apply_timeout_attributions(
                records,
                {eid: v.get("attribution", "") for eid, v in (data.get(key) or {}).items()},
            )
        else:
            flagged = set(data.get("contaminated_episodes") or [])
            records = [
                r.model_copy(update={"oracle_access": True}) if r.episode_id in flagged else r
                for r in records
            ]
    return records


def _report(manifest_path: Path, *, fail_on_unverified: bool) -> None:
    records = _load_records(manifest_path)
    stats = summarize(records)
    console.print_json(json.dumps(stats, indent=2, sort_keys=True))
    # The SAME folded records the stats came from, so the two can never contradict.
    problems = EpisodeManifest(manifest_path).integrity_problems(records)
    if problems:
        console.print("[yellow]integrity problems:[/yellow]")
        for problem in problems:
            console.print(f"  - {problem}")
        if fail_on_unverified:
            raise typer.Exit(1)


if __name__ == "__main__":
    app()
