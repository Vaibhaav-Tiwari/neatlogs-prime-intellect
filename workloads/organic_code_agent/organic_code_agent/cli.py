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
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import benchmark as bench
from .config import (
    DEFAULT_CHECKOUT,
    DEFAULT_OUTPUT_DIR,
    ConfigError,
    load_dotenv,
    neatlogs_ingest_key,
)
from .episode import EpisodeManifest, oracle_access_findings, summarize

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
        harness_spec_version=_harness_spec_version(),
    )
    agent = ClaudeCodeAgent(model=model, max_turns=max_turns)
    emitter = NeatlogsEmitter()

    console.print(f"[bold]subset rule:[/bold] {bench.subset_rule(limit)}")
    console.print(f"[bold]agent:[/bold] {agent.agent_id} {agent.version()} model={model}")
    console.print(f"[bold]episodes:[/bold] {len(tasks)}  ->  {config.manifest_path}")

    reader_cm = NeatlogsReader(api_key) if verify_traces else None
    reader = reader_cm.__enter__() if reader_cm is not None else None
    try:
        runner = EpisodeRunner(config, agent, emitter, reader=reader)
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

    _report(config.manifest_path, fail_on_unverified=fail_on_unverified)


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
    episodes: Annotated[
        Path,
        typer.Option(help="Per-episode artifact directory to audit."),
    ] = DEFAULT_OUTPUT_DIR / "episodes",
) -> None:
    """Audit recorded tool calls for any reach toward the benchmark's reference solutions.

    The agent's workspace never contains ``.meta/``, but without a container runtime its
    ``Bash`` is not jailed there. A pass obtained by reading ``example.py`` out of the
    checkout would not be organic, so this checks what the agent actually did.
    """
    findings = oracle_access_findings(episodes)
    count = len(sorted(Path(episodes).glob("*.json")))
    if findings:
        console.print(f"[red]ORACLE ACCESS SUSPECTED in {len(findings)} tool call(s):[/red]")
        for finding in findings:
            console.print(f"  {finding}")
        raise typer.Exit(1)
    console.print(
        f"[green]clean:[/green] no reference-solution access found across {count} episode(s)"
    )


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


def _report(manifest_path: Path, *, fail_on_unverified: bool) -> None:
    records = EpisodeManifest(manifest_path).read()
    stats = summarize(records)
    console.print_json(json.dumps(stats, indent=2, sort_keys=True))
    problems = EpisodeManifest(manifest_path).integrity_problems()
    if problems:
        console.print("[yellow]integrity problems:[/yellow]")
        for problem in problems:
            console.print(f"  - {problem}")
        if fail_on_unverified:
            raise typer.Exit(1)


if __name__ == "__main__":
    app()
