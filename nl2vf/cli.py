"""Unified ``nl2vf`` CLI (SPEC.md §4).

This module owns only the *command surface*: argument parsing, defaults and help text for
``extract | compile | validate | optimize | export-rl | report``. Each command body raises
:class:`NotImplementedError` naming the agent that owns the subsystem, so the contract that
other agents implement against is visible and stable from day 0 while the implementations
land in parallel.

``nl2vf --help`` and ``nl2vf <command> --help`` are fully functional and are covered by
tests; nothing in this module touches the network or the filesystem at import time.

Owner: Agent 0 (command surface) / Agents 2-6 (command bodies).
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from nl2vf.contracts import SCHEMA_VERSION, GateId, OptimizerId, SplitName, WorkloadId
from nl2vf.extract.split import DEFAULT_SPLIT_SEED
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH

app = typer.Typer(
    name="nl2vf",
    help=(
        "Compile Neatlogs production incidents into hermetic `verifiers` v1 tasksets, then "
        "optimize agents against them with zero GPU training. See SPEC.md."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _not_implemented(agent: str, section: str) -> NotImplementedError:
    return NotImplementedError(f"owned by {agent} — see SPEC.md {section}")


@app.callback()
def main() -> None:
    """nl2vf: Neatlogs-to-verifiers compiler and zero-GPU agent optimization loop."""


@app.command()
def version() -> None:
    """Print the contract schema version this build speaks."""
    typer.echo(f"nl2vf contracts {SCHEMA_VERSION}")


@app.command()
def extract(
    workload: Annotated[
        WorkloadId,
        typer.Option("--workload", "-w", help="Which instrumented workload to pull traces for."),
    ],
    incident_id: Annotated[
        list[str] | None,
        typer.Option(
            "--incident",
            "-i",
            help="Incident id to extract; repeatable. Omit for all open incidents.",
        ),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option("--out", "-o", help="Directory to write IncidentBundle JSON artifacts into."),
    ] = Path("artifacts/incidents"),
    controls_per_incident: Annotated[
        int,
        typer.Option(
            "--controls", min=0, help="Matched healthy control traces to mine per incident."
        ),
    ] = 10,
    holdout_fraction: Annotated[
        float,
        typer.Option("--holdout-fraction", min=0.0, max=1.0, help="Stratified holdout share."),
    ] = 0.4,
    holdout_lock: Annotated[
        Path, typer.Option("--holdout-lock", help="Path of the holdout lock file to seal.")
    ] = DEFAULT_HOLDOUT_LOCK_PATH,
    freeze_dataset: Annotated[
        bool,
        typer.Option(
            "--freeze-dataset/--no-freeze-dataset",
            help="Freeze the holdout into a Neatlogs Dataset via `datasets from-traces`.",
        ),
    ] = True,
    limit: Annotated[
        int | None,
        typer.Option(
            "--limit", min=1, help="Max traces to pull per incident (API cap: 500/capture)."
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option(
            "--seed",
            help="Holdout split seed, recorded in the lock. Changing it re-partitions.",
        ),
    ] = DEFAULT_SPLIT_SEED,
    seal: Annotated[
        bool,
        typer.Option(
            "--seal/--no-seal",
            help="Write holdout_lock.json. --no-seal plans the split and reports it only.",
        ),
    ] = True,
    reseal: Annotated[
        bool,
        typer.Option(
            "--reseal",
            help="Overwrite an EXISTING holdout lock. Re-partitioning after a holdout result "
            "is indistinguishable from leaking, so this must be deliberate.",
        ),
    ] = False,
    manifest: Annotated[
        Path | None,
        typer.Option(
            "--manifest",
            help="Episode manifest (JSONL) whose trace ids are the selection allowlist. "
            "Required for the v2 corpus: --workflow then narrows only, because the namespace "
            "also contains orphan traces absent from the manifest.",
        ),
    ] = None,
    workflow_name: Annotated[
        str | None,
        typer.Option(
            "--workflow-name",
            help="Override the workload's default Neatlogs workflow_name "
            "(e.g. nl2vf_ops_sql_agent_v2).",
        ),
    ] = None,
    allow_scenario_clusters: Annotated[
        bool,
        typer.Option(
            "--allow-scenario-clusters/--triage-incidents-only",
            help="When Neatlogs has clustered no Incident for the workflow, synthesize "
            "incident clusters from the traces' own scenario markers.",
        ),
    ] = True,
) -> None:
    """Pull Neatlogs incidents, normalize span trees, mine controls, seal the 60/40 holdout."""
    from nl2vf.extract.freeze import plan_dataset_freeze
    from nl2vf.extract.mcp import NeatlogsMcpClient
    from nl2vf.extract.pipeline import ExtractionSettings, extract, write_bundles
    from nl2vf.extract.split import HoldoutLockExistsError, seal_split

    settings = ExtractionSettings(
        workload=workload,
        incident_ids=tuple(incident_id or ()),
        controls_per_incident=controls_per_incident or None,
        holdout_fraction=holdout_fraction,
        seed=seed,
        max_traces=limit,
        allow_scenario_clusters=allow_scenario_clusters,
        workflow_name_override=workflow_name,
        manifest_path=manifest,
    )
    with NeatlogsMcpClient() as client:
        result = extract(client, settings)

    written = write_bundles(result, out_dir)
    typer.echo(
        f"extracted {len(result.bundles)} incident(s), "
        f"{sum(len(b.failing_traces) for b in result.bundles)} failing + "
        f"{sum(len(b.control_traces) for b in result.bundles)} control trace(s) "
        f"-> {out_dir}"
    )
    for path in written:
        typer.echo(f"  {path}")
    for warning in result.warnings:
        typer.secho(f"warning: {warning}", fg=typer.colors.YELLOW)
    for item in result.unextractable:
        typer.secho(f"NOT extracted: {item}", fg=typer.colors.RED)

    if not result.corpus_complete:
        typer.secho(
            f"REFUSING TO SEAL: {len(result.transport_losses)} trace(s) were lost to a rate "
            f"limit or transport error, not to their own content, so this run did not finish "
            f"reading the corpus. A split sealed now would be a valid-looking lock over the "
            f"WRONG corpus (SPEC.md §3 invariant 2). Re-run; the bundles and report above are "
            f"still written for inspection.",
            fg=typer.colors.RED,
        )
        for loss in result.transport_losses:
            typer.secho(f"  lost: {loss}", fg=typer.colors.RED)
        raise typer.Exit(code=3)

    plan = result.split
    if plan is None:
        typer.secho(
            "no split planned: nothing was extracted, so no holdout lock was written.",
            fg=typer.colors.RED,
        )
        raise typer.Exit(code=1)

    typer.echo(
        f"split: {len(plan.compile_trace_ids)} compile / {len(plan.holdout_trace_ids)} holdout "
        f"across {len(plan.strata)} stratum/strata (seed {plan.seed})"
    )
    if not seal:
        typer.echo("--no-seal: holdout_lock.json NOT written.")
        return

    try:
        lock = seal_split(plan, path=holdout_lock, reseal=reseal)
    except HoldoutLockExistsError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(code=2) from exc
    typer.echo(f"sealed {holdout_lock} digest={lock.digest}")

    freeze_plan = plan_dataset_freeze(lock)
    if freeze_dataset:
        typer.secho(
            "Neatlogs Dataset freezing needs a HUMAN OAuth CLI login "
            "(`neatlogs local connect`); project keys and service accounts are rejected "
            "(SPEC.md §9.9). Not run. Commands to run in that session:",
            fg=typer.colors.YELLOW,
        )
        for line in freeze_plan.preflight:
            typer.echo(f"  # {line}")
        for batch in freeze_plan.batches:
            typer.echo(f"  {batch.shell_command()}")


@app.command(name="compile")
def compile_(
    bundle: Annotated[
        list[Path],
        typer.Argument(help="IncidentBundle JSON artifact(s) produced by `nl2vf extract`."),
    ],
    out_dir: Annotated[
        Path,
        typer.Option(
            "--out", "-o", help="Directory to emit installable verifiers v1 packages into."
        ),
    ] = Path("compiled_tasksets"),
    harness_spec: Annotated[
        Path,
        typer.Option("--harness-spec", help="Shared harness artifact to compile tasks against."),
    ] = DEFAULT_HARNESS_SPEC_PATH,
    holdout_lock: Annotated[
        Path, typer.Option("--holdout-lock", help="Holdout lock enforced before any input is read.")
    ] = DEFAULT_HOLDOUT_LOCK_PATH,
    split: Annotated[
        SplitName,
        typer.Option(
            "--split", help="Split to compile. Compiling the holdout is a firewall violation."
        ),
    ] = SplitName.COMPILE,
    max_attempts: Annotated[
        int, typer.Option("--max-attempts", min=1, max=3, help="Compiler repair attempts per task.")
    ] = 3,
    grading: Annotated[
        str,
        typer.Option(
            "--grading",
            help=(
                "Where reward Layer 2's withheld assertions run: 'shared_workspace' "
                "(ScoringConfig(mode='shared'); works without a container, anti-gaslighting "
                "intact, anti-tampering NOT enforced) or 'isolated_container' "
                "(ScoringConfig(mode='isolated'); needs a docker/prime runtime). Whichever "
                "is chosen is recorded in the package manifest and on every rollout."
            ),
        ),
    ] = "shared_workspace",
    taxonomy: Annotated[
        Path,
        typer.Option("--taxonomy", help="Markdown file to append uncompilable incidents to."),
    ] = Path("research_log/uncompilable_taxonomy.md"),
    research_log: Annotated[
        Path,
        typer.Option("--research-log", help="Append-only JSONL log of every compile attempt."),
    ] = Path("research_log/iterations.jsonl"),
) -> None:
    """Synthesize the 4-tier hermetic world and 3-layer anti-cheat rewards for each incident.

    Compiling the holdout split is prevented by the firewall, not by ``--split``: every
    bundle's full trace-id set is checked against ``holdout_lock.json`` before any input is
    read, and a missing lock is fatal (SPEC.md §3 invariant 2).
    """
    import json as _json

    from nl2vf.compiler import GradingProfile, compile_incident
    from nl2vf.compiler.pipeline import taxonomy_entry
    from nl2vf.compiler.plan import CompileStatus
    from nl2vf.contracts import IncidentBundle
    from nl2vf.harness import load_harness_spec

    try:
        profile = GradingProfile(grading)
    except ValueError:
        raise typer.BadParameter(
            f"unknown grading profile {grading!r}; expected one of "
            f"{[member.value for member in GradingProfile]}",
            param_hint="--grading",
        ) from None

    # Loaded once: every task in every package embeds this exact revision, and its digest
    # pins which one (invariant 1 -- one shared harness artifact, zero translation).
    harness = load_harness_spec(harness_spec)

    compiled = 0
    refused = 0
    for path in bundle:
        incident = IncidentBundle.model_validate_json(path.read_text(encoding="utf-8"))
        outcome = compile_incident(
            incident,
            harness=harness,
            split=split,
            profile=profile,
            out_dir=out_dir,
            holdout_lock_path=holdout_lock,
            research_log=research_log,
        )
        if outcome.status is CompileStatus.COMPILED:
            compiled += 1
            assert outcome.package is not None
            typer.echo(
                f"compiled {incident.incident_id}: {outcome.package.task_count} task(s) -> "
                f"{outcome.package_dir} "
                f"[{outcome.package.grading_profile.value}, "
                f"ScoringConfig(mode={outcome.package.scoring_mode!r})]"
            )
            for record in outcome.degradations:
                typer.echo(f"  NOT ENFORCED: {record.property_name} -- {record.reason}")
            for field, why in outcome.blocked_contract_fields.items():
                typer.echo(f"  left empty: {field} -- {why}")
        else:
            refused += 1
            assert outcome.uncompilable_reason is not None
            typer.echo(
                f"UNCOMPILABLE {incident.incident_id} "
                f"[{outcome.uncompilable_reason.value}]: {outcome.detail}"
            )
            # An honest refusal is a result, so it is written down rather than only printed.
            taxonomy.parent.mkdir(parents=True, exist_ok=True)
            with taxonomy.open("a", encoding="utf-8") as handle:
                handle.write("\n" + taxonomy_entry(outcome, incident))

    typer.echo(
        _json.dumps({"compiled": compiled, "uncompilable": refused}, sort_keys=True)
    )
    if compiled == 0:
        # Nothing was emitted. Exit non-zero so a pipeline step cannot read "all incidents
        # refused" as success.
        raise typer.Exit(code=1)


@app.command()
def validate(
    taskset: Annotated[
        list[Path],
        typer.Argument(help="Compiled taskset package director(ies) to run the gauntlet on."),
    ],
    gate: Annotated[
        list[GateId] | None,
        typer.Option("--gate", "-g", help="Run only these gates; repeatable. Omit to run all six."),
    ] = None,
    max_attempts: Annotated[
        int,
        typer.Option(
            "--max-attempts", min=1, max=3, help="Compiler repair attempts before giving up."
        ),
    ] = 3,
    rollouts: Annotated[
        int,
        typer.Option(
            "--rollouts", "-k", min=1, help="Rollouts per task for the Gate 6 signal band."
        ),
    ] = 5,
    research_log: Annotated[
        Path,
        typer.Option("--research-log", help="Append-only JSONL log of every gate failure reason."),
    ] = Path("research_log/iterations.jsonl"),
    taxonomy: Annotated[
        Path,
        typer.Option(
            "--taxonomy", help="Markdown file to categorize genuinely uncompilable incidents into."
        ),
    ] = Path("research_log/uncompilable_taxonomy.md"),
    report_out: Annotated[
        Path | None, typer.Option("--report-out", help="Write the GateReport JSONL bundle here.")
    ] = None,
) -> None:
    """Run the 6-gate validation and fuzzing gauntlet. Gate thresholds are never relaxed."""
    raise _not_implemented(
        "Agent 4", "§5 Subsystem E (6-Gate Compiler Validation & Fuzzing Engine)"
    )


@app.command()
def optimize(
    mode: Annotated[
        OptimizerId, typer.Option("--mode", "-m", help="Which zero-GPU optimizer variant to run.")
    ],
    taskset: Annotated[
        list[Path] | None,
        typer.Option(
            "--taskset", "-t", help="Compiled taskset(s) to optimize against. Unused by B1."
        ),
    ] = None,
    harness_spec: Annotated[
        Path,
        typer.Option(
            "--harness-spec", help="Harness artifact to read and write the mutation back into."
        ),
    ] = DEFAULT_HARNESS_SPEC_PATH,
    holdout_lock: Annotated[
        Path, typer.Option("--holdout-lock", help="Holdout lock enforced before any input is read.")
    ] = DEFAULT_HOLDOUT_LOCK_PATH,
    model: Annotated[
        str, typer.Option("--model", help="Cheap inference model driving the optimizer's rollouts.")
    ] = "gpt-4o-mini",
    generations: Annotated[
        int, typer.Option("--generations", min=1, help="Evolutionary generations (B2/B3).")
    ] = 8,
    population: Annotated[
        int, typer.Option("--population", min=1, help="Candidates per generation (B3).")
    ] = 6,
    best_of_n: Annotated[
        int,
        typer.Option("--best-of-n", min=1, help="Candidate trajectories per task (B4 reranking)."),
    ] = 8,
    out_spec: Annotated[
        Path | None,
        typer.Option("--out-spec", help="Write the evolved harness here instead of in place."),
    ] = None,
) -> None:
    """Run B1 brief patch, B2 vf-gepa, B3 harness co-evolution, or B4 best-of-n reranking."""
    raise _not_implemented("Agent 5", "§5 Subsystem F (Zero-GPU Optimization Engine)")


@app.command(name="export-rl")
def export_rl(
    taskset: Annotated[list[Path], typer.Argument(help="Validated taskset package(s) to export.")],
    out_dir: Annotated[
        Path, typer.Option("--out", "-o", help="Directory for rl.toml and exported trajectories.")
    ] = Path("compiled_tasksets/rl"),
    rollouts: Annotated[
        Path | None,
        typer.Option(
            "--rollouts", help="Passing vf-run rollouts to rejection-sample SFT/DPO data from."
        ),
    ] = None,
    sft: Annotated[
        bool, typer.Option("--sft/--no-sft", help="Export rejection-sampled SFT trajectories.")
    ] = True,
    dpo: Annotated[
        bool, typer.Option("--dpo/--no-dpo", help="Export DPO preference pairs.")
    ] = False,
    package_hub: Annotated[
        bool,
        typer.Option(
            "--package-hub/--no-package-hub",
            help="Package for the Prime Intellect Environment Hub.",
        ),
    ] = False,
) -> None:
    """Emit a drop-in rl.toml plus rejection-sampled trajectories for prime-rl."""
    raise _not_implemented("Agent 5", "§5 Subsystem F.5 (Zero-Cost RL-Readiness Export)")


@app.command()
def report(
    results: Annotated[
        Path,
        typer.Argument(
            help=(
                "MatrixReport JSON written by `python -m bench.run_matrix`. The report "
                "already records the denominator policy, baseline, k and provenance that "
                "produced its numbers, so rendering never re-decides any of them."
            )
        ),
    ],
    gate_reports: Annotated[
        Path | None,
        typer.Option(
            "--gate-reports",
            help="Per-gate funnel counts (JSONL) used to draw the gate survival funnel.",
        ),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option("--out", "-o", help="Directory to render charts and the summary table into."),
    ] = Path("artifacts/report"),
    charts: Annotated[
        bool,
        typer.Option("--charts/--no-charts", help="Render the three publication-grade charts."),
    ] = True,
    workload: Annotated[
        WorkloadId | None,
        typer.Option("--workload", "-w", help="Render one workload. Omit for the combined figure."),
    ] = None,
    dark: Annotated[
        bool, typer.Option("--dark/--light", help="Chart theme. Light is the publication default.")
    ] = False,
    acknowledge_unmeasured_cost: Annotated[
        bool,
        typer.Option(
            "--acknowledge-unmeasured-cost",
            help=(
                "Render the Pareto cost axis from rollouts whose cost was never measured. "
                "The chart is then labelled COST NOT MEASURED; without this it is refused, "
                "because an arm plotted at $0 per 100 runs reads as free."
            ),
        ),
    ] = False,
) -> None:
    """Render the holdout comparison matrix, gate funnel and cost/reliability Pareto curve."""
    from bench.plots import ThemeMode, fix_vs_retention, gate_funnel, zero_gpu_pareto
    from bench.run_matrix import MatrixReport, load_jsonl

    matrix = MatrixReport.read(results)
    mode = ThemeMode.DARK if dark else ThemeMode.LIGHT

    typer.echo(f"denominator policy : {matrix.denominator_policy.value}")
    typer.echo(f"baseline agent     : {matrix.baseline_agent}")
    typer.echo(f"k                  : {matrix.k}")
    typer.echo(f"incident tasks (n) : {matrix.selection.incident_count}")
    typer.echo(f"provenance         : {matrix.data_provenance.kind.value}")
    typer.echo(
        "arm firewall       : "
        + ("ran" if matrix.arm_provenance_firewall_ran else "SKIPPED (not the same as passed)")
    )
    typer.echo(f"holdout lock       : {matrix.holdout_lock_digest[:16]}…")
    typer.echo("")
    for row in matrix.headline_table():
        typer.echo(
            f"  {row['variant']:<4} pass@1={row['incident_pass_at_1']:.3f} "
            f"pass@k={row['incident_pass_at_k']:.3f} pass^k={row['incident_pass_pow_k']:.3f} "
            f"retention={row['control_retention_pass_pow_k']:.3f} "
            f"joint={row['joint_reliability']:.3f}"
        )
    if matrix.oracle is not None:
        typer.echo(
            f"  {'oracle':<4} pass^k={matrix.oracle.result.pass_pow_k:.3f} "
            f"(DASHED REFERENCE CEILING over Variant B4's candidate pool, analysis only)"
        )
    for missing in matrix.missing_arms:
        typer.echo(f"\n  NOT RUN {missing.variant.value}: {missing.reason}")
    for note in matrix.notes:
        typer.echo(f"\n  note: {note}")

    if not charts:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered = [
        fix_vs_retention(
            matrix, out_path=out_dir / "fix_vs_retention.png", workload=workload, mode=mode
        ),
        zero_gpu_pareto(
            matrix,
            out_path=out_dir / "zero_gpu_pareto.png",
            workload=workload,
            mode=mode,
            acknowledge_unmeasured_cost=acknowledge_unmeasured_cost,
        ),
    ]
    if gate_reports is not None:
        rendered.insert(
            0, gate_funnel(load_jsonl(gate_reports), matrix, out_path=out_dir / "gate_funnel.png",
                           mode=mode)
        )
    else:
        typer.echo(
            "\n  gate_funnel.png NOT rendered: pass --gate-reports with the per-gate counts. "
            "A §6 deliverable that silently did not render is worse than one that says so."
        )
    typer.echo("")
    for path in rendered:
        typer.echo(f"wrote {path}  (+ {path.with_suffix('.csv').name})")


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    app()
