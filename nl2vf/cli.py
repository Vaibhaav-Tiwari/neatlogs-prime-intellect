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
) -> None:
    """Pull Neatlogs incidents, normalize span trees, mine controls, seal the 60/40 holdout."""
    raise _not_implemented(
        "Agent 2", "§5 Subsystem B (Neatlogs Ingestion, Forensic Graph & Splitter)"
    )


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
    bundle: Annotated[
        list[Path] | None,
        typer.Option(
            "--bundle",
            "-b",
            help=(
                "Incident bundle JSON for a taskset; repeatable, matched by incident_id. "
                "REQUIRED for Gate 2A (production Detection parity needs the source traces, "
                "which live in the bundle, not in the compiled package) and for the repair "
                "loop (there is nothing to recompile from without it). Omit and both are "
                "reported as not-measured rather than passed."
            ),
        ),
    ] = None,
    holdout_lock: Annotated[
        Path,
        typer.Option(
            "--holdout-lock",
            help=(
                "Holdout lock enforced before any trace id is read. Fails closed when absent "
                "(SPEC.md §3 invariant 2) -- that is intended, not a bug."
            ),
        ),
    ] = DEFAULT_HOLDOUT_LOCK_PATH,
    harness_spec: Annotated[
        Path,
        typer.Option(
            "--harness-spec",
            help=(
                "The shared harness artifact (invariant 1). Gate 1 digests it and refuses a "
                "package whose recorded harness_spec_digest no longer matches -- a stale "
                "provenance claim is worse than an absent one."
            ),
        ),
    ] = DEFAULT_HARNESS_SPEC_PATH,
    grading: Annotated[
        str,
        typer.Option(
            "--grading",
            help=(
                "Grading placement to record: 'shared_workspace' (ScoringConfig(mode='shared'); "
                "anti-gaslighting intact, anti-tampering NOT enforced) or 'isolated_container' "
                "(needs a backend with SUPPORTS_TASK_IMAGES, which none here has). Whichever "
                "runs is recorded in every GateReport; never inferred."
            ),
        ),
    ] = "shared_workspace",
    harness_grants_shell: Annotated[
        bool,
        typer.Option(
            "--harness-grants-shell/--no-harness-grants-shell",
            help=(
                "Whether the solver's tool surface grants shell or arbitrary file access. When "
                "true under shared grading, a Layer 2 pass is NOT evidence of a real fix and "
                "Gate 2B says so."
            ),
        ),
    ] = False,
    denominator: Annotated[
        str,
        typer.Option(
            "--denominator",
            help=(
                "What to do with Gate 6's UNSTABLE band when computing the Incident Fix Rate "
                "denominator: 'undecided' (default -- refuses to emit a denominator at all, "
                "because the choice is a methodology decision reserved for the human, "
                "SPEC.md §9.25), 'include_unstable', or 'exclude_unstable'. Whichever is "
                "chosen is recorded alongside every number it produces."
            ),
        ),
    ] = "undecided",
    measured_corpus: Annotated[
        bool,
        typer.Option(
            "--measured-corpus/--no-measured-corpus",
            help=(
                "Feed Gate 6 the measured k=5 Workload 1 baseline aggregates "
                "(24 scenarios x 5 seeds, claude-haiku-4-5). Without them Gate 6 reports that "
                "its band verdict was not measured; saturation is never decided from the "
                "per-task rollouts."
            ),
        ),
    ] = True,
    funnel_out: Annotated[
        Path | None,
        typer.Option(
            "--funnel-out", help="Write the gate-survival funnel markdown here (§6 chart 3)."
        ),
    ] = None,
) -> None:
    """Run the 6-gate validation and fuzzing gauntlet. Gate thresholds are never relaxed.

    SPEC.md §7 rule 4 is unconditional: no option here relaxes a criterion. There is
    deliberately no ``--lenient``, no threshold override and no way to drop an adversary. A
    task that will not pass gets a compiler fix (which this subsystem reports, not owns) or a
    written entry in the uncompilable taxonomy.
    """
    import json as _json

    from nl2vf.compiler.plan import GradingProfile
    from nl2vf.contracts import GateStatus, IncidentBundle
    from nl2vf.validation import (
        DenominatorPolicy,
        GauntletConfig,
        render_funnel_markdown,
        repair_and_validate,
        validate_package,
    )
    from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names
    from nl2vf.validation.funnel import build_funnel

    try:
        profile = GradingProfile(grading)
    except ValueError:
        raise typer.BadParameter(
            f"unknown grading profile {grading!r}; expected one of "
            f"{[member.value for member in GradingProfile]}",
            param_hint="--grading",
        ) from None
    try:
        policy = DenominatorPolicy(denominator)
    except ValueError:
        raise typer.BadParameter(
            f"unknown denominator policy {denominator!r}; expected one of "
            f"{[member.value for member in DenominatorPolicy]}",
            param_hint="--denominator",
        ) from None

    bundles = {}
    for path in bundle or []:
        parsed = IncidentBundle.model_validate_json(path.read_text(encoding="utf-8"))
        bundles[parsed.incident_id] = parsed

    config = GauntletConfig(
        gates=tuple(gate) if gate else tuple(GateId),
        max_attempts=max_attempts,
        rollouts=rollouts,
        profile=profile,
        denominator_policy=policy,
        harness_grants_shell=harness_grants_shell,
        harness_spec_path=harness_spec,
        holdout_lock_path=holdout_lock,
        research_log=research_log,
        taxonomy=taxonomy,
        summaries=measured_summaries() if measured_corpus else (),
        # Keyed by the OPAQUE id, because that is what the band report joins on. The
        # readable names travel separately and only reach human text.
        families=families_by_id() if measured_corpus else {},
        scenario_names=scenario_names() if measured_corpus else {},
    )

    all_reports = []
    all_uncompilable = []
    packages: list[str] = []
    notes: list[str] = []
    saturated: list[str] = []
    checks: list[str] = []
    denominator_value: int | None = None

    for target in taskset:
        matched = _matching_bundle(target, bundles)
        if matched is not None and max_attempts > 1:
            result = repair_and_validate(matched, config=config, out_dir=target.parent)
        else:
            result = validate_package(target, config=config, bundle=matched)
        all_reports.extend(result.reports)
        all_uncompilable.extend(result.uncompilable)
        packages.extend(result.packages)
        notes.extend(result.notes)
        saturated = result.saturated_bucket or saturated
        checks = result.regression_checks or checks
        denominator_value = result.incident_fix_rate_denominator
        for report in result.reports:
            marker = {
                GateStatus.PASSED: "PASS",
                GateStatus.FAILED: "FAIL",
                GateStatus.ERRORED: "ERROR",
                GateStatus.SKIPPED: "SKIP",
            }[report.status]
            typer.echo(f"[{marker}] gate {report.gate.value} {report.task_id}: {report.reason}")

    funnel = build_funnel(
        all_reports,
        packages=packages,
        selected_gates=config.gates,
        uncompilable=all_uncompilable,
        saturated_bucket=saturated,
        regression_checks=checks,
        denominator_policy=config.denominator_policy.value,
        incident_fix_rate_denominator=denominator_value,
        notes=notes,
    )

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        with report_out.open("w", encoding="utf-8") as handle:
            for report in all_reports:
                handle.write(_json.dumps(report.model_dump(mode="json"), sort_keys=True) + "\n")
    if funnel_out is not None:
        funnel_out.parent.mkdir(parents=True, exist_ok=True)
        funnel_out.write_text(render_funnel_markdown(funnel), encoding="utf-8")

    typer.echo(
        _json.dumps(
            {
                "tasks": funnel.tasks_total,
                "passing_all_blocking_gates": funnel.tasks_passing_all_blocking_gates,
                "passing_all_selected_gates": funnel.tasks_passing_all_selected_gates,
                "uncompilable": funnel.tasks_uncompilable,
                "failed": sum(row.failed_after_repair for row in funnel.rows),
                "errored": sum(row.errored for row in funnel.rows),
                "incident_fix_rate_denominator": funnel.incident_fix_rate_denominator,
                "denominator_policy": funnel.denominator_policy,
            },
            sort_keys=True,
        )
    )

    if not all_reports:
        # Nothing ran. Exit non-zero so an empty run cannot read as a clean one -- this
        # project has already shipped an `audit` command that exited 0 on an empty directory.
        raise typer.Exit(code=2)
    if any(
        report.status in (GateStatus.FAILED, GateStatus.ERRORED) for report in all_reports
    ):
        raise typer.Exit(code=1)


def _matching_bundle(taskset: Path, bundles: dict[str, object]) -> object | None:
    """The incident bundle for a taskset directory, matched by incident id.

    Matched through the manifest rather than by filename: a package directory can be renamed,
    and silently pairing a taskset with the wrong incident's traces would make Gate 2A measure
    Detection parity against the wrong production labels.
    """
    if not bundles:
        return None
    import json as _json

    for candidate in (taskset, *sorted(p for p in taskset.iterdir() if p.is_dir())):
        manifest = candidate / "nl2vf_manifest.json"
        if manifest.is_file():
            incident_id = _json.loads(manifest.read_text(encoding="utf-8")).get("incident_id")
            if incident_id in bundles:
                return bundles[incident_id]
    return None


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
        str,
        typer.Option(
            "--model",
            help=(
                "Inference model driving the optimizer. Current-generation ids are "
                "429-throttled on this relay, so Haiku 4.5 is not a cost choice "
                "(SPEC.md §9.17)."
            ),
        ),
    ] = "claude-haiku-4-5-20251001",
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            help=(
                "Workload-1 agent driving rollouts: 'careless' or 'competent' (deterministic, "
                "free, offline) or 'live' (bills; needs --budget-usd)."
            ),
        ),
    ] = "careless",
    seeds: Annotated[
        str, typer.Option("--seeds", help="Comma-separated corpus seeds to optimize over.")
    ] = "1",
    scenario: Annotated[
        list[str] | None,
        typer.Option(
            "--scenario",
            help=(
                "Restrict to these Workload 1 scenarios; repeatable. Omit for the whole "
                "corpus. Pair a chaos scenario with its declared control, or Control "
                "Retention measures a different scenario's health."
            ),
        ),
    ] = None,
    trials: Annotated[
        int, typer.Option("--trials", "-k", min=1, help="Rollouts per task per candidate.")
    ] = 1,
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
    budget_usd: Annotated[
        float,
        typer.Option(
            "--budget-usd",
            min=0.0,
            help=(
                "Spend ceiling for this run, enforced BEFORE each billable call. 0 admits only "
                "free work, which is the default on purpose."
            ),
        ),
    ] = 0.0,
    seed: Annotated[
        int, typer.Option("--seed", help="Makes the B2/B3 search reproducible.")
    ] = 0,
    out_spec: Annotated[
        Path | None,
        typer.Option("--out-spec", help="Write the evolved harness here instead of in place."),
    ] = None,
    research_log: Annotated[
        Path,
        typer.Option("--research-log", help="Append-only JSONL log of this iteration (§7 rule 3)."),
    ] = Path("research_log/iterations.jsonl"),
) -> None:
    """Run B1 brief patch, B2 GEPA prompt evolution, B3 harness co-evolution, or B4 reranking.

    B2 is GEPA via the external `gepa` package: `vf-gepa` does not exist (SPEC.md §9.1).
    Every mutation is serialized back into harness_spec.yaml through `nl2vf.harness`, and the
    writeback is verified by re-reading the file (SPEC.md §3 invariant 1).
    """
    from nl2vf.optimize.cli_impl import run_optimize

    run_optimize(
        mode=mode,
        taskset=taskset,
        harness_spec=harness_spec,
        holdout_lock=holdout_lock,
        model=model,
        agent=agent,
        seeds=seeds,
        scenario=scenario,
        trials=trials,
        generations=generations,
        population=population,
        best_of_n=best_of_n,
        budget_usd=budget_usd,
        seed=seed,
        out_spec=out_spec,
        research_log=research_log,
        echo=typer.echo,
    )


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
    harness_spec: Annotated[
        Path,
        typer.Option("--harness-spec", help="Harness whose system prompt the SFT records carry."),
    ] = DEFAULT_HARNESS_SPEC_PATH,
) -> None:
    """Emit a drop-in rl.toml plus rejection-sampled trajectories for prime-rl.

    `TrainClient` belongs to `verifiers`, not `prime-rl`, and there is no taskset-level
    "TrainClient contract" to validate against (SPEC.md §9.13); the actionable equivalent --
    that the taskset resolves and loads under `env.taskset.id` -- is what gets checked.
    `--package-hub` writes the package and the upload command but never uploads: Hub
    requirements are unverified and there is no PRIME_API_KEY.
    """
    from nl2vf.optimize.cli_impl import run_export_rl

    run_export_rl(
        taskset=taskset,
        out_dir=out_dir,
        rollouts=rollouts,
        sft=sft,
        dpo=dpo,
        package_hub=package_hub,
        harness_spec=harness_spec,
        echo=typer.echo,
    )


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
