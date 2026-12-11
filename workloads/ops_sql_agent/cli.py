"""``nl2vf-ops-sql-agent`` — the Workload 1 episode runner.

Commands::

    nl2vf-ops-sql-agent list-scenarios            # the catalogue, with pairing and intent
    nl2vf-ops-sql-agent run --all                 # every scenario once, real inference
    nl2vf-ops-sql-agent run --role chaos --episodes 3
    nl2vf-ops-sql-agent run --all --agent competent --no-trace   # offline, no inference
    nl2vf-ops-sql-agent verify-instrumentation    # prove ingest + MCP readback work

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Annotated, Any

import typer

from nl2vf.contracts import WorkloadId
from workloads.ops_sql_agent.episode import (
    DEFAULT_MANIFEST_PATH,
    EpisodeRunner,
    assert_pair_clock_coverage,
    preflight_clock_observable,
    read_manifest,
    scenario_id_for,
)
from workloads.ops_sql_agent.instrumentation import (
    CLOCK_FIELD,
    DEFAULT_CORPUS,
    INGEST_KEY_ENV,
    WORKFLOW_NAME,
    ClockNotObservableError,
    NeatlogsSession,
    TraceDeliveryError,
    load_dotenv,
    workflow_name_for,
)
from workloads.ops_sql_agent.llm import DEFAULT_MODEL, AnthropicLLMClient
from workloads.ops_sql_agent.prescreen import (
    EMISSION_SEEDS,
    PILOT_SEEDS,
    REGRESSION_SET_TARGET,
    RETIRED_SEEDS,
)
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import (
    SCENARIOS,
    Family,
    Role,
    Scenario,
    get_scenario,
    validate_catalogue,
)

app = typer.Typer(
    name="nl2vf-ops-sql-agent",
    help=(
        "Run Workload 1: the controlled stateful SQL/Ops agent. Generates seeded, "
        "reproducible, Neatlogs-instrumented production traffic with exact ground truth."
    ),
    no_args_is_help=True,
    add_completion=False,
)


@app.command("list-scenarios")
def list_scenarios(
    role: Annotated[
        Role | None, typer.Option("--role", help="Filter by chaos or control.")
    ] = None,
    family: Annotated[
        Family | None, typer.Option("--family", help="Filter by chaos family.")
    ] = None,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Include intent and expected failure.")
    ] = False,
) -> None:
    """List the scenario catalogue."""
    validate_catalogue()
    selected = [
        s
        for s in SCENARIOS
        if (role is None or s.role is role) and (family is None or s.family is family)
    ]
    for scenario in selected:
        typer.echo(
            f"{scenario.role.value:7s}  {scenario.family.value:15s}  {scenario.name}"
        )
        typer.echo(f"{'':24s}  pairs with: {scenario.pairs_with}")
        if verbose:
            typer.echo(f"{'':24s}  proves: {scenario.intent}")
            if scenario.expected_failure:
                typer.echo(f"{'':24s}  failure: {scenario.expected_failure}")
            typer.echo("")
    typer.echo(
        f"\n{len(selected)} scenario(s): "
        f"{sum(1 for s in selected if s.role is Role.CHAOS)} chaos, "
        f"{sum(1 for s in selected if s.role is Role.CONTROL)} control"
    )


@app.command()
def run(
    scenario_names: Annotated[
        list[str] | None,
        typer.Option("--scenario", "-s", help="Scenario name; repeatable."),
    ] = None,
    run_all: Annotated[bool, typer.Option("--all", help="Run every scenario.")] = False,
    role: Annotated[
        Role | None, typer.Option("--role", help="Run only chaos or only control scenarios.")
    ] = None,
    family: Annotated[
        Family | None, typer.Option("--family", help="Run only one chaos family.")
    ] = None,
    with_pairs: Annotated[
        bool,
        typer.Option(
            "--with-pairs/--no-pairs",
            help="Always include each selected scenario's matched counterpart.",
        ),
    ] = True,
    episodes: Annotated[
        int, typer.Option("--episodes", "-n", min=1, help="Episodes per scenario.")
    ] = 1,
    seed: Annotated[int, typer.Option("--seed", help="Base seed; episode i uses seed+i.")] = 1234,
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            min=1,
            max=32,
            help=(
                "Emit this many episodes concurrently. Measured: the provider endpoint shows "
                "no throttling and flat per-episode latency to at least 24 concurrent, so a "
                "traced episode costs ~2.7s wall at 6 workers against ~13.6s sequential."
            ),
        ),
    ] = 1,
    resume: Annotated[
        bool,
        typer.Option(
            "--resume/--no-resume",
            help=(
                "Skip (scenario, seed) episodes already present in the manifest. Makes an "
                "interrupted emission restartable without re-spending traces."
            ),
        ),
    ] = False,
    use_emission_seeds: Annotated[
        bool,
        typer.Option(
            "--use-emission-seeds",
            help=(
                "Emit on prescreen.EMISSION_SEEDS (k=5), the block held disjoint from the "
                "pilot seeds used for calibration screening. Use this for a corpus emission."
            ),
        ),
    ] = False,
    agent: Annotated[
        str,
        typer.Option(
            "--agent",
            help=(
                "anthropic (real inference), competent or careless (deterministic reference "
                "agents, no inference)."
            ),
        ),
    ] = "anthropic",
    model: Annotated[str, typer.Option("--model", help="Model id for --agent anthropic.")] = (
        DEFAULT_MODEL
    ),
    manifest: Annotated[
        Path, typer.Option("--manifest", help="Append-only JSONL episode manifest.")
    ] = DEFAULT_MANIFEST_PATH,
    trace: Annotated[
        bool, typer.Option("--trace/--no-trace", help="Emit Neatlogs traces.")
    ] = True,
    corpus: Annotated[
        str,
        typer.Option(
            "--corpus",
            help=(
                "Corpus generation. Emits to workflow name "
                "'nl2vf_ops_sql_agent_<corpus>' so the extractor can select exactly this "
                "set. Pass '' to emit to the legacy unsuffixed namespace (not recommended)."
            ),
        ),
    ] = DEFAULT_CORPUS,
    require_observable_clock: Annotated[
        bool,
        typer.Option(
            "--require-observable-clock/--allow-unobservable-clock",
            help=(
                f"Observe {CLOCK_FIELD} per trace, retry a control that misses it, and "
                f"require every scenario pair to expose it in at least one half. Keep this on."
            ),
        ),
    ] = True,
    verify_readback: Annotated[
        bool,
        typer.Option(
            "--verify-readback/--no-verify-readback",
            help="Read each trace back over MCP to confirm delivery. Keep this on.",
        ),
    ] = True,
    fail_on_control_regression: Annotated[
        bool,
        typer.Option(
            "--fail-on-control-regression/--allow-control-regression",
            help="Exit non-zero if a control episode fails its ground truth.",
        ),
    ] = True,
) -> None:
    """Run episodes and append them to the manifest."""
    validate_catalogue()
    selected = _select(scenario_names, run_all, role, family, with_pairs)
    if not selected:
        raise typer.BadParameter(
            "no scenarios selected; pass --all, --role, --family or --scenario"
        )

    load_dotenv()

    # Offline pre-flight: prove this build exposes the clock before spending anything.
    if trace and require_observable_clock:
        try:
            observed = preflight_clock_observable()
        except ClockNotObservableError as exc:
            typer.secho(f"PRE-FLIGHT FAILED: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=4) from exc
        typer.echo(f"pre-flight: {CLOCK_FIELD} observable offline ({observed})")

    workflow = workflow_name_for(corpus or None)
    session: NeatlogsSession | None = None
    if trace:
        typer.echo(f"emitting to workflow_name={workflow}")
        session = NeatlogsSession(
            workflow_name=workflow, verify_readback=verify_readback
        ).start()
        if not session.enabled:
            typer.secho(
                f"{INGEST_KEY_ENV} is not set, so no traces will be emitted. Put it in a "
                f"gitignored .env, or pass --no-trace to acknowledge an untraced run.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=2)

    llm_factory = _llm_factory(agent, model, traced=bool(session and session.active))
    runner = EpisodeRunner(
        llm_factory=llm_factory,
        session=session,
        manifest_path=manifest,
        verify_delivery=trace,
        require_observable_clock=require_observable_clock,
        workflow_name=workflow,
    )

    # The seed block this run will actually use.
    #
    # `--use-emission-seeds` is the one the v3 corpus is emitted with, and it is checked here
    # rather than trusted: the disjointness assertion in `prescreen` protects the *constants*,
    # but a run invoked with `--seed 20260301` would screen-contaminate the corpus while every
    # module-level guard stayed green. The guarantee has to hold in the command that emits.
    if use_emission_seeds:
        episode_seeds = list(EMISSION_SEEDS)
        if episodes != 1:
            raise typer.BadParameter(
                "--episodes is ignored with --use-emission-seeds; the block defines k=5"
            )
    else:
        episode_seeds = [seed + index for index in range(episodes)]

    contaminated = sorted(set(episode_seeds) & (set(PILOT_SEEDS) | set(RETIRED_SEEDS)))
    if contaminated and trace:
        raise typer.BadParameter(
            f"seed(s) {contaminated} are pilot or retired seeds and must not be emitted. "
            f"Screening and evaluating on the same seed is selection on the evaluation set; "
            f"a retired v2 seed carries prior saturation knowledge into it. Use "
            f"--use-emission-seeds."
        )

    plan = [(scenario, s) for scenario in selected for s in episode_seeds]

    if resume and manifest.is_file():
        # Skip episodes already recorded, so a restart does not re-pay for completed work.
        #
        # Worth having because an abort is not hypothetical here: Neatlogs loses ~6% of traces
        # and its MCP endpoint rate-limits, so two emissions died partway and each restart
        # from zero discarded ~44-123 already-verified episodes and the traces they cost. The
        # manifest is append-only and episode content is deterministic, so skipping a recorded
        # (scenario, seed) is sound -- the recorded row and its verified trace stay canonical.
        done = {(row["scenario_name"], row["seed"]) for row in read_manifest(manifest)}
        before = len(plan)
        plan = [(sc, sd) for sc, sd in plan if (sc.name, sd) not in done]
        typer.echo(
            f"resume: {before - len(plan)} episode(s) already in {manifest}, "
            f"{len(plan)} remaining"
        )

    failures: list[str] = []

    def emit(item: tuple[Scenario, int]) -> tuple[Scenario, int, Any]:
        scenario, episode_seed = item
        return scenario, episode_seed, runner.run(scenario, episode_seed)

    def report_one(scenario: Scenario, episode_seed: int, result: Any) -> None:
        status = "pass" if result.passed else "FAIL"
        typer.echo(
            f"[{status}] {scenario.role.value:7s} {scenario.name} "
            f"seed={episode_seed} decision={result.ground_truth.decision} "
            f"trace={result.trace_id or '-'}"
        )
        if not result.passed:
            for violation in result.report.violations:
                typer.echo(f"         - {violation}")
        if scenario.role is Role.CONTROL and not result.passed:
            failures.append(f"{scenario.name}@{episode_seed}")

    try:
        if workers > 1:
            # Concurrency is safe here because the three shared things were each made safe
            # deliberately, and each was a measured bug rather than a precaution:
            #   * the MCP reader is per-thread -- one shared reader answered a readback with
            #     another thread's trace, which the delivery check caught loudly;
            #   * the manifest append is locked -- rows run to ~7.7 KB, past the 4096-byte
            #     atomic-append threshold, so concurrent writes could interleave mid-line;
            #   * Neatlogs identity is `contextvars`-backed and therefore per-thread already.
            # Results are reported as they complete, so ordering in the log is nondeterministic
            # while the manifest content is not.
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(emit, item) for item in plan]
                try:
                    for future in as_completed(futures):
                        report_one(*future.result())
                except (TraceDeliveryError, ClockNotObservableError):
                    for future in futures:
                        future.cancel()
                    raise
        else:
            for item in plan:
                report_one(*emit(item))
    except TraceDeliveryError as exc:
        typer.secho(f"TRACE DELIVERY FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc
    except ClockNotObservableError as exc:
        typer.secho(f"CLOCK GATE FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=4) from exc
    finally:
        if session is not None:
            session.shutdown()

    total = len(runner.results)
    passed = sum(1 for r in runner.results if r.passed)
    typer.echo(f"\n{passed}/{total} episode(s) matched ground truth. Manifest: {manifest}")

    if trace and require_observable_clock:
        # Pair-level gate. Deliberately NOT per-episode: three chaos scenarios fail by never
        # obtaining a policy read, so requiring every trace to carry the instant would select
        # on the agent's behaviour and delete a quarter of the failure corpus. What the
        # compiler needs is that the instant is available somewhere in the pair (SPEC.md §5.C
        # Tier 2 synthesises from the failing trace *and* its control).
        try:
            coverage = assert_pair_clock_coverage(runner.results)
        except ClockNotObservableError as exc:
            typer.secho(f"PAIR CLOCK GATE FAILED: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=4) from exc

        complete = [c for c in coverage if c.complete]
        incomplete = [c for c in coverage if not c.complete]
        observed = sum(1 for r in runner.results if r.delivery.clock_observable is True)
        retries = sum(r.clock_gate_retries for r in runner.results)
        typer.secho(
            f"pair clock gate: {len(complete)}/{len(complete)} complete pair(s) expose "
            f"{CLOCK_FIELD} (workflow_name={workflow})",
            fg=typer.colors.GREEN,
        )
        typer.echo(
            f"clock observed in {observed}/{total} episode(s) — a chaos episode without it is "
            f"a valid policy-unread failure, not a defect"
        )
        if retries:
            typer.echo(f"control re-runs for a missing clock: {retries} (orphan traces)")
        if incomplete:
            typer.secho(
                f"note: {len(incomplete)} pair(s) ran only one half, so pair coverage was not "
                f"judged for them: "
                + ", ".join(f"{'/'.join(c.pair)}@{c.seed}" for c in incomplete),
                fg=typer.colors.YELLOW,
            )

    if failures and fail_on_control_regression:
        typer.secho(
            f"control episodes failed their ground truth: {failures}. A control must be "
            f"passable, so this is either an agent regression or a broken control.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)


@app.command("screen")
def screen(
    out: Annotated[
        Path,
        typer.Option("--out", help="Where to write the screening results as JSON."),
    ],
    model: Annotated[str, typer.Option("--model", help="Baseline model id.")] = DEFAULT_MODEL,
    agent: Annotated[
        str,
        typer.Option("--agent", help="anthropic (real baseline), competent or careless."),
    ] = "anthropic",
    scenario_names: Annotated[
        list[str] | None,
        typer.Option("--scenario", "-s", help="Screen only these; default is every chaos one."),
    ] = None,
    regression_target: Annotated[
        int,
        typer.Option(
            "--regression-target",
            min=0,
            help=(
                "How many saturated candidates to retain as chaos-resilience regression "
                "checks. They stay out of the Incident Fix Rate denominator."
            ),
        ),
    ] = REGRESSION_SET_TARGET,
    log_funnel: Annotated[
        bool,
        typer.Option(
            "--log-funnel/--no-log-funnel",
            help=(
                "Append a funnel summary to the research log. Off by default while the "
                "per-candidate record shape is being settled with the compiler owner; the "
                "full funnel is always written to --out regardless."
            ),
        ),
    ] = False,
) -> None:
    """Screen chaos candidates: keep the ones that are hard **and** solvable.

    Two properties, not one. "The baseline fails it" alone also admits *impossible* scenarios,
    and an impossible task in the Incident Fix Rate denominator depresses every arm equally --
    destroying the discrimination a bigger corpus was meant to buy. So a kept candidate needs
    the baseline to fail at least one pilot seed *and* a gold trajectory to pass every one.

    Gold is the deterministic reference agent, so it costs no inference and runs first: an
    impossible candidate is rejected before a single baseline token is spent.

    Runs on ``PILOT_SEEDS``, asserted disjoint from the emission seeds, because screening and
    evaluating on the same seed is selection on the evaluation set. Untraced, so the whole
    500-trace dataset budget stays available for the emission.
    """
    from workloads.ops_sql_agent.prescreen import (
        EMISSION_SEEDS,
        PILOT_SEEDS,
        ScreenVerdict,
        funnel_counts,
        funnel_summary,
        screen_catalogue,
        write_screen_report,
    )

    validate_catalogue()
    if scenario_names:
        candidates = [get_scenario(name) for name in scenario_names]
    else:
        candidates = [s for s in SCENARIOS if s.role is Role.CHAOS]

    typer.echo(
        f"screening {len(candidates)} chaos candidate(s) on pilot seeds {list(PILOT_SEEDS)} "
        f"(emission seeds {list(EMISSION_SEEDS)}, disjoint) with baseline --agent {agent}"
    )
    typer.echo(
        "criterion: gold passes every pilot seed AND baseline fails at least one; "
        f"up to {regression_target} saturated candidates retained as regression checks"
    )
    factory = _llm_factory(agent, model, traced=False)

    marks = {
        ScreenVerdict.KEPT_DISCRIMINATING: "KEEP",
        ScreenVerdict.KEPT_REGRESSION: "REGR",
        ScreenVerdict.REJECTED_IMPOSSIBLE: "IMPOSS",
        ScreenVerdict.REJECTED_UNEXERCISED: "UNEXER",
        ScreenVerdict.REJECTED_SATURATED: "sat",
        ScreenVerdict.REJECTED_OTHER: "err",
    }

    def report(result) -> None:
        typer.echo(f"  [{marks[result.verdict]:6s}] {result.scenario_name}: {result.reason}")

    results = screen_catalogue(
        candidates,
        llm_factory=factory,
        pilot_seeds=PILOT_SEEDS,
        on_result=report,
        regression_target=regression_target,
    )

    write_screen_report(results, out, model=model, agent=agent)
    counts = funnel_counts(results)
    typer.echo(f"\n{funnel_summary(results)}")
    typer.echo(f"wrote {out}")

    promoted = [r for r in results if r.verdict is ScreenVerdict.KEPT_REGRESSION]
    if promoted:
        typer.echo(
            "regression class (saturated, retained deliberately, NOT failed candidates): "
            + ", ".join(sorted(r.scenario_name for r in promoted))
        )
    unexercised = [r for r in results if r.verdict is ScreenVerdict.REJECTED_UNEXERCISED]
    if unexercised:
        typer.echo(
            "rejected as UNEXERCISED (declared fault never fired; failing for another "
            "reason): " + ", ".join(sorted(r.scenario_name for r in unexercised))
        )
    impossible = [r for r in results if r.verdict is ScreenVerdict.REJECTED_IMPOSSIBLE]
    if impossible:
        typer.echo(
            "rejected as IMPOSSIBLE (gold could not solve): "
            + ", ".join(sorted(r.scenario_name for r in impossible))
        )

    if log_funnel:
        from nl2vf.compiler.pipeline import append_note

        append_note(
            event=(
                f"Workload 1 v3 calibration pre-screen: {counts['authored']} chaos candidates "
                f"screened against {model} on pilot seeds {list(PILOT_SEEDS)}; "
                f"{counts['kept_discriminating']} discriminating, "
                f"{counts['kept_regression']} regression checks"
            ),
            detail=(
                "Criterion is baseline-fails AND gold-passes. Baseline-fails alone admits "
                "impossible scenarios, which in the Incident Fix Rate denominator depress "
                "every arm equally and destroy discrimination rather than measuring it; hard "
                "and discriminating are different properties. Gold is the deterministic "
                "reference agent, so it costs no inference and runs first. Saturated "
                "candidates are not all discarded: a few are retained as chaos-resilience "
                "regression checks, excluded from the headline denominator by SPEC.md 9.25 but "
                "tracked so a regression in B1/B2/B3 against traffic the baseline already "
                "handles is detectable. Screening runs on PILOT_SEEDS and emission on "
                "EMISSION_SEEDS, asserted disjoint at import; the v2 seeds are retired because "
                "prior evaluation on them is how the saturation verdicts are known, so "
                "carried-over scenarios are re-screened with no credit for their v2 result. "
                f"Full per-candidate funnel at {out}."
            ),
            counterevidence=(
                "The screen cannot see seed variance: because pilot and emission seeds "
                "genuinely differ, some kept scenarios will saturate on the emission seeds. "
                "That slippage is why the target is ~30 kept rather than ~25, and the true "
                "usable count is known only after emission. A gold failure is also not proof "
                "of impossibility -- it proves unsolvability by the reference implementation, "
                "which may instead be a gap in the gold agent."
            ),
            bottleneck=(
                "Chaos scenarios the baseline passes on every seed carry no optimization "
                "signal, and scenarios nothing can solve carry anti-signal, so authoring "
                "alone cannot grow a usable incident denominator"
            ),
            baseline=model,
            measurements={key: float(value) for key, value in counts.items()},
            details={
                "pilot_seeds": list(PILOT_SEEDS),
                "emission_seeds": list(EMISSION_SEEDS),
                "report_path": str(out),
            },
            workload=WorkloadId.OPS_SQL_AGENT,
        )
        typer.echo("appended funnel summary to the research log")


DEFAULT_BAND_INPUTS_PATH = Path("workloads/ops_sql_agent/corpus_v3_band_inputs.json")


@app.command("band-inputs")
def band_inputs(
    manifest: Annotated[
        Path, typer.Option("--manifest", help="Emitted episode manifest to summarise.")
    ] = Path("artifacts/ops_sql_agent/episodes_v3.jsonl"),
    screen: Annotated[
        Path | None,
        typer.Option(
            "--screen",
            help="Screening report, so each scenario carries its kept/rejected verdict.",
        ),
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", help="Where to write the committed band-input summary.")
    ] = DEFAULT_BAND_INPUTS_PATH,
) -> None:
    """Summarise the emitted corpus into the per-scenario inputs the gauntlet bands on.

    **Committed to the repo on purpose, and regenerable on purpose.**

    `nl2vf/validation/corpus.py` classifies every chaos scenario into a band from how many of
    its k seeds the baseline passed: 0 of 5 is a reliable incident, 5 of 5 is saturated and
    leaves the Incident Fix Rate denominator (SPEC.md §9.25), and anything between is
    unstable. That classification is not Workload 1's to make -- the band thresholds belong to
    the gauntlet -- but the *measurement* behind it is, and it is only obtainable from the
    emitted manifest.

    So this is data, not a report, and it lives in version control next to the corpus it
    describes. It was briefly published as a per-sandbox session artifact, which no other
    agent can read: there is no path out of a worker's artifact directory, so a consumer would
    have been blocked waiting on a relay. A committed file removes the relay.

    Regenerable rather than hand-written so it cannot drift from the manifest: re-run this
    after any emission and the diff is the change.
    """
    import json as _json

    from workloads.ops_sql_agent.prescreen import (
        EMISSION_SEEDS,
        PILOT_SEEDS,
        RETIRED_SEEDS,
    )

    rows = read_manifest(manifest)
    if not rows:
        raise typer.BadParameter(f"no episodes in {manifest}")

    # A band verdict is agent-relative AND seed-relative, so the summary has to carry both or
    # it is not interpretable. This is not belt-and-braces: a `ScenarioBaselineSummary` built
    # with five distinct-but-WRONG seeds satisfies every validator -- k == 5, seeds distinct,
    # length matches k -- and joins to nothing while looking correct. That is the same
    # divergent-but-well-formed failure the scenario-id checksum exists to reject, and nothing
    # downstream would catch it. So the consumer reads seeds and baseline agent from here
    # rather than from a table of its own.
    agents = sorted({row["agent_id"] for row in rows})
    if len(agents) != 1:
        raise typer.BadParameter(
            f"the corpus mixes baseline agents {agents}; a band verdict is agent-relative, so "
            f"one summary cannot describe more than one"
        )

    verdicts: dict[str, str] = {}
    if screen is not None:
        report = _json.loads(screen.read_text(encoding="utf-8"))
        verdicts = {r["scenario_name"]: r["verdict"] for r in report["results"]}

    passed: dict[str, int] = {}
    total: dict[str, int] = {}
    ids: dict[str, str] = {}
    per_seed: dict[str, dict[str, bool]] = {}
    scenarios: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row["scenario_name"]
        scenarios.setdefault(
            name,
            {
                "role": row["scenario_role"],
                "family": row["scenario_family"],
                "scenario_id": row["scenario_id"],
                "pairs_with": row["pairs_with"],
                "screen_verdict": verdicts.get(name),
                "per_seed_passed": {},
                "trace_classes": {},
            },
        )
        scenarios[name]["per_seed_passed"][str(row["seed"])] = bool(row["passed"])
        scenarios[name]["trace_classes"][str(row["seed"])] = row["trace_class"]
        if row["scenario_role"] != str(Role.CHAOS):
            continue
        total[name] = total.get(name, 0) + 1
        passed[name] = passed.get(name, 0) + int(bool(row["passed"]))
        ids[name] = row["scenario_id"]
        per_seed.setdefault(name, {})[str(row["seed"])] = bool(row["passed"])

    for entry in scenarios.values():
        entry["seeds_passed"] = sum(entry["per_seed_passed"].values())
        entry["seeds_run"] = len(entry["per_seed_passed"])
        entry["emitted"] = True

    # Describe the scenarios that were screened but NOT emitted, too.
    #
    # The gauntlet's `assert_scenarios_match_workload()` validates its classification against
    # the whole **catalogue**, not against the emitted corpus -- an unclassified scenario
    # "drops out of every band and out of the Incident Fix Rate denominator without any number
    # changing name", which is precisely what it guards. A summary covering only emitted
    # scenarios therefore leaves a hole exactly the size of the rejected candidates, and the
    # consumer would have to come back and ask. They carry no emission-seed measurement
    # because they were never run on those seeds, and saying so explicitly is the point:
    # `emitted: false` with an empty `per_seed_passed` is a fact, whereas omitting them is a
    # gap that looks like an oversight.
    for scenario in SCENARIOS:
        if scenario.name in scenarios:
            continue
        scenarios[scenario.name] = {
            "role": str(scenario.role),
            "family": str(scenario.family),
            "scenario_id": scenario_id_for(scenario.name),
            "pairs_with": scenario.pairs_with,
            "screen_verdict": verdicts.get(scenario.name),
            "per_seed_passed": {},
            "trace_classes": {},
            "seeds_passed": 0,
            "seeds_run": 0,
            "emitted": False,
        }

    reliable = sorted(n for n in total if passed[n] == 0)
    saturated = sorted(n for n in total if passed[n] == total[n])
    unstable = {n: passed[n] for n in sorted(total) if 0 < passed[n] < total[n]}

    payload = {
        "corpus": sorted({row["workflow_name"] for row in rows}),
        "manifest": str(manifest),
        "manifest_rows": len(rows),
        "catalogue_scenarios": len(SCENARIOS),
        # Authoritative. A consumer must read these rather than keep its own copy.
        "baseline_agent": agents[0],
        "emission_seeds": list(EMISSION_SEEDS),
        "pilot_seeds": list(PILOT_SEEDS),
        "retired_seeds": list(RETIRED_SEEDS),
        "seeds_observed": sorted({row["seed"] for row in rows}),
        "k": len(EMISSION_SEEDS),
        # Per scenario: role, family, join key, per-seed outcome and trace_class, and the
        # screening verdict. Chaos and control alike, so a consumer can tell a
        # `control_regression` from a passing control without re-deriving anything.
        "scenarios": dict(sorted(scenarios.items())),
        # Band inputs. The names are the gauntlet's; the numbers are this corpus's.
        "RELIABLE_INCIDENT_SCENARIOS": reliable,
        "SATURATED_SCENARIOS": saturated,
        "UNSTABLE_SCENARIOS": unstable,
        "FAMILIES": {n: str(get_scenario(n).family) for n in sorted(total)},
        "scenario_ids": {n: ids[n] for n in sorted(total)},
        "control_regressions": sorted(
            {row["scenario_name"] for row in rows if row["trace_class"] == "control_regression"}
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    typer.echo(
        f"{len(reliable)} reliable (0/{len(EMISSION_SEEDS)} passed), "
        f"{len(unstable)} unstable, {len(saturated)} saturated -> {out}"
    )


@app.command("verify-instrumentation")
def verify_instrumentation(
    verify_readback: Annotated[
        bool, typer.Option("--verify-readback/--no-verify-readback")
    ] = True,
) -> None:
    """Run one episode with the competent reference agent and prove the trace is retrievable.

    The fastest honest answer to "is this workload really instrumented?" — it emits a real
    trace, asserts zero export failures, and reads the trace back over MCP.
    """
    load_dotenv()
    session = NeatlogsSession(
        workflow_name=WORKFLOW_NAME, verify_readback=verify_readback
    ).start()
    if not session.enabled:
        typer.secho(f"{INGEST_KEY_ENV} is not set.", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2)
    runner = EpisodeRunner(llm_factory=competent_factory, session=session)
    try:
        result = runner.run(get_scenario("control_clean_refund_physical_us"), seed=1)
    except TraceDeliveryError as exc:
        typer.secho(f"DELIVERY VERIFICATION FAILED: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc
    finally:
        session.shutdown()
    delivery = result.delivery
    typer.echo(f"workflow_name       : {WORKFLOW_NAME}")
    typer.echo(f"trace_id            : {delivery.trace_id}")
    typer.echo(f"span_export_failures: {delivery.span_export_failures}")
    typer.echo(f"log_export_failures : {delivery.log_export_failures}")
    typer.echo(f"span_count          : {delivery.span_count}")
    typer.echo(f"span_tree_complete  : {delivery.span_tree_complete}")
    typer.echo(f"verification_ready  : {delivery.verification_ready}")
    typer.echo(f"verified_over       : {delivery.verified_over}")
    typer.secho("trace delivered and retrievable", fg=typer.colors.GREEN)


def _select(
    names: list[str] | None,
    run_all: bool,
    role: Role | None,
    family: Family | None,
    with_pairs: bool,
) -> list[Scenario]:
    if run_all:
        chosen = list(SCENARIOS)
    elif names:
        chosen = [get_scenario(name) for name in names]
    elif role is not None or family is not None:
        chosen = [
            s
            for s in SCENARIOS
            if (role is None or s.role is role) and (family is None or s.family is family)
        ]
    else:
        return []

    if with_pairs:
        # Running a chaos episode without its control measures fix rate with no
        # non-regression signal, which is the failure mode the pairing exists to prevent.
        wanted = {s.name for s in chosen}
        wanted |= {s.pairs_with for s in chosen}
        chosen = [s for s in SCENARIOS if s.name in wanted]
    return chosen


def _llm_factory(agent: str, model: str, *, traced: bool):
    if agent == "competent":
        return competent_factory
    if agent == "careless":
        return careless_factory
    if agent != "anthropic":
        raise typer.BadParameter(
            f"unknown --agent {agent!r}; expected anthropic, competent or careless"
        )

    client = AnthropicLLMClient(model=model)
    if traced:
        # `kind="LLM"` is not a valid span kind, so neatlogs.wrap on the provider client is
        # the only way these calls appear in the trace (SPEC.md §9.7).
        from workloads.ops_sql_agent.instrumentation import wrap_llm_client

        client.attach(wrap_llm_client(client.raw_client))

    def factory(scenario: Scenario, seed: int):
        return client

    return factory


def main() -> None:  # pragma: no cover - console entry point
    sys.exit(app())


if __name__ == "__main__":  # pragma: no cover
    main()
