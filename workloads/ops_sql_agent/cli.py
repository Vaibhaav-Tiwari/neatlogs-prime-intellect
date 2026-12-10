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
from pathlib import Path
from typing import Annotated

import typer

from workloads.ops_sql_agent.episode import (
    DEFAULT_MANIFEST_PATH,
    EpisodeRunner,
    assert_pair_clock_coverage,
    preflight_clock_observable,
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

    failures: list[str] = []
    try:
        for scenario in selected:
            for index in range(episodes):
                episode_seed = seed + index
                try:
                    result = runner.run(scenario, episode_seed)
                except TraceDeliveryError as exc:
                    typer.secho(f"TRACE DELIVERY FAILED: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=3) from exc
                except ClockNotObservableError as exc:
                    typer.secho(f"CLOCK GATE FAILED: {exc}", fg=typer.colors.RED, err=True)
                    raise typer.Exit(code=4) from exc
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
