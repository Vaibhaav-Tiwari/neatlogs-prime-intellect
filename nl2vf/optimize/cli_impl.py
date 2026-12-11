"""Command bodies for ``nl2vf optimize`` and ``nl2vf export-rl``.

Split out of :mod:`nl2vf.cli` so that module stays import-light: ``nl2vf --help`` must not
pull in the workloads, the ``anthropic`` SDK or ``verifiers``, and it does not -- everything
here is imported inside the function bodies.

The two commands are thin on purpose. All the judgement lives in the arm modules; this file's
job is to turn flags into an :class:`~nl2vf.optimize.admission.AdmittedInputs`, hand it over,
print a report, and append a research-log entry. The one thing it owns outright is **refusing
to run something that cannot be measured**: a prompt-only arm on a deterministic agent, a B4
on a backend with no sampling diversity, or ``--mode manual``, which is a provenance stamp and
not an optimizer.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nl2vf.contracts import OptimizerId
from nl2vf.optimize.surfaces import B2_SURFACES, B3_SURFACES, Surface

ARM_SURFACES: dict[OptimizerId, tuple[Surface, ...]] = {
    OptimizerId.B1_BRIEF_PATCH: B3_SURFACES,
    OptimizerId.B2_VF_GEPA: B2_SURFACES,
    OptimizerId.B3_HARNESS_COEVO: B3_SURFACES,
    OptimizerId.B4_BEST_OF_N: (),
}
"""Which surfaces each arm may mutate, and therefore which are worth probing.

B1 patches any of the five; B2 is prompt-only (SPEC.md §9.1); B3 co-evolves all five; **B4
mutates none** -- it is a test-time method, so there is no mutation for a reachability or
sensitivity probe to be about, and reporting a verdict on surfaces it does not touch would
imply it does.
"""

__all__ = ["ARM_SURFACES", "run_export_rl", "run_optimize"]

Echo = Callable[[str], None]


def _parse_seeds(seeds: str) -> tuple[int, ...]:
    parsed = tuple(int(part) for part in seeds.replace(" ", "").split(",") if part)
    if not parsed:
        raise ValueError(f"--seeds parsed to nothing from {seeds!r}; expected e.g. '1,2,3'")
    return parsed


def run_optimize(
    *,
    mode: OptimizerId,
    taskset: Sequence[Path] | None,
    harness_spec: Path,
    holdout_lock: Path,
    model: str,
    agent: str,
    seeds: str,
    scenario: Sequence[str] | None,
    trials: int,
    generations: int,
    population: int,
    best_of_n: int,
    budget_usd: float,
    seed: int,
    out_spec: Path | None,
    echo: Echo,
    research_log: Path | None = None,
    completer_factory: Callable[[], Any] | None = None,
) -> None:
    """Run one optimizer arm and report what it did.

    ``completer_factory`` exists so the B1 and B4 command paths are testable offline. Without
    it the only way to exercise them end to end would be a real provider call, so they would
    be the two arms whose *wiring* went unchecked -- and wiring is exactly what a command body
    is.

    Raises:
        ValueError: for ``--mode manual``, an unknown ``--agent``, or an arm that cannot be
            measured on the chosen backend.
    """
    from nl2vf.harness import load_harness_spec
    from nl2vf.optimize.admission import admit
    from nl2vf.optimize.backends.workload1 import (
        AgentKind,
        Workload1Backend,
        corpus_tasks,
    )
    from nl2vf.optimize.behaviour import probe_behaviour
    from nl2vf.optimize.budget import Budget
    from nl2vf.optimize.ids import optimizer_slug, variant_for_optimizer
    from nl2vf.optimize.llm import AnthropicTextCompleter
    from nl2vf.optimize.sensitivity import probe_sensitivity

    variant = variant_for_optimizer(mode)  # raises for MANUAL, with the reason
    try:
        kind = AgentKind(agent)
    except ValueError:
        raise ValueError(
            f"--agent {agent!r} is not one of "
            f"{[member.value for member in AgentKind]}"
        ) from None

    spec = load_harness_spec(harness_spec)
    backend = Workload1Backend(agent=kind, model=model)
    budget = Budget(ceiling_usd=budget_usd)
    tasks = corpus_tasks(
        seeds=_parse_seeds(seeds),
        scenario_names=list(scenario) if scenario else None,
    )
    inputs = admit(
        list(tasks),
        context=f"nl2vf optimize --mode {mode.value}",
        lock_path=holdout_lock,
    )
    echo(
        f"admitted {len(inputs)} compile-split task(s) "
        f"({len(inputs.chaos_tasks)} chaos / {len(inputs.control_tasks)} control) "
        f"against lock digest {inputs.lock_digest[:12]}"
    )

    # Probe only the surfaces THIS arm mutates. Not just cheaper -- more honest: a B4 report
    # carrying a verdict about the exemplar surface would imply B4 touches it, and B4 mutates
    # nothing at all (it is test-time scaling), so for B4 there is nothing to probe.
    probed = ARM_SURFACES[mode]
    sensitivity = (
        probe_sensitivity(backend, spec, inputs, surfaces=probed) if probed else None
    )
    # The behavioural probe: a perturbation with an OBSERVED consequence. Reachability alone
    # is earnable by a consumer that renders every surface and enforces none, so this is what
    # B3's operator pool is actually gated on.
    liveness = (
        probe_behaviour(backend, spec, inputs, surfaces=probed) if probed else None
    )
    echo(f"backend {backend.capabilities.name}:")
    if sensitivity is None:
        echo(
            "  (no surface probe: Variant B4 mutates no harness surface, so there is nothing "
            "for a mutation to reach)"
        )
    else:
        for result in sensitivity.results:
            moved = liveness[result.surface].liveness.value if liveness else "unprobed"
            echo(f"  {result.surface.value:32s} {result.sensitivity.value:12s} {moved}")

    def build_completer() -> Any:
        if completer_factory is not None:
            return completer_factory()
        return AnthropicTextCompleter(model=model, budget=budget)

    target = out_spec if out_spec is not None else harness_spec
    payload: dict[str, Any] = {}
    summary = ""

    if mode is OptimizerId.B1_BRIEF_PATCH:
        from nl2vf.optimize.b1 import run_b1
        from nl2vf.optimize.brief import brief_from_observables, brief_from_scenarios

        # The brief is built from a baseline run's PRODUCTION-OBSERVABLE signals, which is
        # what a real incident brief contains. brief_from_scenarios() would use authored
        # prose the project classifies as privileged and would make B1 an upper bound; it is
        # the labelled fallback for when telemetry alone shows nothing.
        baseline_for_brief = backend.run(
            spec, inputs, trials=1, candidate_id="A-for-brief", budget=budget
        )
        try:
            brief = brief_from_observables(baseline_for_brief.rollouts)
        except ValueError as exc:
            echo(f"no observable incident to brief B1 with ({exc}); falling back")
            echo(
                "  WARNING: the fallback brief carries readable scenario labels and the "
                "privileged scenario_intent / expected_failure prose, so this B1 number is an "
                "UPPER BOUND on a brief-only baseline, not a measurement of one."
            )
            brief = brief_from_scenarios(
                [task.scenario_id for task in inputs.chaos_tasks if task.scenario_id],
                i_accept_this_leaks_labels_and_intent=True,
            )
        echo(brief.provenance_disclosure())
        result = run_b1(
            brief,
            spec,
            inputs,
            backend,
            build_completer(),
            trials=trials,
            budget=budget,
            out_spec=target,
            # Reuse the run the brief was built from: on the live backend a second baseline
            # is 24 episodes of real inference measuring the same thing twice.
            baseline_batch=baseline_for_brief,
        )
        summary = result.summary()
        payload = {
            "brief": result.brief.as_payload(),
            "baseline": result.baseline.as_payload(),
            "candidate": result.candidate.as_payload() if result.candidate else None,
            "rejections": result.rejections,
            "reachability": result.reachability,
            "writeback": result.receipt.as_payload() if result.receipt else None,
        }

    elif mode is OptimizerId.B2_VF_GEPA:
        from nl2vf.optimize.b2 import run_b2

        result = run_b2(
            spec,
            inputs,
            backend,
            build_completer(),
            trials=trials,
            # gepa counts metric calls PER EXAMPLE, not per candidate: the seed valset
            # evaluation alone spends len(trainset), so a budget expressed in candidates
            # never reaches a reflection round. Measured on a 6-task subset with
            # max_metric_calls=6, the engine evaluated the seed and stopped.
            max_metric_calls=max(4, len(inputs) * (generations + 1)),
            seed=seed,
            budget=budget,
            out_spec=target,
            sensitivity=sensitivity,
        )
        summary = result.summary()
        payload = {
            "baseline": result.baseline.as_payload(),
            "candidate": result.candidate.as_payload() if result.candidate else None,
            "metric_calls": result.metric_calls,
            "sensitivity": result.sensitivity,
            "reachability": result.reachability,
            "writeback": result.receipt.as_payload() if result.receipt else None,
        }

    elif mode is OptimizerId.B3_HARNESS_COEVO:
        from nl2vf.optimize.b3 import run_b3

        result = run_b3(
            spec,
            inputs,
            backend,
            generations=generations,
            population=population,
            trials=trials,
            seed=seed,
            budget=budget,
            out_spec=target,
            sensitivity=sensitivity,
            liveness=liveness,
        )
        summary = result.summary()
        payload = {
            "baseline": result.baseline.as_payload(),
            "winner": result.winner.as_payload() if result.winner else None,
            "liveness": result.liveness,
            "surfaces_proven_live": [s.value for s in result.surfaces_proven_live],
            "surfaces_claimed_but_unproven": [
                s.value for s in result.surfaces_claimed_but_unproven
            ],
            "frontier": result.frontier.as_payload(),
            "operators_used": list(result.operators_used),
            "rule": result.rule_description,
            "surfaces_at_risk": [surface.value for surface in result.surfaces_at_risk],
            "sensitivity": result.sensitivity,
            "reachability": result.reachability,
            "writeback": result.receipt.as_payload() if result.receipt else None,
        }

    else:  # OptimizerId.B4_BEST_OF_N
        from nl2vf.optimize.b4 import ObservableSelector, run_b4

        judge = build_completer() if (budget_usd > 0 or completer_factory) else None
        result = run_b4(
            spec,
            inputs,
            backend,
            n=best_of_n,
            selector=ObservableSelector(judge=judge, seed=seed),
            budget=budget,
            allow_degenerate=kind.deterministic,
        )
        summary = result.summary()
        payload = result.as_payload()
        # B4 is a test-time method: there is no harness mutation, so there is nothing to
        # write back and no provenance stamp to make. Said explicitly because "B4 produced no
        # writeback" would otherwise look like a missing feature.
        payload["writeback"] = None
        payload["writeback_note"] = (
            "Variant B4 mutates no harness surface -- it is test-time scaling -- so there is "
            "nothing to serialize into harness_spec.yaml and no provenance stamp to record."
        )

    echo(summary)
    _log_iteration(
        mode=mode,
        variant=variant,
        backend_name=backend.capabilities.name,
        summary=summary,
        payload=payload,
        budget=budget,
        echo=echo,
        research_log=research_log,
    )
    echo(
        f"spend: ${budget.spent_usd:.4f} of ${budget.ceiling_usd:.2f} ceiling "
        f"({budget.calls} call(s)); slug {optimizer_slug(mode)}"
    )


def _log_iteration(
    *,
    mode: OptimizerId,
    variant: Any,
    backend_name: str,
    summary: str,
    payload: dict[str, Any],
    budget: Any,
    echo: Echo,
    research_log: Path | None = None,
) -> None:
    """Append the run to the append-only research log, with substantive counterevidence.

    The counterevidence is assembled from what the run actually produced -- rejected
    candidates, insensitive surfaces, divergent consumers -- rather than written by hand, so
    it cannot degrade into a formality. ``IterationRecord`` rejects the pure-negation strings
    outright, which is the contract making the same point.
    """
    from nl2vf.contracts import IterationRecord, Subsystem
    from nl2vf.research_log import append_iteration

    baseline = payload.get("baseline") or {}
    candidate = payload.get("winner") or payload.get("candidate") or {}

    counter: list[str] = []
    sensitivity = payload.get("sensitivity") or {}
    insensitive = [
        name
        for name, entry in (sensitivity.get("surfaces") or {}).items()
        if entry.get("sensitivity") == "insensitive"
    ]
    if insensitive:
        counter.append(
            f"on {backend_name} the surface(s) {sorted(insensitive)} are measured INSENSITIVE: "
            f"the mutation reaches the harness but cannot change any outcome, so any arm "
            f"confined to them has a ceiling of zero by construction rather than by "
            f"measurement"
        )
    frontier = payload.get("frontier") or {}
    rejected = frontier.get("rejected") or []
    if rejected:
        counter.append(
            f"{len(rejected)} candidate(s) were rejected by the acceptance rule; the first "
            f"reads: {rejected[0].get('verdict', '')[:300]}"
        )
    at_risk = payload.get("surfaces_at_risk") or []
    if at_risk:
        counter.append(
            f"surfaces {sorted(at_risk)} render differently in production than in the "
            f"evaluated harness, so a win on them may not transfer (nl2vf.optimize.parity)"
        )
    if payload.get("rejections"):
        counter.append(f"patch rejection(s): {payload['rejections']}")
    if not counter:
        counter.append(
            f"no candidate failed and no surface was inert on {backend_name}; what was looked "
            f"for was a control-retention regression, an inert mutation surface and a "
            f"production/evaluated rendering divergence, and none of the three appeared in "
            f"this run -- which is a narrow result from one backend and one seed set, not "
            f"evidence that the arm generalizes"
        )

    record = IterationRecord(
        iteration_id=f"agent5-{mode.value}-{backend_name}".replace("/", "-").replace(" ", ""),
        agent="Agent 5",
        subsystems=[Subsystem.OPTIMIZE],
        event="optimizer_run",
        variant=variant,
        bottleneck=(
            f"Variant {variant.value}'s Incident Fix Rate on the compile split, without "
            f"regressing Control Retention"
        ),
        baseline=f"Variant A on {backend_name}: {summary}",
        baseline_metrics={
            key: float(value)
            for key, value in baseline.items()
            if isinstance(value, (int, float))
        },
        delta=summary,
        delta_metrics={
            key: float(value)
            for key, value in candidate.items()
            if isinstance(value, (int, float))
        },
        counterevidence=" ".join(counter),
        details={"backend": backend_name, "budget": budget.as_payload(), **payload},
    )
    path = (
        append_iteration(record, research_log)
        if research_log is not None
        else append_iteration(record)
    )
    echo(f"logged iteration to {path}")


def run_export_rl(
    *,
    taskset: Sequence[Path],
    out_dir: Path,
    rollouts: Path | None,
    sft: bool,
    dpo: bool,
    package_hub: bool,
    harness_spec: Path,
    echo: Echo,
) -> None:
    """Validate compiled tasksets, emit ``rl.toml``, export rejection-sampled trajectories."""
    from nl2vf.harness import load_harness_spec
    from nl2vf.optimize.export_rl import export_rl as do_export

    spec = load_harness_spec(harness_spec)
    loaded = _load_rollouts(rollouts) if rollouts is not None else ()
    result = do_export(
        list(taskset),
        spec,
        out_dir=out_dir,
        rollouts=loaded,
        sft=sft,
        dpo=dpo,
        package_hub=package_hub,
    )
    for validation in result.validations:
        status = "ok" if validation.ok else "FAILED"
        echo(f"{validation.taskset_id}: {status} (module {validation.module_name})")
        for problem in validation.problems:
            echo(f"  - {problem}")
        if validation.resolved_by_verifiers is None:
            echo(
                "  - note: the optional `verifiers` extra is not installed, so the loader's "
                "own resolution was not exercised (unknown, not false)"
            )
    echo(result.summary())
    for note in result.notes:
        echo(f"note: {note}")
    if not result.ok:
        raise SystemExit(1)


def _load_rollouts(path: Path) -> tuple[Any, ...]:
    """Read ``RolloutResult``-shaped JSONL into the rollouts ``export_rl`` expects.

    Deliberately minimal: it reconstructs only the fields rejection sampling reads -- task id,
    pass flag, reward, final response and steps. A rollout file written by ``bench/`` carries
    more, and silently reinterpreting fields we have not agreed on with Agent 6 would be worse
    than reading the few that are already in ``nl2vf.contracts.RolloutResult``.
    """
    from nl2vf.optimize.admission import OptimizationTask
    from nl2vf.optimize.backends.base import ObservableSignals, Rollout, TrajectoryView

    rollouts: list[Rollout] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        task_id = str(record["task_id"])
        rollouts.append(
            Rollout(
                task=OptimizationTask(task_id=task_id, chaos=bool(record.get("chaos", True))),
                trial_index=int(record.get("trial_index", 0)),
                passed=bool(record.get("passed", False)),
                reward=float(record.get("reward", 0.0)),
                observable=ObservableSignals(),
                trajectory=TrajectoryView(
                    steps=tuple(record.get("steps", ())),
                    final_response=record.get("final_response"),
                ),
                harness_version=int(record.get("harness_version", 1)),
            )
        )
    return tuple(rollouts)
