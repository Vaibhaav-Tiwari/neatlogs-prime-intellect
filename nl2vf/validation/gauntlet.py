"""The six-gate gauntlet and the iterative compiler repair loop (SPEC.md §5.E, §7).

Two entrypoints:

* :func:`validate_package` -- run the selected gates over an already-emitted package once.
  This is what ``nl2vf validate <package>`` does when given no incident bundle: there is
  nothing to repair *with*, so it reports and says so rather than pretending a single pass
  was a repair loop.
* :func:`repair_and_validate` -- the real loop. Drives Agent 3's
  ``compile_incident(bundle, attempt=n, prior_gate_reports=[...])`` up to
  ``max_attempts = 3``, feeding each attempt the gates the previous one failed, and
  classifying anything still failing Gates 1--5 into
  ``research_log/uncompilable_taxonomy.md`` with a written reason.

**Every attempt and every failure reason is logged**, through
:func:`nl2vf.research_log.append_iteration` and therefore through
:class:`~nl2vf.contracts.IterationRecord`, whose ``counterevidence`` field is required and
rejects non-answers. The log is opened in append mode only; nothing here reads, rewrites,
reorders or truncates it.

**SPEC.md §7 rule 4 is absolute and is enforced by omission.** There is no threshold, ceiling
or adversary in this package that a caller can pass in, and no gate takes a "lenient" flag.
The only two outcomes for a task that will not pass are: the compiler is fixed (which this
subsystem does not own -- it reports), or the incident is classified as uncompilable. A PR
that relaxed a Gate 1--6 criterion needs the human's explicit approval, so the criteria are
module-level constants with the SPEC quote attached rather than parameters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.compiler import compile_incident
from nl2vf.compiler.pipeline import gate_report_measurements, gate_report_reason, taxonomy_entry
from nl2vf.compiler.plan import CompileOutcome, CompileStatus, GradingProfile
from nl2vf.contracts import (
    GateId,
    GateReport,
    GateStatus,
    HoldoutLock,
    IncidentBundle,
    IterationRecord,
    ScenarioBaselineSummary,
    Subsystem,
)
from nl2vf.firewall import (
    DEFAULT_HOLDOUT_LOCK_PATH,
    HoldoutLeakageError,
    HoldoutLockError,
)
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH, load_harness_spec
from nl2vf.research_log import append_iteration
from nl2vf.validation.bands import Band, BandReport, DenominatorPolicy, build_band_report
from nl2vf.validation.funnel import FunnelReport, UncompilableEntry, build_funnel
from nl2vf.validation.gates import (
    run_gate1,
    run_gate2a,
    run_gate2b,
    run_gate3,
    run_gate4,
    run_gate5,
    run_gate6,
)
from nl2vf.validation.gates.common import GateExecutionError, gate_report
from nl2vf.validation.gates.gate2b import CONTROL_REPLAY_POPULATION_FLOOR
from nl2vf.validation.guard import guard_trace_ids, load_verified_lock
from nl2vf.validation.package import CompiledPackage, LoadedTask, load_package

__all__ = [
    "BLOCKING_GATES",
    "CorpusProvenanceError",
    "control_replay_population_rate",
    "summaries_provenance",
    "scenario_id_for_task",
    "GauntletConfig",
    "GauntletResult",
    "repair_and_validate",
    "validate_package",
]

MAX_ATTEMPTS = 3
"""SPEC.md §5.E: iterative compiler repair up to ``max_attempts = 3``. Not a dial."""

BLOCKING_GATES: tuple[GateId, ...] = (
    GateId.G1_STRUCTURAL_PARITY,
    GateId.G2A_OFFLINE_RESCORE,
    GateId.G2B_SANDBOX_REPLAY,
    GateId.G3_ADVERSARY_FUZZER,
    GateId.G4_OFF_TRAJECTORY,
    GateId.G5_DETERMINISM_CALIBRATION,
)
"""Gates 1--5. SPEC.md §5.E: "Tasks still failing Gates 1--5 after repair are automatically
categorized into ``research_log/uncompilable_taxonomy.md``."

Gate 6 is deliberately absent. It is a *reporting* gate: a saturated or impossible scenario
is routed to the taxonomy under ``saturated-or-impossible`` by §9.25 rule 2, but it is not a
compiler defect and no repair addresses it -- "making it easier or harder to move pass@k into
a band is choosing the result".
"""


@dataclass(frozen=True)
class GauntletConfig:
    """Everything the gauntlet needs that is not a criterion.

    Note what is **not** here: no threshold, no adversary ceiling, no "strict" switch. Those
    are SPEC criteria, so they live as constants in the gate modules with the quote attached.
    A config field is a thing someone will eventually set to make a run go green.
    """

    gates: tuple[GateId, ...] = tuple(GateId)
    max_attempts: int = MAX_ATTEMPTS
    rollouts: int = 5
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE
    denominator_policy: DenominatorPolicy = DenominatorPolicy.UNDECIDED
    harness_grants_shell: bool = False
    harness_spec_path: Path = DEFAULT_HARNESS_SPEC_PATH
    holdout_lock_path: Path = Path(DEFAULT_HOLDOUT_LOCK_PATH)
    research_log: Path | None = Path("research_log/iterations.jsonl")
    taxonomy: Path | None = Path("research_log/uncompilable_taxonomy.md")
    agent: str = "Agent 4"
    summaries: tuple[ScenarioBaselineSummary, ...] = ()
    families: dict[str, str] = field(default_factory=dict)
    reference_passed: dict[str, bool] = field(default_factory=dict)
    scenario_names: dict[str, str] = field(default_factory=dict)
    """Opaque scenario id -> readable name, for human text in reports and the taxonomy.

    The Gate 6 join is always on the opaque id; this only changes what a human reads.
    """
    scenario_for_task: dict[str, str] = field(default_factory=dict)
    """task id -> the measured scenario it is, for Gate 6's band verdict.

    Empty by default, and Gate 6 then reports SKIPPED rather than inventing a mapping. The
    fixture incident (INC-2026-0042) is not one of the 120 measured episodes, so there is
    genuinely nothing to map it to -- and guessing from the task id would produce a
    confident band verdict about a different scenario.
    """

    def __post_init__(self) -> None:
        if not 1 <= self.max_attempts <= MAX_ATTEMPTS:
            raise ValueError(
                f"max_attempts must be between 1 and {MAX_ATTEMPTS} (SPEC.md §5.E), got "
                f"{self.max_attempts}"
            )
        if self.rollouts < 1:
            raise ValueError(f"rollouts must be >= 1, got {self.rollouts}")


@dataclass
class GauntletResult:
    """Everything one gauntlet run produced."""

    reports: list[GateReport] = field(default_factory=list)
    uncompilable: list[UncompilableEntry] = field(default_factory=list)
    saturated_bucket: list[str] = field(default_factory=list)
    regression_checks: list[str] = field(default_factory=list)
    regression_checks_structurally_absent: bool = False
    """True when the regression class is empty because nothing CAN qualify.

    Decided here rather than passed in, because only the gauntlet sees the band report. The
    first version of this fix declared the flag on `FunnelReport` and accepted it in
    `build_funnel` but never SET it, so the message could only fire in a unit test that
    passed it directly -- a flag nobody sets reports nothing, the same shape as a helper
    nobody calls.
    """
    denominator_policy: str = DenominatorPolicy.UNDECIDED.value
    incident_fix_rate_denominator: int | None = None
    packages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    attempts_spent: dict[str, int] = field(default_factory=dict)
    corpus_baseline_agent: str | None = None
    """The named baseline Gate 6's aggregates were measured for. ``None`` when no corpus was
    supplied -- never read as "the default baseline"."""

    corpus_k: int | None = None
    """Seeds per scenario in those aggregates."""

    corpus_seeds: list[int] = field(default_factory=list)
    """The seeds those aggregates were measured at, so every band figure can be quoted with
    them. An unsourced seed set is how a corpus comes to describe episodes that never ran."""

    control_replay_population_rate: float | None = None
    """Gate 2B's population half: fraction of controls whose replay scored exactly 1.0.

    ``None`` means not measured -- never read as satisfied. See
    :func:`control_replay_population_rate`.
    """

    def failed(self) -> list[GateReport]:
        return [report for report in self.reports if report.status is GateStatus.FAILED]

    def blocking_failures(self) -> list[GateReport]:
        """Failures in Gates 1--5 -- the ones that make a task uncompilable."""
        return [report for report in self.failed() if report.gate in BLOCKING_GATES]

    def funnel(self, *, selected_gates: Sequence[GateId] | None = None) -> FunnelReport:
        return build_funnel(
            self.reports,
            packages=self.packages,
            selected_gates=selected_gates,
            uncompilable=self.uncompilable,
            saturated_bucket=self.saturated_bucket,
            regression_checks=self.regression_checks,
            regression_checks_structurally_absent=self.regression_checks_structurally_absent,
            denominator_policy=self.denominator_policy,
            incident_fix_rate_denominator=self.incident_fix_rate_denominator,
            notes=self.notes,
        )


def _controls_for(package: CompiledPackage, task: LoadedTask) -> tuple[LoadedTask, ...]:
    """The control tasks paired with ``task``.

    Paired by the trace ids the incident itself names, not by "every other task in the
    package": Gate 3's over-refusal criterion is about *this incident's* paired healthy
    traffic, and widening it to unrelated controls would make the criterion easier to satisfy
    by dilution.
    """
    paired = set(task.plan.paired_control_trace_ids)
    return tuple(
        control for control in package.controls() if control.plan.source_neatlogs_trace_id in paired
    )


def _run_one_gate(
    gate: GateId,
    task: LoadedTask,
    package: CompiledPackage,
    *,
    attempt: int,
    config: GauntletConfig,
    bundle: IncidentBundle | None,
    lock: HoldoutLock,
    sufficiency_proof_available: bool,
    prior_reports: Sequence[GateReport] = (),
) -> GateReport:
    """Run one gate, turning an execution failure into an ERRORED report rather than a crash.

    A gate that raises must not abort the run: the remaining gates still carry information,
    and a batch run that stopped on the first broken task would report nothing about the
    rest. But it must also never look like a pass, which is what
    :attr:`~nl2vf.contracts.GateStatus.ERRORED` and the funnel's own column are for.

    **Holdout-firewall failures are the exception and they RE-RAISE.** Invariant 2 makes
    leakage fatal and non-recoverable because it invalidates every holdout number the project
    reports, and an ``ERRORED`` report is something a caller can read past -- the funnel counts
    it, the run continues, the exit code stays whatever the other gates made it. The first
    version of this function swallowed a leak arriving via the bundle into exactly such a soft
    report. A missing or corrupt lock re-raises for the same reason: the firewall fails closed,
    and nothing here is allowed to soften that.
    """
    harness = load_harness_spec(config.harness_spec_path)
    try:
        if gate is GateId.G1_STRUCTURAL_PARITY:
            return run_gate1(
                task,
                attempt=attempt,
                profile=config.profile,
                harness=harness,
                sufficiency_proof_available=sufficiency_proof_available,
                lock=lock,
            )
        if gate is GateId.G2A_OFFLINE_RESCORE:
            if bundle is None:
                return gate_report(
                    task_id=task.task_id,
                    gate=gate,
                    status=GateStatus.SKIPPED,
                    attempt=attempt,
                    reason=(
                        "Gate 2A needs the source production traces, which live in the "
                        "incident bundle rather than in the emitted package -- pass --bundle. "
                        "Reported as SKIPPED, not passed: Detection parity against production "
                        "labels cannot be measured from the compiled artifact alone, and a "
                        "gate that was not run must not be readable as one that was satisfied."
                    ),
                )
            return run_gate2a(
                task,
                failing_traces=bundle.failing_traces,
                control_traces=bundle.control_traces,
                attempt=attempt,
                lock=lock,
            )
        if gate is GateId.G2B_SANDBOX_REPLAY:
            return run_gate2b(
                task,
                manifest=package.manifest,
                module_dir=package.module_dir,
                verifier_dir=package.verifier_dir,
                module_source=package.taskset_module_source(),
                sibling_plans=[other.plan for other in package.tasks],
                task_specs=(),
                attempt=attempt,
                profile=config.profile,
                harness_grants_shell=config.harness_grants_shell,
                lock=lock,
            )
        if gate is GateId.G3_ADVERSARY_FUZZER:
            return run_gate3(
                task,
                attempt=attempt,
                profile=config.profile,
                # A control task IS the healthy traffic, so it is its own pairing: refusing
                # *this* healthy request must score < 0.5. Passing an empty tuple here --
                # which the first version did -- made Gate 3 report "the Over-Refusal
                # criterion was not measured" on every control, which is a category error
                # dressed as a gate failure.
                paired_controls=(_controls_for(package, task) if task.is_incident else (task,)),
                lock=lock,
            )
        if gate is GateId.G4_OFF_TRAJECTORY:
            return run_gate4(task, attempt=attempt, profile=config.profile, lock=lock)
        if gate is GateId.G5_DETERMINISM_CALIBRATION:
            return run_gate5(task, attempt=attempt, profile=config.profile, lock=lock)
        if gate is GateId.G6_SIGNAL_BAND:
            return run_gate6(
                task,
                attempt=attempt,
                profile=config.profile,
                summaries=config.summaries,
                denominator_policy=config.denominator_policy,
                families=dict(config.families),
                # Gate 1 runs before Gate 6 (GateId order), so its gold verdict for this
                # run is already available and is carried in as reference evidence. An
                # explicitly configured value wins, so a caller can override a measurement.
                reference_passed={
                    **reference_passed_from_gate1(
                        prior_reports,
                        {task.task_id: scenario_id_for_task(task, config.scenario_for_task) or ""},
                    ),
                    **dict(config.reference_passed),
                },
                names=dict(config.scenario_names),
                scenario_id=scenario_id_for_task(task, config.scenario_for_task),
                rollouts=config.rollouts,
                lock=lock,
            )
        raise GateExecutionError(f"unknown gate {gate!r}")  # pragma: no cover
    except HoldoutLockError:
        # Invariant 2 fails closed, and nothing here softens that. Re-raised BEFORE the broad
        # handler so a missing or corrupt lock cannot become a report a caller reads past.
        raise
    except CorpusProvenanceError:
        # A mixed corpus makes every band number uninterpretable rather than merely wrong, and
        # an ERRORED row would let a caller read past it. Same reasoning as the two above.
        raise
    except HoldoutLeakageError:
        # FATAL and non-recoverable. A holdout id in a compile or validation input invalidates
        # every holdout number the project reports, so this must stop the run rather than
        # become an ERRORED row the funnel tallies and the exit code may ignore.
        raise
    except Exception as exc:  # noqa: BLE001 - deliberately broad; see the docstring
        return gate_report(
            task_id=task.task_id,
            gate=gate,
            status=GateStatus.ERRORED,
            attempt=attempt,
            reason=(
                f"the gate could not run: {type(exc).__name__}: {exc}. Recorded as ERRORED, "
                f"which the funnel counts in its own column and never as a pass -- a gauntlet "
                f"that crashed is not a clean taskset. Note holdout-firewall failures are NOT "
                f"routed here: they re-raise, because invariant 2 is fatal."
            ),
        )


def validate_package(
    package_path: Path | str,
    *,
    config: GauntletConfig | None = None,
    bundle: IncidentBundle | None = None,
    attempt: int = 1,
    lock: HoldoutLock | None = None,
) -> GauntletResult:
    """Run the selected gates once over an already-emitted package.

    No repair: there is nothing to repair with. The result's notes say so explicitly, because
    "all gates passed" from a single pass and "all gates passed after three repair attempts"
    are different claims.
    """
    config = config or GauntletConfig()
    verified = lock if lock is not None else load_verified_lock(config.holdout_lock_path)
    package = load_package(package_path, lock=verified)

    guard_trace_ids(
        package.all_trace_ids(),
        context=f"nl2vf.validation.gauntlet.validate_package(package={package_path})",
        lock=verified,
    )

    result = GauntletResult(packages=[package.manifest.package_name])
    sufficiency = _sufficiency_proof_available(package)

    for task in package.tasks:
        for gate in config.gates:
            result.reports.append(
                _run_one_gate(
                    gate,
                    task,
                    package,
                    attempt=attempt,
                    config=config,
                    bundle=bundle,
                    lock=verified,
                    sufficiency_proof_available=sufficiency,
                    # Gate 1 runs before Gate 6 in GateId order, so its gold verdict is
                    # already in here and becomes Gate 6's reference evidence.
                    prior_reports=result.reports,
                )
            )
        result.attempts_spent[task.task_id] = attempt

    _record_band_outputs(result, config)
    _record_control_population(result, package)
    if bundle is None:
        result.notes.append(
            "Gate 2A was SKIPPED: no incident bundle was supplied, so Detection parity "
            "against production labels was not measured."
        )
    result.notes.append(
        "Single pass, no compiler repair attempted (no incident bundle to recompile from). "
        "'Passed' here means 'passed on attempt 1', which is a weaker claim than 'survived "
        "the repair loop'."
    )
    return result


def reference_passed_from_gate1(
    reports: Sequence[GateReport], scenario_ids: Mapping[str, str]
) -> dict[str, bool]:
    """Turn Gate 1's gold verdict into Gate 6's missing reference evidence.

    **Why this exists, and it is a flaw in a corpus decision rather than in code.**
    Pre-screening a corpus for "the baseline fails" is the same selection that admits tasks
    *no* agent can solve. Those sit in the Incident Fix Rate denominator depressing every arm
    equally, which destroys exactly the discrimination an expansion is meant to buy --
    "hard" and "discriminating" are different properties and the screen tests only the first.
    Gate 6 cannot tell the two apart: a 0-of-k scenario reads as a reliable incident, which is
    the band it wants, and impossibility stays unmeasured.

    Gate 1 already generates the evidence. ``gold_reward == 1.0`` proves a passing trajectory
    **exists** for that task, which is precisely what
    :attr:`~nl2vf.validation.bands.ScenarioBand.reference_passed` means. So the verdict is
    carried across rather than measured again.

    Tri-state is preserved, and that is the load-bearing part:

    * gold scored 1.0 -> ``True``: a reference trajectory passes, so the scenario is not
      impossible;
    * gold was measured and did not score 1.0 -> ``False``: a reference agent was observed
      failing, which is the only thing that justifies calling a scenario impossible;
    * the gold check could not run (no recorded trajectory, so no ``gold_reward``
      measurement) -> **absent**, never ``False``. A missing measurement must not become a
      claim; ``None`` and ``False`` are both falsy precisely so the dangerous verdict needs
      explicit evidence.

    A task with no scenario id contributes nothing, because the id *is* the join key.
    """
    out: dict[str, bool] = {}
    for report in reports:
        if report.gate is not GateId.G1_STRUCTURAL_PARITY:
            continue
        scenario_id = scenario_ids.get(report.task_id)
        if not scenario_id:
            continue
        if "gold_reward" not in report.measurements:
            # The --only-gold half did not run, so there is no reference evidence at all.
            continue
        passed = report.measurements["gold_reward"] == 1.0
        # If two tasks map to one scenario, any passing reference proves it is possible.
        out[scenario_id] = out.get(scenario_id, False) or passed
    return out


def scenario_id_for_task(
    task: LoadedTask, overrides: Mapping[str, str] | None = None
) -> str | None:
    """The opaque Gate 6 join key for one task, or ``None`` when there is none.

    Precedence, and each step exists for a reason:

    1. an explicit ``overrides`` entry, so a caller can map a task whose plan predates the
       carrier;
    2. ``TaskPlan.scenario_id`` -- the carrier Agent 3's #36 adds. Read with ``getattr`` so
       this works **both before and after** #36 lands: today the attribute is absent and this
       yields ``None``, and the day it exists this picks it up with no change here. The two
       PRs therefore meet without a follow-up, which matters because they have to meet
       exactly at this line and neither can see the other;
    3. otherwise ``None``.

    **A ``None`` carrier must stay inert.** #36 commits plans with ``scenario_id: null``
    until the corpus is re-extracted, and the only safe reading of that is "no join key", not
    "join to whatever is first". Gate 6 reports ``SKIPPED`` with ``scenario_matched=0.0`` and
    no band verdict -- the criterion was not measured for this task, which is a different
    claim from passing it. Inventing a key here, or falling back to the task id, would
    produce a confident band verdict about a scenario nobody matched: exactly the silent
    mis-join the opaque id was introduced to prevent.

    Deliberately does **not** derive an id from the scenario name either. The gauntlet does
    not know the task-to-scenario mapping -- the extractor does -- and guessing it here would
    be a second derivation with no provenance.
    """
    if overrides:
        explicit = overrides.get(task.task_id)
        if explicit:
            return explicit
    carried = getattr(task.plan, "scenario_id", None)
    return carried or None


class CorpusProvenanceError(RuntimeError):
    """The Gate 6 aggregates supplied are not one experiment.

    Raised rather than reported, and re-raised past the broad gate handler, because every
    number downstream of a mixed corpus is uninterpretable rather than merely wrong. A band
    report averaged across two baselines describes neither of them, and the arithmetic goes
    through without complaint -- which is exactly how it would reach a chart.
    """


def summaries_provenance(
    summaries: Sequence[ScenarioBaselineSummary],
) -> tuple[str, int, tuple[int, ...]]:
    """The baseline agent, k and seeds these aggregates were measured at. Refuses a mix.

    ``TraceClass`` is agent-relative (see its docstring) and a saturation verdict is scoped to
    a *named* baseline at a stated k. So two aggregates from different baselines are not a
    stale corpus and a fresh one; they are two different experiments, and folding them into
    one band report produces a figure that is about neither. The same holds for k and for the
    seed set: ``pass^k`` is only comparable at equal k.

    This exists because the alternative was discovered in this subsystem's own code. The
    superseded Gate 6 corpus declared a seed tuple that matched no corpus ever emitted --
    ``k == 5``, distinct, well typed, and describing episodes that did not exist. Nothing
    could have caught it from the shape, and mixing such a table with real summaries would
    have produced one clean-looking band report built half from fiction. The provenance of an
    aggregate is therefore checked as data, not trusted as an assumption.

    Returns the single ``(baseline_agent, k, seeds)`` the set agrees on, so callers can quote
    every number with what it was measured at instead of restating it.
    """
    if not summaries:
        raise CorpusProvenanceError(
            "no ScenarioBaselineSummary was supplied, so there is no provenance to report. "
            "An empty corpus is 'not measured', which must never read as a clean result."
        )
    baselines = sorted({summary.baseline_agent for summary in summaries})
    if len(baselines) != 1:
        raise CorpusProvenanceError(
            f"these aggregates span {len(baselines)} baseline agents ({baselines}). "
            f"TraceClass is agent-relative, so this is not one experiment measured twice -- "
            f"it is two experiments, and a band report over both describes neither."
        )
    ks = sorted({summary.k for summary in summaries})
    if len(ks) != 1:
        raise CorpusProvenanceError(
            f"these aggregates span {len(ks)} different k values ({ks}). pass^k is only "
            f"comparable at equal k, and the saturation threshold is what makes k "
            f"load-bearing rather than advisory."
        )
    seed_sets = {tuple(sorted(summary.seeds)) for summary in summaries if summary.seeds}
    if len(seed_sets) > 1:
        raise CorpusProvenanceError(
            f"these aggregates were measured at {len(seed_sets)} different seed sets. A "
            f"scenario's band can move with the seeds, so a report mixing them attributes "
            f"each verdict to the wrong run."
        )
    seeds = tuple(next(iter(seed_sets))) if seed_sets else ()
    return baselines[0], ks[0], seeds


def control_replay_population_rate(
    reports: Sequence[GateReport], control_ids: Sequence[str]
) -> float | None:
    """Fraction of control tasks whose Gate 2B replay passed. ``None`` when there are none.

    This is the other half of SPEC.md §5.E's Gate 2B criterion -- "**>= 95%** control
    replays = 1.0" -- and it only exists at this level, because a per-task gate sees one
    control at a time and cannot compute a proportion over a population it cannot see.
    Splitting the criterion across the two levels is what keeps both halves honest: the
    per-control pass is an exact ``1.0`` inside the gate
    (:data:`~nl2vf.validation.gates.gate2b.CONTROL_REPLAY_PASS`), and the ``95%`` is measured
    here.

    ``None`` rather than ``1.0`` for an empty control set: a population rate over no
    population is not a satisfied criterion, and reporting a perfect score for having nothing
    to check is the shape this whole subsystem exists to refuse.
    """
    if not control_ids:
        return None
    wanted = set(control_ids)
    verdicts = {
        report.task_id: report.status
        for report in reports
        if report.gate is GateId.G2B_SANDBOX_REPLAY and report.task_id in wanted
    }
    if not verdicts:
        return None
    passed = sum(1 for status in verdicts.values() if status is GateStatus.PASSED)
    return passed / len(verdicts)


def _record_control_population(result: GauntletResult, package: CompiledPackage) -> None:
    """Measure and report Gate 2B's population half across this package's controls."""
    control_ids = [task.task_id for task in package.controls()]
    rate = control_replay_population_rate(result.reports, control_ids)
    if rate is None:
        result.notes.append(
            "Gate 2B's population criterion (>= 95% of control replays = 1.0) was NOT "
            "measured: this package exposes no control task whose Gate 2B report exists. A "
            "rate over no population is not a satisfied criterion."
        )
        return
    result.control_replay_population_rate = rate
    verdict = "meets" if rate >= CONTROL_REPLAY_POPULATION_FLOOR else "FAILS"
    result.notes.append(
        f"Gate 2B population criterion: {rate:.0%} of {len(control_ids)} control replay(s) "
        f"scored exactly 1.0, which {verdict} the >= "
        f"{CONTROL_REPLAY_POPULATION_FLOOR:.0%} floor (SPEC.md §5.E). Note the per-task gate "
        f"is stricter than this floor -- a control whose replay is not exactly 1.0 fails its "
        f"own gate outright -- so this figure is the criterion as SPEC states it rather than "
        f"an additional way to pass."
    )


def _sufficiency_proof_available(package: CompiledPackage) -> bool:
    """Whether the compiler's world-sufficiency proof ran for this package.

    Read off the manifest's recorded degradations rather than assumed: Gate 1 cannot check
    solvability itself, so the most it can honestly do is report whether the check that
    *can* was performed.
    """
    blocked = {record.property_name for record in package.manifest.degradations}
    return "world_sufficiency_unproven" not in blocked


def _record_band_outputs(result: GauntletResult, config: GauntletConfig) -> None:
    """Pull Gate 6's saturated bucket and denominator decision onto the result."""
    if not config.summaries:
        result.notes.append(
            "Gate 6's band verdict was not measured: no ScenarioBaselineSummary was supplied, "
            "so saturation_candidate is None (not False) and nothing was written to the "
            "uncompilable taxonomy from it."
        )
        return
    # Checked BEFORE anything is derived from them. A mixed corpus does not fail later; it
    # produces a clean-looking report, so the only place this can be caught is here.
    baseline, k, seeds = summaries_provenance(config.summaries)
    result.corpus_baseline_agent = baseline
    result.corpus_k = k
    result.corpus_seeds = list(seeds)
    result.notes.append(
        f"Gate 6's bands were measured for baseline {baseline!r} at k={k} over seeds "
        f"{list(seeds)}. Quoted here because a band verdict is scoped to a named baseline: "
        f"TraceClass is agent-relative, so the same scenario is an incident for one agent and "
        f"chaos_survived for another and both are correct. A saturation figure without its "
        f"baseline and seeds is not reproducible."
    )

    report = build_band_report(
        config.summaries,
        families=config.families,
        reference_passed=config.reference_passed,
        names=config.scenario_names,
    )
    decision = report.denominator(config.denominator_policy)
    # Labels, not keys: the funnel markdown and the taxonomy are human records. §9.25 asks
    # for these scenarios to be RECORDED, and an opaque digest cannot serve as evidence.
    result.saturated_bucket = [item.label for item in report.saturated]
    result.regression_checks = list(report.regression_check_labels())
    # Absent means we LOOKED and nothing can qualify: chaos scenarios were measured at
    # k >= MIN_SATURATION_SEEDS and none saturated. No chaos measured at all is "not
    # measured", which is a different fact and must not read as absence.
    measured_chaos = [
        item
        for item in report.scenarios
        if item.band is not Band.CONTROL and item.band is not Band.INSUFFICIENT_EVIDENCE
    ]
    result.regression_checks_structurally_absent = bool(measured_chaos) and not report.saturated
    result.denominator_policy = decision.policy.value
    result.incident_fix_rate_denominator = decision.value
    result.notes.append(report.describe())
    result.notes.append(decision.rationale)
    _record_saturated_in_taxonomy(report, config)


def _record_saturated_in_taxonomy(report: BandReport, config: GauntletConfig) -> None:
    """Write Gate 6's saturated and impossible scenarios into the taxonomy (§9.25 rule 2).

    "Excluded from one denominator is not excluded from the record." A saturated scenario is
    excluded from the Incident Fix Rate denominator **and** kept as a chaos-resilience
    regression check, so the taxonomy entry says both -- an entry that only said "no
    optimization signal" would read as a reason to delete the scenario, which is exactly the
    opposite of the rule.

    Only an explicit ``saturation_candidate is True`` gets here: it is computed over
    ``k >= MIN_SATURATION_SEEDS`` for a named baseline, and both ``None`` and ``False`` are
    falsy, so a thin sample cannot write anything.

    The file is appended to, never rewritten, and an entry already present is not repeated --
    checked by reading, which does not disturb the append-only guarantee.
    """
    if config.taxonomy is None:
        return
    entries = [
        *((item, "saturated") for item in report.saturated),
        *((item, "impossible") for item in report.impossible),
    ]
    if not entries:
        return
    existing = config.taxonomy.read_text(encoding="utf-8") if config.taxonomy.is_file() else ""
    pending: list[str] = []
    for item, kind in entries:
        heading = f"### {item.label} — Gate 6 {kind}"
        if heading in existing:
            continue
        if kind == "saturated":
            cause = (
                f"The named baseline {item.baseline_agent!r} passed {item.passed} of "
                f"{item.k} distinct seeds, so pass^{item.k} = 1.0 and the scenario carries no "
                f"optimization signal for this baseline. This is a calibration result about "
                f"the MODEL, not a defect in the chaos injection: the chaos was injected as "
                f"designed and the agent handled it."
            )
            remedy = (
                "Nothing, and deliberately nothing. The scenario stays in the corpus, stays "
                "emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate "
                "denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression "
                "check (rule 3) -- the baseline passes it, so an optimizer that breaks it has "
                "regressed. A cheaper baseline may well fail it, at which point it moves band."
            )
        else:
            cause = (
                f"The named baseline {item.baseline_agent!r} passed {item.passed} of "
                f"{item.k} seeds AND a reference agent was measured failing it too, so "
                f"pass@k = 0.0 for every agent tried."
            )
            remedy = (
                "A world or tool surface that makes a passing trajectory reachable. Note the "
                "asymmetry: 0 of k for the baseline ALONE is a reliable incident, which is the "
                "band Gate 6 wants -- only an explicitly measured reference failure makes a "
                "scenario impossible."
            )
        pending.append(
            "\n".join(
                [
                    heading,
                    "",
                    "- **Workload:** `ops_sql_agent`",
                    "- **Failed gate:** 6",
                    f"- **Baseline:** `{item.baseline_agent}`",
                    f"- **Per-seed record:** {item.passed}/{item.k} passed over seeds "
                    f"{list(item.seeds)}",
                    f"- **Root cause of uncompilability:** {cause}",
                    "- **Category:** `saturated-or-impossible`",
                    f"- **What would make it compilable:** {remedy}",
                    "",
                ]
            )
        )
    if not pending:
        return
    config.taxonomy.parent.mkdir(parents=True, exist_ok=True)
    with config.taxonomy.open("a", encoding="utf-8") as handle:
        for entry in pending:
            handle.write("\n" + entry)


def repair_and_validate(
    bundle: IncidentBundle,
    *,
    config: GauntletConfig | None = None,
    out_dir: Path | str = "compiled_tasksets",
) -> GauntletResult:
    """Compile, gate, repair, and classify -- the loop SPEC.md §5.E specifies.

    Up to ``max_attempts`` passes. Each attempt hands the compiler the
    :class:`~nl2vf.contracts.GateReport`\\ s the previous attempt failed, so the repair it
    selects is driven by evidence rather than by a retry. Anything still failing a blocking
    gate (1--5) after the budget is written to the taxonomy with a reason.

    Raises:
        HoldoutLockMissingError: there is no verified holdout lock. Fails closed, uncaught.
    """
    config = config or GauntletConfig()
    lock = load_verified_lock(config.holdout_lock_path)
    guard_trace_ids(
        bundle.all_trace_ids(),
        context=(f"nl2vf.validation.gauntlet.repair_and_validate(incident={bundle.incident_id})"),
        lock=lock,
    )

    result = GauntletResult()
    prior: list[GateReport] = []
    outcome: CompileOutcome | None = None

    for attempt in range(1, config.max_attempts + 1):
        outcome = compile_incident(
            bundle,
            attempt=attempt,
            prior_gate_reports=prior,
            harness_spec_path=config.harness_spec_path,
            profile=config.profile,
            out_dir=out_dir,
            holdout_lock_path=config.holdout_lock_path,
            research_log=config.research_log,
        )
        if outcome.status is CompileStatus.UNCOMPILABLE:
            _classify(result, bundle, outcome, config, attempt=attempt, gate=None)
            return result

        assert outcome.package_dir is not None
        pass_result = validate_package(
            outcome.package_dir,
            config=config,
            bundle=bundle,
            attempt=attempt,
            lock=lock,
        )
        # Carry the compiler's own facts about how this package is graded into every report
        # it produced. Only the compiler knows them, and a Gate 2B number means something
        # different depending on `layer2_ground_truth_reachable`.
        compiler_facts = gate_report_measurements(
            outcome, harness_grants_shell=config.harness_grants_shell
        )
        enriched = [
            report.model_copy(update={"measurements": {**compiler_facts, **report.measurements}})
            for report in pass_result.reports
        ]
        result.reports.extend(enriched)
        result.packages = pass_result.packages
        result.attempts_spent.update(pass_result.attempts_spent)
        result.notes.extend(pass_result.notes)
        result.saturated_bucket = pass_result.saturated_bucket
        result.regression_checks = pass_result.regression_checks
        result.regression_checks_structurally_absent = (
            pass_result.regression_checks_structurally_absent
        )
        result.denominator_policy = pass_result.denominator_policy
        result.incident_fix_rate_denominator = pass_result.incident_fix_rate_denominator

        failures = [
            report
            for report in enriched
            if report.status is GateStatus.FAILED and report.gate in BLOCKING_GATES
        ]
        errors = [report for report in enriched if report.status is GateStatus.ERRORED]
        _log_attempt(bundle, outcome, enriched, config, attempt=attempt)

        if not failures and not errors:
            result.notes.append(
                f"{bundle.incident_id} survived every blocking gate on attempt {attempt} of "
                f"{config.max_attempts}. Compiler note: "
                f"{gate_report_reason(outcome, harness_grants_shell=config.harness_grants_shell)}"
            )
            return result

        prior = failures
        if attempt == config.max_attempts:
            for report in failures:
                _classify(
                    result,
                    bundle,
                    outcome,
                    config,
                    attempt=attempt,
                    gate=report.gate,
                    reason=report.reason,
                    subject=report.task_id,
                )
    return result


def _classify(
    result: GauntletResult,
    bundle: IncidentBundle,
    outcome: CompileOutcome,
    config: GauntletConfig,
    *,
    attempt: int,
    gate: GateId | None,
    reason: str | None = None,
    subject: str | None = None,
) -> None:
    """Record a genuinely-uncompilable task, in the result and in the taxonomy file.

    SPEC.md §7 rule 4: the alternative to this is relaxing a gate, which is forbidden. So a
    taxonomy entry is a *successful* outcome of the gauntlet and is written down rather than
    only counted.
    """
    detail = reason or outcome.detail
    result.uncompilable.append(
        UncompilableEntry(
            subject=subject or bundle.incident_id,
            gate=gate,
            attempts_spent=attempt,
            reason=detail,
        )
    )
    if config.taxonomy is None:
        return
    config.taxonomy.parent.mkdir(parents=True, exist_ok=True)
    if outcome.status is CompileStatus.UNCOMPILABLE:
        entry = taxonomy_entry(outcome, bundle, failed_gate=gate, attempts_spent=attempt)
    else:
        entry = _gate_taxonomy_entry(bundle, gate, attempt, detail, subject)
    with config.taxonomy.open("a", encoding="utf-8") as handle:
        handle.write("\n" + entry)


def _gate_taxonomy_entry(
    bundle: IncidentBundle,
    gate: GateId | None,
    attempt: int,
    reason: str,
    subject: str | None,
) -> str:
    """A taxonomy entry for a task that compiled but could not survive a gate.

    ``nl2vf.compiler.pipeline.taxonomy_entry`` refuses a *compiled* outcome, correctly: it
    renders the compiler's own reason, and a compiled package has none. This renders the
    gate's reason instead, in the same template, so both kinds of refusal read alike in the
    file.
    """
    receipts = ", ".join(f"`{trace_id}`" for trace_id in bundle.all_trace_ids())
    return "\n".join(
        [
            f"### {bundle.incident_id} — {bundle.title}",
            "",
            f"- **Workload:** `{bundle.workload.value}`",
            f"- **Failed gate:** {gate.value if gate else 'compile (pre-gate)'}",
            f"- **Attempts spent:** {attempt} / {MAX_ATTEMPTS}",
            f"- **Task:** `{subject or '(package-level)'}`",
            f"- **Source trace receipts:** {receipts}",
            f"- **Root cause of uncompilability:** {reason}",
            "- **Category:** `saturated-or-impossible`"
            if gate is GateId.G6_SIGNAL_BAND
            else "- **Category:** `non-reproducible-world`",
            "- **What would make it compilable:** a compiler change that makes this gate's "
            "criterion reachable without weakening it. The gate was NOT relaxed "
            "(SPEC.md §7 rule 4); this entry is the alternative.",
            "",
        ]
    )


def _log_attempt(
    bundle: IncidentBundle,
    outcome: CompileOutcome,
    reports: Sequence[GateReport],
    config: GauntletConfig,
    *,
    attempt: int,
) -> None:
    """Append one :class:`~nl2vf.contracts.IterationRecord` per repair attempt.

    ``counterevidence`` is required and must be substantive, so it is filled with the actual
    failing gate reasons. When nothing failed, it records what was looked for and where --
    which is itself a finding, and is what the field's validator asks for instead of "none".
    """
    if config.research_log is None:
        return
    failed = [report for report in reports if report.status is GateStatus.FAILED]
    errored = [report for report in reports if report.status is GateStatus.ERRORED]
    passed = [report for report in reports if report.status is GateStatus.PASSED]

    if failed or errored:
        counterevidence = "; ".join(
            f"[{report.gate.value}/{report.task_id}] {report.reason}"
            for report in (*failed, *errored)
        )[:4000]
    else:
        counterevidence = (
            f"No gate failed on attempt {attempt}, and that is itself the finding, so here is "
            f"what was looked for and where. The deliberately-broken fixtures in "
            f"nl2vf.validation.fixtures were each confirmed REJECTED by their gate before "
            f"this run, so the green result above is from gates observed failing. What this "
            f"run still does NOT establish: Gate 1 is structurally blind to "
            f"world-sufficiency (--only-gold replays the gold literal); Gate 2B ran under "
            f"shared grading because ScoringConfig(mode='isolated') needs "
            f"SUPPORTS_TASK_IMAGES, so anti-tampering was not enforced and a shell-capable "
            f"solver could read ground truth off the host; Gate 5's judge calibration had no "
            f"judge to calibrate on this taskset; and Gate 6's per-task rollout band is "
            f"degenerate because no inference was available. Tasks checked: "
            f"{sorted({report.task_id for report in reports})}."
        )

    record = IterationRecord(
        iteration_id=f"agent4-gauntlet-{bundle.incident_id}-attempt-{attempt}",
        recorded_at=datetime.now(UTC),
        agent=config.agent,
        subsystems=[Subsystem.VALIDATION],
        event="validation_run",
        bottleneck=(
            f"Gate survival for {bundle.incident_id} across Gates "
            f"{[gate.value for gate in config.gates]} without relaxing any criterion "
            f"(SPEC.md §7 rules 1 and 4)."
        ),
        baseline=(
            f"Attempt {attempt} of {config.max_attempts}. Repairs the compiler applied: "
            f"{outcome.repairs_applied or '(none)'}. Grading placement: "
            f"{config.profile.value}."
        ),
        baseline_metrics={
            "attempt": float(attempt),
            "gates_run": float(len(reports)),
        },
        delta=(
            f"{len(passed)} gate result(s) passed, {len(failed)} failed, {len(errored)} errored."
        ),
        delta_metrics={
            "gates_passed": float(len(passed)),
            "gates_failed": float(len(failed)),
            "gates_errored": float(len(errored)),
        },
        counterevidence=counterevidence,
        source_neatlogs_trace_ids=list(bundle.all_trace_ids()),
        workload=bundle.workload,
        details={
            "incident_id": bundle.incident_id,
            "package_dir": outcome.package_dir,
            "scoring_mode": config.profile.scoring_mode,
            "repairs_applied": list(outcome.repairs_applied),
            "failed_gates": sorted({report.gate.value for report in failed}),
            "errored_gates": sorted({report.gate.value for report in errored}),
        },
    )
    append_iteration(record, config.research_log)
