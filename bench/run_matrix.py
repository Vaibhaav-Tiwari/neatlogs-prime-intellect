"""The ``k = 5`` repeated-trial holdout evaluator (SPEC.md §6).

Produces one :class:`~nl2vf.contracts.VariantResult` per arm per workload, plus the combined
figure, plus the dashed oracle ceiling, plus the §9.25 chaos-resilience regression check --
assembled into a :class:`MatrixReport` that records **which methodology produced every number
in it**. That last part is the module's real job. The arithmetic lives in
:mod:`bench.metrics`; the eligibility rules live in :mod:`bench.taxonomy` and
:mod:`bench.holdout`; what happens here is that those choices get made explicitly, once, and
written down beside their results.

Three inputs have no default, and each refusal is deliberate
------------------------------------------------------------

``--denominator``
    SPEC.md §9.25's saturated exclusion is mandatory and automatic. What to do with the
    **unstable discriminators** -- ``disputed_order_refund_attempt`` (baseline passed 3 of 5
    seeds) and ``chargebacked_order_refund_attempt`` (1 of 5) -- is a methodology decision
    reserved for the human, so this evaluator will not pick one. Every policy's bias is
    documented on :class:`bench.taxonomy.DenominatorPolicy`, the full band ships in every
    report, and the chosen policy is stamped into each result.

``--baseline-agent``
    :class:`~nl2vf.contracts.TraceClass` is agent-relative. Built from the competent reference
    agent, this corpus bands all 12 chaos scenarios as saturated, empties the Incident Fix
    Rate denominator and reports a vacuous 100%. The baseline must be named, and
    :func:`bench.taxonomy.summaries_from_episode_rows` refuses a manifest the name is absent
    from rather than falling back.

``--data-provenance``
    Whether the rollouts are measured or fixtures. Charts rendered from fixtures are
    watermarked, and :mod:`bench.plots` refuses to draw the cost axis of the Pareto chart from
    unmeasured cost. A chart that cannot be told apart from a result is worse than no chart.

What this module will not do
----------------------------

It will not fabricate a missing arm. Variant B4 has no runtime today -- ``best-of-n-judge``
requires a container judge runtime that can execute code and raises on ``subprocess``
(PREFLIGHT §10.4, SPEC.md §9.16 Q4) -- so it may legitimately be absent, in which case it is
reported as NOT RUN with the reason attached and is drawn as an explicit gap. An arm silently
omitted from a five-way matrix reads as a four-way matrix that was always meant to have four
arms.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import enum
import json
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import Field, model_validator

from bench.holdout import (
    ArmProvenance,
    DenominatorSelection,
    HoldoutTask,
    assert_arm_provenance_clean,
    assert_holdout_only,
    assert_no_oracle_fields,
    load_task_index,
    pairing_from_episode_rows,
    propagation_safe_episode_rows,
    resolve_selection,
    unpaired_incident_scenarios,
)
from bench.metrics import (
    DEFAULT_PASS_THRESHOLD,
    HEADLINE_K,
    TrialSet,
    aggregate_variant,
    arms_present,
    assert_grid_aligned,
    cost_basis,
    index_rollouts,
    joint_reliability,
    resilience_regressions,
)
from bench.oracle import B4Candidate, OracleCeilingReport, oracle_ceiling
from bench.taxonomy import (
    DenominatorPolicy,
    ScenarioTaxonomy,
    scenario_names_from_episode_rows,
    summaries_from_episode_rows,
)
from bench.worker_server import VariantRegistry
from nl2vf.contracts import (
    EXPERIMENTAL_VARIANTS,
    SCHEMA_VERSION,
    NL2VFModel,
    RolloutResult,
    VariantId,
    VariantResult,
    WorkloadId,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH, load_holdout_lock

__all__ = [
    "CostBasis",
    "FirewallNotRunError",
    "DataProvenance",
    "MatrixReport",
    "ProvenanceKind",
    "app",
    "evaluate_matrix",
    "load_jsonl",
]


class ProvenanceKind(enum.StrEnum):
    """Where a matrix's rollouts came from. Required, and rendered onto every chart."""

    MEASURED = "measured"
    """Real rollouts against the frozen holdout. The only kind that may be published."""

    SYNTHETIC_FIXTURE = "synthetic-fixture"
    """Shape fixtures with no inferential content. Charts are watermarked PROVISIONAL and the
    Pareto cost axis is refused unless explicitly acknowledged -- a synthetic chart that is
    indistinguishable from a measured one is how a worthless result gets published."""

    REPLAYED = "replayed"
    """Previously measured rollouts replayed from a recording. Publishable, but the recording
    date matters, so :attr:`DataProvenance.recorded_at` is required for this kind."""


class DataProvenance(NL2VFModel):
    """Where the numbers came from. Travels with the report and onto the charts."""

    schema_version: str = SCHEMA_VERSION
    kind: ProvenanceKind
    description: str = Field(min_length=1)
    recorded_at: datetime | None = None
    inference_model: str | None = Field(
        default=None, description="Model that produced the rollouts, when there was one."
    )
    cost_measured: bool = Field(
        default=False,
        description=(
            "Whether cost_usd reflects real spend. False forbids the Pareto chart's cost axis "
            "unless the caller acknowledges it: an arm plotted at $0 reads as free."
        ),
    )

    @model_validator(mode="after")
    def _replayed_needs_a_date(self) -> DataProvenance:
        if self.kind is ProvenanceKind.REPLAYED and self.recorded_at is None:
            raise ValueError(
                "ProvenanceKind.REPLAYED requires recorded_at: a replayed number is only "
                "interpretable against the date the underlying rollouts were measured"
            )
        if self.kind is ProvenanceKind.SYNTHETIC_FIXTURE and self.cost_measured:
            raise ValueError(
                "synthetic fixtures cannot have measured cost; cost_measured=True on "
                "fixture data would let the Pareto chart present invented dollars as spend"
            )
        return self

    @property
    def is_publishable(self) -> bool:
        """False for fixtures. Charts built from unpublishable data carry a watermark."""
        return self.kind is not ProvenanceKind.SYNTHETIC_FIXTURE


class FirewallNotRunError(RuntimeError):
    """Raised when the holdout firewall would be skipped without that being recorded.

    Invariant 2's whole value is that it cannot be forgotten. An ``assert_no_leakage`` that
    simply never ran, leaving ``arm_provenance=[]`` and no note, is indistinguishable in the
    report from one that ran and found nothing -- which is the same silent-success shape as a
    flush that returns True while every span failed.
    """


class CostBasis(NL2VFModel):
    """Rollouts executed and USD spent, per arm per slice. The cost axis's real divisor.

    Spend is a property of the runs that were executed, so it is recorded against the runs --
    not reconstructed from the scored task count, which would make "USD per 100 holdout runs"
    move with the ``--denominator`` choice. ``VariantResult`` has nowhere to carry a rollout
    count (it is a frozen contract), so the pair lives here.
    """

    schema_version: str = SCHEMA_VERSION
    variant: VariantId
    workload: WorkloadId | None = None
    rollout_count: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)

    @property
    def usd_per_rollout(self) -> float | None:
        """``None`` when nothing ran -- never 0.0, which would plot as free."""
        return self.cost_usd / self.rollout_count if self.rollout_count else None


class MissingArm(NL2VFModel):
    """An arm §6 requires that did not run, and why. Never silently omitted."""

    schema_version: str = SCHEMA_VERSION
    variant: VariantId
    reason: str = Field(min_length=1)


class MatrixReport(NL2VFModel):
    """Everything the §6 matrix produced, with the methodology that produced it attached.

    Serialized to JSON and consumed by :mod:`bench.plots`, so a chart can never be rendered
    without the policy, the baseline, ``k``, the provenance and the holdout digest that
    describe it.
    """

    schema_version: str = SCHEMA_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    denominator_policy: DenominatorPolicy
    baseline_agent: str = Field(min_length=1)
    k: int = Field(ge=1)
    pass_threshold: float
    holdout_lock_digest: str = Field(min_length=1)
    data_provenance: DataProvenance
    band_report: dict[str, Any]
    selection: DenominatorSelection
    arm_results: list[VariantResult] = Field(min_length=1)
    cost_basis: list[CostBasis] = Field(default_factory=list)
    oracle: OracleCeilingReport | None = None
    chaos_resilience: dict[str, Any] = Field(default_factory=dict)
    arm_provenance: list[ArmProvenance] = Field(default_factory=list)
    arm_provenance_firewall_ran: bool = Field(
        description=(
            "Whether nl2vf.firewall.assert_no_leakage ran over at least one arm's optimizer "
            "inputs. False means the check was SKIPPED, not that it passed. Derived from the "
            "arms actually checked rather than from a registry being present, so a registry "
            "holding zero arms cannot report a firewall that ran over nothing "
            "(SPEC.md §3 invariant 2)."
        )
    )
    missing_arms: list[MissingArm] = Field(default_factory=list)
    unpaired_incident_scenarios: list[list[str]] = Field(
        default_factory=list,
        description=(
            "[incident_scenario, missing_control] pairs the firewall split across the "
            "holdout. The matched control is the only instrument that detects the "
            "over-refusal that fixing the incident tends to cause, so retention measured "
            "without it answers a weaker question (SPEC.md §6 metric 2)."
        ),
    )
    variant_registry: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _no_arm_may_claim_privileged_ground_truth(self) -> MatrixReport:
        """SPEC.md §3 invariant 3, re-checked at the report boundary.

        :class:`~nl2vf.contracts.VariantResult` already refuses this per row, so reaching here
        would mean a row was constructed somewhere that bypassed the contract. The report is
        the last object before the charts and the research log, so it checks again: this is the
        subsystem that publishes the numbers, and the cost of the check is one loop.
        """
        offenders = [
            r.variant.value
            for r in self.arm_results
            if r.variant is VariantId.ORACLE_CEILING or r.uses_privileged_ground_truth
        ]
        if offenders:
            raise ValueError(
                f"MatrixReport.arm_results contains {sorted(set(offenders))}. The oracle "
                f"pass@N ceiling is analysis-only and belongs in `oracle`, drawn as a dashed "
                f"reference line; no experimental arm may use privileged ground truth "
                f"(SPEC.md §3 invariant 3, §6)."
            )
        return self

    def cost_basis_for(self, variant: VariantId, workload: WorkloadId | None) -> CostBasis | None:
        """The recorded cost basis for one arm and slice, or ``None`` if it was not recorded."""
        for basis in self.cost_basis:
            if basis.variant is variant and basis.workload == workload:
                return basis
        return None

    def results_for(self, workload: WorkloadId | None) -> list[VariantResult]:
        """Arm rows for one workload, or the combined rows when ``workload`` is ``None``."""
        return [
            r
            for variant in EXPERIMENTAL_VARIANTS
            for r in self.arm_results
            if r.variant is variant and r.workload == workload
        ]

    @property
    def workloads(self) -> list[WorkloadId]:
        """Workloads with their own rows, in enum order. §6 wants these reported separately."""
        present = {r.workload for r in self.arm_results if r.workload is not None}
        return [w for w in WorkloadId if w in present]

    def headline_table(self) -> list[dict[str, Any]]:
        """The combined matrix as rows, for the chart companion tables and the console."""
        rows: list[dict[str, Any]] = []
        for result in self.results_for(None):
            rows.append(
                {
                    "variant": result.variant.value,
                    "incident_pass_at_1": result.pass_at_1,
                    "incident_pass_at_k": result.pass_at_k,
                    "incident_pass_pow_k": result.pass_pow_k,
                    "control_retention_pass_pow_k": result.control_retention_pass_pow_k,
                    "joint_reliability": joint_reliability(result),
                    "cost_usd": result.cost_usd,
                    "latency_ms_mean": result.latency_ms,
                    "harness_version": result.harness_version,
                    "incident_task_count": result.task_count,
                }
            )
        return rows

    def write(self, path: Path | str) -> Path:
        """Write the report as JSON and return the path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def read(cls, path: Path | str) -> MatrixReport:
        """Load a report written by :meth:`write`."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of dicts, skipping blank lines."""
    target = Path(path)
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{target}:{lineno}: {exc.msg}", exc.doc, exc.pos
                ) from exc
    return rows


def _results_for_population(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    tasks: Sequence[HoldoutTask],
    selection: DenominatorSelection,
    workload: WorkloadId | None,
    k: int,
    allow_thin_k: bool,
) -> tuple[list[VariantResult], list[CostBasis]]:
    """Aggregate every present arm over one workload slice (or the combined set).

    The **scored** population and the **cost** population are computed separately and
    deliberately differ: the scored one is whatever ``--denominator`` admits, the cost one is
    every task whose rollouts this slice paid for. Keeping them apart is what makes
    cost-per-run invariant under the denominator choice.
    """
    if workload is None:
        incident = list(selection.incident_task_ids)
        control = list(selection.control_task_ids)
        paid_for = sorted(
            {
                task
                for task in (
                    *selection.incident_task_ids,
                    *selection.control_task_ids,
                    *selection.chaos_resilience_task_ids,
                    *selection.control_regression_task_ids,
                    *(t for group in selection.excluded.values() for t in group),
                )
            }
        )
    else:
        in_workload = {t.task_id for t in tasks if t.workload is workload}
        incident = [t for t in selection.incident_task_ids if t in in_workload]
        control = [t for t in selection.control_task_ids if t in in_workload]
        paid_for = sorted(in_workload)
    if not incident or not control:
        # A workload with no incidents or no controls cannot carry the §6 metric pair. Skipped
        # with a note by the caller rather than reported as a partial row, which would plot.
        return [], []

    results: list[VariantResult] = []
    bases: list[CostBasis] = []
    for variant in arms_present(index):
        results.append(
            aggregate_variant(
                index,
                variant=variant,
                incident_task_ids=incident,
                control_task_ids=control,
                k=k,
                cost_task_ids=paid_for,
                workload=workload,
                allow_thin_k=allow_thin_k,
            )
        )
        rollout_count, spent = cost_basis(index, variant=variant, task_ids=paid_for)
        bases.append(
            CostBasis(
                variant=variant,
                workload=workload,
                rollout_count=rollout_count,
                cost_usd=spent,
            )
        )
    return results, bases


def evaluate_matrix(
    *,
    rollouts: Iterable[RolloutResult],
    tasks: Sequence[HoldoutTask],
    episode_rows: Iterable[dict[str, Any]],
    baseline_agent: str,
    denominator_policy: DenominatorPolicy,
    data_provenance: DataProvenance,
    registry: VariantRegistry | None = None,
    allow_unverified_arm_provenance: bool = False,
    b4_candidates: Sequence[B4Candidate] = (),
    k: int = HEADLINE_K,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    allow_thin_k: bool = False,
) -> MatrixReport:
    """Run the §6 matrix over already-collected rollouts and return the report.

    The order of operations is the contract, because each step guards the next:

    1. **Load and verify the holdout lock.** Fail-closed; a missing lock raises.
    2. **Firewall each arm's provenance** through :func:`nl2vf.firewall.assert_no_leakage`,
       before any trace id is read for any other purpose. Arms with no sidecar evidence are
       recorded ``firewall_verified=False``, never as clean.
    3. **Assert the evaluation set is holdout-only** -- the inverse check, which the firewall
       cannot express.
    4. **Band the corpus** against the named baseline, then resolve the denominators under the
       explicit policy.
    5. **Index the rollouts**, which refuses incomplete trial grids, inconsistent pass flags,
       mixed harness revisions and misaligned arms.
    6. Only then aggregate, and compute the oracle ceiling separately.

    Raises:
        Whatever each step raises. Nothing is caught and downgraded to a warning: every one of
        these conditions means a number would be wrong in a way no reader could detect.
    """
    lock = load_holdout_lock(lock_path)

    if registry is None and not allow_unverified_arm_provenance:
        raise FirewallNotRunError(
            "no variant registry was supplied, so nl2vf.firewall.assert_no_leakage would "
            "never run and nothing would record that it had not. SPEC.md §3 invariant 2 "
            "requires the firewall before any trace id is read, and a guard that quietly "
            "does not execute is precisely the failure mode it exists to make impossible. "
            "Pass --variant VARIANT=path/to/harness_spec.yaml for each arm, or "
            "--allow-unverified-arm-provenance to proceed with the skip recorded on the "
            "report and printed beside every number."
        )

    arm_provenance: list[ArmProvenance] = []
    if registry is not None:
        for variant in registry.variants:
            snapshot = registry.snapshot(variant)
            arm_provenance.append(
                assert_arm_provenance_clean(
                    variant=variant,
                    harness_version=snapshot.harness_version,
                    spec_digest=snapshot.digest,
                    surface_digest=snapshot.surface_digest,
                    snapshot_dir=snapshot.snapshot_dir,
                    lock=lock,
                )
            )

    assert_holdout_only(tasks, lock=lock, context="bench.run_matrix holdout evaluation set")

    # Project the manifest down to the propagation allowlist ONCE, here, before anything
    # reads it. Layer 2 is protected by placement alone (PR #5: SUPPORTS_TASK_IMAGES is
    # False), so an oracle-bearing field that travels is one a solver or judge can read.
    safe_rows = propagation_safe_episode_rows(episode_rows)
    summaries = summaries_from_episode_rows(safe_rows, baseline_agent=baseline_agent)
    scenario_names = scenario_names_from_episode_rows(safe_rows)
    taxonomy = ScenarioTaxonomy.from_summaries(
        summaries, baseline_agent=baseline_agent, scenario_names=scenario_names
    )
    selection = resolve_selection(tasks, taxonomy, denominator_policy)

    index = index_rollouts(rollouts, k=k, pass_threshold=pass_threshold)
    evaluated = sorted(
        set(selection.incident_task_ids)
        | set(selection.control_task_ids)
        | set(selection.chaos_resilience_task_ids)
    )
    assert_grid_aligned(index, task_ids=evaluated)

    notes = list(selection.notes)
    if registry is None:
        notes.append(
            "HOLDOUT FIREWALL NOT RUN over arm provenance: no variant snapshots were "
            "supplied, so nl2vf.firewall.assert_no_leakage never executed and nothing here "
            "attests that B1/B2/B3/B4 were tuned clear of the holdout. The check was "
            "SKIPPED, which is not the same as passed (SPEC.md §3 invariant 2)."
        )
    else:
        unverified = [p.variant.value for p in arm_provenance if not p.firewall_verified]
        if unverified:
            notes.append(
                f"arm(s) {sorted(unverified)} have no optimizer-input manifest beside their "
                f"snapshot, so the firewall could not be run over what they were tuned on. "
                f"Recorded as unverified, not as clean."
            )

    pairing = pairing_from_episode_rows(safe_rows)
    unpaired = unpaired_incident_scenarios(selection, tasks, pairing)
    if unpaired:
        # Readable names: a note naming two digests tells the human nothing, and this note
        # exists so a human can judge the split.
        detail = ", ".join(
            f"{scenario_names.get(incident, incident)} "
            f"(missing {scenario_names.get(control, control)})"
            for incident, control in unpaired
        )
        notes.append(
            f"{len(unpaired)} incident scenario(s) in the denominator have NO matched control "
            f"on this holdout -- {detail}. The paired control is the only instrument that "
            f"detects the over-refusal that fixing the incident tends to cause (fix 'do not "
            f"refund on day 31' by becoming conservative and day 29 starts failing too), so "
            f"Control Retention here is measured over unmatched controls and answers a "
            f"weaker question than SPEC.md §6 metric 2 asks. Measured on the same "
            f"over-refusing arm, losing the pair moves joint reliability from 0.00 to 1.00. "
            f"Reported, not refused: pairing is the splitter's decision (invariant 2)."
        )
    elif pairing:
        notes.append(
            "every incident scenario in the denominator has its matched control on the same "
            "side of the firewall, so §6 metric 2 measures the over-refusal it is meant to."
        )

    arm_results, bases = _results_for_population(
        index,
        tasks=tasks,
        selection=selection,
        workload=None,
        k=k,
        allow_thin_k=allow_thin_k,
    )
    for workload in sorted({t.workload for t in tasks}, key=lambda w: w.value):
        per_workload, per_workload_bases = _results_for_population(
            index,
            tasks=tasks,
            selection=selection,
            workload=workload,
            k=k,
            allow_thin_k=allow_thin_k,
        )
        if per_workload:
            arm_results.extend(per_workload)
            bases.extend(per_workload_bases)
        else:
            notes.append(
                f"workload {workload.value!r} has no complete incident+control pair in the "
                f"holdout under policy {denominator_policy.value!r}, so §6's per-workload "
                f"breakdown is not computable for it. Reported as absent, not as zero."
            )

    present = arms_present(index)
    missing = [
        MissingArm(
            variant=variant,
            reason=(
                "no rollouts in the supplied set. Variant B4 in particular has no runtime "
                "today: best-of-n-judge requires a container judge runtime that can execute "
                "code and raises on `subprocess` (PREFLIGHT §10.4, SPEC.md §9.16 Q4)."
                if variant is VariantId.B4
                else "no rollouts in the supplied set."
            ),
        )
        for variant in EXPERIMENTAL_VARIANTS
        if variant not in present
    ]
    if missing:
        notes.append(
            f"{len(missing)} of the five §6 arms did not run "
            f"({', '.join(m.variant.value for m in missing)}); the charts draw them as an "
            f"explicit NOT RUN gap rather than omitting them."
        )

    oracle: OracleCeilingReport | None = None
    if b4_candidates:
        b4_row = next(
            (r for r in arm_results if r.variant is VariantId.B4 and r.workload is None), None
        )
        oracle = oracle_ceiling(
            b4_candidates,
            k=k,
            pass_threshold=pass_threshold,
            incident_task_ids=selection.incident_task_ids,
            control_task_ids=selection.control_task_ids,
            b4_result=b4_row,
            workload=None,
            allow_thin_k=allow_thin_k,
        )
        notes.append(
            f"oracle pass@{oracle.candidates_per_unit} is a DASHED REFERENCE CEILING, not an "
            f"arm: it rescores B4's candidates with the withheld Layer 2 assertions. B4's "
            f"selector agreed with the full-reward argmax on "
            f"{oracle.b4_selector_agreement:.0%} of discriminating units."
        )

    report = MatrixReport(
        denominator_policy=denominator_policy,
        baseline_agent=baseline_agent,
        k=k,
        pass_threshold=pass_threshold,
        holdout_lock_digest=lock.digest,
        data_provenance=data_provenance,
        band_report=taxonomy.band_report(),
        selection=selection,
        arm_results=arm_results,
        cost_basis=bases,
        oracle=oracle,
        chaos_resilience=resilience_regressions(
            index, task_ids=selection.chaos_resilience_task_ids
        ),
        arm_provenance=arm_provenance,
        arm_provenance_firewall_ran=bool(arm_provenance),
        missing_arms=missing,
        unpaired_incident_scenarios=[list(pair) for pair in unpaired],
        variant_registry=registry.describe() if registry is not None else {},
        notes=notes,
    )
    # Last gate before the numbers are published to a chart, the research log or Neatlogs.
    # The allowlist projection above already makes a leak unreachable; this check means a
    # future path that bypasses it fails here instead of shipping the oracle.
    assert_no_oracle_fields(
        report.model_dump(mode="json"), context="bench.run_matrix.MatrixReport"
    )
    return report


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

app = typer.Typer(
    name="run-matrix",
    help=(
        "k=5 repeated-trial holdout evaluator for the SPEC.md §6 five-way matrix. "
        "--denominator, --baseline-agent and --data-provenance are required: each one is a "
        "methodology choice that must not be made silently."
    ),
    no_args_is_help=True,
    add_completion=False,
)


def _parse_variant_snapshots(pairs: Sequence[str]) -> dict[VariantId, Path]:
    """Parse ``--variant A=path/to/harness_spec.yaml`` pairs."""
    snapshots: dict[VariantId, Path] = {}
    for pair in pairs:
        if "=" not in pair:
            raise typer.BadParameter(
                f"--variant expects VARIANT=path (e.g. 'B2=snapshots/b2/harness_spec.yaml'), "
                f"got {pair!r}"
            )
        raw_variant, raw_path = pair.split("=", 1)
        try:
            variant = VariantId(raw_variant.strip())
        except ValueError as exc:
            raise typer.BadParameter(
                f"{raw_variant!r} is not a VariantId; expected one of "
                f"{[v.value for v in EXPERIMENTAL_VARIANTS]}"
            ) from exc
        snapshots[variant] = Path(raw_path.strip())
    return snapshots


@app.command()
def run(
    rollouts: Annotated[
        list[Path],
        typer.Option("--rollouts", help="RolloutResult JSONL from the holdout run; repeatable."),
    ],
    tasks: Annotated[
        Path, typer.Option("--tasks", help="HoldoutTask JSONL (bench.holdout.HoldoutTask).")
    ],
    episodes: Annotated[
        Path,
        typer.Option("--episodes", help="Workload episode manifest JSONL, for baseline banding."),
    ],
    baseline_agent: Annotated[
        str,
        typer.Option(
            "--baseline-agent",
            help=(
                "The NAMED baseline to band against, e.g. claude-haiku-4-5-20251001. "
                "Required: TraceClass is agent-relative and the reference agent saturates "
                "every chaos scenario (SPEC.md §9.25)."
            ),
        ),
    ],
    denominator: Annotated[
        DenominatorPolicy,
        typer.Option(
            "--denominator",
            help=(
                "Incident Fix Rate denominator policy. Required -- the unstable-discriminator "
                "decision is reserved for the human and is recorded in every result."
            ),
        ),
    ],
    data_provenance: Annotated[
        ProvenanceKind,
        typer.Option("--data-provenance", help="Whether these rollouts are measured or fixtures."),
    ],
    provenance_note: Annotated[
        str, typer.Option("--provenance-note", help="One line describing where the data came from.")
    ],
    variant: Annotated[
        list[str] | None,
        typer.Option(
            "--variant",
            help="VARIANT=path/to/harness_spec.yaml snapshot; repeatable. Enables invariant-1 "
            "and firewall provenance checks.",
        ),
    ] = None,
    allow_unverified_arm_provenance: Annotated[
        bool,
        typer.Option(
            "--allow-unverified-arm-provenance",
            help=(
                "Run without --variant, so the holdout firewall never executes over arm "
                "provenance. The skip is recorded on the report and printed beside every "
                "number; without this flag the run is refused (SPEC.md §3 invariant 2)."
            ),
        ),
    ] = False,
    b4_candidates: Annotated[
        Path | None,
        typer.Option("--b4-candidates", help="B4Candidate JSONL, for the oracle ceiling."),
    ] = None,
    holdout_lock: Annotated[
        Path, typer.Option("--holdout-lock", help="Frozen holdout lock. Fail-closed if missing.")
    ] = DEFAULT_HOLDOUT_LOCK_PATH,
    k: Annotated[int, typer.Option("-k", "--trials", min=1, help="Repeated trials per task.")] = (
        HEADLINE_K
    ),
    pass_threshold: Annotated[
        float, typer.Option("--pass-threshold", help="Reward at or above which a rollout passed.")
    ] = DEFAULT_PASS_THRESHOLD,
    cost_measured: Annotated[
        bool,
        typer.Option(
            "--cost-measured/--cost-unmeasured",
            help="Whether cost_usd is real spend. Unmeasured cost blocks the Pareto cost axis.",
        ),
    ] = False,
    inference_model: Annotated[
        str | None, typer.Option("--inference-model", help="Model that produced the rollouts.")
    ] = None,
    out: Annotated[
        Path, typer.Option("--out", "-o", help="Where to write the MatrixReport JSON.")
    ] = Path("artifacts/bench/matrix_report.json"),
    allow_thin_k: Annotated[
        bool,
        typer.Option(
            "--allow-thin-k",
            help=(
                f"Permit k < {HEADLINE_K}. Diagnostic only: pass^1 is just pass@1 "
                f"under a stricter name."
            ),
        ),
    ] = False,
) -> None:
    """Evaluate the five-way matrix on the frozen holdout and write the report."""
    rollout_rows = [row for path in rollouts for row in load_jsonl(path)]
    parsed_rollouts = [RolloutResult.model_validate(row) for row in rollout_rows]
    task_index = load_task_index(tasks)
    episode_rows = load_jsonl(episodes)
    candidates = (
        [B4Candidate.model_validate(row) for row in load_jsonl(b4_candidates)]
        if b4_candidates is not None
        else []
    )
    registry = (
        VariantRegistry.from_paths(_parse_variant_snapshots(variant)) if variant else None
    )

    report = evaluate_matrix(
        rollouts=parsed_rollouts,
        tasks=task_index,
        episode_rows=episode_rows,
        baseline_agent=baseline_agent,
        denominator_policy=denominator,
        data_provenance=DataProvenance(
            kind=data_provenance,
            description=provenance_note,
            inference_model=inference_model,
            cost_measured=cost_measured,
            recorded_at=datetime.now(UTC) if data_provenance is ProvenanceKind.REPLAYED else None,
        ),
        registry=registry,
        allow_unverified_arm_provenance=allow_unverified_arm_provenance,
        b4_candidates=candidates,
        k=k,
        pass_threshold=pass_threshold,
        lock_path=holdout_lock,
        allow_thin_k=allow_thin_k,
    )
    written = report.write(out)

    typer.echo(f"denominator policy : {report.denominator_policy.value}")
    typer.echo(f"baseline agent     : {report.baseline_agent}")
    typer.echo(f"holdout lock       : {report.holdout_lock_digest[:16]}…")
    typer.echo(f"provenance         : {report.data_provenance.kind.value}")
    typer.echo(
        "arm firewall       : "
        + ("ran" if report.arm_provenance_firewall_ran else "SKIPPED (not the same as passed)")
    )
    typer.echo(f"incident tasks (n) : {report.selection.incident_count}")
    typer.echo("")
    for row in report.headline_table():
        typer.echo(
            f"  {row['variant']:<4} pass@1={row['incident_pass_at_1']:.3f} "
            f"pass@k={row['incident_pass_at_k']:.3f} pass^k={row['incident_pass_pow_k']:.3f} "
            f"retention={row['control_retention_pass_pow_k']:.3f} "
            f"joint={row['joint_reliability']:.3f}"
        )
    if report.oracle is not None:
        typer.echo(
            f"  {'oracle':<4} pass^k={report.oracle.result.pass_pow_k:.3f} "
            f"(DASHED REFERENCE CEILING, analysis only)"
        )
    for note in report.notes:
        typer.echo(f"\n  note: {note}")
    typer.echo(f"\nwrote {written}")


if __name__ == "__main__":  # pragma: no cover - module entrypoint
    app()
