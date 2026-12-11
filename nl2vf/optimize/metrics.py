"""Scoring rollouts: Incident Fix Rate, Control Retention, and the §6 pass-rate triple.

One module, so every arm computes its headline numbers the same way. Three decisions in here
are worth stating out loud, because each of them is a way a result could be overstated:

**The split is recorded, never defaulted.** ``VariantResult.split`` defaults to
:attr:`~nl2vf.contracts.SplitName.HOLDOUT`, and everything this subsystem measures is on the
**compile** split -- optimizers train there and the holdout is evaluation-only (SPEC.md §3
invariant 2). :func:`variant_result` therefore takes ``split`` as a required keyword and
writes it through, so a compile-split number can never be read as a holdout result by
omission.

**Saturated scenarios are reported, not removed.** A chaos scenario the baseline already
passes on all k seeds yields no optimization signal
(``ScenarioBaselineSummary.saturation_candidate``), and dropping those from the Incident Fix
Rate denominator would raise every arm's score. SPEC.md §9.25 proposes exactly that exclusion
and is **an open pull request, not a decision**, so :func:`score_candidate` keeps every chaos
task in the denominator and reports the saturated set alongside. Choosing the generous
denominator while the question is open is the direction that cannot flatter the method.

**``pass@1`` is the per-trial rate, not the first trial.** Taking trial 0 would make the
number depend on an arbitrary ordering; the mean over trials is what ``pass@1`` means and it
keeps the contract's ``pass^k <= pass@1 <= pass@k`` ordering true by construction.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    RolloutResult,
    ScenarioBaselineSummary,
    SplitName,
    VariantId,
    VariantResult,
    WorkloadId,
    scenario_id_violation,
)
from nl2vf.optimize.backends.base import Rollout, RolloutBatch

__all__ = [
    "CandidateScore",
    "rollout_results",
    "scenario_summaries",
    "score_candidate",
    "variant_result",
]


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _per_task(rollouts: Sequence[Rollout]) -> dict[str, list[Rollout]]:
    grouped: dict[str, list[Rollout]] = {}
    for rollout in rollouts:
        grouped.setdefault(rollout.task.task_id, []).append(rollout)
    return grouped


@dataclass(frozen=True, slots=True)
class PassRates:
    """The §6 pass-rate triple over a set of tasks, each run ``k`` times."""

    tasks: int
    k: int
    pass_at_1: float
    """Mean fraction of trials that passed: the probability a single sample passes."""

    pass_at_k: float
    """Fraction of tasks where at least one of k trials passed."""

    pass_pow_k: float
    """Strict: fraction of tasks where all k trials passed."""

    @classmethod
    def over(cls, rollouts: Sequence[Rollout]) -> PassRates:
        grouped = _per_task(rollouts)
        if not grouped:
            return cls(tasks=0, k=0, pass_at_1=0.0, pass_at_k=0.0, pass_pow_k=0.0)
        k = max(len(trials) for trials in grouped.values())
        per_task_rate = [
            _rate(sum(1 for r in trials if r.passed), len(trials)) for trials in grouped.values()
        ]
        any_passed = sum(1 for trials in grouped.values() if any(r.passed for r in trials))
        all_passed = sum(1 for trials in grouped.values() if all(r.passed for r in trials))
        return cls(
            tasks=len(grouped),
            k=k,
            pass_at_1=sum(per_task_rate) / len(per_task_rate),
            pass_at_k=_rate(any_passed, len(grouped)),
            pass_pow_k=_rate(all_passed, len(grouped)),
        )


@dataclass(frozen=True, slots=True)
class CandidateScore:
    """One candidate harness's score on one task set. What the optimizers compare.

    Two axes, kept separate on purpose, because SPEC.md §5.F.3's acceptance rule is a joint
    one: a candidate goes onto the Pareto frontier only if Incident Fix Rate rises **without**
    regressing Control Retention. Collapsing them into a single scalar is how an optimizer
    learns to over-refuse -- refusing everything maximizes "no incident reproduced" while
    quietly destroying healthy traffic, and the paired controls exist to make that visible.
    """

    candidate_id: str
    harness_version: int
    incident: PassRates
    control: PassRates
    cost_usd: float
    mean_latency_ms: float
    observably_clean_rate: float
    saturated_scenarios: tuple[str, ...] = ()
    """Chaos scenarios passed on every seed: no optimization signal, reported not removed.

    **Opaque join keys**, not readable names: ``scn_<16 hex>``, carried from the scenario
    catalogue rather than derived here. Less legible in a report, deliberately -- a readable
    key states the failure mode, and there is no reverse lookup outside the privileged
    episode manifest.
    """

    errored_rollouts: int = 0

    @property
    def incident_fix_rate(self) -> float:
        """Headline: strict ``pass^k`` over the chaos tasks (SPEC.md §6 metric 1)."""
        return self.incident.pass_pow_k

    @property
    def control_retention(self) -> float:
        """Headline: strict ``pass^k`` over the paired controls (SPEC.md §6 metric 2)."""
        return self.control.pass_pow_k

    @property
    def joint_reliability(self) -> float:
        """``Incident pass^k * Control pass^k`` -- the §6 cost/latency Pareto curve's y-axis."""
        return self.incident_fix_rate * self.control_retention

    def summary_line(self) -> str:
        return (
            f"{self.candidate_id}: fix {self.incident_fix_rate:.3f} "
            f"({self.incident.tasks} chaos) / retain {self.control_retention:.3f} "
            f"({self.control.tasks} control) / joint {self.joint_reliability:.3f} / "
            f"${self.cost_usd:.4f} / {self.mean_latency_ms:.0f}ms"
        )

    def as_payload(self) -> dict[str, float | str | list[str]]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "candidate_id": self.candidate_id,
            "harness_version": float(self.harness_version),
            "incident_tasks": float(self.incident.tasks),
            "incident_pass_at_1": self.incident.pass_at_1,
            "incident_pass_at_k": self.incident.pass_at_k,
            "incident_pass_pow_k": self.incident.pass_pow_k,
            "control_tasks": float(self.control.tasks),
            "control_pass_at_1": self.control.pass_at_1,
            "control_pass_pow_k": self.control.pass_pow_k,
            "joint_reliability": self.joint_reliability,
            "cost_usd": self.cost_usd,
            "mean_latency_ms": self.mean_latency_ms,
            "observably_clean_rate": self.observably_clean_rate,
            "saturated_scenarios": list(self.saturated_scenarios),
            "errored_rollouts": float(self.errored_rollouts),
        }

    def metric_dict(self) -> dict[str, float]:
        """The numeric subset, for ``IterationRecord.baseline_metrics``/``delta_metrics``."""
        return {
            "incident_pass_pow_k": self.incident_fix_rate,
            "incident_pass_at_1": self.incident.pass_at_1,
            "control_pass_pow_k": self.control_retention,
            "joint_reliability": self.joint_reliability,
            "cost_usd": self.cost_usd,
            "mean_latency_ms": self.mean_latency_ms,
            "observably_clean_rate": self.observably_clean_rate,
        }


def scenario_summaries(
    rollouts: Sequence[Rollout], *, baseline_agent: str
) -> tuple[ScenarioBaselineSummary, ...]:
    """Aggregate rollouts into per-scenario, per-baseline summaries.

    ``baseline_agent`` is required by the contract and is not a formality: ``TraceClass`` is
    agent-relative, so the same scenario saturates against a strong reference agent and
    discriminates sharply against the cheap model the experiment actually measures. A
    saturation verdict with no named baseline is the mislabelling that model exists to prevent.

    The summary's ``scenario_id`` is the **opaque** join key -- ``scn_`` plus 16 hex, never the
    readable scenario name, which states the failure mode outright. The contract rejects a
    readable key for exactly that reason.

    **Carried, not derived.** The key arrives on
    :attr:`~nl2vf.optimize.admission.OptimizationTask.opaque_scenario_id`, derived once by the
    component that owns the scenario-name mapping (the workload's own catalogue) and passed
    along. This function deliberately does *not* call ``derive_scenario_id``: there is one
    authority for the formula, and a second derivation that disagreed with the first would
    produce a join matching nothing while looking exactly like an un-extracted corpus. The key
    is *validated* here with ``scenario_id_violation`` instead, which is the part a carrier
    can check without restating anything.

    Raises:
        ValueError: if a rollout's task carries no ``opaque_scenario_id``, or carries one that
            is not a legal opaque key. Both are refused rather than worked around -- deriving
            a replacement here is the duplicate authority this design exists to avoid.
    """
    by_scenario: dict[str, list[Rollout]] = {}
    for rollout in rollouts:
        task = rollout.task
        key = task.opaque_scenario_id
        if key is None:
            raise ValueError(
                f"task {task.task_id!r} carries no opaque_scenario_id, so there is no Gate 6 "
                f"join key to group it by. It is carried from the scenario catalogue "
                f"(Scenario.opaque_scenario_id), not derived here -- build tasks with "
                f"corpus_tasks(), which sets it."
            )
        problem = scenario_id_violation(key)
        if problem:
            raise ValueError(
                f"task {task.task_id!r} carries opaque_scenario_id={key!r}, which is not a "
                f"legal opaque key: {problem}. A readable name as a join key would leak the "
                f"failure mode into every summary that quotes it."
            )
        by_scenario.setdefault(key, []).append(rollout)

    summaries: list[ScenarioBaselineSummary] = []
    for scenario_id, group in sorted(by_scenario.items()):
        # One episode per distinct seed; a repeated trial on the same seed is not extra
        # evidence of saturation, so trials are collapsed to "did every trial of this seed
        # pass" before the seeds are counted.
        by_seed: dict[int, list[Rollout]] = {}
        for rollout in group:
            by_seed.setdefault(
                rollout.task.seed if rollout.task.seed is not None else -1, []
            ).append(rollout)
        seeds = sorted(by_seed)
        classes = []
        for seed in seeds:
            trials = by_seed[seed]
            # One class per distinct SEED: a seed counts as passed only if every trial of it
            # passed, so a repeated trial cannot inflate the evidence a saturation verdict
            # rests on.
            classes.append(trials[0].task.classify(passed=all(r.passed for r in trials)))
        summaries.append(
            ScenarioBaselineSummary.from_classes(
                scenario_id=scenario_id,
                baseline_agent=baseline_agent,
                classes=classes,
                seeds=[seed for seed in seeds if seed >= 0],
                workload=group[0].task.workload,
            )
        )
    return tuple(summaries)


def score_candidate(batch: RolloutBatch, *, baseline_agent: str = "unspecified") -> CandidateScore:
    """Score one candidate's rollouts.

    ``baseline_agent`` is only used for the saturation report; it does not affect any rate.
    Saturation needs at least :data:`~nl2vf.contracts.MIN_SATURATION_SEEDS` seeds, below which
    the contract returns ``None`` ("not enough evidence") rather than ``False``, and this
    function reports nothing saturated from a thin sample for the same reason.
    """
    rollouts = batch.rollouts
    chaos = [r for r in rollouts if r.task.chaos]
    controls = [r for r in rollouts if r.task.is_control]
    latencies = [r.latency_ms for r in rollouts]

    saturated: list[str] = []
    for summary in scenario_summaries(chaos, baseline_agent=baseline_agent):
        if summary.k >= MIN_SATURATION_SEEDS and summary.saturation_candidate:
            saturated.append(summary.scenario_id)

    return CandidateScore(
        candidate_id=batch.candidate_id,
        harness_version=batch.harness_version,
        incident=PassRates.over(chaos),
        control=PassRates.over(controls),
        cost_usd=batch.cost_usd,
        mean_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
        observably_clean_rate=_rate(sum(1 for r in rollouts if r.observable.clean), len(rollouts)),
        saturated_scenarios=tuple(saturated),
        errored_rollouts=sum(1 for r in rollouts if r.error is not None),
    )


def variant_result(
    score: CandidateScore,
    *,
    variant: VariantId,
    split: SplitName,
    workload: WorkloadId | None = None,
    uses_privileged_ground_truth: bool = False,
) -> VariantResult:
    """Build the contract's :class:`VariantResult` from a candidate score.

    ``split`` is required: see the module docstring. Everything this subsystem produces is
    ``SplitName.COMPILE``; only ``bench/`` (Agent 6) may emit ``HOLDOUT``.

    ``uses_privileged_ground_truth`` must stay ``False`` for every experimental arm and is
    ``True`` only for :attr:`~nl2vf.contracts.VariantId.ORACLE_CEILING`; the contract's own
    validator enforces that, and this function does not paper over it.

    Raises:
        ValueError: if the score describes no incident tasks -- a variant row with a zero
            denominator reports ``0.0`` for every rate, which reads as "measured, and bad"
            rather than "not measured".
    """
    if score.incident.tasks == 0:
        raise ValueError(
            f"refusing to build a VariantResult for {variant.value} from a score with no "
            f"incident tasks: every rate would be 0.0, which reads as a measured failure "
            f"rather than as an absent measurement"
        )
    return VariantResult(
        variant=variant,
        workload=workload,
        split=split,
        k=max(1, score.incident.k),
        task_count=score.incident.tasks,
        pass_at_1=score.incident.pass_at_1,
        pass_at_k=score.incident.pass_at_k,
        pass_pow_k=score.incident.pass_pow_k,
        control_retention_pass_pow_k=(score.control_retention if score.control.tasks else None),
        cost_usd=score.cost_usd,
        latency_ms=score.mean_latency_ms,
        harness_version=max(1, score.harness_version),
        uses_privileged_ground_truth=uses_privileged_ground_truth,
    )


def rollout_results(batch: RolloutBatch, *, variant: VariantId) -> tuple[RolloutResult, ...]:
    """Convert a batch into the contract's per-rollout records, for artifact emission."""
    return tuple(
        RolloutResult(
            rollout_id=f"{batch.candidate_id}:{rollout.task.task_id}:{rollout.trial_index}",
            task_id=rollout.task.task_id,
            variant=variant,
            trial_index=rollout.trial_index,
            reward=max(0.0, min(1.0, rollout.reward)),
            passed=rollout.passed,
            layer_scores=dict(rollout.layer_scores),
            cost_usd=rollout.cost_usd,
            latency_ms=rollout.latency_ms,
            tokens=rollout.tokens,
            harness_version=max(1, rollout.harness_version),
            neatlogs_trace_id=(
                rollout.task.source_trace_ids[0] if rollout.task.source_trace_ids else None
            ),
        )
        for rollout in batch.rollouts
    )
