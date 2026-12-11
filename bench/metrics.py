"""``pass@1`` / ``pass@k`` / strict ``pass^k`` over k repeated trials, with the integrity guards.

The arithmetic here is four lines long. Everything else in this module exists because a
pass-rate computed from slightly wrong inputs looks exactly like one computed from right
inputs, and this project has already been bitten five times by signals that were green while
measuring the wrong thing. So the aggregation refuses, rather than averages over, each of
these:

====================================  =======================================================
Input defect                           What the chart would have shown
====================================  =======================================================
Fewer than k trials for a task         ``pass^k`` over 1 trial, which is just ``pass@1``
Duplicate ``trial_index``              one lucky trial counted twice
``passed`` disagreeing with ``reward`` a relaxed pass protocol, invisibly
Arms on different task sets            arm-vs-arm deltas that compare different exams
Arms on different trial grids          ``pass^k`` differences that are seed luck
Two harness revisions inside one arm   an "arm" that is two arms averaged together
An empty population                   a vacuous 1.0 that renders as a perfect score
====================================  =======================================================

The last one deserves its own sentence, because it is the one that produces a *beautiful*
chart: every rate in this module is a mean over a population, and the mean of an empty
population is not 100%, it is undefined. :func:`task_metrics` raises on it.

Definitions, fixed here so nothing re-derives them
--------------------------------------------------

For one task with ``k`` trials, where ``p_i`` is trial ``i``'s pass bit:

* ``pass@1  = mean(p_i)``  -- the expected single-attempt pass rate.
* ``pass@k  = max(p_i)``   -- at least one of k attempts passed.
* ``pass^k  = min(p_i)``   -- strict: **all** k attempts passed.

Over a population of tasks each is the unweighted mean of the per-task value, so every task
counts once regardless of how many trials it happens to carry -- which it cannot anyway,
since :func:`index_rollouts` requires exactly ``k``. The ordering ``pass^k <= pass@1 <=
pass@k`` follows from ``min <= mean <= max`` and is re-checked by
:class:`nl2vf.contracts.VariantResult` on construction.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from nl2vf.contracts import (
    EXPERIMENTAL_VARIANTS,
    RolloutResult,
    VariantId,
    VariantResult,
    WorkloadId,
)

__all__ = [
    "DEFAULT_PASS_THRESHOLD",
    "HEADLINE_K",
    "MetricIntegrityError",
    "TaskMetrics",
    "TrialSet",
    "aggregate_variant",
    "arms_present",
    "assert_grid_aligned",
    "cost_basis",
    "index_rollouts",
    "joint_reliability",
    "resilience_regressions",
    "task_metrics",
]

HEADLINE_K = 5
"""``k`` for the §6 headline matrix: five repeated trials per task.

Not merely a default. ``pass^k`` is a claim about reliability across repeats, so computing it
at ``k = 1`` turns the strictest metric in §6 into the loosest one while leaving its name
unchanged. :func:`aggregate_variant` refuses ``k < HEADLINE_K`` unless the caller passes
``allow_thin_k=True`` and accepts the recorded caveat.
"""

DEFAULT_PASS_THRESHOLD = 1.0
"""Composite reward at or above which a rollout counts as passed.

``1.0`` because the §6 metrics are pass/fail over a task whose reward stack is designed to
reach 1.0 only when every layer is satisfied; a lower bar is a *relaxed protocol*, which is
precisely how this project once produced a 100% benchmark pass rate that meant nothing. The
threshold is an explicit argument everywhere it is used and is recorded into every result, so
a relaxed run is distinguishable from a strict one after the fact.
"""


class MetricIntegrityError(RuntimeError):
    """Raised when rollout inputs cannot support the metric being asked of them.

    Separate from :class:`ValueError` so a caller can tell "your numbers are not computable"
    apart from "your arguments are the wrong type". Every message names the offending
    rollouts, because "the grid is misaligned" is not actionable over 600 rollouts.
    """


@dataclass(frozen=True, slots=True)
class TrialSet:
    """The ``k`` trials of one variant on one task, validated as a complete set."""

    variant: VariantId
    task_id: str
    trials: tuple[RolloutResult, ...]

    @property
    def k(self) -> int:
        return len(self.trials)

    @property
    def pass_at_1(self) -> float:
        """Expected single-attempt pass rate: the mean pass bit over the k trials."""
        return sum(1.0 for trial in self.trials if trial.passed) / self.k

    @property
    def pass_at_k(self) -> float:
        """1.0 if at least one trial passed."""
        return 1.0 if any(trial.passed for trial in self.trials) else 0.0

    @property
    def pass_pow_k(self) -> float:
        """Strict: 1.0 only if **every** trial passed."""
        return 1.0 if all(trial.passed for trial in self.trials) else 0.0

    @property
    def cost_usd(self) -> float:
        return sum(trial.cost_usd for trial in self.trials)

    @property
    def latency_ms_total(self) -> float:
        return sum(trial.latency_ms for trial in self.trials)


@dataclass(frozen=True, slots=True)
class TaskMetrics:
    """The three §6 pass metrics over a population of tasks, plus the population size."""

    task_count: int
    pass_at_1: float
    pass_at_k: float
    pass_pow_k: float

    def as_dict(self) -> dict[str, float]:
        return {
            "task_count": float(self.task_count),
            "pass_at_1": self.pass_at_1,
            "pass_at_k": self.pass_at_k,
            "pass_pow_k": self.pass_pow_k,
        }


def index_rollouts(
    rollouts: Iterable[RolloutResult],
    *,
    k: int,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
) -> dict[tuple[VariantId, str], TrialSet]:
    """Group rollouts into complete :class:`TrialSet`\\ s, refusing anything incomplete.

    Args:
        rollouts: every rollout from the matrix run, in any order.
        k: trials required per ``(variant, task)``. Exactly ``k``: not "at least".
        pass_threshold: reward at or above which ``passed`` must be ``True``, and below which
            it must be ``False``. Checked per rollout -- see :data:`DEFAULT_PASS_THRESHOLD`.

    Raises:
        MetricIntegrityError: on a duplicate ``rollout_id``; on a ``(variant, task)`` with a
            trial count other than ``k``; on a duplicated or out-of-range ``trial_index``; on
            a ``passed`` flag inconsistent with ``reward`` against ``pass_threshold``; or on
            an arm whose rollouts span more than one ``harness_version``.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")

    materialized = list(rollouts)
    if not materialized:
        raise MetricIntegrityError(
            "no rollouts were supplied. An empty rollout set produces no metrics, not "
            "perfect ones; refusing to return an empty index that a caller would then "
            "average to 1.0 or 0.0 depending on which way its loop happens to be written."
        )

    ids = [r.rollout_id for r in materialized]
    duplicates = sorted({rid for rid in ids if ids.count(rid) > 1})
    if duplicates:
        raise MetricIntegrityError(
            f"duplicate rollout_id(s) {duplicates}: the same rollout counted twice shifts "
            f"every rate it appears in, and a duplicated passing trial is the direction the "
            f"error always flatters"
        )

    inconsistent = [
        f"{r.rollout_id}(reward={r.reward}, passed={r.passed})"
        for r in materialized
        if r.passed is not (r.reward >= pass_threshold)
    ]
    if inconsistent:
        raise MetricIntegrityError(
            f"{len(inconsistent)} rollout(s) have a `passed` flag inconsistent with their "
            f"reward at pass_threshold={pass_threshold}: {sorted(inconsistent)[:8]}. Either "
            f"the run used a relaxed pass protocol or the two fields drifted apart; both "
            f"produce a pass rate whose label no longer describes it."
        )

    buckets: dict[tuple[VariantId, str], list[RolloutResult]] = {}
    for rollout in materialized:
        buckets.setdefault((rollout.variant, rollout.task_id), []).append(rollout)

    harness_versions: dict[VariantId, set[int]] = {}
    for (variant, _task), group in buckets.items():
        harness_versions.setdefault(variant, set()).update(r.harness_version for r in group)
    split_arms = {
        variant.value: sorted(versions)
        for variant, versions in harness_versions.items()
        if len(versions) > 1
    }
    if split_arms:
        raise MetricIntegrityError(
            f"arm(s) {split_arms} have rollouts from more than one harness_version. An arm "
            f"is defined by one harness_spec.yaml revision (SPEC.md §3 invariant 1); "
            f"averaging two revisions under one label reports a harness that was never run."
        )

    indexed: dict[tuple[VariantId, str], TrialSet] = {}
    for key, group in sorted(buckets.items(), key=lambda item: (item[0][0].value, item[0][1])):
        variant, task_id = key
        if len(group) != k:
            raise MetricIntegrityError(
                f"variant {variant.value} on task {task_id!r} has {len(group)} trial(s), "
                f"expected exactly k={k}. pass^k over fewer than k trials is a different and "
                f"weaker metric wearing the same name; refusing to average over what exists."
            )
        seen = sorted(r.trial_index for r in group)
        if seen != list(range(k)):
            raise MetricIntegrityError(
                f"variant {variant.value} on task {task_id!r} has trial indices {seen}, "
                f"expected {list(range(k))}. A duplicated or missing trial index means the k "
                f"repeats are not k distinct repeats."
            )
        indexed[key] = TrialSet(
            variant=variant,
            task_id=task_id,
            trials=tuple(sorted(group, key=lambda r: r.trial_index)),
        )
    return indexed


def arms_present(index: dict[tuple[VariantId, str], TrialSet]) -> list[VariantId]:
    """The experimental arms that actually have rollouts, in §6 reporting order.

    Returns only arms. :attr:`VariantId.ORACLE_CEILING` is excluded even if it somehow
    appears as a rollout variant: it is a post-hoc rescoring, never a run.
    """
    present = {variant for variant, _task in index}
    return [variant for variant in EXPERIMENTAL_VARIANTS if variant in present]


def assert_grid_aligned(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    task_ids: Sequence[str],
) -> None:
    """Fail unless every arm covers the same tasks, and all of ``task_ids`` among them.

    Two separate properties, and conflating them produces a check that fires on a healthy run:

    1. **The arms agree with each other.** Every present arm must have been evaluated on an
       identical task set. Two arms measured on different exams cannot be subtracted, and the
       difference does not announce itself -- it looks like a result.
    2. **The scored population is covered.** Every task in ``task_ids`` must be present for
       every arm, so no arm is scored on a subset of the denominator.

    What is deliberately *not* an error: an arm having rollouts for tasks outside ``task_ids``.
    A denominator policy legitimately excludes scenarios that were still run -- the §9.25
    saturated set always is, and :attr:`bench.taxonomy.DenominatorPolicy.RELIABLE_ONLY`
    excludes the unstable band too. Those rollouts were paid for and still count toward cost;
    they simply do not count toward the fix rate.

    Raises:
        MetricIntegrityError: if the arms disagree on their task sets, or any arm is missing
            part of the scored population.
    """
    expected = set(task_ids)
    if not expected:
        raise ValueError("task_ids must not be empty")

    coverage = {
        variant: {task for (arm, task) in index if arm is variant}
        for variant in arms_present(index)
    }
    if not coverage:
        raise MetricIntegrityError("no experimental arm has any rollouts")

    problems: list[str] = []
    reference_arm, reference_tasks = next(iter(coverage.items()))
    for variant, got in coverage.items():
        if got != reference_tasks:
            only_here = sorted(got - reference_tasks)
            only_there = sorted(reference_tasks - got)
            problems.append(
                f"{variant.value} and {reference_arm.value} were evaluated on different task "
                f"sets ({variant.value}-only: {only_here[:4]}, "
                f"{reference_arm.value}-only: {only_there[:4]})"
            )
        missing = sorted(expected - got)
        if missing:
            problems.append(
                f"{variant.value} is missing {len(missing)} scored task(s): {missing[:6]}"
            )
    if problems:
        raise MetricIntegrityError(
            "the arms do not share an aligned holdout grid, so arm-to-arm deltas would "
            "compare different exams: " + "; ".join(problems)
        )


def task_metrics(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    variant: VariantId,
    task_ids: Sequence[str],
    population: str,
) -> TaskMetrics:
    """The three pass metrics for one arm over one population of tasks.

    Args:
        index: output of :func:`index_rollouts`.
        variant: the arm.
        task_ids: the population. Every id must be present for ``variant``.
        population: human name of the population, used in error messages ("incident",
            "control", "chaos-resilience") so a failure says which metric it broke.

    Raises:
        ValueError: if ``task_ids`` is empty -- the mean of an empty population is undefined,
            and returning 1.0 or 0.0 here is how a missing measurement becomes a chart.
        MetricIntegrityError: if any requested task has no trials for this arm.
    """
    if not task_ids:
        raise ValueError(
            f"the {population} population is empty for variant {variant.value}; a rate over "
            f"zero tasks is undefined, not perfect, and must not be plotted as either"
        )
    missing = sorted(task for task in task_ids if (variant, task) not in index)
    if missing:
        raise MetricIntegrityError(
            f"variant {variant.value} has no trials for {len(missing)} {population} task(s): "
            f"{missing[:6]}. Dropping them would shrink the denominator silently."
        )

    sets = [index[(variant, task)] for task in task_ids]
    count = len(sets)
    return TaskMetrics(
        task_count=count,
        pass_at_1=sum(s.pass_at_1 for s in sets) / count,
        pass_at_k=sum(s.pass_at_k for s in sets) / count,
        pass_pow_k=sum(s.pass_pow_k for s in sets) / count,
    )


def _cost_and_latency(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    variant: VariantId,
    task_ids: Sequence[str] | None,
) -> tuple[int, float, float, set[int]]:
    """Rollouts executed, USD spent, mean latency and harness revisions for one arm."""
    if task_ids is None:
        own = [trial_set for (arm, _task), trial_set in index.items() if arm is variant]
    else:
        own = [index[(variant, task)] for task in task_ids if (variant, task) in index]
    rollout_count = sum(trial_set.k for trial_set in own)
    total_cost = sum(trial_set.cost_usd for trial_set in own)
    mean_latency = (
        sum(trial_set.latency_ms_total for trial_set in own) / rollout_count
        if rollout_count
        else 0.0
    )
    harness_versions = {trial.harness_version for trial_set in own for trial in trial_set.trials}
    return rollout_count, total_cost, mean_latency, harness_versions


def cost_basis(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    variant: VariantId,
    task_ids: Sequence[str] | None = None,
) -> tuple[int, float]:
    """``(rollouts_executed, usd_spent)`` for one arm over ``task_ids``.

    The pair that makes cost-per-run computable **without** reference to the scored
    population. :class:`nl2vf.contracts.VariantResult` carries the total spend but not the
    rollout count that produced it, and reconstructing the count from the scored task count
    is exactly the mistake this function exists to remove: it makes the cost axis move with
    the ``--denominator`` choice. :class:`bench.run_matrix.MatrixReport` records this pair per
    arm so :mod:`bench.plots` divides by the right number.
    """
    rollout_count, total_cost, _latency, _versions = _cost_and_latency(
        index, variant=variant, task_ids=task_ids
    )
    return rollout_count, total_cost


def aggregate_variant(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    variant: VariantId,
    incident_task_ids: Sequence[str],
    control_task_ids: Sequence[str],
    k: int,
    cost_task_ids: Sequence[str] | None = None,
    workload: WorkloadId | None = None,
    allow_thin_k: bool = False,
) -> VariantResult:
    """Aggregate one arm into the §6 :class:`nl2vf.contracts.VariantResult` row.

    ``cost_usd`` is the **total** spent on the rollouts named by ``cost_task_ids``, and
    ``latency_ms`` is their **mean per rollout**. The two have deliberately different shapes
    and are easy to swap, so they are computed here once rather than at each call site.

    ``cost_task_ids`` is explicit rather than implied, and that is the whole point. Spend is a
    property of the **runs that were executed** -- it has nothing to do with which tasks count
    toward the Incident Fix Rate. Deriving the cost basis from the scored population instead
    (``task_count * k``) couples the zero-GPU cost axis to the ``--denominator`` choice, so a
    methodology decision about fix-rate attribution would silently reposition the cost Pareto.
    Pass every task whose rollouts this arm actually paid for -- incidents, controls and
    resilience checks for the slice being reported. ``None`` means every task of this arm in
    the index, which is correct only for the combined figure.

    ``uses_privileged_ground_truth`` is always ``False``: this function aggregates arms. The
    oracle ceiling is built by :func:`bench.oracle.oracle_ceiling`, which is the only place
    that may set it ``True`` (SPEC.md §3 invariant 3).

    Raises:
        ValueError: if ``variant`` is :attr:`VariantId.ORACLE_CEILING` -- an arm aggregation
            of the oracle line would silently produce a series with
            ``uses_privileged_ground_truth=False``, i.e. an oracle disguised as an arm.
        MetricIntegrityError: if ``k < HEADLINE_K`` and ``allow_thin_k`` is not set.
    """
    if variant is VariantId.ORACLE_CEILING:
        raise ValueError(
            "refusing to aggregate VariantId.ORACLE_CEILING as an experimental arm. The "
            "oracle pass@N line is scored with the withheld Layer 2 assertions and is "
            "analysis-only; build it with bench.oracle.oracle_ceiling(), which sets "
            "uses_privileged_ground_truth=True (SPEC.md §3 invariant 3, §6)."
        )
    if k < HEADLINE_K and not allow_thin_k:
        raise MetricIntegrityError(
            f"k={k} is below the §6 headline k={HEADLINE_K}. pass^k at k<{HEADLINE_K} is a "
            f"weaker metric under the same name -- at k=1 it is exactly pass@1. Pass "
            f"allow_thin_k=True only for a diagnostic run, and record k beside the number."
        )

    incident = task_metrics(
        index, variant=variant, task_ids=incident_task_ids, population="incident"
    )
    control = task_metrics(index, variant=variant, task_ids=control_task_ids, population="control")

    rollout_count, total_cost, mean_latency, harness_versions = _cost_and_latency(
        index, variant=variant, task_ids=cost_task_ids
    )

    return VariantResult(
        variant=variant,
        workload=workload,
        k=k,
        task_count=incident.task_count,
        pass_at_1=incident.pass_at_1,
        pass_at_k=incident.pass_at_k,
        pass_pow_k=incident.pass_pow_k,
        control_retention_pass_pow_k=control.pass_pow_k,
        cost_usd=total_cost,
        latency_ms=mean_latency,
        harness_version=next(iter(harness_versions)),
        uses_privileged_ground_truth=False,
    )


def joint_reliability(result: VariantResult) -> float:
    """``Incident pass^k * Control pass^k`` -- the §6 Pareto chart's y-axis.

    Raises:
        ValueError: if control retention was never measured. A joint reliability that
            silently treats missing retention as 1.0 rewards an arm for a regression check
            that was never run, which is the exact shape of the over-refusal blind spot §6
            metric 2 exists to close.
    """
    if result.control_retention_pass_pow_k is None:
        raise ValueError(
            f"variant {result.variant.value} has no control_retention_pass_pow_k, so joint "
            f"reliability is not computable. Treating missing retention as 1.0 would credit "
            f"an arm for a silent-regression check that never ran."
        )
    return result.pass_pow_k * result.control_retention_pass_pow_k


def resilience_regressions(
    index: dict[tuple[VariantId, str], TrialSet],
    *,
    task_ids: Sequence[str],
    baseline: VariantId = VariantId.A,
) -> dict[str, Any]:
    """The §9.25 rule 3 regression check: which arms broke a scenario the baseline handled.

    The saturated scenarios are excluded from the Incident Fix Rate denominator precisely
    because the baseline passes them, which makes them a free additional control: an arm that
    fixes seven incidents while breaking a chaos scenario the baseline already survived has
    not obviously improved anything, and without this check the trade is invisible.

    Returns a mapping with, per arm, its strict ``pass^k`` on the resilience population and
    the task ids where the baseline passed strictly and the arm did not. An empty
    ``task_ids`` returns an explicit "not measurable" record rather than an empty pass.
    """
    if not task_ids:
        return {
            "measurable": False,
            "reason": (
                "no saturated chaos scenario landed in the holdout split, so the §9.25 "
                "rule 3 regression check cannot be run on this split. Not a pass."
            ),
            "arms": {},
        }

    baseline_strict = {
        task: index[(baseline, task)].pass_pow_k
        for task in task_ids
        if (baseline, task) in index
    }
    arms: dict[str, Any] = {}
    for variant in arms_present(index):
        regressed = sorted(
            task
            for task in task_ids
            if baseline_strict.get(task) == 1.0
            and (variant, task) in index
            and index[(variant, task)].pass_pow_k < 1.0
        )
        measured = [task for task in task_ids if (variant, task) in index]
        arms[variant.value] = {
            "task_count": len(measured),
            "pass_pow_k": (
                sum(index[(variant, task)].pass_pow_k for task in measured) / len(measured)
                if measured
                else None
            ),
            "regressed_task_ids": regressed,
            "regressed": bool(regressed),
        }
    return {"measurable": True, "baseline": baseline.value, "arms": arms}
