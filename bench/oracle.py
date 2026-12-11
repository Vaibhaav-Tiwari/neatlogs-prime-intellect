"""The dashed oracle ``pass@N`` ceiling, and the guard that keeps Variant B4 out of it.

SPEC.md §6 wants an oracle reference line: Variant B4 produces ``N`` candidate trajectories
per task, and rescoring them with the **withheld Layer 2 assertions** (``private_tests.py``,
expected DB fixtures) gives the best a perfect selector could have done. That number is
genuinely useful -- it separates "the candidate pool contains no solution" from "the selector
failed to find the solution it had" -- and it is reported as a dashed reference line only.

The trap this module exists for
-------------------------------

``best-of-n``'s own notion of "best" is **argmax of the full reward**. Full reward includes
Layer 2. So an implementation that reports "best-of-n's score" as Variant B4 is reporting the
oracle ceiling under B4's name, and the resulting chart shows an arm beating the baseline by
the oracle's margin. The number is real; the label is a lie; and nothing else in the pipeline
notices, because every individual value is valid.

That failure has already caught one agent on this project, so the guard is structural rather
than advisory:

* :func:`assert_selector_is_not_oracle` refuses a candidate set in which B4's selector score
  **is** the full reward, or in which the selected candidate is the full-reward argmax in
  every non-degenerate unit. Both are the signature of the conflation.
* :func:`oracle_ceiling` is the only function in ``bench`` that constructs a
  :class:`~nl2vf.contracts.VariantResult` with ``uses_privileged_ground_truth=True``, it
  refuses to build one for any variant but :attr:`VariantId.ORACLE_CEILING`, and
  :func:`bench.metrics.aggregate_variant` symmetrically refuses the oracle. There is no
  single call that can produce an oracle wearing an arm's label.
* :func:`assert_no_oracle_among_arms` is called by every chart before it plots, so the
  ceiling cannot reach an arm series even if one slipped through upstream.

The invariant being defended is SPEC.md §3 invariant 3, and the contract already enforces half
of it: ``VariantResult`` rejects ``uses_privileged_ground_truth=True`` on B4 with a
purpose-written error. What the contract cannot see is a B4 row whose *numbers* came from the
oracle while the flag stayed ``False``. That gap is what lives here.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from pydantic import Field, model_validator

from bench.metrics import DEFAULT_PASS_THRESHOLD, HEADLINE_K, MetricIntegrityError
from nl2vf.contracts import (
    SCHEMA_VERSION,
    NL2VFModel,
    VariantId,
    VariantResult,
    WorkloadId,
)

__all__ = [
    "B4Candidate",
    "OracleCeilingReport",
    "OracleConflationError",
    "assert_no_oracle_among_arms",
    "assert_selector_is_not_oracle",
    "oracle_ceiling",
]


class OracleConflationError(RuntimeError):
    """Raised when privileged ground truth has reached, or may have reached, an arm.

    Loud and specific on purpose: the honest responses are to fix the selector or to relabel
    the series as :attr:`VariantId.ORACLE_CEILING`, and both are cheap. Plotting it is not an
    option, because a reader cannot tell the difference from the chart.
    """


class B4Candidate(NL2VFModel):
    """One candidate trajectory B4 produced for one ``(task, trial)``, scored twice.

    The two scores are the whole point of the model, and keeping them in separate fields is
    what makes the conflation detectable:

    * :attr:`selector_score` is what B4's reranker was allowed to see -- Layer 1 runtime
      Detection/schema checks plus an answer-blind judge reading the trajectory and the policy
      rules. Production-observable, nothing else (SPEC.md §3 invariant 3).
    * :attr:`full_reward` is the composite reward **including** the withheld Layer 2
      assertions. Visible only in post-hoc analysis, and only to the oracle line.
    """

    schema_version: str = SCHEMA_VERSION
    task_id: str = Field(min_length=1)
    trial_index: int = Field(ge=0)
    candidate_index: int = Field(ge=0)
    selector_score: float = Field(
        description=(
            "Production-observable rerank score. No Layer 2 content may contribute to it."
        )
    )
    full_reward: float = Field(
        ge=0.0, le=1.0, description="Composite reward including withheld Layer 2 assertions."
    )
    selected_by_b4: bool = Field(
        description="True for the one candidate B4's selector actually shipped for this unit."
    )
    passed_full: bool = Field(
        description="Whether full_reward meets the pass threshold. The oracle's pass bit."
    )

    @property
    def unit(self) -> tuple[str, int]:
        """``(task_id, trial_index)`` -- the unit within which selection happens."""
        return (self.task_id, self.trial_index)


class OracleCeilingReport(NL2VFModel):
    """The oracle line plus the evidence that B4 was measured independently of it."""

    schema_version: str = SCHEMA_VERSION
    result: VariantResult
    candidates_per_unit: int = Field(ge=1, description="N in pass@N.")
    unit_count: int = Field(ge=1)
    b4_selector_agreement: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of non-degenerate units where B4's pick was the full-reward argmax. "
            "1.0 means B4 is indistinguishable from the oracle and is refused upstream."
        ),
    )
    headroom_pass_pow_k: float = Field(
        description="Oracle pass^k minus B4 pass^k: what a perfect selector would have added."
    )

    @model_validator(mode="after")
    def _must_be_the_oracle_line(self) -> OracleCeilingReport:
        if self.result.variant is not VariantId.ORACLE_CEILING:
            raise ValueError(
                f"OracleCeilingReport wraps the dashed reference line, but its result is "
                f"variant {self.result.variant.value!r}"
            )
        return self


def _group_units(
    candidates: Iterable[B4Candidate],
) -> dict[tuple[str, int], list[B4Candidate]]:
    units: dict[tuple[str, int], list[B4Candidate]] = {}
    for candidate in candidates:
        units.setdefault(candidate.unit, []).append(candidate)
    return units


def assert_selector_is_not_oracle(
    candidates: Sequence[B4Candidate],
    *,
    context: str = "bench.oracle",
) -> float:
    """Refuse a candidate set in which B4's selector cannot be told apart from the oracle.

    Two checks, in increasing subtlety:

    1. **The selector read the full reward.** If ``selector_score == full_reward`` for every
       candidate, the reranker's input *is* the withheld-assertion score. This is the direct
       form of the trap and it is the cheapest thing in the world to check.
    2. **The selector always picks the full-reward argmax.** Across every unit where it could
       have been wrong -- more than one candidate, and not all candidates tied on
       ``full_reward`` -- B4 chose a maximizer every single time. An answer-blind judge plus
       Layer 1 checks does not do that; an oracle does. Perfect agreement is therefore
       treated as evidence of conflation rather than as a strong result.

    Returns:
        The agreement fraction over non-degenerate units, so the caller can record how close
        to the ceiling the selector ran. A high-but-not-perfect value is a legitimate finding.

    Raises:
        OracleConflationError: on either signature.
        ValueError: if ``candidates`` is empty, or a unit has no candidate marked
            ``selected_by_b4`` (B4 shipped nothing, so there is no B4 result to compare), or
            a unit has more than one.
    """
    if not candidates:
        raise ValueError(f"{context}: no B4 candidates supplied, so nothing can be verified")

    if all(
        math.isclose(c.selector_score, c.full_reward, rel_tol=0.0, abs_tol=1e-12)
        for c in candidates
    ):
        raise OracleConflationError(
            f"{context}: every candidate's selector_score equals its full_reward, so Variant "
            f"B4's reranker was scoring with the withheld Layer 2 assertions. That series is "
            f"the oracle pass@N ceiling, not an experimental arm: report it as "
            f"VariantId.ORACLE_CEILING with uses_privileged_ground_truth=True, or re-run B4 "
            f"against production-observable signals only (SPEC.md §3 invariant 3)."
        )

    units = _group_units(candidates)
    non_degenerate = 0
    agreed = 0
    for unit, group in sorted(units.items()):
        chosen = [c for c in group if c.selected_by_b4]
        if len(chosen) != 1:
            raise ValueError(
                f"{context}: unit {unit} has {len(chosen)} candidate(s) marked "
                f"selected_by_b4, expected exactly 1; B4 ships one trajectory per unit and "
                f"without knowing which, its score cannot be separated from the oracle's"
            )
        if len(group) < 2:
            continue
        best = max(c.full_reward for c in group)
        worst = min(c.full_reward for c in group)
        if math.isclose(best, worst, rel_tol=0.0, abs_tol=1e-12):
            # Every candidate scores the same, so picking a maximizer carries no information.
            continue
        non_degenerate += 1
        if math.isclose(chosen[0].full_reward, best, rel_tol=0.0, abs_tol=1e-12):
            agreed += 1

    if non_degenerate == 0:
        # Nothing discriminating to check. Report no agreement rather than a vacuous 1.0: a
        # candidate pool where every option scores alike cannot vouch for the selector.
        return 0.0

    agreement = agreed / non_degenerate
    if agreed == non_degenerate:
        raise OracleConflationError(
            f"{context}: Variant B4's selector chose the full-reward argmax in all "
            f"{non_degenerate} unit(s) where it could have chosen otherwise. "
            f"`best-of-n`'s own 'best' metric IS argmax of the full reward, i.e. the oracle "
            f"ceiling -- a production-observable reranker does not reproduce it exactly. "
            f"Refusing to report this as B4: either the selector is reading privileged "
            f"ground truth, or these rows are the oracle line mislabelled (SPEC.md §3 "
            f"invariant 3, §6)."
        )
    return agreement


def assert_no_oracle_among_arms(results: Iterable[VariantResult], *, context: str) -> None:
    """Fail if an arm series carries privileged ground truth, or the oracle is among the arms.

    Called by every chart in :mod:`bench.plots` before it draws, so the dashed ceiling cannot
    become a bar or a labelled point even if something upstream mixed the two lists. Cheap,
    and the failure it prevents is the headline-grade one.

    Raises:
        OracleConflationError: if any result is the oracle line, or any arm has
            ``uses_privileged_ground_truth=True``.
    """
    offenders = [
        r.variant.value
        for r in results
        if r.variant is VariantId.ORACLE_CEILING or r.uses_privileged_ground_truth
    ]
    if offenders:
        raise OracleConflationError(
            f"{context}: {sorted(set(offenders))} may not appear in an arm series. The oracle "
            f"pass@N ceiling is analysis-only and is drawn as a DASHED REFERENCE LINE, never "
            f"as an arm (SPEC.md §6; §3 invariant 3)."
        )


def oracle_ceiling(
    candidates: Sequence[B4Candidate],
    *,
    k: int = HEADLINE_K,
    pass_threshold: float = DEFAULT_PASS_THRESHOLD,
    incident_task_ids: Sequence[str],
    control_task_ids: Sequence[str] | None = None,
    b4_result: VariantResult | None = None,
    workload: WorkloadId | None = None,
    allow_thin_k: bool = False,
) -> OracleCeilingReport:
    """Compute the dashed oracle ``pass@N`` ceiling from B4's candidate pool.

    The oracle picks, per ``(task, trial)``, the candidate with the highest ``full_reward``
    and takes its pass bit. The three §6 metrics are then computed over the resulting
    per-trial bits exactly as :mod:`bench.metrics` computes them for an arm, so the ceiling is
    directly comparable to the arms it sits above.

    :func:`assert_selector_is_not_oracle` runs first, unconditionally. Computing the ceiling
    is the one legitimate reason to read ``full_reward``, which makes this the right place to
    insist that B4's own numbers were produced without it.

    Args:
        candidates: every B4 candidate, for incident **and** control tasks.
        k: trials per task. The ceiling must be computed at the same k as the arms.
        pass_threshold: reward at or above which ``passed_full`` must be ``True``. Must match
            the threshold the arms were scored at, or the ceiling and the arms are measured
            against different bars.
        incident_task_ids: the Incident Fix Rate denominator, from
            :class:`bench.holdout.DenominatorSelection`. The ceiling is only meaningful over
            the same population as the arms it is drawn above.
        control_task_ids: control population, for the ceiling's retention figure.
        b4_result: B4's own aggregated row, used to report the headroom the selector left on
            the table. Must not itself be privileged.
        workload: ``None`` for the combined figure.
        allow_thin_k: as :func:`bench.metrics.aggregate_variant`.

    Raises:
        OracleConflationError: via :func:`assert_selector_is_not_oracle`, or if ``b4_result``
            is not Variant B4 or claims privileged ground truth.
        MetricIntegrityError: if a requested task has no candidates, or a task's trial grid is
            not exactly ``k`` trials.
    """
    agreement = assert_selector_is_not_oracle(candidates, context="bench.oracle.oracle_ceiling")

    # The oracle's pass bits come from `passed_full`, so an inconsistent flag inflates the
    # ceiling directly -- the same relaxed-protocol hazard `index_rollouts` refuses for arms,
    # and it had no equivalent here. A ceiling drawn above the arms because its pass flags
    # were generous is the most misleading possible version of this chart.
    inconsistent = [
        f"{c.task_id}/t{c.trial_index}/c{c.candidate_index}"
        f"(full_reward={c.full_reward}, passed_full={c.passed_full})"
        for c in candidates
        if c.passed_full is not (c.full_reward >= pass_threshold)
    ]
    if inconsistent:
        raise MetricIntegrityError(
            f"{len(inconsistent)} B4 candidate(s) have a `passed_full` flag inconsistent with "
            f"their full_reward at pass_threshold={pass_threshold}: {sorted(inconsistent)[:6]}. "
            f"The oracle ceiling is computed from those flags, so an over-generous one raises "
            f"the dashed reference line above where the withheld assertions actually put it."
        )

    if b4_result is not None:
        if b4_result.variant is not VariantId.B4:
            raise OracleConflationError(
                f"oracle_ceiling(b4_result=...) expects the Variant B4 row, got "
                f"{b4_result.variant.value!r}; the headroom figure compares the ceiling to "
                f"the selector that produced its candidate pool"
            )
        if b4_result.uses_privileged_ground_truth:
            raise OracleConflationError(
                "the supplied B4 row claims uses_privileged_ground_truth=True, which "
                "VariantResult forbids for B4 and which would make the headroom figure a "
                "comparison of the oracle against itself (SPEC.md §3 invariant 3)"
            )

    if k < HEADLINE_K and not allow_thin_k:
        raise MetricIntegrityError(
            f"oracle pass@N at k={k} is below the §6 headline k={HEADLINE_K}; pass "
            f"allow_thin_k=True for a diagnostic and record k beside the number"
        )

    units = _group_units(candidates)
    candidates_per_unit = {len(group) for group in units.values()}
    if len(candidates_per_unit) != 1:
        raise MetricIntegrityError(
            f"B4 produced differing candidate counts per unit ({sorted(candidates_per_unit)}); "
            f"pass@N needs one N, and a ceiling averaged over mixed N is not a pass@N of "
            f"anything"
        )
    n_candidates = next(iter(candidates_per_unit))

    def _population_metrics(task_ids: Sequence[str], population: str) -> tuple[float, float, float]:
        if not task_ids:
            raise ValueError(
                f"the oracle ceiling's {population} population is empty; a ceiling over zero "
                f"tasks is undefined, not perfect"
            )
        at_1: list[float] = []
        at_k: list[float] = []
        pow_k: list[float] = []
        for task_id in task_ids:
            bits: list[bool] = []
            for trial in range(k):
                group = units.get((task_id, trial))
                if not group:
                    raise MetricIntegrityError(
                        f"no B4 candidates for {population} task {task_id!r} trial {trial}; "
                        f"the ceiling must be computed on the same k x task grid as the arms"
                    )
                best = max(group, key=lambda c: c.full_reward)
                bits.append(best.passed_full)
            at_1.append(sum(1.0 for bit in bits if bit) / k)
            at_k.append(1.0 if any(bits) else 0.0)
            pow_k.append(1.0 if all(bits) else 0.0)
        count = len(task_ids)
        return (sum(at_1) / count, sum(at_k) / count, sum(pow_k) / count)

    incident_at_1, incident_at_k, incident_pow_k = _population_metrics(
        incident_task_ids, "incident"
    )
    control_pow_k: float | None = None
    if control_task_ids:
        control_pow_k = _population_metrics(control_task_ids, "control")[2]

    harness_versions = {1}
    if b4_result is not None:
        harness_versions = {b4_result.harness_version}

    result = VariantResult(
        variant=VariantId.ORACLE_CEILING,
        workload=workload,
        k=k,
        task_count=len(incident_task_ids),
        pass_at_1=incident_at_1,
        pass_at_k=incident_at_k,
        pass_pow_k=incident_pow_k,
        control_retention_pass_pow_k=control_pow_k,
        # The ceiling is a rescoring of rollouts already paid for by B4; attributing B4's
        # spend to it a second time would double-count the matrix's cost.
        cost_usd=0.0,
        latency_ms=0.0,
        harness_version=next(iter(harness_versions)),
        uses_privileged_ground_truth=True,
    )
    return OracleCeilingReport(
        result=result,
        candidates_per_unit=n_candidates,
        unit_count=len(units),
        b4_selector_agreement=agreement,
        headroom_pass_pow_k=(
            incident_pow_k - b4_result.pass_pow_k if b4_result is not None else incident_pow_k
        ),
    )
