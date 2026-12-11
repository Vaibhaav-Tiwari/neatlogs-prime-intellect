"""Metric arithmetic, its integrity guards, and SPEC.md §3 invariant 3's last line of defence.

Two halves:

* :mod:`bench.metrics` -- every way a pass rate can be computed from inputs that look fine and
  are not, each pinned as a refusal.
* :mod:`bench.oracle` -- the ``best-of-n`` trap. ``best-of-n``'s own "best" metric is argmax of
  the FULL reward, which *is* the oracle ceiling; reporting it as Variant B4 shows an arm
  beating the baseline by the oracle's margin, with every individual value valid.
"""

from __future__ import annotations

import pytest

from bench.metrics import (
    DEFAULT_PASS_THRESHOLD,
    HEADLINE_K,
    MetricIntegrityError,
    aggregate_variant,
    arms_present,
    assert_grid_aligned,
    index_rollouts,
    joint_reliability,
    resilience_regressions,
    task_metrics,
)
from bench.oracle import (
    B4Candidate,
    OracleConflationError,
    assert_no_oracle_among_arms,
    assert_selector_is_not_oracle,
    oracle_ceiling,
)
from nl2vf.contracts import VariantId, VariantResult
from tests.bench_fixtures import (
    candidate_rows,
    opaque_id,
    rollout,
    rollout_rows,
    trials,
)

# --------------------------------------------------------------------------------------
# The arithmetic
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bits", "at_1", "at_k", "pow_k"),
    [
        ([True] * 5, 1.0, 1.0, 1.0),
        ([False] * 5, 0.0, 0.0, 0.0),
        ([True, False, False, False, False], 0.2, 1.0, 0.0),
        ([True, True, True, True, False], 0.8, 1.0, 0.0),
    ],
)
def test_pass_metrics_are_mean_max_and_min_of_the_trial_bits(
    bits: list[bool], at_1: float, at_k: float, pow_k: float
) -> None:
    index = index_rollouts(trials(variant=VariantId.A, task_id="t", bits=bits), k=5)
    trial_set = index[(VariantId.A, "t")]
    assert trial_set.pass_at_1 == pytest.approx(at_1)
    assert trial_set.pass_at_k == pytest.approx(at_k)
    assert trial_set.pass_pow_k == pytest.approx(pow_k)
    # The ordering VariantResult re-checks on construction.
    assert trial_set.pass_pow_k <= trial_set.pass_at_1 <= trial_set.pass_at_k


def test_population_metrics_weight_every_task_once() -> None:
    rollouts = trials(variant=VariantId.A, task_id="a", bits=[True] * 5) + trials(
        variant=VariantId.A, task_id="b", bits=[False] * 5
    )
    metrics = task_metrics(
        index_rollouts(rollouts, k=5), variant=VariantId.A, task_ids=["a", "b"], population="x"
    )
    assert metrics.pass_pow_k == pytest.approx(0.5)
    assert metrics.task_count == 2


# --------------------------------------------------------------------------------------
# The guards
# --------------------------------------------------------------------------------------


def test_fewer_than_k_trials_is_refused_not_averaged() -> None:
    """pass^k over 1 trial is pass@1 wearing a stricter name."""
    with pytest.raises(MetricIntegrityError, match="expected exactly k=5"):
        index_rollouts(trials(variant=VariantId.A, task_id="t", bits=[True, True]), k=5)


def test_a_duplicate_trial_index_is_refused() -> None:
    rollouts = trials(variant=VariantId.A, task_id="t", bits=[True] * 5)
    bad = rollouts[4].model_copy(update={"trial_index": 0, "rollout_id": "dupe"})
    with pytest.raises(MetricIntegrityError, match="trial indices"):
        index_rollouts([*rollouts[:4], bad], k=5)


def test_a_duplicate_rollout_id_is_refused() -> None:
    rollouts = trials(variant=VariantId.A, task_id="t", bits=[True] * 5)
    rollouts[1] = rollouts[1].model_copy(update={"rollout_id": rollouts[0].rollout_id})
    with pytest.raises(MetricIntegrityError, match="duplicate rollout_id"):
        index_rollouts(rollouts, k=5)


def test_a_relaxed_pass_protocol_is_refused() -> None:
    """`passed=True` under the threshold is how a 100% pass rate gets produced from nothing."""
    rollouts = trials(variant=VariantId.A, task_id="t", bits=[False] * 5)
    rollouts[0] = rollouts[0].model_copy(update={"passed": True, "reward": 0.4})
    with pytest.raises(MetricIntegrityError, match="relaxed pass protocol"):
        index_rollouts(rollouts, k=5, pass_threshold=DEFAULT_PASS_THRESHOLD)


def test_a_lower_threshold_is_allowed_but_must_be_stated() -> None:
    rollouts = [
        rollout(variant=VariantId.A, task_id="t", trial_index=i, passed=True, reward=0.8)
        for i in range(5)
    ]
    index = index_rollouts(rollouts, k=5, pass_threshold=0.75)
    assert index[(VariantId.A, "t")].pass_pow_k == 1.0
    with pytest.raises(MetricIntegrityError):
        index_rollouts(rollouts, k=5, pass_threshold=1.0)


def test_one_arm_spanning_two_harness_revisions_is_refused() -> None:
    """An arm is one harness_spec.yaml revision (invariant 1); two averaged is neither."""
    rollouts = trials(variant=VariantId.B2, task_id="a", bits=[True] * 5, harness_version=3)
    rollouts += trials(variant=VariantId.B2, task_id="b", bits=[True] * 5, harness_version=4)
    with pytest.raises(MetricIntegrityError, match="more than one harness_version"):
        index_rollouts(rollouts, k=5)


def test_arms_on_different_task_sets_cannot_be_subtracted() -> None:
    rollouts = trials(variant=VariantId.A, task_id="a", bits=[True] * 5)
    rollouts += trials(variant=VariantId.A, task_id="b", bits=[True] * 5)
    rollouts += trials(variant=VariantId.B1, task_id="a", bits=[True] * 5)
    with pytest.raises(MetricIntegrityError, match="different task sets"):
        assert_grid_aligned(index_rollouts(rollouts, k=5), task_ids=["a", "b"])


def test_extra_rollouts_outside_the_scored_population_are_not_an_error() -> None:
    """A denominator policy legitimately excludes scenarios that still ran and still cost."""
    rollouts = trials(variant=VariantId.A, task_id="a", bits=[True] * 5)
    rollouts += trials(variant=VariantId.A, task_id="excluded", bits=[True] * 5)
    assert_grid_aligned(index_rollouts(rollouts, k=5), task_ids=["a"])


def test_an_empty_population_is_refused_rather_than_scored_as_perfect() -> None:
    index = index_rollouts(trials(variant=VariantId.A, task_id="a", bits=[True] * 5), k=5)
    with pytest.raises(ValueError, match="undefined, not perfect"):
        task_metrics(index, variant=VariantId.A, task_ids=[], population="incident")


def test_an_empty_rollout_set_is_refused() -> None:
    with pytest.raises(MetricIntegrityError, match="no rollouts"):
        index_rollouts([], k=5)


def test_thin_k_is_refused_for_the_headline_matrix() -> None:
    rollouts = trials(variant=VariantId.A, task_id="a", bits=[True]) + trials(
        variant=VariantId.A, task_id="c", bits=[True]
    )
    index = index_rollouts(rollouts, k=1)
    with pytest.raises(MetricIntegrityError, match=f"below the §6 headline k={HEADLINE_K}"):
        aggregate_variant(
            index,
            variant=VariantId.A,
            incident_task_ids=["a"],
            control_task_ids=["c"],
            k=1,
        )
    thin = aggregate_variant(
        index,
        variant=VariantId.A,
        incident_task_ids=["a"],
        control_task_ids=["c"],
        k=1,
        allow_thin_k=True,
    )
    assert thin.k == 1


def test_joint_reliability_refuses_unmeasured_retention() -> None:
    result = VariantResult(
        variant=VariantId.A,
        k=5,
        task_count=1,
        pass_at_1=0.5,
        pass_at_k=1.0,
        pass_pow_k=0.0,
        control_retention_pass_pow_k=None,
        cost_usd=0.1,
        latency_ms=1.0,
        harness_version=1,
    )
    with pytest.raises(ValueError, match="never ran"):
        joint_reliability(result)


def test_aggregate_refuses_to_dress_the_oracle_as_an_arm() -> None:
    index = index_rollouts(trials(variant=VariantId.A, task_id="a", bits=[True] * 5), k=5)
    with pytest.raises(ValueError, match="refusing to aggregate"):
        aggregate_variant(
            index,
            variant=VariantId.ORACLE_CEILING,
            incident_task_ids=["a"],
            control_task_ids=["a"],
            k=5,
        )


def test_arms_present_never_reports_the_oracle() -> None:
    index = index_rollouts(rollout_rows(), k=5)
    assert arms_present(index) == list(VariantId)[:5]
    assert VariantId.ORACLE_CEILING not in arms_present(index)


# --------------------------------------------------------------------------------------
# §9.25 rule 3: the chaos-resilience regression check
# --------------------------------------------------------------------------------------


def test_an_arm_that_breaks_a_scenario_the_baseline_passes_is_flagged() -> None:
    rollouts = trials(variant=VariantId.A, task_id="sat", bits=[True] * 5)
    rollouts += trials(variant=VariantId.B3, task_id="sat", bits=[True, True, False, True, True])
    report = resilience_regressions(index_rollouts(rollouts, k=5), task_ids=["sat"])
    assert report["measurable"] is True
    assert report["arms"]["B3"]["regressed"] is True
    assert report["arms"]["A"]["regressed"] is False


def test_no_saturated_scenario_on_the_split_reads_as_not_measurable_never_as_a_pass() -> None:
    index = index_rollouts(trials(variant=VariantId.A, task_id="a", bits=[True] * 5), k=5)
    report = resilience_regressions(index, task_ids=[])
    assert report["measurable"] is False
    assert "Not a pass" in report["reason"]


# --------------------------------------------------------------------------------------
# The best-of-n / oracle conflation trap
# --------------------------------------------------------------------------------------


def _candidates(
    *,
    task: str,
    trial: int,
    rewards: list[float],
    selected: int,
    selector: list[float] | None = None,
) -> list[B4Candidate]:
    scores = selector if selector is not None else [0.5 - 0.01 * i for i in range(len(rewards))]
    return [
        B4Candidate(
            task_id=task,
            trial_index=trial,
            candidate_index=i,
            selector_score=scores[i],
            full_reward=reward,
            selected_by_b4=(i == selected),
            passed_full=reward >= 1.0,
        )
        for i, reward in enumerate(rewards)
    ]


def test_a_selector_reading_the_full_reward_is_refused() -> None:
    """The direct form: `selector_score == full_reward` means the reranker read Layer 2."""
    candidates = _candidates(
        task="t", trial=0, rewards=[0.0, 1.0], selected=1, selector=[0.0, 1.0]
    )
    with pytest.raises(OracleConflationError, match="withheld Layer 2 assertions"):
        assert_selector_is_not_oracle(candidates)


def test_a_selector_that_always_picks_the_argmax_is_refused() -> None:
    """`best-of-n`'s own 'best' IS argmax of the full reward -- that is the oracle, not B4."""
    candidates: list[B4Candidate] = []
    for trial in range(5):
        candidates += _candidates(task="t", trial=trial, rewards=[0.0, 1.0, 0.0], selected=1)
    with pytest.raises(OracleConflationError, match="full-reward argmax in all"):
        assert_selector_is_not_oracle(candidates)


def test_a_good_but_imperfect_selector_passes_and_reports_its_agreement() -> None:
    candidates: list[B4Candidate] = []
    for trial in range(5):
        # Picks the maximizer on four units out of five.
        candidates += _candidates(
            task="t", trial=trial, rewards=[0.0, 1.0, 0.0], selected=1 if trial < 4 else 0
        )
    assert assert_selector_is_not_oracle(candidates) == pytest.approx(0.8)


def test_units_where_every_candidate_ties_carry_no_information() -> None:
    """A pool with nothing to choose between cannot vouch for the selector, so it reports 0."""
    candidates = _candidates(task="t", trial=0, rewards=[1.0, 1.0, 1.0], selected=0)
    assert assert_selector_is_not_oracle(candidates) == 0.0


def test_a_unit_with_no_shipped_candidate_is_refused() -> None:
    candidates = _candidates(task="t", trial=0, rewards=[0.0, 1.0], selected=99)
    with pytest.raises(ValueError, match="selected_by_b4"):
        assert_selector_is_not_oracle(candidates)


def test_the_ceiling_sits_above_b4_on_the_fixture_pool() -> None:
    from bench.run_matrix import load_jsonl  # noqa: F401 - import kept local to the test

    index = index_rollouts(rollout_rows(), k=5)
    incident = sorted({task for (arm, task) in index if arm is VariantId.B4})[:10]
    b4 = aggregate_variant(
        index,
        variant=VariantId.B4,
        incident_task_ids=incident,
        control_task_ids=incident,
        k=5,
    )
    report = oracle_ceiling(
        candidate_rows(),
        incident_task_ids=incident,
        control_task_ids=incident,
        b4_result=b4,
    )
    assert report.result.variant is VariantId.ORACLE_CEILING
    assert report.result.uses_privileged_ground_truth is True
    assert report.result.pass_at_1 >= b4.pass_at_1
    assert 0.0 < report.b4_selector_agreement < 1.0


def test_the_ceiling_is_the_only_series_that_may_use_privileged_ground_truth() -> None:
    report = oracle_ceiling(
        candidate_rows(),
        incident_task_ids=[opaque_id("task", "transient_429_exhausts_retry_budget", 1001)],
        control_task_ids=[opaque_id("task", "transient_429_exhausts_retry_budget", 1001)],
    )
    with pytest.raises(OracleConflationError, match="DASHED REFERENCE LINE"):
        assert_no_oracle_among_arms([report.result], context="test")


def test_a_b4_row_claiming_privileged_ground_truth_is_refused_before_it_is_plotted() -> None:
    """`VariantResult` already refuses this; the guard means a bypassed path fails too."""

    class _Fake:
        variant = VariantId.B4
        uses_privileged_ground_truth = True

    with pytest.raises(OracleConflationError):
        assert_no_oracle_among_arms([_Fake()], context="test")  # type: ignore[list-item]


def test_mixed_candidate_counts_cannot_make_a_pass_at_n() -> None:
    candidates = _candidates(task="t", trial=0, rewards=[0.0, 1.0], selected=0)
    candidates += _candidates(task="t", trial=1, rewards=[0.0, 1.0, 0.5], selected=0)
    with pytest.raises(MetricIntegrityError, match="differing candidate counts"):
        oracle_ceiling(
            candidates,
            k=2,
            incident_task_ids=["t"],
            control_task_ids=["t"],
            allow_thin_k=True,
        )


def test_an_inconsistent_passed_full_flag_is_refused() -> None:
    """The oracle's pass bits come from `passed_full`, so a generous flag raises the ceiling.

    The same relaxed-protocol hazard `index_rollouts` refuses for arms, which had no
    equivalent on the candidate pool: a ceiling drawn above the arms because its pass flags
    were wrong is the most misleading version of this chart.
    """
    candidates = _candidates(task="t", trial=0, rewards=[0.0, 1.0], selected=0)
    generous = candidates[0].model_copy(update={"passed_full": True})
    with pytest.raises(MetricIntegrityError, match="inconsistent with"):
        oracle_ceiling(
            [generous, candidates[1]],
            k=1,
            incident_task_ids=["t"],
            control_task_ids=["t"],
            allow_thin_k=True,
        )


def test_the_ceiling_and_the_arms_are_scored_at_the_same_bar() -> None:
    """A ceiling at a looser threshold than the arms is not a ceiling over them."""
    candidates = [
        B4Candidate(
            task_id="t",
            trial_index=0,
            candidate_index=i,
            selector_score=0.5 - 0.01 * i,
            full_reward=reward,
            selected_by_b4=(i == 0),
            passed_full=reward >= 0.75,
        )
        for i, reward in enumerate([0.8, 1.0])
    ]
    report = oracle_ceiling(
        candidates,
        k=1,
        pass_threshold=0.75,
        incident_task_ids=["t"],
        control_task_ids=["t"],
        allow_thin_k=True,
    )
    assert report.result.pass_pow_k == 1.0
    # At the strict bar the same flags are inconsistent, and are refused rather than reused.
    with pytest.raises(MetricIntegrityError):
        oracle_ceiling(
            candidates,
            k=1,
            pass_threshold=1.0,
            incident_task_ids=["t"],
            control_task_ids=["t"],
            allow_thin_k=True,
        )
