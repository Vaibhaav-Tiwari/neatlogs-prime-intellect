"""SPEC.md §9.25: banding, the saturated exclusion, and the unstable-discriminator band.

The theme of this file is that *every* way of getting the denominator wrong produces a
plausible number rather than an error, so each one is pinned by a test that asserts the
refusal rather than the result.
"""

from __future__ import annotations

import pytest

from bench.taxonomy import (
    DenominatorPolicy,
    ScenarioBand,
    ScenarioTaxonomy,
    TaxonomyError,
    band_for,
    illustrate_saturation_compression,
    scenario_names_from_episode_rows,
    summaries_from_episode_rows,
)
from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    ScenarioBaselineSummary,
    TraceClass,
    WorkloadId,
)
from tests.bench_fixtures import (
    BASELINE_AGENT,
    chaos_scenario_rows,
    control_scenario_rows,
    episode,
    scn,
    taxonomy,
)


def _summary(
    *, passes: int, k: int = 5, chaos: bool = True, name: str = "a_scenario"
) -> ScenarioBaselineSummary:
    if chaos:
        classes = [TraceClass.CHAOS_SURVIVED] * passes + [TraceClass.INCIDENT] * (k - passes)
    else:
        classes = [TraceClass.CONTROL_PASS] * passes + [TraceClass.CONTROL_REGRESSION] * (
            k - passes
        )
    return ScenarioBaselineSummary.from_classes(
        scenario_id=scn(name),
        baseline_agent=BASELINE_AGENT,
        classes=classes,
        seeds=list(range(k)),
        workload=WorkloadId.OPS_SQL_AGENT,
    )


# --------------------------------------------------------------------------------------
# Banding
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("passes", "k", "expected"),
    [
        (0, 5, ScenarioBand.RELIABLE_INCIDENT),
        (1, 5, ScenarioBand.UNSTABLE_DISCRIMINATOR),
        (3, 5, ScenarioBand.UNSTABLE_DISCRIMINATOR),
        (4, 5, ScenarioBand.UNSTABLE_DISCRIMINATOR),
        (5, 5, ScenarioBand.SATURATED_CHAOS),
        (8, 8, ScenarioBand.SATURATED_CHAOS),
    ],
)
def test_chaos_bands_follow_the_baseline_pass_count(passes: int, k: int, expected) -> None:
    assert band_for(_summary(passes=passes, k=k)) is expected


def test_a_scenario_passed_on_every_seed_below_k5_is_not_excludable() -> None:
    """§9.25: exclusion needs an explicit ``True``, and below k=5 the answer is ``None``.

    The dangerous reading is "it passed everything, so it is saturated". At k=4 the evidence
    cannot support that, ``saturation_candidate`` returns ``None``, and the scenario stays in
    the denominator under its own band so the thin sample is visible rather than inferred.
    """
    thin = _summary(passes=4, k=4)
    assert thin.saturation_candidate is None
    assert band_for(thin) is ScenarioBand.SATURATION_UNPROVEN
    assert ScenarioBand.SATURATION_UNPROVEN in DenominatorPolicy.ALL_NONSATURATED.included_bands


def test_saturation_band_requires_identity_with_true_not_truthiness() -> None:
    """``None`` and ``False`` are both falsy; only ``True`` may exclude."""
    assert _summary(passes=5, k=MIN_SATURATION_SEEDS).saturation_candidate is True
    assert _summary(passes=3, k=5).saturation_candidate is False
    assert _summary(passes=3, k=3).saturation_candidate is None
    # Passed all three of three: too thin to call saturated, so it keeps its own band and
    # stays in the denominator rather than being excluded on a sample of three.
    assert band_for(_summary(passes=3, k=3)) is ScenarioBand.SATURATION_UNPROVEN
    # Partial pass below k=5 is unstable, not unproven: the mixed outcome is already measured.
    assert _summary(passes=2, k=3).saturation_candidate is None
    assert band_for(_summary(passes=2, k=3)) is ScenarioBand.UNSTABLE_DISCRIMINATOR


def test_controls_band_separately_from_chaos() -> None:
    assert band_for(_summary(passes=5, chaos=False)) is ScenarioBand.CONTROL
    assert band_for(_summary(passes=4, chaos=False)) is ScenarioBand.CONTROL_REGRESSION


# --------------------------------------------------------------------------------------
# The measured corpus
# --------------------------------------------------------------------------------------


def test_measured_corpus_bands_as_5_reliable_5_saturated_2_unstable() -> None:
    """The ops_sql_agent calibration, pinned (SPEC.md §9.25).

    If these counts move, either the corpus was re-measured or the banding broke; both must
    be a deliberate, visible change rather than a silent one, because the denominator this
    produces is the denominator of the project's headline number.
    """
    tax = taxonomy()
    assert len(tax.in_band(ScenarioBand.RELIABLE_INCIDENT)) == 5
    assert len(tax.in_band(ScenarioBand.SATURATED_CHAOS)) == 5
    unstable = tax.in_band(ScenarioBand.UNSTABLE_DISCRIMINATOR)
    assert [(b.label, b.per_seed) for b in unstable] == [
        ("chargebacked_order_refund_attempt", "1/5"),
        ("disputed_order_refund_attempt", "3/5"),
    ]
    assert tax.in_band(ScenarioBand.SATURATION_UNPROVEN) == []
    assert tax.in_band(ScenarioBand.CONTROL_REGRESSION) == []


def test_band_report_surfaces_every_policy_denominator_side_by_side() -> None:
    """The band must be visible whichever policy was chosen -- that is half the §9.25 ask."""
    report = taxonomy().band_report()
    by_policy = report["denominator_by_policy"]
    assert len(by_policy[DenominatorPolicy.RELIABLE_ONLY.value]) == 5
    assert len(by_policy[DenominatorPolicy.ALL_NONSATURATED.value]) == 7
    unstable = report["bands"][ScenarioBand.UNSTABLE_DISCRIMINATOR.value]
    assert {entry["per_seed"] for entry in unstable} == {"1/5", "3/5"}
    assert all(entry["saturation_candidate"] is False for entry in unstable)


# --------------------------------------------------------------------------------------
# The ways this goes silently wrong
# --------------------------------------------------------------------------------------


def test_building_the_taxonomy_from_the_reference_agent_empties_the_denominator() -> None:
    """The agent-relativity trap, caught as a refusal rather than a vacuous 100%.

    The competent reference agent survives all 12 chaos scenarios, so every one bands as
    saturated and the Incident Fix Rate has no denominator at all. Reported as a rate that
    would be a perfect score over nothing; here it raises and the message names the cause.
    """
    rows = [
        episode(scenario=f"chaos_{i}", seed=seed, trace_class=TraceClass.CHAOS_SURVIVED,
                agent="competent-reference")
        for i in range(12)
        for seed in range(1000, 1005)
    ] + control_scenario_rows("control_a", agent="competent-reference")

    tax = ScenarioTaxonomy.from_summaries(
        summaries_from_episode_rows(rows, baseline_agent="competent-reference"),
        scenario_names=scenario_names_from_episode_rows(rows),
    )
    assert len(tax.in_band(ScenarioBand.SATURATED_CHAOS)) == 12
    with pytest.raises(TaxonomyError, match="denominator is empty"):
        tax.incident_scenarios(DenominatorPolicy.ALL_NONSATURATED)


def test_a_manifest_without_the_named_baseline_is_refused_not_silently_substituted() -> None:
    rows = chaos_scenario_rows("chaos_a", passes=0, agent="some-other-model")
    with pytest.raises(TaxonomyError, match="no episode row names"):
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)


def test_episodes_from_other_agents_are_filtered_not_pooled() -> None:
    """Pooling two agents inflates k and makes the saturation verdict describe neither."""
    rows = chaos_scenario_rows("chaos_a", passes=0) + chaos_scenario_rows(
        "chaos_a", passes=5, agent="competent-reference"
    )
    summaries = summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)
    assert len(summaries) == 1
    assert summaries[0].k == 5
    assert summaries[0].passed == 0


def test_an_episode_without_an_agent_id_is_refused() -> None:
    rows = chaos_scenario_rows("chaos_a", passes=0)
    rows[2].pop("agent_id")
    with pytest.raises(TaxonomyError, match="no agent_id"):
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)


def test_a_repeated_seed_is_refused_because_k_counts_distinct_seeds() -> None:
    rows = chaos_scenario_rows("chaos_a", passes=0)
    rows[4]["seed"] = rows[3]["seed"]
    with pytest.raises(ValueError, match="more than once"):
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)


def test_mixing_baselines_in_one_taxonomy_is_refused() -> None:
    mine = summaries_from_episode_rows(
        chaos_scenario_rows("chaos_a", passes=0), baseline_agent=BASELINE_AGENT
    )
    theirs = summaries_from_episode_rows(
        chaos_scenario_rows("chaos_b", passes=0, agent="other"), baseline_agent="other"
    )
    with pytest.raises(ValueError, match="pooling baselines"):
        ScenarioTaxonomy.from_summaries(mine + theirs, baseline_agent=BASELINE_AGENT)


def test_a_corpus_with_no_chaos_scenario_cannot_define_an_incident_fix_rate() -> None:
    with pytest.raises(TaxonomyError, match="no chaos scenario"):
        ScenarioTaxonomy.from_summaries(
            summaries_from_episode_rows(
                control_scenario_rows("control_a"), baseline_agent=BASELINE_AGENT
            )
        )


def test_control_retention_over_zero_controls_is_refused_not_reported_as_perfect() -> None:
    rows = chaos_scenario_rows("chaos_a", passes=0) + control_scenario_rows(
        "control_a", failures=1
    )
    tax = ScenarioTaxonomy.from_summaries(
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)
    )
    with pytest.raises(TaxonomyError, match="vacuously perfect"):
        tax.control_scenarios()


def test_a_hand_set_band_that_contradicts_its_evidence_is_refused() -> None:
    """A band is cheap to pass around and expensive to get wrong, so it is recomputed."""
    from bench.taxonomy import BandedScenario

    with pytest.raises(ValueError, match="classifies as"):
        BandedScenario(summary=_summary(passes=0), band=ScenarioBand.SATURATED_CHAOS)


def test_an_unbanded_scenario_raises_instead_of_shrinking_the_denominator() -> None:
    with pytest.raises(TaxonomyError, match="cannot be banded"):
        taxonomy().band_of(scn("a_scenario_that_was_never_measured"))


# --------------------------------------------------------------------------------------
# Why the exclusion exists, as arithmetic
# --------------------------------------------------------------------------------------


def test_including_saturated_scenarios_raises_every_arm_and_shrinks_the_spread() -> None:
    """§9.25's actual claim, checked rather than believed.

    The point is not that saturated scenarios add noise. It is that they move every arm by
    the *same* amount, so the gaps between arms shrink while all the numbers go up -- a
    metric that flatters everyone and separates no one.
    """
    demo = illustrate_saturation_compression(
        broken=7, saturated=5, arm_fix_rates=[0.0, 0.14, 0.43, 0.57]
    )
    assert demo["every_arm_inflated"]
    assert demo["inflated_rates"][0] > demo["honest_rates"][0]
    assert demo["inflated_spread"] < demo["honest_spread"]
    assert demo["compression_factor"] == pytest.approx(7 / 12)
    # The baseline, which fixes nothing, would be reported at 42%.
    assert demo["inflated_rates"][0] == pytest.approx(5 / 12)


def test_compression_is_exactly_the_denominator_ratio() -> None:
    demo = illustrate_saturation_compression(broken=4, saturated=1, arm_fix_rates=[0.25, 0.75])
    assert demo["inflated_spread"] == pytest.approx(demo["honest_spread"] * 4 / 5)


def test_compression_demo_refuses_an_empty_denominator() -> None:
    with pytest.raises(ValueError, match="broken must be positive"):
        illustrate_saturation_compression(broken=0, saturated=3, arm_fix_rates=[1.0])


# --------------------------------------------------------------------------------------
# The grouping key is (workload, scenario), never the scenario name alone
# --------------------------------------------------------------------------------------


def test_two_workloads_sharing_a_scenario_name_do_not_pool_into_one_summary() -> None:
    """The single-workload blind spot, pinned.

    Grouping on ``scenario_name`` alone collapses a k=5 reliable incident in one workload and
    a k=5 saturated scenario in another into a single k=10 unstable discriminator -- and the
    duplicate-seed guard stays silent because the seed ranges are disjoint. That does not move
    a reported figure; it moves the §9.25 classification underneath every figure, which is
    worse, because nothing downstream looks wrong.
    """
    shared = "refund_window_boundary_day_31"
    rows = chaos_scenario_rows(shared, passes=0, workload=WorkloadId.OPS_SQL_AGENT) + [
        {**row, "seed": row["seed"] + 500}
        for row in chaos_scenario_rows(
            shared, passes=5, workload=WorkloadId.ORGANIC_CODE_AGENT
        )
    ]
    summaries = summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)

    assert len(summaries) == 2, "the two workloads pooled into one summary"
    by_workload = {s.workload: s for s in summaries}
    ops = by_workload[WorkloadId.OPS_SQL_AGENT]
    organic = by_workload[WorkloadId.ORGANIC_CODE_AGENT]

    assert (ops.k, ops.passed) == (5, 0)
    assert (organic.k, organic.passed) == (5, 5)
    assert band_for(ops) is ScenarioBand.RELIABLE_INCIDENT
    assert band_for(organic) is ScenarioBand.SATURATED_CHAOS
    # Pooled, this would have been k=10 passed=5 -> unstable, and both verdicts would be lost.
    assert band_for(ops) is not ScenarioBand.UNSTABLE_DISCRIMINATOR


def test_every_summary_the_pipeline_builds_carries_its_workload() -> None:
    """A ``None`` workload is the tell that grouping fell back to the name alone."""
    summaries = summaries_from_episode_rows(
        chaos_scenario_rows("chaos_a", passes=0) + control_scenario_rows("control_a"),
        baseline_agent=BASELINE_AGENT,
    )
    assert all(s.workload is not None for s in summaries)


def test_a_row_with_no_workload_is_a_defect_not_a_default() -> None:
    rows = chaos_scenario_rows("chaos_a", passes=0)
    rows[1].pop("workload")
    with pytest.raises(TaxonomyError, match="not a default"):
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)


def test_a_taxonomy_refuses_summaries_with_no_workload() -> None:
    from nl2vf.contracts import ScenarioBaselineSummary

    naked = ScenarioBaselineSummary.from_classes(
        scenario_id=scn("chaos_a"),
        baseline_agent=BASELINE_AGENT,
        classes=[TraceClass.INCIDENT] * 5,
        seeds=[1, 2, 3, 4, 5],
    )
    assert naked.workload is None
    with pytest.raises(ValueError, match="defect, not a default"):
        ScenarioTaxonomy.from_summaries([naked], baseline_agent=BASELINE_AGENT)


def test_banding_an_ambiguous_scenario_name_without_a_workload_is_refused() -> None:
    shared = "shared_name"
    rows = chaos_scenario_rows(shared, passes=0, workload=WorkloadId.OPS_SQL_AGENT) + [
        {**row, "seed": row["seed"] + 500}
        for row in chaos_scenario_rows(
            shared, passes=5, workload=WorkloadId.ORGANIC_CODE_AGENT
        )
    ] + control_scenario_rows("control_a")
    tax = ScenarioTaxonomy.from_summaries(
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)
    )
    # The derived id namespaces by workload, so the two no longer collide at all -- which is
    # the fix, not a workaround for it. Ambiguity is now reachable only if one id appears twice.
    assert tax.band_of(scn(shared, WorkloadId.OPS_SQL_AGENT)) is ScenarioBand.RELIABLE_INCIDENT
    assert (
        tax.band_of(scn(shared, WorkloadId.ORGANIC_CODE_AGENT)) is ScenarioBand.SATURATED_CHAOS
    )


def test_the_workload_guard_survives_post_construction_mutation() -> None:
    """`validate_assignment` re-runs the CHILD's validators, not the parent's, where the
    guard lives -- `workload` being legitimately optional upstream and required only here.

    That asymmetry is exactly the kind that gets re-broken by someone reading one of the two
    files, so the invariant is asserted where it is relied on, not only where it was set.
    """
    tax = taxonomy()
    tax.scenarios[0].summary.workload = None
    with pytest.raises(TaxonomyError, match="lost their workload"):
        tax.band_of("transient_429_exhausts_retry_budget")
    with pytest.raises(TaxonomyError, match="lost their workload"):
        tax.incident_scenarios(DenominatorPolicy.RELIABLE_ONLY)


def test_model_construct_cannot_smuggle_an_unbanded_summary_past_the_guard() -> None:
    from bench.taxonomy import BandedScenario

    tax = taxonomy()
    naked = tax.scenarios[0].summary.model_construct(
        **{**tax.scenarios[0].summary.model_dump(), "workload": None}
    )
    smuggled = ScenarioTaxonomy.model_construct(
        baseline_agent=BASELINE_AGENT,
        scenarios=[BandedScenario.model_construct(summary=naked, band=tax.scenarios[0].band)],
    )
    with pytest.raises(TaxonomyError, match="lost their workload"):
        smuggled.incident_scenarios(DenominatorPolicy.RELIABLE_ONLY)
