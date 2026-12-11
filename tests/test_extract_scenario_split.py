"""The scenario-atomic split for a multi-seed corpus.

The property that matters: **no scenario straddles the firewall.** A holdout containing seed 3
of a scenario whose seeds 1, 2, 4 and 5 are in compile is not a held-out scenario -- the
compiled task was built from four runs of the same world. Everything else here protects that.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nl2vf.contracts import TraceClass, TraceOutcome
from nl2vf.extract.split import (
    SCENARIO_SPLIT_ALGORITHM_ID,
    ScenarioGroup,
    class_unstable_scenarios,
    group_scenarios,
    plan_scenario_split,
    seal_split,
)

# The real ops catalogue's shape: 12 chaos + 12 control scenarios over four families.
FAMILY_BY_INDEX = {
    0: "transient_http", 1: "transient_http", 2: "transient_http",
    3: "policy_edge", 4: "policy_edge", 5: "policy_edge",
    6: "policy_edge", 7: "policy_edge", 8: "policy_edge",
    9: "retrieval", 10: "retrieval", 11: "multi_turn",
}


def corpus(seeds: int = 5, flip: set[tuple[int, int]] | None = None) -> list[dict]:
    """``seeds`` episodes for each of 24 scenarios. ``flip`` makes (index, seed) survive chaos."""
    flip = flip or set()
    rows = []
    for index in range(24):
        chaos = index < 12
        family = FAMILY_BY_INDEX[index if chaos else index - 12]
        scenario = f"{'chaos' if chaos else 'control'}_{index:02d}"
        for seed in range(1, seeds + 1):
            if chaos:
                cls = (
                    TraceClass.CHAOS_SURVIVED
                    if (index, seed) in flip
                    else TraceClass.INCIDENT
                )
            else:
                cls = TraceClass.CONTROL_PASS
            rows.append(
                {
                    "incident_id": f"inc_{index:02d}",
                    "scenario": scenario,
                    "family": family,
                    "trace_id": f"{scenario}-s{seed}",
                    "outcome": cls.outcome,
                    "trace_class": cls.value,
                    "seed": seed,
                }
            )
    return rows


# ---------------------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------------------


def test_five_seeds_of_a_scenario_form_one_atom():
    groups = group_scenarios(corpus())
    assert len(groups) == 24, "24 scenarios, not 120 traces"
    assert all(len(g.trace_ids) == 5 for g in groups)
    assert {g.family for g in groups} == {
        "transient_http", "policy_edge", "retrieval", "multi_turn"
    }


def test_a_trace_with_no_scenario_becomes_its_own_atom():
    """Never silently merged into another scenario's group."""
    rows = [
        {"incident_id": "i", "trace_id": "orphan", "outcome": TraceOutcome.FAILING},
        {"incident_id": "i", "scenario": "s", "trace_id": "t1", "outcome": TraceOutcome.FAILING},
    ]
    groups = group_scenarios(rows)
    assert len(groups) == 2
    assert any(g.trace_ids == ("orphan",) for g in groups)


def test_a_trace_in_two_scenarios_is_refused():
    rows = [
        {"incident_id": "i", "scenario": "a", "trace_id": "t", "outcome": TraceOutcome.FAILING},
        {"incident_id": "i", "scenario": "b", "trace_id": "t", "outcome": TraceOutcome.FAILING},
    ]
    with pytest.raises(ValueError, match="cannot belong to two scenarios"):
        plan_scenario_split(group_scenarios(rows))


# ---------------------------------------------------------------------------------------
# The governing property
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("seeds", [1, 2, 3, 5, 8])
def test_no_scenario_ever_straddles_the_firewall(seeds: int):
    groups = group_scenarios(corpus(seeds=seeds))
    plan = plan_scenario_split(groups, seed=20261210)
    compile_ids, holdout_ids = set(plan.compile_trace_ids), set(plan.holdout_trace_ids)
    for group in groups:
        ids = set(group.trace_ids)
        on_compile = bool(ids & compile_ids)
        on_holdout = bool(ids & holdout_ids)
        assert not (on_compile and on_holdout), (
            f"scenario {group.scenario!r} straddles the firewall: "
            f"{sorted(ids & compile_ids)} in compile, {sorted(ids & holdout_ids)} in holdout. "
            f"A partially-held-out scenario is not held out."
        )


def test_every_trace_is_assigned_exactly_once():
    rows = corpus()
    plan = plan_scenario_split(group_scenarios(rows), seed=1)
    assert len(plan.compile_trace_ids) + len(plan.holdout_trace_ids) == len(rows)
    assert not set(plan.compile_trace_ids) & set(plan.holdout_trace_ids)


def test_the_split_is_deterministic_and_seed_sensitive():
    groups = group_scenarios(corpus())
    assert (
        plan_scenario_split(groups, seed=20261210).holdout_trace_ids
        == plan_scenario_split(groups, seed=20261210).holdout_trace_ids
    )
    assert (
        plan_scenario_split(groups, seed=20261210).holdout_trace_ids
        != plan_scenario_split(groups, seed=7).holdout_trace_ids
    )


def test_scenario_order_does_not_affect_the_split():
    rows = corpus()
    forward = plan_scenario_split(group_scenarios(rows), seed=3)
    backward = plan_scenario_split(group_scenarios(list(reversed(rows))), seed=3)
    assert forward.holdout_trace_ids == backward.holdout_trace_ids


def test_adding_a_family_does_not_reshuffle_the_others():
    """Each stratum permutes from its own key, so a later corpus cannot move frozen scenarios."""
    base = corpus()
    grown = base + [
        {
            "incident_id": "inc_new", "scenario": "chaos_new", "family": "brand_new",
            "trace_id": f"chaos_new-s{s}", "outcome": TraceOutcome.FAILING,
            "trace_class": TraceClass.INCIDENT.value, "seed": s,
        }
        for s in range(1, 6)
    ]
    before = plan_scenario_split(group_scenarios(base), seed=5)
    after = plan_scenario_split(group_scenarios(grown), seed=5)
    policy_before = {t for t in before.holdout_trace_ids if t.startswith(("chaos_0", "control_0"))}
    policy_after = {t for t in after.holdout_trace_ids if t.startswith(("chaos_0", "control_0"))}
    assert policy_before == policy_after


# ---------------------------------------------------------------------------------------
# Stratification by family, and its forced limitation
# ---------------------------------------------------------------------------------------


def test_strata_are_family_crossed_with_outcome_not_incident():
    """Measured reason: one scenario per incident makes every incident stratum n=1.

    With ``(incident, outcome)`` strata and scenarios as atoms, every stratum has a single
    member, the rounding rule sends it wholly to compile, and the 120-trace corpus produced a
    **0.21** achieved holdout. Family is the coarser axis we actually care about preserving.
    """
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    assert plan.algorithm == SCENARIO_SPLIT_ALGORITHM_ID
    keys = {(s["family"], s["outcome"]) for s in plan.strata}
    assert keys == {
        (f, o)
        for f in ("transient_http", "policy_edge", "retrieval", "multi_turn")
        for o in ("failing", "passing")
    }
    assert plan.achieved_holdout_fraction > 0.3


def test_a_single_scenario_family_cannot_be_held_out_and_that_is_reported():
    """``multi_turn`` has exactly one chaos and one control scenario in the real catalogue.

    A one-scenario stratum cannot be split without losing a side, so the rounding rule sends it
    to compile. **Consequence Agent 6 must know: the holdout says nothing about the multi-turn
    failure mode.** Pinned here so it is a stated limitation rather than a surprise in §6.
    """
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    singletons = [s for s in plan.strata if s["size"] == 1]
    assert {s["family"] for s in singletons} == {"multi_turn"}
    for stratum in singletons:
        assert stratum["holdout"] == [], "a 1-scenario stratum has no holdout side"
        assert stratum["compile"], "and keeps its compile side"
    multi_turn_held_out = [
        t for s in plan.strata if s["family"] == "multi_turn" for t in s["holdout"]
    ]
    assert multi_turn_held_out == []


def test_larger_families_are_represented_on_both_sides():
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    for stratum in plan.strata:
        if stratum["size"] >= 2:
            assert stratum["compile"] and stratum["holdout"], stratum["family"]


# ---------------------------------------------------------------------------------------
# Class instability
# ---------------------------------------------------------------------------------------


def test_a_scenario_that_flips_class_across_seeds_is_flagged():
    """``chargebacked_order_refund_attempt`` was measured flipping between runs."""
    groups = group_scenarios(corpus(flip={(3, 2), (3, 4)}))
    unstable = class_unstable_scenarios(groups)
    assert len(unstable) == 1
    assert unstable[0]["scenario"] == "chaos_03"
    assert unstable[0]["classes"] == {"incident": 3, "chaos_survived": 2}
    assert unstable[0]["outcome_mixed"] is True
    assert "near the agent's decision boundary" in unstable[0]["note"]
    assert "NAMED baseline" in unstable[0]["note"]


def test_a_stable_corpus_flags_nothing():
    assert class_unstable_scenarios(group_scenarios(corpus())) == []


def test_a_flipping_scenario_still_moves_as_one_unit():
    """Mixed classes travel with the scenario; they do not split it."""
    groups = group_scenarios(corpus(flip={(3, 2), (3, 4)}))
    plan = plan_scenario_split(groups, seed=20261210)
    flipper = next(g for g in groups if g.scenario == "chaos_03")
    ids = set(flipper.trace_ids)
    assert ids <= set(plan.compile_trace_ids) or ids <= set(plan.holdout_trace_ids)


def test_dominant_outcome_breaks_ties_towards_failing():
    """A scenario that failed half its seeds is stratified as failing, not passing.

    Conservative on purpose: an evenly-split scenario still contains real failures, and
    treating it as a control would put a failing trace in the non-regression bucket.
    """
    group = ScenarioGroup(
        incident_id="i", scenario="s", trace_ids=("a", "b"),
        outcomes=(TraceOutcome.FAILING, TraceOutcome.PASSING),
    )
    assert group.dominant_outcome is TraceOutcome.FAILING
    assert group.is_outcome_mixed is True


# ---------------------------------------------------------------------------------------
# Sealing
# ---------------------------------------------------------------------------------------


def test_a_scenario_atomic_plan_seals_and_names_its_algorithm(tmp_path: Path):
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    lock = seal_split(plan, path=tmp_path / "holdout_lock.json")
    assert SCENARIO_SPLIT_ALGORITHM_ID in lock.note
    assert "LABEL PROVENANCE" in lock.note, "the labels caveat must still travel with the lock"
    assert len(lock.holdout_trace_ids) == len(plan.holdout_trace_ids)
    assert not set(lock.holdout_trace_ids) & set(lock.compile_trace_ids)


# ---------------------------------------------------------------------------------------
# Apportionment and note accuracy -- both found by review, so both pinned
# ---------------------------------------------------------------------------------------


def test_apportionment_lands_on_the_closest_achievable_fraction():
    """Per-stratum rounding gave 8 of 24 scenarios (33.3%) when 10 (41.67%) is reachable.

    The spec asks for 60/40, so the allocation that gets nearest without splitting an atom is
    the right one: |0.4167 - 0.4| = 0.0167 against |0.3333 - 0.4| = 0.0667.
    """
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    assert plan.achieved_holdout_fraction == pytest.approx(50 / 120)
    held_out_scenarios = sum(len(s["scenarios_holdout"]) for s in plan.strata)
    assert held_out_scenarios == 10, "10 of 24 scenarios is the closest achievable to 0.4"
    # And the neighbouring allocations really are further away.
    assert abs(10 / 24 - 0.4) < abs(9 / 24 - 0.4)
    assert abs(10 / 24 - 0.4) < abs(8 / 24 - 0.4)


def test_apportionment_never_empties_a_splittable_stratum():
    """Every stratum with 2+ atoms keeps at least one on each side."""
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    for stratum in plan.strata:
        if stratum["size"] >= 2:
            assert stratum["scenarios_compile"], stratum["family"]
            assert stratum["scenarios_holdout"], stratum["family"]


def test_apportionment_is_deterministic():
    groups = group_scenarios(corpus())
    a = plan_scenario_split(groups, seed=20261210)
    b = plan_scenario_split(groups, seed=20261210)
    assert a.holdout_trace_ids == b.holdout_trace_ids


def test_the_note_never_claims_a_direction_it_did_not_go():
    """Regression test for a contradiction found in the signed-artefact review.

    The v1 note hardcoded "the achieved share exceeds the target" -- carried into a v2 lock
    whose achieved share was BELOW target. A signed artefact whose own explanation contradicts
    its own figures is the exact class of error this project keeps catching.
    """
    # Below target: many single-atom strata force atoms to compile.
    rows = [
        {"incident_id": f"i{i}", "scenario": f"s{i}", "family": f"fam{i}",
         "trace_id": f"s{i}-t", "outcome": TraceOutcome.FAILING}
        for i in range(10)
    ]
    low = plan_scenario_split(group_scenarios(rows), seed=1)
    assert low.achieved_holdout_fraction < 0.4
    assert "below target" in low.note()
    assert "above target" not in low.note()

    high = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    assert high.achieved_holdout_fraction > 0.4
    assert "above target" in high.note()
    assert "below target" not in high.note()


def test_the_note_explains_the_quantisation_rather_than_asserting_a_mechanism():
    plan = plan_scenario_split(group_scenarios(corpus()), seed=20261210)
    note = plan.note()
    assert "SCENARIO-ATOMIC" in note
    assert "quantises in whole scenarios" in note
    assert "closest reachable" in note or "closest achievable" in note
