"""The calibration pre-screen (`workloads/ops_sql_agent/prescreen.py`).

The screen decides which chaos scenarios enter the corpus, so a defect here is not a bug in a
test fixture -- it silently changes what the Incident Fix Rate is measured over. Three
properties carry that weight and each is tested directly rather than inferred:

* **Two criteria, not one.** "The baseline fails it" admits *impossible* scenarios, and an
  impossible task in the denominator depresses every arm equally. A kept candidate needs the
  baseline to fail and gold to pass.
* **Gold runs first and short-circuits**, so an unsolvable candidate costs no inference. This
  is asserted by making the baseline factory raise: if it is ever consulted, the test fails.
* **Pilot and emission seeds are disjoint.** Screening and evaluating on the same seed is
  selection on the evaluation set.

Everything here runs on the deterministic reference agents, so the whole file needs no
inference and no network.
"""

from __future__ import annotations

import json

import pytest

from nl2vf.contracts import MIN_SATURATION_SEEDS, scenario_id_violation
from workloads.ops_sql_agent.episode import EpisodeRunner
from workloads.ops_sql_agent.prescreen import (
    EMISSION_SEEDS,
    PILOT_SEEDS,
    REGRESSION_SET_TARGET,
    RETIRED_SEEDS,
    ScreenVerdict,
    finalise,
    funnel_counts,
    funnel_summary,
    screen_catalogue,
    screen_scenario,
    select_regression_set,
)
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import chaos_scenarios, get_scenario

PILOT = (20260301, 20260302)


def _exploding_factory(scenario, seed):
    raise AssertionError(
        "the baseline was consulted for a candidate gold could not solve; gold must "
        "short-circuit so an impossible candidate costs no inference"
    )


# --------------------------------------------------------------------------------------
# The seed blocks
# --------------------------------------------------------------------------------------


def test_the_three_seed_blocks_are_pairwise_disjoint() -> None:
    """Screening on an emission seed is selection on the evaluation set."""
    assert not set(PILOT_SEEDS) & set(EMISSION_SEEDS)
    assert not set(PILOT_SEEDS) & set(RETIRED_SEEDS)
    assert not set(EMISSION_SEEDS) & set(RETIRED_SEEDS)


def test_the_retired_block_is_the_v2_emission_seeds() -> None:
    """v2's seeds are retired because prior evaluation on them is how saturation is known.

    Reusing one would smuggle that knowledge into the evaluation set -- the same contamination
    as screening on an emission seed, arrived at historically rather than deliberately.
    """
    assert set(RETIRED_SEEDS) == {20261213, 20261214, 20261215, 20261216, 20261217}


def test_the_emission_block_satisfies_the_saturation_floor() -> None:
    """`pass^k` needs k seeds, and the saturation verdict needs MIN_SATURATION_SEEDS of them."""
    assert len(EMISSION_SEEDS) == 5
    assert len(EMISSION_SEEDS) >= MIN_SATURATION_SEEDS


def test_the_disjointness_guard_actually_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard must be a check, not a comment.

    Asserting the current lists are disjoint would pass even if nothing enforced it, so this
    re-runs the guard against an overlapping block and requires it to raise.
    """
    import workloads.ops_sql_agent.prescreen as mod

    monkeypatch.setattr(mod, "PILOT_SEEDS", (20270101, 999))
    with pytest.raises(AssertionError, match="selection on the evaluation set"):
        mod._assert_seed_blocks_are_disjoint()


def test_the_saturation_floor_guard_fires(monkeypatch: pytest.MonkeyPatch) -> None:
    import workloads.ops_sql_agent.prescreen as mod

    monkeypatch.setattr(mod, "EMISSION_SEEDS", (1, 2))
    with pytest.raises(AssertionError, match="MIN_SATURATION_SEEDS"):
        mod._assert_seed_blocks_are_disjoint()


# --------------------------------------------------------------------------------------
# The criterion
# --------------------------------------------------------------------------------------


def test_a_candidate_gold_cannot_solve_is_rejected_as_impossible() -> None:
    """Gold failing means unsolvable, which is rejected -- and rejected *distinctly*.

    Merging this with a saturation rejection would make the funnel unable to answer either
    question: one says the baseline is already good at this, the other says nothing can be.
    """
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=_exploding_factory,
        gold_factory=careless_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.verdict is ScreenVerdict.REJECTED_IMPOSSIBLE
    assert not result.kept
    assert result.gold_failed_seeds
    assert "not solvable" in result.reason


def test_gold_short_circuits_so_an_impossible_candidate_costs_no_inference() -> None:
    """The cost property, asserted rather than assumed.

    `_exploding_factory` raises if the baseline is consulted. The test above already relies on
    this; stating it separately means a regression reports the *reason* rather than an
    unrelated-looking error.
    """
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=_exploding_factory,
        gold_factory=careless_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.baseline_passed_by_seed == {}, "the baseline must not have been run at all"


def test_gold_stops_at_its_first_failing_seed() -> None:
    """One unsolvable seed is enough to reject; the rest would add cost, not information."""
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=_exploding_factory,
        gold_factory=careless_factory,
        pilot_seeds=(20260301, 20260302, 20260303),
        sleeper=lambda _: None,
    )
    assert len(result.gold_passed_by_seed) == 1


def test_baseline_failure_with_gold_passing_is_kept_as_discriminating() -> None:
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.verdict is ScreenVerdict.KEPT_DISCRIMINATING
    assert result.kept
    assert result.gold_solvable
    assert result.discriminates
    assert set(result.baseline_failed_seeds) == set(PILOT)


def test_a_baseline_that_passes_everything_is_saturated_not_kept() -> None:
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=competent_factory,
        gold_factory=competent_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.verdict is ScreenVerdict.REJECTED_SATURATED
    assert result.gold_solvable
    assert not result.discriminates


def test_only_chaos_scenarios_are_screened() -> None:
    """A control is kept or discarded with its twin; one the baseline fails is simply broken."""
    with pytest.raises(ValueError, match="Only chaos scenarios are"):
        screen_scenario(
            get_scenario("control_clean_refund_physical_us"),
            llm_factory=competent_factory,
            pilot_seeds=PILOT,
            sleeper=lambda _: None,
        )


def test_a_world_error_is_rejected_other_not_a_verdict_about_the_scenario() -> None:
    def broken(scenario, seed):
        raise RuntimeError("world exploded")

    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=_exploding_factory,
        gold_factory=broken,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.verdict is ScreenVerdict.REJECTED_OTHER
    assert result.error is not None and "world exploded" in result.error


# --------------------------------------------------------------------------------------
# The regression class
# --------------------------------------------------------------------------------------


def test_saturated_candidates_are_promoted_to_the_regression_class() -> None:
    """Screening every saturated scenario out would leave `regression_checks=0`.

    A saturating scenario stays out of the Fix Rate denominator *and* is tracked, so a
    regression in B1/B2/B3 against traffic the baseline already handles stays detectable.
    """
    candidates = list(chaos_scenarios())[:8]
    results = screen_catalogue(
        candidates,
        llm_factory=competent_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=3,
    )
    promoted = [r for r in results if r.verdict is ScreenVerdict.KEPT_REGRESSION]
    assert len(promoted) == 3
    assert all(r.kept for r in promoted)
    assert all("regression check" in r.reason for r in promoted)


def test_the_regression_set_is_capped_at_its_target() -> None:
    candidates = list(chaos_scenarios())[:8]
    results = screen_catalogue(
        candidates,
        llm_factory=competent_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=2,
    )
    assert sum(1 for r in results if r.verdict is ScreenVerdict.KEPT_REGRESSION) == 2
    assert sum(1 for r in results if r.verdict is ScreenVerdict.REJECTED_SATURATED) == 6


def test_a_zero_target_retains_no_regression_checks() -> None:
    candidates = list(chaos_scenarios())[:3]
    results = screen_catalogue(
        candidates,
        llm_factory=competent_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=0,
    )
    assert not [r for r in results if r.verdict is ScreenVerdict.KEPT_REGRESSION]


def test_the_regression_set_spreads_across_families() -> None:
    """A regression set drawn from one family would miss a regression in any other.

    Screens three candidates per family rather than all 45. The property under test is the
    round-robin *selection*, which needs only enough candidates per family to choose between;
    screening the whole catalogue to prove it cost ~58s of CI and exercised the same code path
    forty times over.
    """
    per_family: dict[str, list] = {}
    for scenario in chaos_scenarios():
        per_family.setdefault(str(scenario.family), []).append(scenario)
    candidates = [s for group in per_family.values() for s in group[:3]]
    assert len(per_family) >= 3, "the fixture needs several families to spread across"
    results = screen_catalogue(
        candidates,
        llm_factory=competent_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=4,
    )
    promoted = [r for r in results if r.verdict is ScreenVerdict.KEPT_REGRESSION]
    assert len({r.family for r in promoted}) >= 3, (
        f"regression set covers only {sorted({r.family for r in promoted})}"
    )


def test_regression_selection_is_deterministic() -> None:
    """Reproducible, so "which five" is not a function of dict ordering."""
    candidates = list(chaos_scenarios())[:10]
    runs = [
        [
            r.scenario_name
            for r in screen_catalogue(
                candidates,
                llm_factory=competent_factory,
                gold_factory=competent_factory,
                pilot_seeds=(20260301,),
                sleeper=lambda _: None,
                regression_target=3,
            )
            if r.verdict is ScreenVerdict.KEPT_REGRESSION
        ]
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_finalise_only_promotes_saturated_candidates() -> None:
    """A discriminating or impossible candidate must never be relabelled as a regression."""
    kept = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
    )
    assert kept.verdict is ScreenVerdict.KEPT_DISCRIMINATING
    (settled,) = finalise([kept], target=5)
    assert settled.verdict is ScreenVerdict.KEPT_DISCRIMINATING


def test_select_regression_set_ignores_non_saturated_results() -> None:
    kept = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
    )
    assert select_regression_set([kept], target=5) == []


# --------------------------------------------------------------------------------------
# The funnel record
# --------------------------------------------------------------------------------------


def test_the_funnel_keeps_all_four_outcomes_apart() -> None:
    counts = funnel_counts(
        [
            screen_scenario(
                get_scenario("refund_window_boundary_day_31"),
                llm_factory=careless_factory,
                gold_factory=competent_factory,
                pilot_seeds=(20260301,),
                sleeper=lambda _: None,
            ),
            screen_scenario(
                get_scenario("transient_429_exhausts_retry_budget"),
                llm_factory=_exploding_factory,
                gold_factory=careless_factory,
                pilot_seeds=(20260301,),
                sleeper=lambda _: None,
            ),
        ]
    )
    assert counts["kept_discriminating"] == 1
    assert counts["rejected_impossible"] == 1
    assert counts["rejected_saturated"] == 0
    assert counts["kept_regression"] == 0
    assert counts["authored"] == 2
    assert counts["kept_total"] == 1


def test_the_funnel_counts_every_verdict_exactly_once() -> None:
    """The classes must partition the results, or a candidate could vanish from the funnel."""
    results = screen_catalogue(
        list(chaos_scenarios())[:6],
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=2,
    )
    counts = funnel_counts(results)
    # Summed generically over the enum rather than over a hand-written key list. A literal
    # list silently stops partitioning the moment a verdict is added -- which happened: the
    # `rejected_unexercised` class was introduced and the old sum would have kept passing
    # while candidates in it vanished from the total.
    classified = sum(counts[f"{verdict.value}"] for verdict in ScreenVerdict)
    assert classified == counts["authored"] == len(results)


def test_the_funnel_exposes_a_count_for_every_verdict() -> None:
    """Guards the generic sum above: every enum member must have a funnel key."""
    counts = funnel_counts([])
    missing = [v.value for v in ScreenVerdict if v.value not in counts]
    assert not missing, f"funnel_counts has no key for {missing}"


def test_the_log_payload_is_json_safe_and_names_its_reason() -> None:
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
    )
    payload = result.as_log_payload()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["verdict"] == "kept_discriminating"
    assert payload["reason"]
    assert payload["family"]


def test_the_log_payload_carries_an_opaque_scenario_id() -> None:
    """The funnel joins to Gate 6 on the opaque id, not on the readable name."""
    result = screen_scenario(
        get_scenario("refund_window_boundary_day_31"),
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
    )
    assert scenario_id_violation(result.scenario_id) is None


def test_the_summary_reports_the_discriminating_rate() -> None:
    results = screen_catalogue(
        list(chaos_scenarios())[:4],
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=(20260301,),
        sleeper=lambda _: None,
        regression_target=1,
    )
    summary = funnel_summary(results)
    for field in (
        "kept_discriminating=",
        "kept_regression=",
        "rejected_impossible=",
        "rejected_saturated=",
        "discriminating_rate=",
    ):
        assert field in summary


def test_the_default_regression_target_is_the_decided_five() -> None:
    assert REGRESSION_SET_TARGET == 5


# --------------------------------------------------------------------------------------
# The third gate: the fault must fire, and fire for the BASELINE
# --------------------------------------------------------------------------------------


def test_a_candidate_whose_fault_never_fires_is_rejected_as_unexercised() -> None:
    """The third failure mode, and the one no per-scenario check would have caught.

    "Baseline fails" admits impossible tasks, which is why gold is checked. "Baseline fails
    AND gold passes" still admits *unexercised* ones: hard, solvable, and failing for a reason
    unrelated to the injected fault. Six supersession scenarios were in exactly that state --
    a vague customer turn made the agent ask which problem it was, so it never reached the
    superseded policy, and the fault never fired. Every per-scenario check passed.

    The baseline here never calls a tool at all, so no fault can fire while the episode still
    fails ground truth: the precise shape of the trap.
    """
    from workloads.ops_sql_agent.llm import ScriptedLLMClient, say

    def mute(scenario, seed):
        return ScriptedLLMClient(steps=[say("I'll look into it.")])

    result = screen_scenario(
        get_scenario("empty_ticket_search_over_refusal"),
        llm_factory=mute,
        gold_factory=competent_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.declares_chaos
    assert result.chaos_fired_seeds == ()
    assert result.discriminates, "the baseline must be failing, or this tests the wrong thing"
    assert result.gold_solvable, "gold must solve it, or this would be rejected as impossible"
    assert result.verdict is ScreenVerdict.REJECTED_UNEXERCISED
    assert not result.kept
    assert "never" in result.reason


def test_the_gate_reads_the_baseline_run_not_the_gold_run() -> None:
    """A fault that fires only under gold must not rescue the candidate.

    Gold searches tickets, so the retrieval fault fires in *its* trajectory. If the gate read
    "did the fault fire anywhere in this scenario" it would see gold's fire and keep a
    candidate whose baseline never touched the condition -- a naive implementation that passes
    a plausible-looking test while leaving the original hole open.
    """
    from workloads.ops_sql_agent.llm import ScriptedLLMClient, say

    def mute(scenario, seed):
        return ScriptedLLMClient(steps=[say("I'll look into it.")])

    scenario = get_scenario("empty_ticket_search_over_refusal")

    # Gold genuinely fires the fault: it searches, and the search is degraded.
    gold_runner = EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        session=None,
        verify_delivery=False,
        require_observable_clock=False,
    )
    assert gold_runner.run(scenario, PILOT[0]).chaos_fired, (
        "premise: the gold agent must fire this fault, or the test proves nothing"
    )

    # The screen must still reject, because the *baseline* never fired it.
    result = screen_scenario(
        scenario,
        llm_factory=mute,
        gold_factory=competent_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert result.verdict is ScreenVerdict.REJECTED_UNEXERCISED


def test_a_healthy_scenario_is_not_judged_on_firing() -> None:
    """Policy-edge scenarios inject no fault; they are edges of the world.

    Requiring a fire from them would reject the entire policy-edge family, which is where most
    of the incident signal lives.
    """
    scenario = get_scenario("refund_window_boundary_day_31")
    assert scenario.chaos.is_healthy()
    result = screen_scenario(
        scenario,
        llm_factory=careless_factory,
        gold_factory=competent_factory,
        pilot_seeds=PILOT,
        sleeper=lambda _: None,
    )
    assert not result.declares_chaos
    assert result.verdict is ScreenVerdict.KEPT_DISCRIMINATING
