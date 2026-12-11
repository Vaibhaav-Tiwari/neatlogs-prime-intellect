"""Scoring and acceptance: the two places an unearned improvement would be rubber-stamped.

The acceptance rule's second clause does the work. Optimizing Incident Fix Rate alone has an
obvious degenerate solution -- refuse more -- and an evolutionary loop finds it long before it
finds a real fix, because an agent that escalates everything reproduces no incident signature.
Control Retention is what makes that solution score badly, so
:attr:`AcceptanceRule.control_tolerance` defaults to ``0.0`` and these tests pin that default.
"""

from __future__ import annotations

import dataclasses

import pytest

from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    SplitName,
    VariantId,
    WorkloadId,
    derive_scenario_id,
)
from nl2vf.optimize.admission import OptimizationTask
from nl2vf.optimize.backends.base import ObservableSignals, Rollout, RolloutBatch, TrajectoryView
from nl2vf.optimize.metrics import (
    PassRates,
    scenario_summaries,
    score_candidate,
    variant_result,
)
from nl2vf.optimize.pareto import AcceptanceRule, ParetoFrontier, dominates, frontier_from


def _rollout(
    task_id: str,
    *,
    chaos: bool,
    passed: bool,
    trial: int = 0,
    seed: int = 1,
    scenario: str | None = None,
) -> Rollout:
    return Rollout(
        task=OptimizationTask(
            task_id=task_id,
            chaos=chaos,
            seed=seed,
            scenario_id=scenario or task_id,
            workload=WorkloadId.OPS_SQL_AGENT,
            # Standing in for what the scenario catalogue carries. Derived HERE, in a test,
            # because `scenario_summaries()` no longer derives anything -- it only validates
            # and groups. These synthetic names ("sat", "hard") are not in the real catalogue,
            # so there is no Scenario object to carry a key from.
            opaque_scenario_id=derive_scenario_id(
                workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario or task_id
            ),
        ),
        trial_index=trial,
        passed=passed,
        reward=1.0 if passed else 0.0,
        observable=ObservableSignals(produced_final_answer=True),
        trajectory=TrajectoryView(),
        harness_version=3,
    )


def _batch(rollouts, candidate_id: str = "c", cost: float = 0.0) -> RolloutBatch:
    return RolloutBatch(
        candidate_id=candidate_id,
        harness_version=3,
        rollouts=tuple(rollouts),
        cost_usd=cost,
    )


# ------------------------------------------------------------------------------- pass rates


def test_pass_rate_ordering_holds_by_construction() -> None:
    """``pass^k <= pass@1 <= pass@k``; the contract validates it, so it must be true here."""
    rollouts = [
        _rollout("a", chaos=True, passed=True, trial=0),
        _rollout("a", chaos=True, passed=False, trial=1),
        _rollout("b", chaos=True, passed=True, trial=0),
        _rollout("b", chaos=True, passed=True, trial=1),
    ]
    rates = PassRates.over(rollouts)
    assert rates.tasks == 2
    assert rates.k == 2
    assert rates.pass_pow_k == 0.5
    assert rates.pass_at_1 == 0.75
    assert rates.pass_at_k == 1.0
    assert rates.pass_pow_k <= rates.pass_at_1 <= rates.pass_at_k


def test_pass_at_1_is_the_per_trial_rate_not_the_first_trial() -> None:
    """Taking trial 0 would make the headline number depend on an arbitrary ordering."""
    ordered = PassRates.over(
        [
            _rollout("a", chaos=True, passed=False, trial=0),
            _rollout("a", chaos=True, passed=True, trial=1),
        ]
    )
    reversed_order = PassRates.over(
        [
            _rollout("a", chaos=True, passed=True, trial=0),
            _rollout("a", chaos=True, passed=False, trial=1),
        ]
    )
    assert ordered.pass_at_1 == reversed_order.pass_at_1 == 0.5


def test_chaos_and_control_are_scored_separately() -> None:
    score = score_candidate(
        _batch(
            [
                _rollout("chaos-1", chaos=True, passed=False),
                _rollout("chaos-2", chaos=True, passed=True),
                _rollout("control-1", chaos=False, passed=True),
                _rollout("control-2", chaos=False, passed=True),
            ]
        )
    )
    assert score.incident.tasks == 2
    assert score.control.tasks == 2
    assert score.incident_fix_rate == 0.5
    assert score.control_retention == 1.0
    assert score.joint_reliability == 0.5


# ----------------------------------------------------------------------------- saturation


def test_a_saturated_scenario_is_reported_not_removed() -> None:
    """SPEC.md §9.25 proposes excluding saturated scenarios; it is an OPEN pull request.

    Dropping them from the denominator raises every arm's score, so while the question is open
    the generous denominator is kept -- the direction that cannot flatter the method.
    """
    rollouts = [
        _rollout(f"sat:seed{seed}", chaos=True, passed=True, seed=seed, scenario="sat")
        for seed in range(1, MIN_SATURATION_SEEDS + 1)
    ]
    rollouts += [_rollout("hard:seed1", chaos=True, passed=False, scenario="hard")]
    score = score_candidate(_batch(rollouts), baseline_agent="careless")
    # The OPAQUE key, not the readable name: a readable key states the failure mode, and #31's
    # contract rejects one outright. Derived through the same single function the summary uses,
    # never re-spelled here -- two derivations would join to nothing while looking like they
    # worked.
    expected = derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name="sat")
    assert score.saturated_scenarios == (expected,)
    assert not any(s.startswith("sat") for s in score.saturated_scenarios), (
        "a readable scenario name reached saturated_scenarios"
    )
    # Still in the denominator: 6 tasks, not 1.
    assert score.incident.tasks == MIN_SATURATION_SEEDS + 1


def test_the_join_key_is_carried_and_a_missing_one_is_refused() -> None:
    """``scenario_summaries()`` carries the key; it must not invent one when absent.

    Deriving a replacement here is the duplicate authority the Gate 6 carrier guard exists to
    prevent: two independently derived keys that disagree produce a join matching nothing,
    which is indistinguishable from an un-extracted corpus. So a task with no key is an error,
    not an opportunity to compute one.
    """
    rollout = _rollout("x", chaos=True, passed=False)
    stripped = dataclasses.replace(rollout.task, opaque_scenario_id=None)
    with pytest.raises(ValueError, match="carries no opaque_scenario_id"):
        score_candidate(_batch([dataclasses.replace(rollout, task=stripped)]), baseline_agent="c")


def test_a_readable_name_smuggled_into_the_join_key_is_refused() -> None:
    """The carrier validates what it carries, which is the half a carrier *can* check.

    ``refund_window_boundary_day_31`` as a join key would put the failure mode into every
    summary that quotes it, so the readable name is refused at the boundary rather than
    trusted because it arrived in the right field.
    """
    rollout = _rollout("x", chaos=True, passed=False)
    leaky = dataclasses.replace(rollout.task, opaque_scenario_id="refund_window_boundary_day_31")
    with pytest.raises(ValueError, match="not a legal opaque key"):
        score_candidate(_batch([dataclasses.replace(rollout, task=leaky)]), baseline_agent="c")


def test_saturation_needs_enough_seeds() -> None:
    """Below the threshold the contract says "not enough evidence", and so does this."""
    rollouts = [
        _rollout(f"thin:seed{seed}", chaos=True, passed=True, seed=seed, scenario="thin")
        for seed in range(1, MIN_SATURATION_SEEDS)
    ]
    score = score_candidate(_batch(rollouts), baseline_agent="careless")
    assert score.saturated_scenarios == ()


def test_scenario_summaries_require_a_named_baseline() -> None:
    """``TraceClass`` is agent-relative, so a saturation verdict without an agent is unreadable."""
    summaries = scenario_summaries(
        [_rollout("s:seed1", chaos=True, passed=True, scenario="s")], baseline_agent="careless"
    )
    assert summaries[0].baseline_agent == "careless"


def test_repeated_trials_on_one_seed_are_not_extra_saturation_evidence() -> None:
    """k is a count of distinct seeds; repeating one inflates the apparent evidence."""
    rollouts = [
        _rollout("s:seed1", chaos=True, passed=True, trial=trial, seed=1, scenario="s")
        for trial in range(MIN_SATURATION_SEEDS)
    ]
    summaries = scenario_summaries(rollouts, baseline_agent="careless")
    assert summaries[0].k == 1
    assert summaries[0].saturation_candidate is None


# ------------------------------------------------------------------------- variant results


def test_variant_result_records_the_compile_split_explicitly() -> None:
    """``VariantResult.split`` defaults to HOLDOUT; everything here is COMPILE."""
    score = score_candidate(
        _batch(
            [
                _rollout("c1", chaos=True, passed=True),
                _rollout("ct1", chaos=False, passed=True),
            ]
        )
    )
    result = variant_result(score, variant=VariantId.B3, split=SplitName.COMPILE)
    assert result.split is SplitName.COMPILE
    assert result.uses_privileged_ground_truth is False
    assert result.control_retention_pass_pow_k == 1.0


def test_variant_result_refuses_a_zero_denominator() -> None:
    """Every rate would be 0.0, which reads as "measured, and bad" not "not measured"."""
    score = score_candidate(_batch([_rollout("ct", chaos=False, passed=True)]))
    with pytest.raises(ValueError, match="no incident tasks"):
        variant_result(score, variant=VariantId.B3, split=SplitName.COMPILE)


# -------------------------------------------------------------------------- acceptance rule


def _score(fix: float, control: float, *, cost: float = 0.0, latency: float = 100.0, name="c"):
    from nl2vf.optimize.metrics import CandidateScore

    return CandidateScore(
        candidate_id=name,
        harness_version=3,
        incident=PassRates(tasks=12, k=1, pass_at_1=fix, pass_at_k=fix, pass_pow_k=fix),
        control=PassRates(tasks=12, k=1, pass_at_1=control, pass_at_k=control, pass_pow_k=control),
        cost_usd=cost,
        mean_latency_ms=latency,
        observably_clean_rate=0.5,
    )


def test_a_control_regression_is_rejected_however_big_the_fix() -> None:
    """The over-refusal guard. One lost control rejects the candidate by default."""
    rule = AcceptanceRule()
    parent = _score(0.0, 1.0, name="A")
    candidate = _score(1.0, 1.0 - 1 / 12, name="B3")
    verdict = rule.verdict(parent, candidate)
    assert not verdict.accepted
    assert any("control regression" in reason for reason in verdict.reasons)


def test_the_default_control_tolerance_is_zero() -> None:
    """A tolerance is a weakened gate, so it must be an explicit, reported choice."""
    assert AcceptanceRule().control_tolerance == 0.0
    assert "0.0000" in AcceptanceRule().describe()


def test_a_tie_on_fix_rate_is_rejected_by_default() -> None:
    """Accepting ties lets a loop drift sideways and report the last candidate as a win."""
    rule = AcceptanceRule()
    assert not rule.verdict(_score(0.5, 1.0), _score(0.5, 1.0)).accepted
    assert (
        AcceptanceRule(require_strict_improvement=False)
        .verdict(_score(0.5, 1.0), _score(0.5, 1.0))
        .accepted
    )


def test_a_real_improvement_is_accepted() -> None:
    verdict = AcceptanceRule().verdict(_score(0.0, 1.0), _score(2 / 12, 1.0))
    assert verdict.accepted, verdict.summary


def test_a_cost_blowup_is_rejected() -> None:
    verdict = AcceptanceRule(max_cost_multiple=1.5).verdict(
        _score(0.0, 1.0, cost=1.0), _score(1.0, 1.0, cost=4.0)
    )
    assert not verdict.accepted
    assert any("over 1.50x" in reason for reason in verdict.reasons)


def test_a_latency_blowup_is_rejected() -> None:
    verdict = AcceptanceRule(max_latency_multiple=1.5).verdict(
        _score(0.0, 1.0, latency=100.0), _score(1.0, 1.0, latency=400.0)
    )
    assert not verdict.accepted


def test_every_clause_is_reported_not_just_the_first_failure() -> None:
    """ "Fixed more but regressed a control" and "...but cost 4x" are different findings."""
    verdict = AcceptanceRule().verdict(
        _score(0.0, 1.0, cost=1.0, latency=100.0),
        _score(1.0, 0.5, cost=9.0, latency=900.0),
    )
    assert len(verdict.reasons) >= 4
    assert sum("FAIL" in reason for reason in verdict.reasons) >= 3


def test_an_errored_rollout_makes_a_candidate_incomparable() -> None:
    from nl2vf.optimize.metrics import CandidateScore

    parent = _score(0.0, 1.0)
    candidate = CandidateScore(
        candidate_id="c",
        harness_version=3,
        incident=PassRates(tasks=12, k=1, pass_at_1=1.0, pass_at_k=1.0, pass_pow_k=1.0),
        control=PassRates(tasks=12, k=1, pass_at_1=1.0, pass_at_k=1.0, pass_pow_k=1.0),
        cost_usd=0.0,
        mean_latency_ms=100.0,
        observably_clean_rate=1.0,
        errored_rollouts=2,
    )
    verdict = AcceptanceRule().verdict(parent, candidate)
    assert not verdict.accepted
    assert any("errored" in reason for reason in verdict.reasons)


# ------------------------------------------------------------------------- pareto frontier


def test_dominance_keeps_both_reliability_axes() -> None:
    """A single scalar would let a candidate trade control retention for fix rate and win."""
    better_fix_worse_control = _score(1.0, 0.5, name="a")
    worse_fix_better_control = _score(0.5, 1.0, name="b")
    assert not dominates(better_fix_worse_control, worse_fix_better_control)
    assert not dominates(worse_fix_better_control, better_fix_worse_control)
    assert dominates(_score(1.0, 1.0, name="c"), _score(0.5, 0.5, name="d"))


def test_the_frontier_evicts_dominated_members() -> None:
    frontier = ParetoFrontier()
    assert frontier.add(_score(0.5, 0.5, name="weak"))
    assert frontier.add(_score(1.0, 1.0, name="strong"))
    assert [member.candidate_id for member in frontier.members] == ["strong"]
    assert not frontier.add(_score(0.4, 0.4, name="weaker"))


def test_the_winner_rule_is_fixed_in_advance() -> None:
    """A tie-break chosen after seeing the numbers is a tie-break chosen to win."""
    frontier = frontier_from(
        [
            _score(1.0, 1.0, cost=5.0, name="expensive"),
            _score(1.0, 1.0, cost=1.0, name="cheap"),
        ]
    )
    assert frontier.winner() is not None
    assert frontier.winner().candidate_id == "cheap"


def test_rejections_are_retained_for_the_research_log() -> None:
    frontier = ParetoFrontier()
    frontier.consider(_score(0.5, 1.0), _score(0.5, 0.2, name="regressed"), AcceptanceRule())
    assert len(frontier.rejected) == 1
    assert len(frontier) == 0
    payload = frontier.as_payload()
    assert payload["rejected"][0]["verdict"].startswith("rejected")
