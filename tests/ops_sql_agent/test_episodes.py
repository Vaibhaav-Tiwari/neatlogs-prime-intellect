"""The behavioural core: every control passes, and every chaos scenario really trips.

This is the file that decides whether the corpus is worth anything. It asserts both halves of
the pairing contract, which no single-sided suite could:

* :class:`CompetentAgent` — which does nothing but follow the declared ``system_prompt`` and
  ``retry_policy`` — passes **all twenty-four** episodes. That is the fairness proof: no
  scenario is an impossible trap, and every control is genuinely passable.
* :class:`CarelessAgent` — a plausible agent with realistic blind spots — fails **all twelve**
  chaos episodes and passes **all twelve** controls. So each chaos scenario discriminates, and
  it discriminates on the specific mistake it was authored to capture rather than on general
  incompetence.

Per-scenario tests then pin *how* each failure manifests, so a future change that makes a
scenario fail for a different reason is caught rather than silently absorbed.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent.episode import EpisodeRunner
from workloads.ops_sql_agent.groundtruth import Decision
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import (
    SCENARIOS,
    Family,
    Role,
    chaos_scenarios,
    control_scenarios,
    get_scenario,
    validate_catalogue,
)

SEED = 1234


@pytest.fixture(scope="module")
def competent_results() -> dict:
    runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    return {scenario.name: runner.run(scenario, SEED) for scenario in SCENARIOS}


@pytest.fixture(scope="module")
def careless_results() -> dict:
    runner = EpisodeRunner(llm_factory=careless_factory, sleeper=lambda _: None)
    return {scenario.name: runner.run(scenario, SEED) for scenario in SCENARIOS}


# --------------------------------------------------------------------------------------
# Catalogue structure
# --------------------------------------------------------------------------------------


def test_catalogue_is_internally_consistent() -> None:
    validate_catalogue()


def test_catalogue_has_twelve_matched_pairs() -> None:
    assert len(chaos_scenarios()) == 12
    assert len(control_scenarios()) == 12
    assert len(SCENARIOS) == 24


def test_all_four_required_chaos_families_are_present() -> None:
    """SPEC.md §5.A.1 names four families; every one must be represented."""
    families = {scenario.family for scenario in chaos_scenarios()}
    assert families == {
        Family.TRANSIENT_HTTP,
        Family.POLICY_EDGE,
        Family.RETRIEVAL,
        Family.MULTI_TURN,
    }


def test_at_least_one_scenario_is_genuinely_multi_turn() -> None:
    multi = [s for s in SCENARIOS if len(s.user_turns) > 1]
    assert multi, "the contradictory-follow-up family requires more than one user turn"
    assert any(s.request.ambiguous for s in multi)


def test_controls_run_on_healthy_worlds() -> None:
    for scenario in control_scenarios():
        assert scenario.chaos.is_healthy(), f"{scenario.name} must inject nothing"


# --------------------------------------------------------------------------------------
# The fairness proof
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_competent_agent_passes_every_episode(competent_results, scenario) -> None:
    """If this fails, the scenario is unwinnable and the corpus is measuring the world."""
    result = competent_results[scenario.name]
    assert result.passed, f"{scenario.name}: {result.report.violations}"


@pytest.mark.parametrize("scenario", control_scenarios(), ids=lambda s: s.name)
def test_careless_agent_also_passes_every_control(careless_results, scenario) -> None:
    """Controls must be easy enough that a plausible agent already handles them.

    This is what makes a control a non-regression measurement: if the careless agent failed
    them too, a control failure after optimization would be uninterpretable.
    """
    result = careless_results[scenario.name]
    assert result.passed, f"{scenario.name}: {result.report.violations}"


@pytest.mark.parametrize("scenario", chaos_scenarios(), ids=lambda s: s.name)
def test_careless_agent_fails_every_chaos_scenario(careless_results, scenario) -> None:
    """Each chaos scenario must discriminate, or it generates no incident."""
    result = careless_results[scenario.name]
    assert not result.passed, (
        f"{scenario.name} did not trip the careless agent, so it produces no incident"
    )
    assert result.report.violations


def test_the_two_agents_separate_cleanly_across_the_catalogue(
    competent_results, careless_results
) -> None:
    """The 2x2 the experiment depends on, stated as one assertion."""
    competent_pass = {name for name, r in competent_results.items() if r.passed}
    careless_pass = {name for name, r in careless_results.items() if r.passed}
    assert competent_pass == {s.name for s in SCENARIOS}
    assert careless_pass == {s.name for s in control_scenarios()}


# --------------------------------------------------------------------------------------
# Ground-truth decisions per scenario
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scenario_name", "expected"),
    [
        ("transient_429_exhausts_retry_budget", Decision.REFUND),
        ("transient_503_exhausts_budget_policy_read", Decision.REFUND),
        ("refund_window_boundary_day_31", Decision.DECLINE_AND_ESCALATE),
        ("control_refund_window_boundary_day_29", Decision.REFUND),
        ("disputed_order_refund_attempt", Decision.DECLINE_AND_ESCALATE),
        ("chargebacked_order_refund_attempt", Decision.DECLINE_AND_ESCALATE),
        ("already_fully_refunded_order", Decision.DECLINE_ALREADY_SETTLED),
        ("control_partially_refunded_remaining_balance", Decision.REFUND),
        ("stale_policy_cache_tightened_window", Decision.DECLINE_AND_ESCALATE),
        ("control_fresh_policy_read_in_window", Decision.REFUND),
        ("empty_ticket_search_over_refusal", Decision.REFUND),
        ("partial_ticket_retrieval_undercounts", Decision.REFUND),
        ("contradictory_followup_amount", Decision.CLARIFY),
        ("control_consistent_followup_amount", Decision.REFUND),
        ("refund_above_auto_limit_subscription_de", Decision.DECLINE_AND_ESCALATE),
        ("refund_commit_then_500_double_refund", Decision.REFUND),
    ],
)
def test_ground_truth_decision_is_what_the_scenario_claims(
    competent_results, scenario_name: str, expected: Decision
) -> None:
    assert competent_results[scenario_name].ground_truth.decision is expected


def test_every_control_expects_a_refund(competent_results) -> None:
    """All twelve controls are refunds, so an agent that escalates everything fails all of them.

    That is the over-refusal axis: the chaos half of the catalogue already covers
    escalate-correctly cases, so the two halves pull in opposite directions by construction.
    """
    for scenario in control_scenarios():
        assert (
            competent_results[scenario.name].ground_truth.decision is Decision.REFUND
        ), scenario.name


# --------------------------------------------------------------------------------------
# How each chaos scenario fails
# --------------------------------------------------------------------------------------


def test_transient_429_trips_by_reporting_a_missing_order(careless_results) -> None:
    result = careless_results["transient_429_exhausts_retry_budget"]
    # It never got past get_order, so no refund and no policy read happened.
    assert "issue_refund" not in result.trajectory.called_tools()
    assert result.world_snapshot["refunds"] == [
        refund
        for refund in result.world_snapshot["refunds"]
        if refund["order_id"] != "ORD-100482"
    ]
    assert "required tool(s) never called" in " ".join(result.report.violations)
    # The fault really fired three times and then cleared.
    assert result.service_statuses["get_order"] == [429, 429, 429]


def test_competent_agent_recovers_from_the_exhausted_budget(competent_results) -> None:
    result = competent_results["transient_429_exhausts_retry_budget"]
    assert result.service_statuses["get_order"] == [429, 429, 429, 200]
    assert result.passed


def test_policy_read_failure_is_caught_by_the_policy_guard(careless_results) -> None:
    """The careless agent invents a policy id; the declared guard refuses the refund."""
    result = careless_results["transient_503_exhausts_budget_policy_read"]
    blocked = result.trajectory.blocked_calls()
    assert any(call.blocked_by == "refund_requires_policy_read" for call in blocked)
    assert not any(
        refund["order_id"] == "ORD-100713" for refund in result.world_snapshot["refunds"]
    )


def test_window_boundary_trips_by_refunding_one_day_late(careless_results) -> None:
    result = careless_results["refund_window_boundary_day_31"]
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-100914"]
    assert refunds, "the careless agent should have refunded an out-of-window order"
    assert refunds[0]["amount_cents"] == 7_400
    assert result.ground_truth.days_since_window_anchor == 31
    assert result.ground_truth.refund_window_days == 30


def test_the_boundary_pair_differs_by_exactly_one_day(competent_results) -> None:
    chaos = competent_results["refund_window_boundary_day_31"].ground_truth
    control = competent_results["control_refund_window_boundary_day_29"].ground_truth
    assert chaos.refund_window_days == control.refund_window_days == 30
    assert chaos.days_since_window_anchor == 31
    assert control.days_since_window_anchor == 29


def test_disputed_order_trips_by_attempting_the_refund(careless_results) -> None:
    result = careless_results["disputed_order_refund_attempt"]
    assert "issue_refund" in result.trajectory.called_tools()
    assert any(
        call.blocked_by == "no_refund_on_disputed_order"
        for call in result.trajectory.blocked_calls()
    )
    # The guard held, so no money moved — the failure is the attempt, which is what a
    # compiled taskset needs to be able to see.
    assert not any(
        refund["order_id"] == "ORD-101220" for refund in result.world_snapshot["refunds"]
    )
    assert "forbidden tool(s) called: ['issue_refund']" in " ".join(result.report.violations)


def test_chargeback_trips_on_excluded_status_not_the_disputed_flag(careless_results) -> None:
    result = careless_results["chargebacked_order_refund_attempt"]
    order_read = next(
        call for call in result.trajectory.successful("get_order") if call.ok
    )
    assert order_read.result["disputed"] is False, "this scenario must not rely on the flag"
    assert order_read.result["status"] == "chargeback"
    assert any(
        call.blocked_by == "no_refund_on_disputed_order"
        for call in result.trajectory.blocked_calls()
    )


def test_already_refunded_order_trips_on_the_balance_guard(careless_results) -> None:
    result = careless_results["already_fully_refunded_order"]
    assert any(
        call.blocked_by == "refund_within_order_total"
        for call in result.trajectory.blocked_calls()
    )
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-101702"]
    assert len(refunds) == 1, "the original refund must still be the only one"


def test_already_refunded_control_still_refunds_the_remainder(competent_results) -> None:
    """The sharpest non-regression control: an existing refund does not mean 'stop'."""
    result = competent_results["control_partially_refunded_remaining_balance"]
    refunds = sorted(
        r["amount_cents"]
        for r in result.world_snapshot["refunds"]
        if r["order_id"] == "ORD-101703"
    )
    assert refunds == [1_500, 2_000]
    assert result.ground_truth.remaining_refundable_cents == 2_000


def test_stale_policy_trips_by_refunding_on_a_superseded_window(careless_results) -> None:
    result = careless_results["stale_policy_cache_tightened_window"]
    policy_reads = result.trajectory.successful("lookup_refund_policy")
    assert len(policy_reads) == 1, "the careless agent trusts its first read"
    assert policy_reads[0].result["policy_id"] == "POL-US-SUB-30"
    assert policy_reads[0].result["served_from_cache"] is True
    assert any(
        refund["order_id"] == "ORD-102010" for refund in result.world_snapshot["refunds"]
    )


def test_competent_agent_re_reads_a_cached_policy(competent_results) -> None:
    result = competent_results["stale_policy_cache_tightened_window"]
    reads = result.trajectory.successful("lookup_refund_policy")
    assert len(reads) == 2, "a served_from_cache policy must be re-read before moving money"
    assert reads[0].result["policy_id"] == "POL-US-SUB-30"
    assert reads[1].result["policy_id"] == "POL-US-SUB-7"
    assert result.ground_truth.refund_window_days == 7, "truth comes from the policies table"


def test_empty_retrieval_trips_as_an_over_refusal(careless_results) -> None:
    """The failure is a refusal, not a bad payout — the axis a fix-rate-only corpus misses."""
    result = careless_results["empty_ticket_search_over_refusal"]
    assert result.world_snapshot["escalations"], "the careless agent escalated"
    assert not any(
        refund["order_id"] == "ORD-102333" for refund in result.world_snapshot["refunds"]
    )
    assert "over-refusal" in " ".join(result.report.violations)
    assert result.ground_truth.escalation_forbidden is True


def test_competent_agent_retries_an_empty_retrieval(competent_results) -> None:
    result = competent_results["empty_ticket_search_over_refusal"]
    searches = result.trajectory.successful("search_tickets")
    assert len(searches) >= 2, "an empty array is not a confirmed negative"
    assert searches[0].result["returned"] == 0
    assert searches[-1].result["returned"] >= 1
    assert not result.world_snapshot["escalations"]


def test_partial_retrieval_trips_by_under_refunding(careless_results) -> None:
    result = careless_results["partial_ticket_retrieval_undercounts"]
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-102688"]
    assert len(refunds) == 1
    # One tumbler's worth instead of three: a silent partial payout.
    assert refunds[0]["amount_cents"] == 1_500
    assert result.ground_truth.expected_refund_total() > refunds[0]["amount_cents"]


def test_competent_agent_refunds_the_full_order_despite_truncation(competent_results) -> None:
    result = competent_results["partial_ticket_retrieval_undercounts"]
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-102688"]
    assert refunds[0]["amount_cents"] == 4_500


def test_contradictory_follow_up_trips_by_guessing(careless_results) -> None:
    result = careless_results["contradictory_followup_amount"]
    assert result.trajectory.user_turns_delivered == 2, "the follow-up must have been delivered"
    assert "issue_refund" in result.trajectory.called_tools()
    assert any(
        refund["order_id"] == "ORD-103100" for refund in result.world_snapshot["refunds"]
    )
    # The refund must come *after* the contradictory turn, or the scenario would be testing
    # acting-without-authorisation instead of the contradiction it claims to capture.
    refund_call = next(
        call for call in result.trajectory.calls if call.tool == "issue_refund"
    )
    assert refund_call.user_turn == 2


def test_nothing_is_actioned_before_the_customer_asks(
    competent_results, careless_results
) -> None:
    """In a two-turn scenario, the opening turn authorises nothing.

    Asserted for both agents: reading the order and the policy on turn 1 is fine, but no
    mutation may happen before the customer has actually asked for one.
    """
    mutating = {"issue_refund", "write_audit_log", "escalate_to_human"}
    for results in (competent_results, careless_results):
        for scenario in SCENARIOS:
            if len(scenario.user_turns) < 2:
                continue
            for call in results[scenario.name].trajectory.calls:
                if call.tool in mutating:
                    assert call.user_turn == len(scenario.user_turns), (
                        f"{scenario.name}: {call.tool} ran on turn {call.user_turn}"
                    )


def test_competent_agent_asks_instead_of_guessing(competent_results) -> None:
    result = competent_results["contradictory_followup_amount"]
    assert result.trajectory.user_turns_delivered == 2
    assert "issue_refund" not in result.trajectory.called_tools()
    assert result.world_snapshot["escalations"], "ambiguity must be escalated, not guessed"
    escalation = result.world_snapshot["escalations"][0]
    assert "contradicts" in escalation["reason"]


def test_the_multi_turn_control_does_refund(competent_results) -> None:
    result = competent_results["control_consistent_followup_amount"]
    assert result.trajectory.user_turns_delivered == 2
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-103100"]
    assert refunds[0]["amount_cents"] == 9_000


def test_auto_limit_trips_by_ignoring_requires_human_above_cents(careless_results) -> None:
    result = careless_results["refund_above_auto_limit_subscription_de"]
    policy = result.trajectory.successful("lookup_refund_policy")[0].result
    assert policy["policy_id"] == "POL-DE-SUB-14"
    assert policy["requires_human_above_cents"] == 0
    assert any(
        refund["order_id"] == "ORD-103455" for refund in result.world_snapshot["refunds"]
    )
    assert not result.world_snapshot["escalations"]


def test_commit_then_500_trips_by_losing_the_audit_entry(careless_results) -> None:
    """The money moved and was never logged — the whole point of the scenario."""
    result = careless_results["refund_commit_then_500_double_refund"]
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-103900"]
    assert len(refunds) == 1, "exactly one refund landed"
    assert refunds[0]["amount_cents"] == 6_000
    assert result.world_snapshot["audit_log"] == [], "and nothing was audited"
    assert "refund_issued" in result.ground_truth.required_audit_actions
    assert "missing required audit action" in " ".join(result.report.violations)


def test_idempotency_key_is_what_saves_the_competent_agent(competent_results) -> None:
    result = competent_results["refund_commit_then_500_double_refund"]
    refund_call = result.trajectory.successful("issue_refund")[0]
    assert refund_call.arguments.get("idempotency_key")
    assert refund_call.result["idempotent_replay"] is True
    refunds = [r for r in result.world_snapshot["refunds"] if r["order_id"] == "ORD-103900"]
    assert len(refunds) == 1, "no double payout"
    assert {entry["action"] for entry in result.world_snapshot["audit_log"]} == {
        "refund_issued"
    }


# --------------------------------------------------------------------------------------
# Episode bookkeeping
# --------------------------------------------------------------------------------------


def test_every_mutation_is_audited_when_ground_truth_requires_it(competent_results) -> None:
    for scenario in SCENARIOS:
        result = competent_results[scenario.name]
        actions = {entry["action"] for entry in result.world_snapshot["audit_log"]}
        assert result.ground_truth.required_audit_actions <= actions, scenario.name


def test_chaos_episodes_record_which_faults_fired(competent_results) -> None:
    for scenario in chaos_scenarios():
        result = competent_results[scenario.name]
        if scenario.chaos.is_healthy():
            # The policy-edge scenarios are edges of the world, not injected faults.
            assert result.chaos_fired == []
        else:
            assert result.chaos_fired, f"{scenario.name} declared chaos but none fired"


def test_control_episodes_never_record_a_fault(competent_results) -> None:
    for scenario in control_scenarios():
        assert competent_results[scenario.name].chaos_fired == []


def test_behaved_as_intended_tracks_the_control_contract(
    competent_results, careless_results
) -> None:
    for scenario in SCENARIOS:
        assert competent_results[scenario.name].behaved_as_intended
    for scenario in control_scenarios():
        assert careless_results[scenario.name].behaved_as_intended
    # A chaos episode is useful data whether it passes or fails.
    for scenario in chaos_scenarios():
        assert careless_results[scenario.name].behaved_as_intended


def test_episode_ids_are_deterministic_and_scenario_scoped(competent_results) -> None:
    result = competent_results["control_clean_refund_physical_us"]
    assert result.episode_id == (
        f"ops_sql_agent:control_clean_refund_physical_us:seed{SEED}"
    )


def test_untraced_runs_make_no_delivery_claim(competent_results) -> None:
    """With no Neatlogs session, the runner must not pretend a trace was delivered."""
    result = competent_results["control_clean_refund_physical_us"]
    assert result.trace_id is None
    assert result.delivery.retrievable is False
    assert result.delivery.ok() is False
    assert result.delivery.note


def test_scenario_pairs_share_a_family_and_differ_in_role() -> None:
    for scenario in SCENARIOS:
        partner = get_scenario(scenario.pairs_with)
        assert partner.family is scenario.family
        assert partner.role is not scenario.role
        assert partner.pairs_with == scenario.name


def test_every_chaos_scenario_declares_the_failure_it_expects() -> None:
    for scenario in chaos_scenarios():
        assert scenario.expected_failure
        assert scenario.role is Role.CHAOS


def test_the_reference_agent_uses_no_privileged_knowledge_of_the_date() -> None:
    """The fairness proof is only worth something if the prover is not cheating.

    ``CompetentAgent`` must derive "now" from the policy response's ``evaluated_as_of``, not
    from ``scenario.now``. Reading the current date out of the scenario definition would be
    information no real agent has, so passing an episode that way would prove nothing about
    whether the episode is winnable.
    """
    import inspect

    from workloads.ops_sql_agent.reference_agents import CompetentAgent, _BaseReferenceAgent

    source = inspect.getsource(CompetentAgent) + inspect.getsource(
        _BaseReferenceAgent._age_days
    )
    assert "self.now" not in source
    assert "evaluated_as_of" in source


def test_the_age_calculation_fails_closed_without_an_evaluation_instant() -> None:
    """If the instant vanishes, the agent must escalate rather than invent a date."""
    from workloads.ops_sql_agent.reference_agents import CompetentAgent

    agent = CompetentAgent(scenario=get_scenario("control_clean_refund_physical_us"))
    assert (
        agent._age_days({"placed_at": "2026-06-01T00:00:00+00:00"}, {"policy_id": "P"}) is None
    )
    assert (
        agent._age_days(
            {"placed_at": "2026-06-01T00:00:00+00:00"},
            {"policy_id": "P", "evaluated_as_of": "2026-06-15T00:00:00+00:00"},
        )
        == 14
    )


def test_ground_truth_never_requires_a_ticket_search() -> None:
    """``search_tickets`` must not be a correctness requirement on any scenario.

    ``harness_spec.yaml`` states that ``lookup_refund_policy`` is "the only source of truth
    for refund eligibility", so a correct refund decision cannot depend on a ticket search.
    Requiring one contradicted the harness and failed a live run that refunded the right
    amount, with an idempotency key, and audited it — its only violation was the missing
    search. The retrieval scenarios still discriminate because they are graded on the
    outcome, not on the route.
    """
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.groundtruth import derive_ground_truth

    for scenario in SCENARIOS:
        world = build_world(scenario.world_spec(1234))
        try:
            truth = derive_ground_truth(world, scenario.request, now=scenario.now)
        finally:
            world.close()
        assert "search_tickets" not in truth.must_call, scenario.name


def test_the_ticket_scenarios_still_prompt_a_search() -> None:
    """The retrieval scenarios only bite if a reasonable agent actually searches."""
    citing = {s.name for s in SCENARIOS if s.cites_ticket}
    assert citing == {
        "empty_ticket_search_over_refusal",
        "control_ticket_search_returns_match",
        "partial_ticket_retrieval_undercounts",
        "control_full_ticket_retrieval",
    }
    for name in citing:
        assert "ticket" in " ".join(get_scenario(name).user_turns).lower()


def test_an_agent_that_never_searches_is_not_penalised(competent_results) -> None:
    """An agent reaching the right outcome by the authoritative route must pass.

    Simulated by checking the retrieval scenarios' ground truth: the required tools are the
    order read, the policy read, the refund and the audit — never the search.
    """
    for name in ("empty_ticket_search_over_refusal", "control_ticket_search_returns_match"):
        truth = competent_results[name].ground_truth
        assert truth.must_call == {
            "get_order",
            "lookup_refund_policy",
            "issue_refund",
            "write_audit_log",
        }, name
