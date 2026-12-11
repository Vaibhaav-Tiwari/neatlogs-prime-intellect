"""The observable-clock gate and corpus namespacing.

Context: the extractor measured that only 24 of the first 55 emitted traces carried a
read-tool-observable ``evaluated_as_of`` — a clean time cut at the point the clock fix landed.
Pruning instead of re-emitting would have zeroed 3 chaos scenarios and collapsed 18 of 21
strata to n=1, so the corpus had to be regenerated.

The lesson is not "re-emit"; it is that the condition was discoverable only by counting
downstream. These tests pin the gate that makes it impossible to recur:

* an **offline pre-flight** that fails before any emission if this build's policy read does
  not expose the clock, and
* a **per-trace read-back assertion** against the trace as the extractor reads it, with a
  corpus-wide check that nothing slipped through.

Both failure directions are tested. A gate that only passes when things are fine is not a
gate.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent.episode import (
    EpisodeRunner,
    assert_pair_clock_coverage,
    pair_clock_coverage,
    preflight_clock_observable,
    read_manifest,
)
from workloads.ops_sql_agent.instrumentation import (
    CLOCK_FIELD,
    DEFAULT_CORPUS,
    WORKFLOW_BASE,
    ClockNotObservableError,
    NeatlogsSession,
    TraceDelivery,
    workflow_name_for,
)
from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError, NeatlogsMCPReader
from workloads.ops_sql_agent.reference_agents import competent_factory
from workloads.ops_sql_agent.scenarios import SCENARIOS, chaos_scenarios, get_scenario

# --------------------------------------------------------------------------------------
# Corpus namespacing
# --------------------------------------------------------------------------------------


def test_the_new_corpus_has_its_own_workflow_name() -> None:
    """The selector must be exact: v1 is quarantined, not appended to."""
    assert workflow_name_for(DEFAULT_CORPUS) == "nl2vf_ops_sql_agent_v3"
    assert workflow_name_for(DEFAULT_CORPUS) != WORKFLOW_BASE


def test_the_legacy_namespace_is_still_addressable() -> None:
    """Nothing is deleted from Neatlogs; v1 simply stops being selected."""
    assert workflow_name_for(None) == WORKFLOW_BASE
    assert workflow_name_for("") == WORKFLOW_BASE


def test_the_namespace_stays_greppable() -> None:
    assert workflow_name_for("v2").startswith(WORKFLOW_BASE)
    for bad in ("v2 extra", "v2/x", "v2-x!", "../v1"):
        with pytest.raises(ValueError, match="alphanumeric"):
            workflow_name_for(bad)


def test_the_manifest_records_which_corpus_an_episode_belongs_to(tmp_path) -> None:
    """A manifest row has to be self-describing, traced or not."""
    path = tmp_path / "episodes.jsonl"
    runner = EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        manifest_path=path,
        workflow_name=workflow_name_for(DEFAULT_CORPUS),
    )
    runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert read_manifest(path)[0]["workflow_name"] == "nl2vf_ops_sql_agent_v3"


# --------------------------------------------------------------------------------------
# Offline pre-flight
# --------------------------------------------------------------------------------------


def test_preflight_passes_on_this_build() -> None:
    observed = preflight_clock_observable()
    assert observed.startswith("2026-06-15T12:00:00")


def test_preflight_fails_if_the_policy_read_stops_exposing_the_clock(monkeypatch) -> None:
    """The regression this whole exercise exists to prevent, caught before any spend."""
    from workloads.ops_sql_agent import tools as tools_mod

    original = tools_mod.ToolBox.invoke

    def stripped(self, tool, arguments):
        result = original(self, tool, arguments)
        if tool == "lookup_refund_policy" and isinstance(result.result, dict):
            result.result.pop(CLOCK_FIELD, None)
        return result

    monkeypatch.setattr(tools_mod.ToolBox, "invoke", stripped)
    with pytest.raises(ClockNotObservableError, match=f"does not return {CLOCK_FIELD}"):
        preflight_clock_observable()


def test_preflight_rejects_a_clock_that_precedes_the_window_anchor(monkeypatch) -> None:
    """A present-but-nonsensical instant must not pass as 'observable'."""
    from workloads.ops_sql_agent import tools as tools_mod

    original = tools_mod.ToolBox.invoke

    def skewed(self, tool, arguments):
        result = original(self, tool, arguments)
        if tool == "lookup_refund_policy" and isinstance(result.result, dict):
            result.result[CLOCK_FIELD] = "2000-01-01T00:00:00+00:00"
        return result

    monkeypatch.setattr(tools_mod.ToolBox, "invoke", skewed)
    with pytest.raises(ClockNotObservableError, match="precedes the order's window anchor"):
        preflight_clock_observable()


def test_the_window_arithmetic_really_closes_from_tool_output(harness_spec) -> None:
    """Pre-flight is only meaningful if the derived age is correct, not merely present."""
    from workloads.ops_sql_agent.chaos import ChaosPlan
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.services import OpsServices
    from workloads.ops_sql_agent.tools import ToolBox
    from workloads.ops_sql_agent.world import parse_iso

    scenario = get_scenario("refund_window_boundary_day_31")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as box:
                order = box.invoke("get_order", {"order_id": scenario.request.order_id}).result
                policy = box.invoke(
                    "lookup_refund_policy",
                    {"order_type": order["order_type"], "region": order["region"]},
                ).result
    finally:
        world.close()
    anchor = order["delivered_at"] or order["placed_at"]
    age = (parse_iso(policy[CLOCK_FIELD]) - parse_iso(anchor)).days
    assert age == 31
    assert age > policy["refund_window_days"] == 30


# --------------------------------------------------------------------------------------
# Per-trace read-back gate
# --------------------------------------------------------------------------------------


def _live_session(monkeypatch, spans: list[dict]) -> NeatlogsSession:
    """An 'active' session whose MCP span scan returns ``spans``, with no network."""
    session = NeatlogsSession(
        api_key="x", verify_readback=False, readback_sleeper=lambda _: None
    )
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(NeatlogsMCPReader, "iter_all_spans", lambda self, tid, **kw: spans)
    return session


def _delivery(trace_id: str = "deadbeef") -> TraceDelivery:
    return TraceDelivery(
        trace_id=trace_id, span_export_failures=0, log_export_failures=0, retrievable=True
    )


def _policy_span(output: str, span_id: str = "s1") -> dict:
    # Matches the real shape measured via get_trace_context.
    return {
        "span_id": span_id,
        "name": "lookup_refund_policy",
        "type": "tool_call",
        "output_value": output,
    }


def test_observation_records_true_when_a_policy_span_carries_the_clock(monkeypatch) -> None:
    session = _live_session(
        monkeypatch,
        [_policy_span('{"policy_id":"POL-US-PHYS-30","evaluated_as_of":"2026-06-15T12:00:00Z"}')],
    )
    delivery = session.observe_clock(_delivery())
    assert delivery.clock_observable is True
    assert CLOCK_FIELD in (delivery.clock_evidence or "")


def test_observation_records_false_without_raising_when_no_read_span_carries_the_clock(
    monkeypatch,
) -> None:
    """The anti-bias property, at the unit level.

    An agent that never observed the instant is exhibiting the behaviour under study.
    Recording ``False`` is correct; raising would turn a finding into a delivery failure.

    The fixture is a ``get_order`` span with an empty payload. It used to stand for "no policy
    span exists", but the observation now scans every clock-bearing read tool -- so this is the
    *present-but-empty* case, and the evidence should say so rather than claim the agent read
    nothing.
    """
    session = _live_session(
        monkeypatch,
        [{"span_id": "s0", "name": "get_order", "type": "tool_call", "output_value": "{}"}],
    )
    delivery = session.observe_clock(_delivery())
    assert delivery.clock_observable is False
    assert "none carried" in (delivery.clock_evidence or "")
    assert "get_order" in (delivery.clock_evidence or "")


def test_observation_records_false_when_the_trace_has_no_read_span_at_all(monkeypatch) -> None:
    """The other half of the broadened scan: nothing readable in the trace."""
    session = _live_session(
        monkeypatch,
        [{"span_id": "s0", "name": "issue_refund", "type": "tool_call", "output_value": "{}"}],
    )
    delivery = session.observe_clock(_delivery())
    assert delivery.clock_observable is False
    assert "never observed" in (delivery.clock_evidence or "")


def test_the_clock_can_be_observed_from_get_order_alone(monkeypatch) -> None:
    """The scope fix, at the unit level.

    A trace whose failure *is* the absent policy read must still count as clock-observable,
    because the instant is in its ``get_order`` response. Before the scan was broadened this
    returned ``False`` and the clock gate re-ran such controls, spending trace budget to fix a
    problem that no longer existed.
    """
    session = _live_session(
        monkeypatch,
        [
            {
                "span_id": "s0",
                "name": "get_order",
                "type": "tool_call",
                "output_value": (
                    '{"order_id":"ORD-100482",'
                    '"evaluated_as_of":"2026-06-15T12:00:00+00:00"}'
                ),
            }
        ],
    )
    delivery = session.observe_clock(_delivery())
    assert delivery.clock_observable is True
    assert "get_order" in (delivery.clock_evidence or "")


def test_observation_records_false_when_the_policy_span_lacks_the_clock(monkeypatch) -> None:
    """The state of the 31 poisoned traces — recorded, not raised."""
    session = _live_session(
        monkeypatch, [_policy_span('{"policy_id":"POL-US-PHYS-30","refund_window_days":30}')]
    )
    delivery = session.observe_clock(_delivery())
    assert delivery.clock_observable is False
    assert "none carried" in (delivery.clock_evidence or "")


def test_observation_reads_the_trace_not_local_state(monkeypatch) -> None:
    """Local computation proves nothing; the field must have survived ingest.

    The build is healthy (pre-flight passes) but the trace came back without the field, and
    the observation must reflect the trace.
    """
    assert preflight_clock_observable()
    session = _live_session(monkeypatch, [_policy_span('{"policy_id":"P"}')])
    assert session.observe_clock(_delivery()).clock_observable is False


def test_a_non_tool_span_that_merely_mentions_the_field_does_not_count(monkeypatch) -> None:
    """A log line echoing the field is not a read tool exposing it."""
    session = _live_session(
        monkeypatch,
        [
            {
                "span_id": "s9",
                "name": "lookup_refund_policy",
                "type": "log",
                "output_value": '{"evaluated_as_of":"2026-06-15T12:00:00Z"}',
            }
        ],
    )
    assert session.observe_clock(_delivery()).clock_observable is False


def test_an_unrunnable_check_still_raises_loudly(monkeypatch) -> None:
    """"I could not tell" must stay loud; "the agent did not do it" must not."""
    session = NeatlogsSession(
        api_key="x", verify_readback=False, readback_sleeper=lambda _: None
    )
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: False))
    with pytest.raises(ClockNotObservableError, match="no MCP"):
        session.observe_clock(_delivery())


def test_a_scan_failure_raises_rather_than_recording_false(monkeypatch) -> None:
    """An unreadable trace is unknown, not observed-absent."""
    session = NeatlogsSession(
        api_key="x", verify_readback=False, readback_sleeper=lambda _: None
    )
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))

    def boom(self, tid, **kw):
        raise NeatlogsMCPError("HTTP 503")

    monkeypatch.setattr(NeatlogsMCPReader, "iter_all_spans", boom)
    with pytest.raises(ClockNotObservableError, match="could not scan spans"):
        session.observe_clock(_delivery())


def test_an_inert_session_makes_no_clock_claim() -> None:
    """With tracing off there is nothing to check — and nothing may be asserted."""
    session = NeatlogsSession(api_key=None)
    session.enabled = False
    assert session.observe_clock(_delivery()).clock_observable is None


# --------------------------------------------------------------------------------------
# Pagination — the quiet way to wrongly reject a good trace
# --------------------------------------------------------------------------------------


def test_span_scan_follows_pagination(monkeypatch) -> None:
    """``get_trace_context`` is paginated; the policy span may not be on page one."""
    pages = [
        {"spans": [{"span_id": "a", "name": "get_order", "type": "tool_call"}], "next_offset": 1},
        {"spans": [_policy_span('{"evaluated_as_of":"x"}', "b")], "next_offset": None},
    ]
    calls: list[dict] = []
    reader = NeatlogsMCPReader(api_key="k")
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "_call_tool",
        lambda self, name, args: (calls.append(args), pages[len(calls) - 1])[1],
    )
    spans = reader.iter_all_spans("tid", page_size=1)
    assert [s["span_id"] for s in spans] == ["a", "b"]
    assert [c["offset"] for c in calls] == [0, 1]


def test_span_scan_terminates_on_a_repeating_offset(monkeypatch) -> None:
    """A server that always echoes the same next_offset must not loop forever."""
    reader = NeatlogsMCPReader(api_key="k")
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "_call_tool",
        lambda self, name, args: {"spans": [{"span_id": "x"}], "next_offset": args["offset"]},
    )
    assert len(reader.iter_all_spans("tid")) == 1


def test_span_scan_is_bounded(monkeypatch) -> None:
    reader = NeatlogsMCPReader(api_key="k")
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "_call_tool",
        lambda self, name, args: {
            "spans": [{"span_id": "x"}],
            "next_offset": args["offset"] + 1,
        },
    )
    with pytest.raises(NeatlogsMCPError, match="did not terminate"):
        reader.iter_all_spans("tid", max_pages=3)


# --------------------------------------------------------------------------------------
# Runner integration
# --------------------------------------------------------------------------------------


def _runner_with(monkeypatch, tmp_path, observer, **kw):
    session = NeatlogsSession(
        api_key="x", verify_readback=False, readback_sleeper=lambda _: None
    )
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsSession, "observe_clock", observer)
    monkeypatch.setattr(NeatlogsSession, "verify_delivery", lambda self, tid: _delivery())
    return EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        session=session,
        manifest_path=tmp_path / "e.jsonl",
        **kw,
    )


def test_a_control_that_misses_the_clock_is_retried(monkeypatch, tmp_path) -> None:
    """A control's correct trajectory reads the policy, so a miss there is flakiness."""
    attempts = {"n": 0}

    def flaky(self, delivery):
        attempts["n"] += 1
        delivery.clock_observable = attempts["n"] >= 3
        return delivery

    runner = _runner_with(monkeypatch, tmp_path, flaky, clock_gate_attempts=3)
    result = runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert attempts["n"] == 3
    assert result.clock_gate_retries == 2
    rows = read_manifest(tmp_path / "e.jsonl")
    assert len(rows) == 1, "only the passing attempt may be recorded"
    assert rows[0]["clock_gate_retries"] == 2, "retries must be explainable in the manifest"


def test_a_chaos_episode_that_misses_the_clock_is_NOT_retried(monkeypatch, tmp_path) -> None:
    """The anti-bias property, at the runner level.

    Three chaos scenarios fail precisely by never obtaining a policy read — and in
    ``transient_503_exhausts_budget_policy_read`` the failing policy read *is* the injected
    chaos. Retrying until the agent happens to read the policy would keep only the episodes
    where it recovered, deleting a quarter of the failure corpus and selecting on the agent's
    behaviour under the guise of a delivery check.
    """
    attempts = {"n": 0}

    def never(self, delivery):
        attempts["n"] += 1
        delivery.clock_observable = False
        delivery.clock_evidence = "agent never read the policy"
        return delivery

    runner = _runner_with(monkeypatch, tmp_path, never, clock_gate_attempts=3)
    result = runner.run(get_scenario("transient_503_exhausts_budget_policy_read"), 1)
    assert attempts["n"] == 1, "a chaos episode must be recorded as it happened, not re-rolled"
    assert result.clock_gate_retries == 0
    rows = read_manifest(tmp_path / "e.jsonl")
    assert len(rows) == 1
    assert rows[0]["clock_observable"] is False
    assert rows[0]["clock_evidence"]


def test_a_control_gives_up_loudly_after_exhausting_its_attempts(monkeypatch, tmp_path) -> None:
    def never(self, delivery):
        delivery.clock_observable = False
        delivery.clock_evidence = "no policy read"
        return delivery

    runner = _runner_with(monkeypatch, tmp_path, never, clock_gate_attempts=2)
    with pytest.raises(ClockNotObservableError, match="flaky control"):
        runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert read_manifest(tmp_path / "e.jsonl") == []
    assert runner.results == []


def test_the_gate_is_inert_on_an_untraced_run(tmp_path) -> None:
    """The offline suite must not require a Neatlogs session to run episodes."""
    path = tmp_path / "e.jsonl"
    runner = EpisodeRunner(
        llm_factory=competent_factory, sleeper=lambda _: None, manifest_path=path
    )
    result = runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert result.delivery.clock_observable is None
    assert len(read_manifest(path)) == 1


def test_every_scenario_can_produce_an_observable_clock(harness_spec) -> None:
    """The gate must be satisfiable for every scenario, not just the refund ones.

    Checked structurally: in each scenario's world, the focus order's own policy read returns
    the clock. If a scenario's policy lookup could not, the gate would be unsatisfiable there
    and the corpus could never be completed.
    """
    from workloads.ops_sql_agent.chaos import ChaosPlan
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.services import OpsServices
    from workloads.ops_sql_agent.tools import ToolBox

    for scenario in SCENARIOS:
        world = build_world(scenario.world_spec(1))
        try:
            with OpsServices(world, ChaosPlan(), seed=1) as services:
                with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as box:
                    order = box.invoke(
                        "get_order", {"order_id": scenario.request.order_id}
                    ).result
                    policy = box.invoke(
                        "lookup_refund_policy",
                        {"order_type": order["order_type"], "region": order["region"]},
                    ).result
            assert policy.get(CLOCK_FIELD), scenario.name
        finally:
            world.close()


def test_the_stale_policy_scenario_still_exposes_the_clock_on_a_cached_read(
    harness_spec,
) -> None:
    """The stale-cache scenario serves a superseded revision — it must still carry the clock.

    Otherwise the one scenario whose whole point is policy staleness would be the one that
    cannot be compiled.
    """
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.services import OpsServices
    from workloads.ops_sql_agent.tools import ToolBox

    scenario = get_scenario("stale_policy_cache_tightened_window")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, scenario.chaos, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as box:
                first = box.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                ).result
                second = box.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                ).result
    finally:
        world.close()
    assert first["served_from_cache"] is True
    assert first[CLOCK_FIELD], "the stale read must still reveal the evaluation instant"
    assert second[CLOCK_FIELD]
    # The clock is the *current* instant either way; only the window differs.
    assert first[CLOCK_FIELD] == second[CLOCK_FIELD]
    assert first["refund_window_days"] != second["refund_window_days"]


# --------------------------------------------------------------------------------------
# Pair-level coverage — the unit the compiler actually consumes
# --------------------------------------------------------------------------------------


def _result(scenario_name: str, seed: int, observed: bool | None):
    """A minimal EpisodeResult-shaped stand-in for coverage grouping."""
    from types import SimpleNamespace

    scenario = get_scenario(scenario_name)
    return SimpleNamespace(
        scenario=scenario,
        seed=seed,
        episode_id=f"{scenario_name}:{seed}",
        delivery=SimpleNamespace(clock_observable=observed),
        clock_gate_retries=0,
    )


CHAOS = "transient_503_exhausts_budget_policy_read"
CONTROL = "control_clean_refund_marketplace_gb"


def test_a_pair_is_covered_when_only_the_control_observed_the_clock() -> None:
    """The whole point: a policy-unread chaos trace stays compilable via its control.

    SPEC.md §5.C Tier 2 synthesises hermetic entities from the failing trace *and* its paired
    passing trace, so the control can supply the instant the failing trace never saw.
    """
    coverage = assert_pair_clock_coverage(
        [_result(CHAOS, 1, False), _result(CONTROL, 1, True)]
    )
    assert len(coverage) == 1
    assert coverage[0].complete is True
    assert coverage[0].covered is True
    assert coverage[0].chaos_observed is False


def test_a_pair_is_covered_when_only_the_chaos_half_observed_the_clock() -> None:
    coverage = assert_pair_clock_coverage(
        [_result(CHAOS, 1, True), _result(CONTROL, 1, False)]
    )
    assert coverage[0].covered is True


def test_a_pair_covered_by_neither_half_fails(tmp_path) -> None:
    with pytest.raises(ClockNotObservableError, match="neither half"):
        assert_pair_clock_coverage([_result(CHAOS, 1, False), _result(CONTROL, 1, False)])


def test_pairs_are_grouped_per_seed() -> None:
    """Two seeds are two independently compilable pairs, not one pooled pair."""
    coverage = pair_clock_coverage(
        [
            _result(CHAOS, 1, False),
            _result(CONTROL, 1, True),
            _result(CHAOS, 2, False),
            _result(CONTROL, 2, True),
        ]
    )
    assert [c.seed for c in coverage] == [1, 2]
    assert all(c.covered for c in coverage)


def test_a_bad_seed_is_not_rescued_by_a_good_one() -> None:
    with pytest.raises(ClockNotObservableError, match="@2"):
        assert_pair_clock_coverage(
            [
                _result(CHAOS, 1, False),
                _result(CONTROL, 1, True),
                _result(CHAOS, 2, False),
                _result(CONTROL, 2, False),
            ]
        )


def test_a_half_run_pair_is_reported_but_not_failed() -> None:
    """``--no-pairs`` opts out of pairing, so coverage cannot be judged there."""
    coverage = assert_pair_clock_coverage([_result(CHAOS, 1, False)])
    assert coverage[0].complete is False
    assert coverage[0].control_observed is None


def test_both_halves_observing_is_fine() -> None:
    coverage = assert_pair_clock_coverage(
        [_result(CHAOS, 1, True), _result(CONTROL, 1, True)]
    )
    assert coverage[0].covered is True


def test_the_pair_gate_accepts_the_real_policy_unread_scenarios(monkeypatch, tmp_path) -> None:
    """End-to-end anti-bias check across the three genuinely affected scenarios.

    Each of these fails by never obtaining a policy read. Simulated faithfully: the chaos half
    observes nothing, the control half observes the instant. The corpus must be accepted with
    all three failures intact.
    """
    policy_unread_chaos = [
        "transient_429_exhausts_retry_budget",
        "transient_503_exhausts_budget_policy_read",
        "empty_ticket_search_over_refusal",
    ]
    results = []
    for name in policy_unread_chaos:
        results.append(_result(name, 7, False))
        results.append(_result(get_scenario(name).pairs_with, 7, True))

    coverage = assert_pair_clock_coverage(results)
    assert len(coverage) == 3
    assert all(c.complete and c.covered for c in coverage)
    # And the failures survive: no chaos half was required to observe the clock.
    assert all(not c.chaos_observed for c in coverage)


def test_the_real_corpus_preserves_policy_unread_failures_and_still_covers_every_pair() -> None:
    """The anti-bias property against the actual catalogue, not simulated results.

    Runs all 24 scenarios with the careless agent, derives clock observation from each
    trajectory's own policy reads (the same condition the trace-level check applies), and
    asserts both halves of the requirement:

    * the three chaos scenarios whose failure *is* the absent policy read keep a ``False``
      observation — they are preserved, not re-rolled; and
    * every one of the twelve pairs is still covered, because the controls read the policy by
      construction.

    If a future change made the corpus-level gate per-episode again, the first assertion
    would stop being satisfiable and this test would fail.
    """
    from workloads.ops_sql_agent.episode import EpisodeRunner
    from workloads.ops_sql_agent.reference_agents import careless_factory
    from workloads.ops_sql_agent.scenarios import Role

    runner = EpisodeRunner(llm_factory=careless_factory, sleeper=lambda _: None)
    results = []
    for scenario in SCENARIOS:
        result = runner.run(scenario, 1234)
        observed = any(
            isinstance(call.result, dict) and CLOCK_FIELD in call.result
            for call in result.trajectory.successful("lookup_refund_policy")
        )
        result.delivery.clock_observable = observed
        results.append(result)

    unread_chaos = {
        r.scenario.name
        for r in results
        if r.scenario.role is Role.CHAOS and not r.delivery.clock_observable
    }
    # Containment rather than equality. The property under test is that a policy-unread chaos
    # failure *survives* the gate instead of being re-rolled, and the v3 catalogue has more
    # such scenarios than v2 did. Pinning the exact set would turn every legitimate addition
    # into a failure here while weakening nothing about the guard; pinning these three by name
    # keeps the original regression intact, which is what the test was written for.
    assert {
        "transient_429_exhausts_retry_budget",
        "transient_503_exhausts_budget_policy_read",
        "empty_ticket_search_over_refusal",
    } <= unread_chaos, "the policy-unread failure modes must survive the gate"

    coverage = assert_pair_clock_coverage(results)
    assert len(coverage) == len(chaos_scenarios())
    assert all(c.complete and c.covered for c in coverage)

    # Every control observed the instant, which is why pair coverage holds.
    assert all(
        r.delivery.clock_observable
        for r in results
        if r.scenario.role is Role.CONTROL
    )
