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
from workloads.ops_sql_agent.scenarios import SCENARIOS, get_scenario

# --------------------------------------------------------------------------------------
# Corpus namespacing
# --------------------------------------------------------------------------------------


def test_the_new_corpus_has_its_own_workflow_name() -> None:
    """The selector must be exact: v1 is quarantined, not appended to."""
    assert workflow_name_for(DEFAULT_CORPUS) == "nl2vf_ops_sql_agent_v2"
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
    assert read_manifest(path)[0]["workflow_name"] == "nl2vf_ops_sql_agent_v2"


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
    session = NeatlogsSession(api_key="x", verify_readback=False)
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


def test_gate_passes_when_a_policy_span_carries_the_clock(monkeypatch) -> None:
    session = _live_session(
        monkeypatch,
        [_policy_span('{"policy_id":"POL-US-PHYS-30","evaluated_as_of":"2026-06-15T12:00:00Z"}')],
    )
    delivery = session.assert_clock_observable(_delivery())
    assert delivery.clock_observable is True
    assert CLOCK_FIELD in (delivery.clock_evidence or "")


def test_gate_fails_when_no_policy_span_exists(monkeypatch) -> None:
    """An agent that never read the policy cannot ground a window-dependent task."""
    session = _live_session(
        monkeypatch,
        [{"span_id": "s0", "name": "get_order", "type": "tool_call", "output_value": "{}"}],
    )
    with pytest.raises(ClockNotObservableError, match="no successful lookup_refund_policy"):
        session.assert_clock_observable(_delivery())


def test_gate_fails_when_the_policy_span_lacks_the_clock(monkeypatch) -> None:
    """The exact state of the 31 poisoned traces."""
    session = _live_session(
        monkeypatch, [_policy_span('{"policy_id":"POL-US-PHYS-30","refund_window_days":30}')]
    )
    with pytest.raises(ClockNotObservableError, match="none carried"):
        session.assert_clock_observable(_delivery())
    # And the record says so, rather than staying silent.
    delivery = _delivery()
    with pytest.raises(ClockNotObservableError):
        session.assert_clock_observable(delivery)
    assert delivery.clock_observable is False


def test_gate_checks_the_trace_not_local_state(monkeypatch) -> None:
    """Local computation proves nothing; the field must have survived ingest.

    Here the build is healthy (pre-flight would pass) but the trace came back without the
    field. The gate must still fail.
    """
    assert preflight_clock_observable()
    session = _live_session(monkeypatch, [_policy_span('{"policy_id":"P"}')])
    with pytest.raises(ClockNotObservableError):
        session.assert_clock_observable(_delivery())


def test_gate_ignores_a_non_tool_span_that_merely_mentions_the_field(monkeypatch) -> None:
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
    with pytest.raises(ClockNotObservableError, match="no successful lookup_refund_policy"):
        session.assert_clock_observable(_delivery())


def test_gate_requires_a_credential(monkeypatch) -> None:
    session = NeatlogsSession(api_key="x", verify_readback=False)
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: False))
    with pytest.raises(ClockNotObservableError, match="no MCP"):
        session.assert_clock_observable(_delivery())


def test_gate_surfaces_a_scan_failure_rather_than_passing(monkeypatch) -> None:
    """An unreadable trace is not an observable one."""
    session = NeatlogsSession(api_key="x", verify_readback=False)
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))

    def boom(self, tid, **kw):
        raise NeatlogsMCPError("HTTP 503")

    monkeypatch.setattr(NeatlogsMCPReader, "iter_all_spans", boom)
    with pytest.raises(ClockNotObservableError, match="could not scan spans"):
        session.assert_clock_observable(_delivery())


def test_an_inert_session_makes_no_clock_claim() -> None:
    """With tracing off there is nothing to check — and nothing may be asserted."""
    session = NeatlogsSession(api_key=None)
    session.enabled = False
    delivery = session.assert_clock_observable(_delivery())
    assert delivery.clock_observable is None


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


def test_the_runner_retries_an_episode_whose_trace_lacks_the_clock(monkeypatch, tmp_path) -> None:
    """A live agent may skip the policy read; the remedy is a fresh trace, not a bad row."""
    attempts = {"n": 0}

    def flaky_gate(self, delivery):
        attempts["n"] += 1
        if attempts["n"] < 3:
            delivery.clock_observable = False
            raise ClockNotObservableError("no evaluated_as_of")
        delivery.clock_observable = True
        return delivery

    session = NeatlogsSession(api_key="x", verify_readback=False)
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsSession, "assert_clock_observable", flaky_gate)
    monkeypatch.setattr(NeatlogsSession, "verify_delivery", lambda self, tid: _delivery())

    path = tmp_path / "e.jsonl"
    runner = EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        session=session,
        manifest_path=path,
        clock_gate_attempts=3,
    )
    runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert attempts["n"] == 3
    # Only the passing attempt is recorded — failed attempts must not enter the manifest.
    assert len(read_manifest(path)) == 1
    assert len(runner.results) == 1


def test_the_runner_gives_up_loudly_after_exhausting_its_attempts(monkeypatch, tmp_path) -> None:
    def always_fail(self, delivery):
        delivery.clock_observable = False
        raise ClockNotObservableError("no evaluated_as_of")

    session = NeatlogsSession(api_key="x", verify_readback=False)
    session._started = True  # noqa: SLF001
    monkeypatch.setattr(NeatlogsSession, "assert_clock_observable", always_fail)
    monkeypatch.setattr(NeatlogsSession, "verify_delivery", lambda self, tid: _delivery())

    path = tmp_path / "e.jsonl"
    runner = EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        session=session,
        manifest_path=path,
        clock_gate_attempts=2,
    )
    with pytest.raises(ClockNotObservableError, match="after 2 attempt"):
        runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert read_manifest(path) == [], "a gated-out episode must leave no manifest row"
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
    """The gate must be satisfiable for all 24 scenarios, not just the refund ones.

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
