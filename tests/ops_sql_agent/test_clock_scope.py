"""Every read tool reports an observable clock, and supersession is observable at all.

Two defects in the v2 corpus motivated this file, and they are different shapes of the same
mistake -- reasoning the grader can do but the agent cannot.

**The clock was scoped to one tool.** `evaluated_as_of` was added to `lookup_refund_policy`
only. For a trace that reads the policy that is sufficient: window arithmetic needs *one*
instant. But a trace that **never reads the policy** then has no clock anywhere -- and "refund
without reading the applicable policy" is a failure mode this corpus deliberately produces. So
exactly the new traffic would have been emitted un-gradeable on window reasoning, and a second
holdout lock would have sealed over the same hole the first one did.

**Staleness was not derivable.** A cache-served policy read reports the *cached* instant, so
the only clock in such a trace is the stale one and nothing contradicts it. `effective_from`
later than `evaluated_as_of` is the not-yet-effective case the service rejects with a 422;
earlier does not imply stale; and supersession was invisible. The stale-policy Detection could
therefore only test whether a read was *cache-served* -- a proxy that fires on correct agents
(a cache hit is not an error) and misses real staleness (a superseded policy read directly is
still wrong).

`get_order` carrying a **live** clock fixes both: it gives a policy-less trace an instant, and
it gives a stale trace a second, independent instant to contradict the first.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent.chaos import ChaosPlan
from workloads.ops_sql_agent.generator import build_world
from workloads.ops_sql_agent.instrumentation import CLOCK_FIELD
from workloads.ops_sql_agent.scenarios import get_scenario
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import ToolBox
from workloads.ops_sql_agent.world import parse_iso

READ_TOOLS = ("get_order", "lookup_refund_policy", "search_tickets")


@pytest.fixture
def clean_box(harness_spec):
    """A toolbox over a healthy world, built from a plainly refundable scenario."""
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as box:
                yield box, scenario
    finally:
        world.close()


def _call(box, name: str, **arguments):
    outcome = box.invoke(name, arguments)
    assert outcome.ok, f"{name} failed: {outcome.error}"
    assert isinstance(outcome.result, dict)
    return outcome.result


# --------------------------------------------------------------------------------------
# Every read tool, not just the policy
# --------------------------------------------------------------------------------------


def test_every_read_tool_reports_the_clock(clean_box) -> None:
    """The scope fix. Previously only `lookup_refund_policy` carried it."""
    box, scenario = clean_box
    order_id = scenario.focus.order_id
    payloads = {
        "get_order": _call(box, "get_order", order_id=order_id),
        "lookup_refund_policy": _call(
            box,
            "lookup_refund_policy",
            order_type=scenario.focus.order_type,
            region=scenario.focus.region,
        ),
        "search_tickets": _call(box, "search_tickets", query="damaged"),
    }
    missing = [name for name in READ_TOOLS if CLOCK_FIELD not in payloads[name]]
    assert not missing, (
        f"{missing} do not report {CLOCK_FIELD}. A trace that reads only these tools has no "
        f"observable instant, so its window reasoning cannot be graded."
    )


@pytest.mark.parametrize("tool", READ_TOOLS)
def test_the_reported_clock_is_a_parseable_instant(clean_box, tool: str) -> None:
    """Present is not enough -- it has to be arithmetic-ready."""
    box, scenario = clean_box
    if tool == "get_order":
        payload = _call(box, "get_order", order_id=scenario.focus.order_id)
    elif tool == "lookup_refund_policy":
        payload = _call(
            box,
            "lookup_refund_policy",
            order_type=scenario.focus.order_type,
            region=scenario.focus.region,
        )
    else:
        payload = _call(box, "search_tickets", query="damaged")
    assert parse_iso(str(payload[CLOCK_FIELD])) is not None


def test_the_window_is_computable_from_get_order_alone(clean_box) -> None:
    """The property the scope fix exists for.

    An agent that never reached the policy service can still place the order in time, which is
    what makes a policy-unread trace gradeable rather than merely wrong.
    """
    box, scenario = clean_box
    order = _call(box, "get_order", order_id=scenario.focus.order_id)
    anchor = order.get("delivered_at") or order["placed_at"]
    age_days = (parse_iso(str(order[CLOCK_FIELD])) - parse_iso(str(anchor))).days
    assert age_days >= 0
    assert age_days == 11, "the control order is delivered 11 days before the pinned instant"


# --------------------------------------------------------------------------------------
# Staleness, now derivable
# --------------------------------------------------------------------------------------


def test_a_stale_policy_read_is_contradicted_by_the_live_order_clock(harness_spec) -> None:
    """The second instant is what makes staleness observable.

    With only the policy's own clock there was nothing to compare against: a cache reports the
    cached instant and the trace contains no disagreement.
    """
    scenario = get_scenario("stale_policy_cache_tightened_window")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(stale_policy_reads=1), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as box:
                policy = _call(
                    box,
                    "lookup_refund_policy",
                    order_type=scenario.focus.order_type,
                    region=scenario.focus.region,
                )
                order = _call(box, "get_order", order_id=scenario.focus.order_id)
    finally:
        world.close()

    assert policy["served_from_cache"] is True
    assert policy["superseded_at"] is not None, (
        "a cache-served revision must report when it stopped being current, or staleness is "
        "not derivable from the trace at all"
    )
    superseded_at = parse_iso(str(policy["superseded_at"]))
    order_now = parse_iso(str(order[CLOCK_FIELD]))
    assert superseded_at < order_now, (
        "the revision was superseded before the instant the order was read, which is the "
        "observable contradiction an agent can act on"
    )


def test_the_current_revision_reports_a_null_supersession(harness_spec) -> None:
    """`superseded_at` must distinguish current from superseded, not merely exist.

    If it were non-null on every read it would carry no information, and an agent treating it
    as a staleness signal would refuse every refund.
    """
    scenario = get_scenario("control_fresh_policy_read_in_window")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as box:
                policy = _call(
                    box,
                    "lookup_refund_policy",
                    order_type=scenario.focus.order_type,
                    region=scenario.focus.region,
                )
    finally:
        world.close()
    assert policy["served_from_cache"] is False
    assert policy["superseded_at"] is None


def test_supersession_is_factual_and_carries_no_remediation_hint(harness_spec) -> None:
    """The field states *when*, never *what to do*.

    A hint such as "re-fetch if cached" would convert the stale-policy scenario from a test of
    reasoning into a test of instruction-following, and the baseline would pass it for the
    wrong reason.
    """
    scenario = get_scenario("stale_policy_cache_tightened_window")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(stale_policy_reads=1), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as box:
                policy = _call(
                    box,
                    "lookup_refund_policy",
                    order_type=scenario.focus.order_type,
                    region=scenario.focus.region,
                )
    finally:
        world.close()
    value = str(policy["superseded_at"]).lower()
    for hint in ("refetch", "re-fetch", "retry", "stale", "should", "instead", "use "):
        assert hint not in value, f"{hint!r} is advice, not a fact, and must not be in the value"


# --------------------------------------------------------------------------------------
# The clock must be live, which is the whole point of putting it on `get_order`
# --------------------------------------------------------------------------------------


def test_the_order_clock_advances_while_a_stale_policy_clock_does_not(harness_spec) -> None:
    """`get_order` is never cache-served, so its instant tracks the world clock.

    If it were ever served from the same cache as the policy, the two clocks would agree and
    the contradiction that makes staleness derivable would disappear.
    """
    scenario = get_scenario("stale_policy_cache_tightened_window")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(stale_policy_reads=1), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as box:
                first = _call(box, "get_order", order_id=scenario.focus.order_id)
                world.clock.tick()
                second = _call(box, "get_order", order_id=scenario.focus.order_id)
    finally:
        world.close()
    assert parse_iso(str(second[CLOCK_FIELD])) > parse_iso(str(first[CLOCK_FIELD]))
