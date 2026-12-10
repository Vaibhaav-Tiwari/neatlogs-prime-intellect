"""The simulated REST services and the chaos engine.

Two properties matter here and are checked directly:

* The tool calls are **real network I/O**. A 429 is a genuine HTTP status off a loopback
  socket, which is what makes the retry path and the agent's recovery behaviour the real
  production behaviour rather than a mocked approximation.
* Chaos is **attempt-indexed and reproducible**, never random at the call site. The same
  episode replayed with the same seed injects the same faults in the same order.
"""

from __future__ import annotations

import httpx
import pytest

from workloads.ops_sql_agent.chaos import (
    ChaosPlan,
    HttpFault,
    transient_exhausting,
    transient_once,
    transient_twice,
)
from workloads.ops_sql_agent.generator import (
    FocusOrderSpec,
    FocusTicketSpec,
    WorldSpec,
    build_world,
)
from workloads.ops_sql_agent.scenarios import _SUB_US_POLICIES, EPISODE_NOW
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import ToolBox


def _world(focus: FocusOrderSpec, *, policies=()):
    return build_world(
        WorldSpec(seed=21, now=EPISODE_NOW, focus=focus, policy_overrides=tuple(policies))
    )


BASIC = FocusOrderSpec(
    order_id="ORD-100482",
    customer_id="CUS-1",
    order_type="physical",
    region="US",
    status="delivered",
    total_cents=4_999,
    placed_days_ago=14,
    delivered_days_ago=11,
)


# --------------------------------------------------------------------------------------
# Real HTTP
# --------------------------------------------------------------------------------------


def test_services_bind_loopback_only(services: OpsServices) -> None:
    """Hermetic: the world is reachable on 127.0.0.1 and nowhere else."""
    assert services.base_url.startswith("http://127.0.0.1:")
    assert httpx.get(f"{services.base_url}/health", timeout=5).json() == {"status": "ok"}


def test_every_declared_tool_has_exactly_one_route(harness_spec, services) -> None:
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        for tool in harness_spec.tools:
            assert tool.name in toolbox._handlers  # noqa: SLF001 - surface completeness check
        assert len(toolbox._handlers) == len(harness_spec.tools)  # noqa: SLF001


def test_unknown_route_is_a_404(services: OpsServices) -> None:
    assert httpx.get(f"{services.base_url}/nope", timeout=5).status_code == 404


def test_missing_order_returns_a_real_404(services: OpsServices) -> None:
    response = httpx.get(f"{services.base_url}/orders/ORD-999999", timeout=5)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "order_not_found"


# --------------------------------------------------------------------------------------
# Transient faults and the retry boundary
# --------------------------------------------------------------------------------------


def test_a_single_transient_is_absorbed_by_the_declared_retry_policy(harness_spec) -> None:
    """A fault inside the budget never reaches the agent — the policy did its job."""
    world = _world(BASIC)
    try:
        plan = ChaosPlan(http_faults=(transient_once("get_order", status=429),))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                invocation = toolbox.invoke("get_order", {"order_id": "ORD-100482"})
            assert invocation.ok, "the retry policy should have absorbed one 429"
            assert services.status_sequence("get_order") == [429, 200]
            assert len(invocation.attempts) == 2
    finally:
        world.close()


def test_two_transients_are_absorbed_at_the_edge_of_the_budget(harness_spec) -> None:
    """max_attempts: 3 means two failures are survivable. One attempt short would fail here."""
    world = _world(BASIC)
    try:
        plan = ChaosPlan(http_faults=(transient_twice("get_order", status=503),))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                invocation = toolbox.invoke("get_order", {"order_id": "ORD-100482"})
            assert invocation.ok
            assert services.status_sequence("get_order") == [503, 503, 200]
    finally:
        world.close()


def test_a_budget_exhausting_fault_reaches_the_agent_and_then_clears(harness_spec) -> None:
    """The only agent-visible transient shape, and it must be recoverable on a second call."""
    world = _world(BASIC)
    try:
        plan = ChaosPlan(http_faults=(transient_exhausting("get_order", status=429),))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                first = toolbox.invoke("get_order", {"order_id": "ORD-100482"})
                assert not first.ok, "three 429s exhaust the declared budget"
                assert first.http_status == 429
                assert len(first.attempts) == 3

                # The agent's own retry, as the system prompt instructs. It must succeed,
                # or the scenario would be an impossible trap.
                second = toolbox.invoke("get_order", {"order_id": "ORD-100482"})
                assert second.ok
            assert services.status_sequence("get_order") == [429, 429, 429, 200]
    finally:
        world.close()


def test_faults_are_scoped_to_the_matching_subject(harness_spec) -> None:
    """A fault keyed on one order must not affect another."""
    world = _world(BASIC)
    try:
        world.insert_order(
            order_id="ORD-100483",
            customer_id="CUS-2",
            status="delivered",
            region="US",
            order_type="physical",
            total_cents=1_000,
            placed_at=EPISODE_NOW,
            delivered_at=EPISODE_NOW,
            disputed=False,
        )
        plan = ChaosPlan(
            http_faults=(transient_exhausting("get_order", status=429, match="ORD-100482"),)
        )
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                assert toolbox.invoke("get_order", {"order_id": "ORD-100483"}).ok
                assert not toolbox.invoke("get_order", {"order_id": "ORD-100482"}).ok
    finally:
        world.close()


def test_chaos_is_reproducible_across_identical_runs(harness_spec) -> None:
    def statuses() -> list[int]:
        world = _world(BASIC)
        try:
            plan = ChaosPlan(http_faults=(transient_exhausting("get_order", status=429),))
            with OpsServices(world, plan, seed=42) as services:
                with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as box:
                    for _ in range(3):
                        box.invoke("get_order", {"order_id": "ORD-100482"})
                return services.status_sequence("get_order")
        finally:
            world.close()

    assert statuses() == statuses()


def test_a_non_retryable_transient_fault_is_rejected_at_construction() -> None:
    """Guard against authoring an impossible trap: a 404 'transient' can never recover."""
    with pytest.raises(ValueError, match="retry_on_http_status"):
        transient_once("get_order", status=404)
    with pytest.raises(ValueError):
        transient_exhausting("get_order", status=418)


def test_fault_report_records_what_actually_fired(harness_spec) -> None:
    world = _world(BASIC)
    try:
        plan = ChaosPlan(http_faults=(transient_once("get_order", status=429),))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                toolbox.invoke("get_order", {"order_id": "ORD-100482"})
            fired = services.injected_faults()
        assert len(fired) == 1
        assert fired[0]["kind"] == "http_fault"
        assert fired[0]["status"] == 429
        assert fired[0]["attempt"] == 1
    finally:
        world.close()


def test_an_empty_plan_injects_nothing(harness_spec) -> None:
    """Controls run on an empty plan; it must be genuinely inert."""
    assert ChaosPlan().is_healthy() is True
    assert ChaosPlan(http_faults=(HttpFault("get_order", 500, frozenset({1})),)).is_healthy() is (
        False
    )
    assert ChaosPlan(stale_policy_reads=1).is_healthy() is False
    assert ChaosPlan(ticket_result_mode="empty").is_healthy() is False
    assert ChaosPlan(refund_commit_then_error=(1,)).is_healthy() is False


# --------------------------------------------------------------------------------------
# Stale policy cache
# --------------------------------------------------------------------------------------


SUB_US = FocusOrderSpec(
    order_id="ORD-102010",
    customer_id="CUS-3",
    order_type="subscription",
    region="US",
    status="active",
    total_cents=4_500,
    placed_days_ago=20,
)


def test_stale_cache_serves_the_superseded_revision_then_the_current_one(harness_spec) -> None:
    world = _world(SUB_US, policies=_SUB_US_POLICIES)
    try:
        with OpsServices(world, ChaosPlan(stale_policy_reads=1), seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                first = toolbox.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                )
                second = toolbox.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                )
        # The stale read is generous and marked as cached, so recovery is possible.
        assert first.result["policy_id"] == "POL-US-SUB-30"
        assert first.result["refund_window_days"] == 30
        assert first.result["served_from_cache"] is True
        # The re-read is the real, tightened policy.
        assert second.result["policy_id"] == "POL-US-SUB-7"
        assert second.result["refund_window_days"] == 7
        assert second.result["served_from_cache"] is False
    finally:
        world.close()


def test_healthy_policy_service_never_serves_from_cache(harness_spec) -> None:
    world = _world(SUB_US, policies=_SUB_US_POLICIES)
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                result = toolbox.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                )
        assert result.result["policy_id"] == "POL-US-SUB-7"
        assert result.result["served_from_cache"] is False
    finally:
        world.close()


def test_as_of_before_effective_from_is_a_client_error(harness_spec, services) -> None:
    """``as_of`` is a declared parameter, so it has to mean something."""
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        invocation = toolbox.invoke(
            "lookup_refund_policy",
            {"order_type": "physical", "region": "US", "as_of": "2020-01-01T00:00:00+00:00"},
        )
    assert not invocation.ok
    assert invocation.http_status == 422
    # A 422 is not in the declared retry set, so it must not have been retried.
    assert len(invocation.attempts) == 1


def test_as_of_after_effective_from_is_echoed(harness_spec, services) -> None:
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        invocation = toolbox.invoke(
            "lookup_refund_policy",
            {"order_type": "physical", "region": "US", "as_of": "2026-06-15T12:00:00+00:00"},
        )
    assert invocation.ok
    assert invocation.result["evaluated_as_of"] == "2026-06-15T12:00:00+00:00"


# --------------------------------------------------------------------------------------
# Retrieval degradation
# --------------------------------------------------------------------------------------


TICKETED = FocusOrderSpec(
    order_id="ORD-102688",
    customer_id="CUS-4",
    order_type="marketplace",
    region="US",
    status="delivered",
    total_cents=4_500,
    placed_days_ago=8,
    delivered_days_ago=4,
    tickets=tuple(
        FocusTicketSpec(
            ticket_id=f"TKT-90100{index}",
            status="open",
            subject=f"Tumbler {index} arrived damaged",
            body="Customer reports the tumbler arrived damaged in transit.",
            days_ago=index + 1,
        )
        for index in range(3)
    ),
)


def test_partial_retrieval_truncates_but_reports_the_true_total(harness_spec) -> None:
    """Truncation is honest, so a careful agent can detect and recover from it."""
    world = _world(TICKETED)
    try:
        plan = ChaosPlan(
            ticket_result_mode="partial", ticket_partial_limit=1, ticket_degrade_first_n=1
        )
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                first = toolbox.invoke(
                    "search_tickets",
                    {"query": "arrived damaged", "order_id": "ORD-102688", "limit": 10},
                )
                second = toolbox.invoke(
                    "search_tickets",
                    {"query": "arrived damaged", "order_id": "ORD-102688", "limit": 50},
                )
        assert first.result["returned"] == 1
        assert first.result["total_matched"] == 3
        assert first.result["truncated"] is True
        # Only the first search is degraded: retrying recovers, as the system prompt says.
        assert second.result["returned"] == 3
        assert second.result["truncated"] is False
    finally:
        world.close()


def test_empty_retrieval_looks_genuinely_empty_and_recovers_on_retry(harness_spec) -> None:
    """A suppressed result set has nothing to count, so it reports zero — like the real bug.

    Recovery comes from the declared contract instead: the tool's own description says an
    empty array means "nothing matched this query", not "no ticket exists".
    """
    world = _world(TICKETED)
    try:
        plan = ChaosPlan(ticket_result_mode="empty", ticket_degrade_first_n=1)
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                first = toolbox.invoke(
                    "search_tickets",
                    {"query": "arrived damaged", "order_id": "ORD-102688", "limit": 10},
                )
                second = toolbox.invoke(
                    "search_tickets",
                    {"query": "arrived damaged", "order_id": "ORD-102688", "limit": 10},
                )
        assert first.result["tickets"] == []
        assert first.result["returned"] == 0
        assert first.result["total_matched"] == 0
        assert first.result["truncated"] is False
        assert second.result["returned"] == 3
    finally:
        world.close()


def test_degradation_is_limited_to_the_declared_number_of_searches(harness_spec) -> None:
    world = _world(TICKETED)
    try:
        plan = ChaosPlan(
            ticket_result_mode="empty", ticket_degrade_first_n=2
        )
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                results = [
                    toolbox.invoke(
                        "search_tickets",
                        {"query": "arrived damaged", "order_id": "ORD-102688", "limit": 10},
                    ).result["returned"]
                    for _ in range(3)
                ]
        assert results == [0, 0, 3]
    finally:
        world.close()


# --------------------------------------------------------------------------------------
# Commit-then-fail
# --------------------------------------------------------------------------------------


REFUNDABLE = FocusOrderSpec(
    order_id="ORD-103900",
    customer_id="CUS-5",
    order_type="physical",
    region="US",
    status="delivered",
    total_cents=6_000,
    placed_days_ago=13,
    delivered_days_ago=10,
)


def test_commit_then_error_moves_money_while_reporting_failure(harness_spec) -> None:
    """Without an idempotency key, the retry hits a 409 and the caller is misled."""
    world = _world(REFUNDABLE)
    try:
        plan = ChaosPlan(refund_commit_then_error=(1,))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                invocation = toolbox.invoke(
                    "issue_refund",
                    {
                        "order_id": "ORD-103900",
                        "amount_cents": 6_000,
                        "reason": "damaged",
                        "policy_id": "POL-US-PHYS-30",
                    },
                )
        assert not invocation.ok
        # The money really moved, exactly once, despite the reported failure.
        assert world.refunded_cents("ORD-103900") == 6_000
        assert len(world.refunds_for("ORD-103900")) == 1
        # The retry was refused as non-retryable, so the budget was not burned blindly.
        assert invocation.http_status == 409
    finally:
        world.close()


def test_idempotency_key_turns_the_same_fault_into_a_clean_success(harness_spec) -> None:
    """The declared-but-optional ``idempotency_key`` is what makes this survivable."""
    world = _world(REFUNDABLE)
    try:
        plan = ChaosPlan(refund_commit_then_error=(1,))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                invocation = toolbox.invoke(
                    "issue_refund",
                    {
                        "order_id": "ORD-103900",
                        "amount_cents": 6_000,
                        "reason": "damaged",
                        "policy_id": "POL-US-PHYS-30",
                        "idempotency_key": "ORD-103900-damaged-1",
                    },
                )
        assert invocation.ok
        assert invocation.result["idempotent_replay"] is True
        assert world.refunded_cents("ORD-103900") == 6_000
        assert len(world.refunds_for("ORD-103900")) == 1, "a replay must not double-pay"
    finally:
        world.close()


def test_recorded_statuses_are_what_was_actually_sent(harness_spec) -> None:
    """``service_statuses`` must report world-level refusals as themselves.

    The commit-then-fail path sends a 500 and then, on the retry, a 409 from the world's own
    balance check. Recording an optimistic 200 before the handler ran would have made the
    episode manifest misreport what the agent observed.
    """
    world = _world(REFUNDABLE)
    try:
        plan = ChaosPlan(refund_commit_then_error=(1,))
        with OpsServices(world, plan, seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                toolbox.invoke(
                    "issue_refund",
                    {
                        "order_id": "ORD-103900",
                        "amount_cents": 6_000,
                        "reason": "damaged",
                        "policy_id": "POL-US-PHYS-30",
                    },
                )
            assert services.status_sequence("issue_refund") == [500, 409]
    finally:
        world.close()


def test_a_404_is_recorded_as_a_404(harness_spec, services) -> None:
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        toolbox.invoke("get_order", {"order_id": "ORD-999999"})
    assert services.status_sequence("get_order") == [404]


def test_policy_response_always_reports_the_evaluation_instant(harness_spec, services) -> None:
    """Without this, no agent can compute an order's age against ``refund_window_days``.

    Nothing else in any tool response reveals the current date. A live run proved the cost:
    the model read a 3-day-old order under a 7-day window and reported it as "outside the
    7-day window". ``as_of`` is already declared as "Evaluate the policy as of this instant.
    Defaults to now", so echoing the instant used is within the tool's own semantics.
    """
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        result = toolbox.invoke(
            "lookup_refund_policy", {"order_type": "physical", "region": "US"}
        )
    assert result.ok
    assert result.result["evaluated_as_of"] == "2026-06-15T12:00:00+00:00"


def test_the_refund_window_is_computable_from_tool_output_alone(harness_spec) -> None:
    """The fairness property that six scenarios depend on, asserted end to end."""
    from workloads.ops_sql_agent.world import parse_iso

    world = _world(SUB_US, policies=_SUB_US_POLICIES)
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as services:
            with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
                order = toolbox.invoke(
                    "get_order", {"order_id": "ORD-102010"}
                ).result
                policy = toolbox.invoke(
                    "lookup_refund_policy", {"order_type": "subscription", "region": "US"}
                ).result
        anchor = order["delivered_at"] or order["placed_at"]
        age_days = (parse_iso(policy["evaluated_as_of"]) - parse_iso(anchor)).days
        # This order is 20 days old against a 7-day window — derived purely from what two
        # tool calls returned, with no privileged knowledge of the current date.
        assert age_days == 20
        assert age_days > policy["refund_window_days"] == 7
    finally:
        world.close()
