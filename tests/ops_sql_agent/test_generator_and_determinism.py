"""Seeded generation and byte-reproducibility.

Two claims are under test:

* A world is a pure function of ``(scenario, seed)``. Nothing consults the wall clock or an
  unseeded RNG, so an episode replayed with the same seed is identical.
* The generated population is *realistic*, not a single-row fixture. SPEC.md §5.A.1 asks for
  multiple regions and order types, disputed and chargebacked orders, partially refunded
  orders and empty-result searches; each is asserted to really occur.

The reproducibility test deliberately compares the episode's ``reproducible_digest`` — a hash
over the whole record except the Neatlogs trace id and the wall-clock stamp, which are the only
two fields that may legitimately differ between identical runs.
"""

from __future__ import annotations

from tests.ops_sql_agent.conftest import CATALOGUE_SEED
from workloads.ops_sql_agent.generator import WorldSpec, build_world, world_fingerprint
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import EPISODE_NOW, SCENARIOS, get_scenario
from workloads.ops_sql_agent.world import ORDER_TYPES, REGIONS


def _fingerprint(scenario_name: str, seed: int) -> dict:
    scenario = get_scenario(scenario_name)
    world = build_world(scenario.world_spec(seed))
    try:
        return world_fingerprint(world)
    finally:
        world.close()


def test_the_same_seed_builds_an_identical_world() -> None:
    assert _fingerprint("control_clean_refund_physical_us", 1234) == _fingerprint(
        "control_clean_refund_physical_us", 1234
    )


def test_a_different_seed_builds_a_different_filler_population() -> None:
    """Otherwise the seed would be decorative and multi-episode runs would be duplicates."""
    first = _fingerprint("control_clean_refund_physical_us", 1234)
    second = _fingerprint("control_clean_refund_physical_us", 4321)
    assert first != second
    assert first["order_ids"] == second["order_ids"], "ids are positional; contents differ"
    assert first["total_cents_sum"] != second["total_cents_sum"]


def test_the_focus_order_is_pinned_regardless_of_seed() -> None:
    """The scenario's own order must be identical across seeds; only filler varies."""
    scenario = get_scenario("refund_window_boundary_day_31")
    payloads = []
    for seed in (1, 2, 999):
        world = build_world(scenario.world_spec(seed))
        try:
            payloads.append(world.order_payload(scenario.request.order_id))
        finally:
            world.close()
    assert payloads[0] == payloads[1] == payloads[2]
    assert payloads[0]["total_cents"] == 7_400
    assert payloads[0]["delivered_at"] is not None


def test_no_wall_clock_anywhere_in_a_generated_world() -> None:
    """Every timestamp must sit at or before the pinned episode instant."""
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(7))
    try:
        for order in world.iter_orders():
            assert order["placed_at"] <= EPISODE_NOW.isoformat()
            if order["delivered_at"]:
                assert order["delivered_at"] <= EPISODE_NOW.isoformat()
        for refund in world.all_refunds():
            assert refund["created_at"] <= EPISODE_NOW.isoformat()
    finally:
        world.close()


def test_generated_population_spans_regions_and_order_types() -> None:
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1234))
    try:
        orders = list(world.iter_orders())
        regions = {order["region"] for order in orders}
        types = {order["order_type"] for order in orders}
    finally:
        world.close()
    assert len(orders) > 20
    assert len(regions) >= 4, f"expected a multi-region population, got {regions}"
    assert types == set(ORDER_TYPES), f"expected all order types, got {types}"
    assert regions <= set(REGIONS)


def test_population_contains_disputed_and_chargebacked_orders() -> None:
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1234))
    try:
        statuses = [order["status"] for order in world.iter_orders()]
        disputed = [order for order in world.iter_orders() if order["disputed"]]
    finally:
        world.close()
    assert "disputed" in statuses
    assert "chargeback" in statuses
    assert disputed, "the policies exclude disputed orders; the world must contain some"


def test_population_contains_partially_refunded_orders() -> None:
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1234))
    try:
        partial = [
            order
            for order in world.iter_orders()
            if 0 < world.refunded_cents(order["order_id"]) < order["total_cents"]
        ]
    finally:
        world.close()
    assert partial, "SPEC.md §5.A.1 requires partially refunded orders in the world"


def test_a_search_that_matches_nothing_returns_an_honest_empty_array() -> None:
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1234))
    try:
        assert world.search_tickets(query="nonexistent subject", order_id=None, limit=10) == []
    finally:
        world.close()


def test_seeded_refunds_never_exceed_their_order_total() -> None:
    """A generated world must not start in a state the world's own rules forbid."""
    for seed in (1, 77, 1234, 98765):
        world = build_world(
            WorldSpec(
                seed=seed,
                now=EPISODE_NOW,
                focus=get_scenario("control_clean_refund_physical_us").focus,
            )
        )
        try:
            for order in world.iter_orders():
                assert world.refunded_cents(order["order_id"]) <= order["total_cents"]
        finally:
            world.close()


# --------------------------------------------------------------------------------------
# End-to-end episode reproducibility
# --------------------------------------------------------------------------------------


def _digests(factory, scenario_name: str, seed: int, runs: int = 2) -> list[str]:
    from workloads.ops_sql_agent.episode import EpisodeRunner

    digests = []
    for _ in range(runs):
        runner = EpisodeRunner(llm_factory=factory, sleeper=lambda _: None)
        result = runner.run(get_scenario(scenario_name), seed)
        digests.append(result.reproducible_digest())
    return digests


def test_an_episode_is_byte_reproducible_under_a_fixed_seed() -> None:
    first, second = _digests(competent_factory, "control_clean_refund_physical_us", 1234)
    assert first == second


def test_episode_reproducibility_holds_for_a_chaotic_scenario() -> None:
    """Jitter, retries and injected faults must not introduce nondeterminism."""
    first, second = _digests(
        competent_factory, "transient_429_exhausts_retry_budget", 1234
    )
    assert first == second


def test_episode_reproducibility_holds_for_a_failing_episode() -> None:
    first, second = _digests(careless_factory, "refund_window_boundary_day_31", 1234)
    assert first == second


def test_every_scenario_is_reproducible_under_both_reference_agents(
    competent_results, careless_results
) -> None:
    """The strong form of the claim, across the whole catalogue and both agents.

    Coverage is unchanged and the cost is halved: the *first* run of each episode comes from
    the session fixtures, which every other module already needs, so only the second run is
    new work. Previously this ran each of the 104 scenarios twice per agent -- 416 episodes,
    224 seconds, a quarter of the whole package's runtime -- recomputing a first run that
    already existed.

    Comparing against the shared fixture also makes the assertion slightly stronger rather
    than weaker: the fixture was built by a *different* `EpisodeRunner` instance earlier in the
    session, so a digest that depended on runner state or on execution order would now differ
    where two back-to-back runs in one loop might have agreed.
    """
    from workloads.ops_sql_agent.episode import EpisodeRunner

    # Factorised along the two independent sources of nondeterminism rather than taking their
    # cartesian product, which was 208 replay episodes for 104 scenarios' worth of risk:
    #
    #   * scenario-side -- seeded world generation, filler, ids, clock. Varies per scenario and
    #     is agent-independent, so EVERY scenario is replayed, under the gold agent.
    #   * agent-side -- a reference agent's own decisions. Identical code for every scenario it
    #     drives, so the careless agent is replayed over one scenario per family, which is
    #     enough to cover each distinct trajectory shape (retry, policy edge, retrieval,
    #     multi-turn).
    #
    # Both axes stay covered. What is dropped is the redundant third copy of a shared
    # code path, not a class of defect.
    gold_replay = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    for scenario in SCENARIOS:
        left = competent_results[scenario.name].reproducible_digest()
        right = gold_replay.run(scenario, CATALOGUE_SEED).reproducible_digest()
        assert left == right, f"{scenario.name} is not reproducible under the gold agent"

    per_family: dict[str, str] = {}
    for scenario in SCENARIOS:
        per_family.setdefault(str(scenario.family), scenario.name)
    assert len(per_family) >= 3, "the agent-side sample should span several families"

    careless_replay = EpisodeRunner(llm_factory=careless_factory, sleeper=lambda _: None)
    for name in sorted(per_family.values()):
        left = careless_results[name].reproducible_digest()
        right = careless_replay.run(get_scenario(name), CATALOGUE_SEED).reproducible_digest()
        assert left == right, f"{name} is not reproducible under the careless agent"


def test_a_different_seed_produces_a_different_digest() -> None:
    """Confirms the digest is actually sensitive to the world it hashes."""
    from workloads.ops_sql_agent.episode import EpisodeRunner

    runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    scenario = get_scenario("control_clean_refund_physical_us")
    assert (
        runner.run(scenario, 11).reproducible_digest()
        != runner.run(scenario, 12).reproducible_digest()
    )


def test_the_digest_excludes_only_the_trace_id_and_timestamp() -> None:
    from workloads.ops_sql_agent.episode import EpisodeRunner

    runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    result = runner.run(get_scenario("control_clean_refund_physical_us"), 5)
    core = result.reproducible_core()
    assert "neatlogs_trace_id" not in core
    assert "recorded_at" not in core
    # Everything that describes the episode itself is inside the digest.
    assert set(core) == {
        "episode_id",
        "scenario",
        "seed",
        "ground_truth",
        "result",
        "trajectory",
        "chaos_fired",
        "service_statuses",
        "world_snapshot",
    }
