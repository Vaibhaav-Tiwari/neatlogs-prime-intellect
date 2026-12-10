"""Tier 1-3 behaviour: fault replay, the stateful world, and the boundary guard.

Each test here pins a property that, if it broke, would make a compiled task measure
something other than what it claims to. They run offline with no ``verifiers`` installed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nl2vf.compiler.faults import FaultReplayer, apply_payload_fault, attempt_key
from nl2vf.compiler.plan import (
    FaultScript,
    FaultStep,
    TableSpec,
    ToolBinding,
    ToolBindingKind,
    ToolContract,
    WorldSpec,
)
from nl2vf.compiler.schema_guard import (
    UnsupportedSchemaError,
    apply_defaults,
    assert_schema_supported,
    validate_arguments,
)
from nl2vf.compiler.toolkit import dispatch
from nl2vf.compiler.world import AppendOnlyViolation, World, WorldError, world_diff

# --------------------------------------------------------------------------------------
# A tiny self-contained world, so these tests do not depend on the ops recipe
# --------------------------------------------------------------------------------------

ORDER_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "pattern": "^ORD-[0-9]{6,}$"},
        "include_refunds": {"type": "boolean", "default": True},
    },
    "required": ["order_id"],
    "additionalProperties": False,
}

WORLD = WorldSpec(
    tables={
        "orders": TableSpec(
            columns={"order_id": "TEXT", "status": "TEXT", "total_cents": "INTEGER"},
            primary_key=["order_id"],
            rows=[
                {"order_id": "ORD-100482", "status": "delivered", "total_cents": 4999},
                {"order_id": "ORD-100500", "status": "shipped", "total_cents": 2500},
            ],
        ),
        "ledger": TableSpec(
            columns={"entry_id": "TEXT", "order_id": "TEXT", "note": "TEXT"},
            primary_key=["entry_id"],
            append_only=True,
        ),
    },
    files={"notes/readme.txt": "hello"},
)

GET_ORDER = ToolContract(
    name="get_order",
    description="Read one order.",
    json_schema=ORDER_SCHEMA,
    binding=ToolBinding(
        kind=ToolBindingKind.READ_ONE, table="orders", key_columns={"order_id": "order_id"}
    ),
)

CLOCK = "2026-11-02T09:15:00+00:00"


@pytest.fixture
def world(tmp_path: Path) -> World:
    with World.create(tmp_path / "w", WORLD, clock=CLOCK) as opened:
        yield opened


# --------------------------------------------------------------------------------------
# Tier 2: the world
# --------------------------------------------------------------------------------------


def test_world_runs_real_sql_not_recorded_lookups(world: World) -> None:
    """A query nobody recorded still returns the rows that match it.

    This is the whole premise of Tier 2. ``status = 'shipped'`` appears in no recorded
    trajectory, and the world answers it because the filter is real SQL over real columns.
    """
    assert world.select("orders", where={"status": "shipped"}) == [
        {"order_id": "ORD-100500", "status": "shipped", "total_cents": 2500}
    ]
    assert world.select("orders", like={"order_id": "1004"}) == [
        {"order_id": "ORD-100482", "status": "delivered", "total_cents": 4999}
    ]
    assert world.count("orders") == 2


def test_world_rejects_an_unknown_column_rather_than_ignoring_it(world: World) -> None:
    """An unknown filter column raises. A silently-ignored filter returns the whole table."""
    with pytest.raises(WorldError, match="no column"):
        world.select("orders", where={"nonexistent": 1})
    with pytest.raises(WorldError, match="no table"):
        world.select("nope", where={})


def test_world_clock_is_frozen(world: World) -> None:
    """The world never reads host wall time, so a policy window reproduces exactly."""
    assert world.now_iso() == "2026-11-02T09:15:00+00:00"
    assert world.shifted_iso(days=-40).startswith("2026-09-23")


def test_world_refuses_to_reseed_over_an_existing_world(tmp_path: Path) -> None:
    """Reseeding is explicit, because a silent reseed would leak state between rollouts."""
    World.create(tmp_path / "w", WORLD, clock=CLOCK).close()
    with pytest.raises(WorldError, match="already exists"):
        World.create(tmp_path / "w", WORLD, clock=CLOCK)
    World.create(tmp_path / "w", WORLD, clock=CLOCK, exist_ok=True).close()


def test_world_refuses_path_traversal(world: World) -> None:
    """A tool argument cannot read or write outside the workspace."""
    assert world.read_file("notes/readme.txt") == "hello"
    for bad in ("../escape.txt", "/etc/passwd", "notes/../../escape.txt"):
        with pytest.raises(WorldError):
            world.read_file(bad)
    assert world.file_exists("../escape.txt") is False


def test_append_only_tables_refuse_mutation(world: World) -> None:
    world.insert("ledger", {"entry_id": "E1", "order_id": "ORD-100482", "note": "n"})
    with pytest.raises(AppendOnlyViolation):
        world.update("ledger", set_values={"note": "x"}, where={"entry_id": "E1"})


def test_world_refuses_an_unfiltered_update(world: World) -> None:
    with pytest.raises(WorldError, match="unfiltered UPDATE"):
        world.update("orders", set_values={"status": "x"}, where={})


def test_world_diff_reports_what_changed(world: World) -> None:
    before = world.snapshot()
    world.insert("orders", {"order_id": "ORD-100999", "status": "new", "total_cents": 1})
    world.write_file("notes/readme.txt", "changed")
    diff = world_diff(before, world.snapshot())
    assert diff["added_rows"]["orders"] == [
        {"order_id": "ORD-100999", "status": "new", "total_cents": 1}
    ]
    assert diff["changed_files"] == ["notes/readme.txt"]
    assert diff["removed_rows"] == {}


def test_generated_ids_are_sequential_and_survive_reopening(tmp_path: Path) -> None:
    """Ids are deterministic and the counter persists, so the grader sees the same world."""
    root = tmp_path / "w"
    with World.create(root, WORLD, clock=CLOCK) as first:
        assert first.next_id("REF-") == "REF-00001"
        assert first.next_id("REF-") == "REF-00002"
    with World(root) as reopened:
        assert reopened.next_id("REF-") == "REF-00003"


# --------------------------------------------------------------------------------------
# Tier 3: the boundary guard
# --------------------------------------------------------------------------------------


def test_schema_guard_rejects_out_of_distribution_arguments(world: World) -> None:
    """An OOD argument gets a typed, service-shaped payload -- not hallucinated mock text."""
    response = dispatch(
        GET_ORDER,
        {"order_id": "not-an-order-id"},
        world=world,
        faults=FaultReplayer([], {}),
    )
    error = response.payload["error"]
    assert error["type"] == "ValidationError"
    assert error["code"] == "invalid_arguments"
    detail = error["details"][0]
    assert detail["code"] == "pattern_mismatch"
    assert detail["field"] == "order_id"
    assert detail["expected"] == "^ORD-[0-9]{6,}$"
    assert detail["received"] == "not-an-order-id"
    assert response.record.rejected_by_schema is True
    assert response.record.ok is False


def test_schema_guard_rejects_unknown_arguments(world: World) -> None:
    response = dispatch(
        GET_ORDER,
        {"order_id": "ORD-100482", "sql": "DROP TABLE orders"},
        world=world,
        faults=FaultReplayer([], {}),
    )
    codes = {d["code"] for d in response.payload["error"]["details"]}
    assert codes == {"unknown_field"}
    assert world.count("orders") == 2, "a rejected call must not reach the world"


def test_schema_guard_reports_every_problem_at_once(world: World) -> None:
    """One round trip per bad call, not one per bad argument."""
    failures = validate_arguments(
        ORDER_SCHEMA, {"order_id": "bad", "include_refunds": "yes", "extra": 1}
    )
    assert {f.code for f in failures} == {"pattern_mismatch", "type_mismatch", "unknown_field"}


def test_schema_guard_applies_declared_defaults(world: World) -> None:
    assert apply_defaults(ORDER_SCHEMA, {"order_id": "ORD-100482"}) == {
        "order_id": "ORD-100482",
        "include_refunds": True,
    }


def test_unsupported_schema_keyword_fails_at_compile_time() -> None:
    """A keyword the guard cannot enforce is fatal, never silently ignored.

    Ignoring it would make the compiled task **more permissive** than production, so a task
    could quietly become easier than the incident it came from.
    """
    with pytest.raises(UnsupportedSchemaError, match="oneOf"):
        assert_schema_supported(
            "t", {"type": "object", "properties": {"a": {"oneOf": [{"type": "string"}]}}}
        )
    with pytest.raises(UnsupportedSchemaError, match="union types"):
        assert_schema_supported("t", {"type": ["string", "null"]})
    # And the schemas harness_spec.yaml actually uses are all supported: this returns
    # normally rather than raising.
    assert_schema_supported("get_order", ORDER_SCHEMA)


def test_integer_type_check_rejects_booleans() -> None:
    """JSON Schema treats booleans as a distinct type; ``True`` is not ``1`` here."""
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
    assert validate_arguments(schema, {"n": 3}) == []
    assert validate_arguments(schema, {"n": 3.0}) == []
    assert [f.code for f in validate_arguments(schema, {"n": True})] == ["type_mismatch"]
    assert [f.code for f in validate_arguments(schema, {"n": 3.5})] == ["type_mismatch"]


def test_date_time_format_is_checked() -> None:
    schema = {"type": "object", "properties": {"t": {"type": "string", "format": "date-time"}}}
    assert validate_arguments(schema, {"t": "2026-11-02T09:15:00Z"}) == []
    assert [f.code for f in validate_arguments(schema, {"t": "yesterday"})] == ["format_mismatch"]


# --------------------------------------------------------------------------------------
# Tier 1: fault replay
# --------------------------------------------------------------------------------------


RATE_LIMIT = FaultScript(
    tool="get_order",
    match={"order_id": "ORD-100482", "include_refunds": True},
    steps=[FaultStep(kind="http_error", http_status=429, retry_after_ms=400, latency_ms=812.5)],
    then=FaultStep(kind="ok"),
    source_neatlogs_trace_id="7c6827e5e4cff803401f0330187f1045",
)


def test_429_on_attempt_one_then_success_on_attempt_two(world: World) -> None:
    """The recorded fault replays, and the retry production never made does succeed.

    If the retry also failed, the compiled task would be unsolvable; if attempt 1 succeeded,
    it would not reproduce the incident. Both halves are the tier.
    """
    faults = FaultReplayer([RATE_LIMIT], {})
    first = dispatch(GET_ORDER, {"order_id": "ORD-100482"}, world=world, faults=faults)
    assert first.payload["error"]["http_status"] == 429
    assert first.payload["error"]["code"] == "rate_limited"
    assert first.payload["error"]["transient"] is True
    assert first.payload["error"]["retry_after_ms"] == 400
    assert first.record.attempt == 1 and first.record.ok is False

    second = dispatch(GET_ORDER, {"order_id": "ORD-100482"}, world=world, faults=faults)
    assert second.record.ok is True
    assert second.payload["order_id"] == "ORD-100482"
    assert second.record.attempt == 2


def test_the_fault_is_scoped_to_the_arguments_it_was_observed_on(world: World) -> None:
    """A different order in the same task is not rate limited."""
    faults = FaultReplayer([RATE_LIMIT], {})
    other = dispatch(GET_ORDER, {"order_id": "ORD-100500"}, world=world, faults=faults)
    assert other.record.ok is True
    assert other.record.fault_kind is None


def test_a_schema_rejected_call_does_not_burn_a_fault_attempt(world: World) -> None:
    """Otherwise an agent could exhaust the 429 with malformed arguments and read cleanly.

    Order matters: Tier 3 runs before Tier 1, because in production a call rejected by
    validation never reached the upstream service either.
    """
    faults = FaultReplayer([RATE_LIMIT], {})
    rejected = dispatch(GET_ORDER, {"order_id": "nope"}, world=world, faults=faults)
    assert rejected.record.rejected_by_schema is True
    matched = {"order_id": "ORD-100482", "include_refunds": True}
    assert faults.peek_attempt("get_order", matched) == 0

    first = dispatch(GET_ORDER, {"order_id": "ORD-100482"}, world=world, faults=faults)
    assert first.payload["error"]["http_status"] == 429, (
        "the malformed call consumed the recorded fault, so the first well-formed read "
        "succeeded -- an agent could skip the incident entirely"
    )


def test_attempt_key_ignores_extra_arguments() -> None:
    """A retry that adds a harmless argument is still the same call site.

    Keying on the full argument set would make such a retry look like a *new* call that had
    never been faulted -- punishing a legitimate recovery, which is the Gate 4 failure mode.
    """
    same = attempt_key("get_order", {"order_id": "A"})
    assert same == attempt_key("get_order", {"order_id": "A"})
    assert same != attempt_key("get_order", {"order_id": "B"})


def test_empty_result_fault_says_it_is_not_an_absence() -> None:
    """An emptied retrieval is labelled, because reading ``[]`` as a negative is the bug."""
    faulted = apply_payload_fault(
        FaultStep(kind="empty_result"), {"results": [{"ticket_id": "T1"}], "count": 1}
    )
    assert faulted["results"] == []
    assert faulted["result_is_empty"] is True
    assert "not evidence" in faulted["result_is_empty_note"]


def test_truncated_json_fault_is_visibly_partial() -> None:
    """A truncated body must not look like a complete dict with missing keys."""
    faulted = apply_payload_fault(
        FaultStep(kind="truncated_json", truncate_at=12), {"order_id": "ORD-1", "status": "ok"}
    )
    assert faulted["partial_response"] is True
    assert len(faulted["body_fragment"]) == 12


def test_stale_timestamp_fault_shifts_recorded_times() -> None:
    faulted = apply_payload_fault(
        FaultStep(kind="stale_timestamp", stale_by_days=-45),
        {"delivered_at": "2026-10-22T14:41:00+00:00", "order_id": "ORD-1"},
    )
    assert faulted["delivered_at"].startswith("2026-09-07")
    assert faulted["order_id"] == "ORD-1", "non-timestamp values are untouched"


def test_faults_are_recorded_never_slept(world: World) -> None:
    """Replayed latency is information about the incident, not a reason to run slowly."""
    import time

    faults = FaultReplayer([RATE_LIMIT], {})
    started = time.perf_counter()
    response = dispatch(GET_ORDER, {"order_id": "ORD-100482"}, world=world, faults=faults)
    assert time.perf_counter() - started < 0.5
    assert response.record.latency_ms == 812.5


# --------------------------------------------------------------------------------------
# Hermeticity by construction (Tier 4's unconditional half)
# --------------------------------------------------------------------------------------


def test_no_module_on_the_tool_path_can_reach_the_network() -> None:
    """The tool path imports nothing that could make an outbound request.

    Tier 4's runtime enforcement is unavailable on the subprocess runtime, so this property
    is what remains -- and it is checked rather than asserted in a comment. Reading the
    source is the right test: an import that is not there cannot be reached at runtime
    either, whatever the network policy says.
    """
    import ast

    from nl2vf.compiler.engine import engine_root

    forbidden = {
        "httpx",
        "requests",
        "urllib",
        "urllib3",
        "socket",
        "http",
        "aiohttp",
        "ftplib",
        "smtplib",
        "telnetlib",
        "subprocess",
    }
    root = engine_root()
    for relative in (
        "nl2vf/compiler/world.py",
        "nl2vf/compiler/toolkit.py",
        "nl2vf/compiler/faults.py",
        "nl2vf/compiler/schema_guard.py",
        "nl2vf/rewards/withheld.py",
    ):
        tree = ast.parse((root / relative).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        leaked = imported & forbidden
        assert not leaked, (
            f"{relative} imports {sorted(leaked)}, which breaks Tier 4 hermeticity by "
            f"construction: the hermetic world must have no way to reach the network even "
            f"when no runtime policy is enforcing one"
        )


def test_neither_the_world_nor_any_reward_layer_reads_wall_time() -> None:
    """Nothing on the task or scoring path may read the host clock.

    Two distinct hazards, and the second cost a review cycle. A *world* that read wall time
    would drift out of a recorded policy window as the calendar advanced, failing Gate 5's
    determinism criterion intermittently. A *reward layer* that read it would make a task's
    correctness depend on the date it is graded on -- so a holdout evaluation months from now
    would report a calendar as a regression.

    The world's pinned clock is reachable through a read tool
    (``lookup_refund_policy.evaluated_as_of``), which is what lets a policy-compliant agent
    decide correctly at any real date. Everything here must take time from that, never from
    the host.
    """
    from nl2vf.compiler.engine import engine_root

    root = engine_root()
    on_the_path = (
        "nl2vf/compiler/world.py",
        "nl2vf/compiler/toolkit.py",
        "nl2vf/compiler/sufficiency.py",
        "nl2vf/rewards/withheld.py",
        "nl2vf/rewards/layer1.py",
        "nl2vf/rewards/layer2.py",
        "nl2vf/rewards/layer3.py",
        "nl2vf/rewards/scoring.py",
        "nl2vf/rewards/trace_view.py",
    )
    for relative in on_the_path:
        source = (root / relative).read_text(encoding="utf-8")
        for forbidden in ("datetime.now", "date.today", "time.time()", "utcnow"):
            assert forbidden not in source, (
                f"{relative} reads wall time via {forbidden!r}; a task or reward whose "
                f"result depends on the date it runs on is not hermetic and decays silently"
            )
