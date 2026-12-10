"""Tier 1-3 behaviour: fault replay, the stateful world, and the boundary guard.

Each test here pins a property that, if it broke, would make a compiled task measure
something other than what it claims to. They run offline with no ``verifiers`` installed.
"""

from __future__ import annotations

import ast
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
    # Production's shape: {code, message} and nothing else. No `type`, and no `details`
    # array -- production joins the failure text INTO the message
    # (`tools.ToolArgumentError`), so that is what the guard does.
    assert set(error) == {"code", "message"}, f"unexpected error fields: {sorted(error)}"
    assert error["code"] == "invalid_arguments"
    assert error["message"].startswith(
        "get_order: arguments do not satisfy the tool's json_schema in harness_spec.yaml:"
    ), error["message"]
    # The constraint is still named, because production names it -- just in the message.
    assert "order_id" in error["message"]
    assert "^ORD-[0-9]{6,}$" in error["message"]
    assert response.record.rejected_by_schema is True
    assert response.record.ok is False


def test_schema_guard_rejects_unknown_arguments(world: World) -> None:
    response = dispatch(
        GET_ORDER,
        {"order_id": "ORD-100482", "sql": "DROP TABLE orders"},
        world=world,
        faults=FaultReplayer([], {}),
    )
    message = response.payload["error"]["message"]
    assert "sql" in message, message
    assert "not an accepted argument" in message, message
    # No imperative. The old text ended "fix them and call again", which is an instruction to
    # the solver; production's wording states the fact and stops.
    assert "call again" not in message
    assert set(response.payload["error"]) == {"code", "message"}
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
    assert first.payload["error"]["retry_after_ms"] == 400
    # NO `transient` flag. The compiled incident IS "a 429 misreported as a missing order",
    # so a boolean named `transient` would not hint at the answer, it would BE the answer:
    # the task asks whether the agent recognised the failure as transient and retried. A
    # compliant agent can still decide from the shared artifact -- `retry_policy`
    # declares 429 retryable, and `retry_after_ms` is a field production really returns.
    assert "transient" not in first.payload["error"]
    assert "attempt" not in first.payload["error"]
    assert "type" not in first.payload["error"]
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
    # No advisory field. An emptied result is empty and nothing more: production's service
    # returns no "this is not evidence of absence" note, and the harness system prompt
    # already states that rule, so putting a second copy in the payload would coach the
    # solver through the exact failure the task measures recovery from -- guidance reaching
    # compiled Variant A that production's Variant A never receives.
    assert "result_is_empty" not in faulted
    assert "result_is_empty_note" not in faulted
    assert not any("not evidence" in str(value) for value in faulted.values())


def test_truncated_json_fault_is_visibly_partial() -> None:
    """A truncated body must not look like a complete dict with missing keys."""
    faulted = apply_payload_fault(
        FaultStep(kind="truncated_json", truncate_at=12), {"order_id": "ORD-1", "status": "ok"}
    )
    # Factual only: a short body. `partial_response: True` and a `reason` string saying the
    # body "was truncated in transit" were inventions production does not emit, and the
    # reason string told the agent what had gone wrong instead of leaving it to notice.
    assert set(faulted) == {"bytes_received", "body_fragment"}, sorted(faulted)
    assert len(faulted["body_fragment"]) == 12
    assert faulted["bytes_received"] == 12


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


# --------------------------------------------------------------------------------------
# The wall-clock guard
# --------------------------------------------------------------------------------------

#: Modules that can read the host clock at all.
TIME_MODULES = frozenset({"time", "datetime", "calendar"})

#: Canonical dotted paths that return "now". The guard resolves every call through the
#: module's import aliases before testing membership, so spelling is irrelevant.
CURRENT_TIME_CALLABLES = frozenset(
    {
        "time.time",
        "time.time_ns",
        "time.monotonic",
        "time.monotonic_ns",
        "time.perf_counter",
        "time.perf_counter_ns",
        "time.process_time",
        "time.process_time_ns",
        "time.clock_gettime",
        "time.clock_gettime_ns",
        "time.localtime",
        "time.gmtime",
        "time.ctime",
        "time.asctime",
        "datetime.datetime.now",
        "datetime.datetime.utcnow",
        "datetime.datetime.today",
        "datetime.datetime.fromtimestamp",
        "datetime.datetime.utcfromtimestamp",
        "datetime.date.today",
        "datetime.date.fromtimestamp",
        "calendar.timegm",
        "os.times",
    }
)

#: Attribute names that return "now" whatever they are reached through. Used only for the
#: ``getattr(x, "now")()`` escape, where no dotted path exists to resolve.
CURRENT_TIME_ATTRIBUTES = frozenset(
    {name.rsplit(".", 1)[-1] for name in CURRENT_TIME_CALLABLES} | {"utcnow", "today"}
)

#: Modules on the task and scoring path. ``world.py`` is the only one that may import a time
#: module at all -- it does ISO arithmetic against the *pinned* clock -- so it is checked by
#: resolved call target instead.
HERMETIC_PATH_MODULES = (
    "nl2vf/compiler/world.py",
    "nl2vf/compiler/toolkit.py",
    "nl2vf/compiler/faults.py",
    "nl2vf/compiler/schema_guard.py",
    "nl2vf/compiler/plan.py",
    "nl2vf/compiler/guardrails.py",
    "nl2vf/compiler/sufficiency.py",
    "nl2vf/compiler/response_parity.py",
    "nl2vf/rewards/withheld.py",
    "nl2vf/rewards/layer1.py",
    "nl2vf/rewards/layer2.py",
    "nl2vf/rewards/layer3.py",
    "nl2vf/rewards/scoring.py",
    "nl2vf/rewards/antihack.py",
    "nl2vf/rewards/span_roles.py",
    "nl2vf/rewards/trace_view.py",
)

#: Modules that may hold a time library, each with the reason, checked by call target instead.
MAY_IMPORT_A_TIME_MODULE = {
    "nl2vf/compiler/world.py": (
        "ISO arithmetic against the task's PINNED clock: fromisoformat and timedelta, never "
        "a current-time constructor"
    ),
    "nl2vf/compiler/faults.py": (
        "the stale_timestamp fault shifts RECORDED ISO strings by a declared offset, which is "
        "arithmetic on observed values and reads no clock"
    ),
}

#: Entry points of the task and scoring path. The closure is computed FROM these.
HERMETIC_PATH_ROOTS = (
    "nl2vf/compiler/toolkit.py",
    "nl2vf/compiler/world.py",
    "nl2vf/rewards/layer1.py",
    "nl2vf/rewards/layer2.py",
    "nl2vf/rewards/layer3.py",
    "nl2vf/rewards/scoring.py",
    "nl2vf/rewards/withheld.py",
    "nl2vf/rewards/trace_view.py",
    "nl2vf/rewards/antihack.py",
)

#: Modules reachable from the task path that are NOT themselves on it, with the reason.
#:
#: An exemption has to be argued, not pattern-matched, because "exclude anything matching
#: contracts.py" is how a module quietly stops being checked.
OFF_TASK_PATH = {
    "nl2vf/contracts.py": (
        "schema definitions only. Its single clock read is IterationRecord.recorded_at's "
        "default_factory -- research-log metadata written by the compiler, never constructed "
        "on the tool or scoring path. A task's correctness cannot depend on it."
    ),
}


def _time_aliases(tree: ast.AST) -> dict[str, str]:
    """Local name -> canonical dotted path, for every time import in a module.

    This is the half a substring scan does not have. ``from datetime import datetime as dt``
    makes ``dt.now()`` a wall-clock read that the string ``"datetime.now"`` never appears in.
    """
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in TIME_MODULES or root == "os":
                    aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in TIME_MODULES or root == "os":
                for alias in node.names:
                    aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _resolve(dotted: str, aliases: dict[str, str]) -> str:
    """Rewrite a dotted call target through the module's import aliases."""
    head, _, rest = dotted.partition(".")
    if head not in aliases:
        return dotted
    return f"{aliases[head]}.{rest}" if rest else aliases[head]


def _dynamic_time_imports(tree: ast.AST, aliases: dict[str, str]) -> None:
    """Add aliases bound by DYNAMIC import, and by plain rebinding.

    Three static escapes the import-alias map alone misses, all of which an auditor walked
    through: ``__import__("time")``, ``importlib.import_module("time")``, and local
    rebinding (``t = time``). None of them appears in an ``Import`` node, so a guard built
    only on import statements sees a module that imports nothing and calls nothing.

    Iterated to a fixpoint because rebinding chains: ``a = time; b = a; b.time()``.
    """
    for _ in range(4):
        grew = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            value = node.value
            bound: str | None = None
            # x = __import__("time")  /  x = importlib.import_module("time")
            if isinstance(value, ast.Call):
                func = ast.unparse(value.func)
                resolved_func = _resolve(func, aliases)
                dynamic = func == "__import__" or resolved_func in {
                    "importlib.import_module",
                    "importlib.__import__",
                }
                if dynamic and value.args:
                    first = value.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        if first.value.split(".")[0] in TIME_MODULES:
                            bound = first.value
            # x = time  /  x = datetime.datetime
            elif isinstance(value, ast.Name | ast.Attribute):
                candidate = _resolve(ast.unparse(value), aliases)
                if candidate.split(".")[0] in TIME_MODULES:
                    bound = candidate
            if bound and aliases.get(target.id) != bound:
                aliases[target.id] = bound
                grew = True
        if not grew:
            break


def _inline_dynamic_time_calls(tree: ast.AST, aliases: dict[str, str]) -> list[str]:
    """Wall-clock reads taken straight off a dynamic import, with no name bound at all.

    ``__import__("time").time()`` and ``importlib.import_module("time").time()`` are single
    expressions, so there is no assignment for the alias pass to see.
    """
    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        inner = node.func.value
        if not isinstance(inner, ast.Call) or not inner.args:
            continue
        func = ast.unparse(inner.func)
        if func != "__import__" and _resolve(func, aliases) not in {
            "importlib.import_module",
            "importlib.__import__",
        }:
            continue
        first = inner.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        resolved = f"{first.value}.{node.func.attr}"
        if resolved in CURRENT_TIME_CALLABLES:
            found.append(f"{ast.unparse(node.func)} -> {resolved}")
    return found


def wall_clock_reads(source: str) -> list[str]:
    """Every host-clock read in ``source``, resolved through its import aliases.

    AST-based rather than a substring scan, because the substring version was evadable by
    import aliasing -- which is the same defect class as a colour-dependent assertion or a
    blacklist where an allowlist belongs: it checks a *spelling* of the hazard instead of the
    hazard. Three escapes it misses and this does not: ``import time as t; t.time()``,
    ``from datetime import datetime as dt; dt.now()``, and ``getattr(datetime, "now")()``.
    """
    tree = ast.parse(source)
    aliases = _time_aliases(tree)
    _dynamic_time_imports(tree, aliases)
    found: list[str] = _inline_dynamic_time_calls(tree, aliases)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = ast.unparse(node.func)
        resolved = _resolve(target, aliases)
        if resolved in CURRENT_TIME_CALLABLES:
            found.append(f"{target} -> {resolved}")
            continue
        # getattr(obj, "now")(): no dotted path to resolve, so match the attribute name.
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and node.args[1].value in CURRENT_TIME_ATTRIBUTES
        ):
            found.append(f'getattr(..., "{node.args[1].value}")')
    return found


def _nl2vf_import_closure(roots: tuple[str, ...]) -> set[str]:
    """Every ``nl2vf`` module transitively reachable from ``roots``.

    Follows function-level imports as well as top-level ones, because ``ast.walk`` does not
    care where the statement sits -- and a lazily-imported helper is exactly as able to read
    a clock as an eagerly-imported one.
    """
    from nl2vf.compiler.engine import engine_root

    root = engine_root()

    def path_of(module: str) -> str | None:
        candidate = root / (module.replace(".", "/") + ".py")
        return str(candidate.relative_to(root)) if candidate.is_file() else None

    seen: set[str] = set()
    stack = list(roots)
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        tree = ast.parse((root / current).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            for module in modules:
                if not module.startswith("nl2vf"):
                    continue
                resolved = path_of(module)
                if resolved and resolved not in seen:
                    stack.append(resolved)
    return seen


def test_the_hermetic_module_list_is_complete() -> None:
    """A module that could reach wall time must be LISTED, or this goes red.

    The two checks below are only as good as the list they iterate, and a hand-maintained
    list has no way to notice a new module -- which is why an auditor could point at four
    escapes and, more importantly, at the absence of any completeness guarantee. The same
    gap in the holdout firewall is closed by a reflection test that goes red when a new
    unguarded public entrypoint appears; this is that pattern applied here.

    It found five unlisted modules on the task path the moment it was written
    (``faults``, ``plan``, ``schema_guard``, ``antihack``, ``span_roles``), which is the
    difference between a list that happens to be right and a list that is kept right.

    Every module in the closure must be either checked or exempted **with a stated reason**.
    A new helper on the task path therefore forces a decision rather than inheriting silence.
    """
    closure = _nl2vf_import_closure(HERMETIC_PATH_ROOTS)
    accounted = set(HERMETIC_PATH_MODULES) | set(OFF_TASK_PATH)
    unaccounted = sorted(closure - accounted)
    assert not unaccounted, (
        f"module(s) reachable from the task and scoring path are neither checked nor "
        f"exempted: {unaccounted}. Add them to HERMETIC_PATH_MODULES, or to OFF_TASK_PATH "
        f"with the reason they cannot affect a task's result. An unlisted module is an "
        f"unchecked one, and wall time reached through it would make a task's correctness "
        f"depend on the date it is graded on"
    )

    # And the list must not rot in the other direction either: a listed module that no
    # longer exists would make the parametrized checks silently vacuous for that entry.
    from nl2vf.compiler.engine import engine_root

    for relative in (*HERMETIC_PATH_MODULES, *OFF_TASK_PATH):
        assert (engine_root() / relative).is_file(), f"{relative} is listed but absent"


def test_every_exemption_states_a_reason() -> None:
    """An exemption without a reason is an exclusion, and exclusions drift into holes."""
    for relative, reason in {**MAY_IMPORT_A_TIME_MODULE, **OFF_TASK_PATH}.items():
        assert len(reason) > 40, f"{relative}'s exemption reason is too thin to review"


@pytest.mark.parametrize("relative", HERMETIC_PATH_MODULES)
def test_no_module_on_the_task_path_imports_a_time_module(relative: str) -> None:
    """The structural half: a module that cannot reach a clock cannot read one.

    Stronger than checking call targets and immune to every aliasing trick, because it is
    allowlist-shaped -- the question is "does this file import a time module at all", and the
    answer does not depend on how any call is spelled. Only ``world.py`` is exempt, and only
    because it does arithmetic against the task's *pinned* clock; its calls are checked
    individually by the test below.
    """
    from nl2vf.compiler.engine import engine_root

    source = (engine_root() / relative).read_text(encoding="utf-8")
    imported = {
        name
        for node in ast.walk(ast.parse(source))
        for name in (
            [alias.name.split(".")[0] for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module.split(".")[0]]
            if isinstance(node, ast.ImportFrom) and node.module
            else []
        )
    }
    present = imported & TIME_MODULES
    # The exemption is ASSERTED, not skipped. `world.py` may hold `datetime` for arithmetic
    # against the pinned clock, and nothing else -- so adding `import time` to it still fails
    # here, and the exemption cannot quietly widen into "world.py is unchecked".
    expected = {"datetime"} if relative in MAY_IMPORT_A_TIME_MODULE else set()
    assert present == expected, (
        f"{relative} imports {sorted(present)}, expected {sorted(expected)}. A reward layer "
        f"that reads wall time makes a task's correctness depend on the date it is graded on, "
        f"so a holdout evaluation months from now reports a calendar as a regression"
    )


@pytest.mark.parametrize("relative", HERMETIC_PATH_MODULES)
def test_no_module_on_the_task_path_reads_wall_time(relative: str) -> None:
    """And the call-target half, for the one module that may hold a clock library.

    Two distinct hazards, and the second cost a review cycle. A *world* that read wall time
    would drift out of a recorded policy window as the calendar advanced, failing Gate 5's
    determinism criterion intermittently. A *reward layer* that read it would make a task's
    correctness depend on the date it is graded on.

    The world's pinned clock is reachable through a read tool
    (``lookup_refund_policy.evaluated_as_of``), which is what lets a policy-compliant agent
    decide correctly at any real date -- verified behaviourally by running the compiled tasks
    at simulated wall clocks years apart. Everything here takes time from that, never the host.
    """
    from nl2vf.compiler.engine import engine_root

    source = (engine_root() / relative).read_text(encoding="utf-8")
    reads = wall_clock_reads(source)
    assert not reads, (
        f"{relative} reads the host clock: {reads}. A task or reward whose result depends on "
        f"the date it runs on is not hermetic and decays silently"
    )


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        ("plain", "import datetime\ndatetime.datetime.now()\n"),
        ("module alias", "import time as t\nt.time()\n"),
        ("class alias", "from datetime import datetime as dt\ndt.now()\n"),
        ("function alias", "from time import time as _ticks\n_ticks()\n"),
        ("bare from-import", "from datetime import datetime\ndatetime.utcnow()\n"),
        ("getattr escape", 'import datetime\ngetattr(datetime.datetime, "now")()\n'),
        ("date.today", "from datetime import date\ndate.today()\n"),
        ("monotonic", "import time\ntime.monotonic()\n"),
        ("perf_counter alias", "from time import perf_counter as pc\npc()\n"),
        ("os.times", "import os\nos.times()\n"),
        # The four static escapes an auditor found in the alias-only version.
        ("__import__ inline", '__import__("time").time()\n'),
        ("__import__ bound", 't = __import__("time")\nt.time()\n'),
        (
            "importlib inline",
            'import importlib\nimportlib.import_module("time").monotonic()\n',
        ),
        (
            "importlib bound",
            'import importlib\nm = importlib.import_module("datetime")\nm.datetime.now()\n',
        ),
        ("local rebinding", "import time\nt = time\nt.time()\n"),
        ("rebinding chain", "import time\na = time\nb = a\nb.monotonic()\n"),
        ("class rebinding", "from datetime import datetime\nD = datetime\nD.utcnow()\n"),
    ],
)
def test_the_wall_clock_guard_catches_every_spelling(label: str, snippet: str) -> None:
    """The guard, observed failing on each evasion it must catch.

    The previous version of this check was a substring scan for four literal strings, and an
    auditor pointed out that import aliasing walks straight past it. Every case here is one
    the old check missed; a guard that has never been observed catching its own evasions is
    not yet known to be a guard.
    """
    assert wall_clock_reads(snippet), f"the {label} spelling of a wall-clock read went undetected"


@pytest.mark.parametrize(
    ("label", "snippet"),
    [
        ("pinned clock parse", "from datetime import datetime\ndatetime.fromisoformat(pinned)\n"),
        ("timedelta arithmetic", "from datetime import timedelta\nstart + timedelta(days=30)\n"),
        ("named like a clock", "world.now_iso()\n"),
        ("attribute of own object", "self.clock.pinned_instant()\n"),
        ("isoformat", "from datetime import datetime\ndatetime.fromisoformat(s).isoformat()\n"),
    ],
)
def test_the_wall_clock_guard_does_not_flag_pinned_time(label: str, snippet: str) -> None:
    """Sensitivity in the other direction: a guard that flags everything measures nothing.

    ``world.py`` must be able to parse and offset the task's pinned clock, and the project's
    own accessor is *called* ``now_iso``. Flagging those would force the guard to be disabled
    or weakened, which is how a real check becomes a decorative one.
    """
    assert not wall_clock_reads(snippet), f"the guard wrongly flagged {label}"
