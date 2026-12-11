"""World sufficiency: prove the task is solvable from the world before emitting it.

The failure this module exists to prevent, stated plainly: **a compiled task whose reward
requires a value the agent cannot obtain through its own tools is not a task.** It measures
memorization of the gold literal, or the ability to read the withheld assertions off disk.
It looks green -- gold passes, the untouched case scores 0.0, every adversary is refused --
and every optimizer arm run against it produces numbers that resemble learning and mean
nothing.

It happened. An earlier `extract_world` merged observations first-wins *per row* with failing
traces first, so an incident whose `get_order` errored seeded `{order_id: "ORD-100482"}` and
discarded the paired control carrying `total_cents: 4999`. The withheld assertion required
`amount_cents == 4999`, a number reachable from nowhere in the world.

**Why the check belongs here and not in a downstream gate.** Gate 1's `--only-gold` replays
the recorded gold trajectory, so it passes whether or not the world could have produced the
literals that trajectory passes. Gold/no-op parity is therefore *not* evidence of
solvability, and no amount of it would have caught this. The property has to be proved where
the world is built.

**How it is proved.** A forward reachability closure over the seeded world, through the
task's own read tools:

1. seed what the agent knows for free -- tokens in its prompt, enum values in its tool
   schemas, booleans;
2. repeatedly: for every read-capable tool, add every scalar value in every row that tool
   could return given arguments already known;
3. to fixpoint.

Then two checks against that closure:

* **Assertion sufficiency** -- every literal a withheld assertion compares against must be
  reachable, or be a value the world itself generates (an id prefix, a literal column, a
  timestamp).
* **Gold derivability** -- every value the gold trajectory passes that *also exists in the
  world* must be reachable. A gold argument that appears in no table (a free-text audit
  `detail`, a caller-invented idempotency key) is the agent's to author and is skipped. This
  is the check that answers "could this be solved without the gold literal?" directly, and
  it catches the bug above from a second, independent direction.
* **Decision-input observability** -- every value the task's *decision rules* need in order
  to pick the correct action must be readable. This is a different question from the first
  two, and the difference cost a second review cycle: assertion sufficiency proves the agent
  can reach the state the reward requires, not that it can tell **which** state is correct.
  The world's clock was reachable only through *mutating* tools, so an agent applying its own
  system prompt's refund-window rule had to guess the date -- and from the day the window
  closed, the taskset scored a compliant agent 0.0 and rewarded it for ignoring the rule.
  Declared as :class:`~nl2vf.compiler.plan.DecisionInput` on the plan.

A task that fails either check is **uncompilable**
(:attr:`~nl2vf.compiler.plan.UncompilableReason.UNOBSERVABLE_GROUND_TRUTH`), not emitted
with a note. SPEC.md §7 rule 4: fix the compiler, or classify the incident.

The closure is deliberately *optimistic* about the agent's **queries** -- a free-text search
can be widened, so any row in its table is assumed findable. Optimism is the safe direction
for that: it can only let a solvable task through, never reject a sound one.

It is **not** optimistic about the tool boundary. Reachability is gated on
:func:`nl2vf.compiler.schema_guard.validate_arguments` -- the same function the dispatcher's
Tier 3 guard calls, not a copy of its rules -- so a row whose key could never survive
validation (``ORD-99`` against ``^ORD-[0-9]{6,}$``) is correctly unreachable. A sufficiency
checker more permissive than the real tools would reintroduce the bug it exists to prevent
and add confidence to it, which is the worst available outcome; sharing the code path is the
only version that cannot drift.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import (
    Layer2Assertion,
    Predicate,
    TaskPlan,
    ToolBindingKind,
    ToolContract,
    WorldSpec,
)

__all__ = [
    "MAX_CLOSURE_ROUNDS",
    "Closure",
    "RequiredValue",
    "SufficiencyReport",
    "check_world_sufficiency",
    "reachable",
]

MAX_CLOSURE_ROUNDS = 12
"""Fixpoint iteration cap.

A read chain longer than this in a compiled task would mean an agent must make twelve
dependent lookups before it can act, which is its own problem. The cap also makes the check
terminate on a pathological binding graph rather than hanging the compiler.
"""


class RequiredValue(BaseModel):
    """One value the reward or the gold needs, and where the requirement came from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: Any
    source: str = Field(description="Human-readable origin, e.g. \"assertion 'refund_amount'\".")
    detail: str = Field(default="", description="Which field or argument needs it.")


class SufficiencyReport(BaseModel):
    """The outcome of the sufficiency check for one compiled task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    sufficient: bool
    unreachable: list[RequiredValue] = Field(default_factory=list)
    undecidable: list[str] = Field(
        default_factory=list,
        description=(
            "Decision inputs no read tool can supply. A task with any of these does not "
            "measure repair: the correct action is undeterminable from observations, so the "
            "agent must guess and the reward grades the guess."
        ),
    )
    reachable_count: int = 0
    reachable_fields: int = 0
    clock_readable: bool = False
    rounds: int = 0

    @property
    def decidable(self) -> bool:
        """Whether every decision input is observable."""
        return not self.undecidable

    def failure_detail(self) -> str:
        """A message that names what is missing and says why it is fatal."""
        if self.undecidable:
            return (
                f"task {self.task_id!r} cannot be decided from observations: "
                f"{'; '.join(self.undecidable)}. These are DECISION INPUTS -- values the "
                f"task's own policy rules need in order to choose the correct action -- and "
                f"no read tool supplies them. An agent that follows its system prompt would "
                f"have to guess, and the reward would grade the guess; worse, a task whose "
                f"correct action depends on an unobservable clock silently INVERTS once the "
                f"calendar passes the policy window, scoring a compliant agent 0.0 and "
                f"rewarding it for ignoring the rule. End-state sufficiency does not catch "
                f"this: it proves the agent can reach the state the reward requires, not "
                f"that it can tell which state is correct. Expose the value through a read "
                f"tool, or classify the incident as uncompilable."
            )
        items = "; ".join(
            f"{item.value!r} (needed by {item.source}{': ' + item.detail if item.detail else ''})"
            for item in self.unreachable
        )
        return (
            f"task {self.task_id!r} is not solvable from its own world: the value(s) {items} "
            f"cannot be obtained through any of the task's read tools from the seeded world. "
            f"An agent could only satisfy the reward by already knowing the literal, or by "
            f"reading the withheld assertions off disk -- so the task would measure "
            f"memorization or filesystem access rather than repair, and every optimizer arm "
            f"run against it would produce numbers that look like learning and mean nothing. "
            f"Gate 1 cannot detect this (--only-gold replays the gold literal, so it passes "
            f"regardless), which is why it is checked here. Usual cause: no paired passing "
            f"control observed the entity the incident turns on, so the world has only the "
            f"arguments of the call that failed. Supply a control that read it successfully, "
            f"or classify the incident as uncompilable."
        )


# --------------------------------------------------------------------------------------
# The reachability closure
# --------------------------------------------------------------------------------------


class Closure(BaseModel):
    """What an agent could learn from the world through its own read tools."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    values: set[Any] = Field(default_factory=set)
    """Every scalar obtainable. Membership is by value, because an assertion compares
    against a literal and what matters is whether the agent can ever have seen it."""
    fields: set[tuple[str, str]] = Field(default_factory=set)
    """Every ``(table, column)`` an agent could actually read a non-null value from.

    Tracked separately from :attr:`values` because a **decision input** is a field, not a
    literal: "can the agent read ``orders.delivered_at``?" is a different question from
    "can the agent reach the value 4999?", and only the first tells you whether it can
    decide which action is correct."""
    clock_readable: bool = False
    """Whether any READ tool reports the instant it evaluated at.

    False means a time-bounded policy rule is undecidable from observations: the agent must
    guess the date, and the task grades the guess -- and inverts outright once the calendar
    passes the window."""
    rounds: int = 0


def reachable(
    world: WorldSpec,
    tools: list[ToolContract],
    *,
    prompt: str,
) -> Closure:
    """Compute the forward reachability closure over ``world`` through ``tools``.

    Read tools only: a mutating tool cannot make anything *decidable*, because the agent
    would have to act before it could learn what the right action was.
    """
    known: set[Any] = _free_knowledge(tools, prompt=prompt)
    readers = [tool for tool in tools if not tool.mutating]
    fields: set[tuple[str, str]] = set()
    clock_readable = any(tool.binding.exposes_clock_as for tool in readers)

    rounds = 0
    for rounds in range(1, MAX_CLOSURE_ROUNDS + 1):  # noqa: B007 - the count is returned
        grew = False
        for tool in readers:
            for table, row in _rows_readable_by(tool, world, known):
                for column, value in row.items():
                    if value is not None and table:
                        fields.add((table, column))
                    for scalar in _scalars(value):
                        if scalar not in known:
                            known.add(scalar)
                            grew = True
        if not grew:
            break
    return Closure(
        values=known, fields=fields, clock_readable=clock_readable, rounds=rounds
    )


def _free_knowledge(tools: list[ToolContract], *, prompt: str) -> set[Any]:
    """What the agent knows before calling anything.

    Three sources, all genuinely free: identifier-ish and numeric tokens in its own prompt
    (the customer names the order), every ``enum`` value in its tool schemas (the agent can
    pick ``refund_issued`` because the schema offers it), and booleans.
    """
    known: set[Any] = {True, False, None}
    known |= _tokens(prompt)
    for tool in tools:
        known |= _schema_enum_values(tool.json_schema)
    return known


def _schema_enum_values(schema: Any) -> set[Any]:
    found: set[Any] = set()
    if not isinstance(schema, dict):
        return found
    for value in schema.get("enum") or []:
        found.add(value)
    for sub in (schema.get("properties") or {}).values():
        found |= _schema_enum_values(sub)
    items = schema.get("items")
    if isinstance(items, dict):
        found |= _schema_enum_values(items)
    return found


def _tokens(text: str) -> set[Any]:
    """Identifier-ish and numeric tokens in free text.

    ``"My order ORD-100482 arrived smashed"`` yields ``ORD-100482``. Deliberately generous:
    over-collecting here can only make the closure more optimistic, which is the safe
    direction (see the module docstring).
    """
    import re

    found: set[Any] = set()
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_.:-]*", text or ""):
        found.add(token)
        try:
            found.add(int(token))
        except ValueError:
            pass
    return found


def _passes_tier3(tool: ToolContract, arguments: dict[str, Any]) -> bool:
    """Whether the Tier 3 boundary guard would accept these arguments.

    Calls the **same** validation path the dispatcher uses
    (:func:`nl2vf.compiler.schema_guard.validate_arguments`), not a reimplementation of the
    rules. A sufficiency checker more permissive than the real tools reintroduces exactly
    the bug it exists to prevent, with added confidence: it would call a row reachable --
    ``ORD-99`` against a ``^ORD-[0-9]{6,}$`` pattern, say -- that every actual call is
    rejected for. Sharing the code path is the only version of this that cannot drift.
    """
    from nl2vf.compiler.schema_guard import apply_defaults, validate_arguments

    with_defaults = apply_defaults(tool.json_schema, arguments)
    return not validate_arguments(tool.json_schema, with_defaults)


def _rows_readable_by(
    tool: ToolContract, world: WorldSpec, known: set[Any]
) -> list[tuple[str, dict[str, Any]]]:
    """``(table, row)`` pairs this read tool could return, given what the agent knows.

    Reachability is gated on the Tier 3 guard accepting the arguments that would have to be
    passed, so a row whose key cannot survive validation is correctly treated as
    unreachable.
    """
    binding = tool.binding
    table = world.tables.get(binding.table) if binding.table else None
    if table is None:
        return []
    table_name = str(binding.table)

    if binding.kind is ToolBindingKind.READ_ONE:
        reachable_rows: list[tuple[str, dict[str, Any]]] = []
        for row in table.rows:
            arguments = {
                argument: row.get(column)
                for column, argument in binding.key_columns.items()
            }
            # Every key value must be something the agent could know AND something the
            # declared schema accepts.
            if not all(value in known for value in arguments.values()):
                continue
            if not _passes_tier3(tool, arguments):
                continue
            reachable_rows.append((table_name, row))

        # A READ_ONE that embeds related rows hands those over in the same response.
        for reference in binding.embed.values():
            related_table, _, foreign_column = reference.partition(":")
            related = world.tables.get(related_table)
            key_column = next(iter(binding.key_columns), None)
            if related is None or not foreign_column or key_column is None:
                continue
            visible = {row.get(key_column) for _, row in reachable_rows}
            reachable_rows += [
                (related_table, row)
                for row in related.rows
                if row.get(foreign_column) in visible
            ]
        return reachable_rows

    if binding.kind is ToolBindingKind.SEARCH:
        # Optimistic about the query itself -- free text can be widened -- but still bound
        # by the schema and by any REQUIRED equality filter whose value must be known.
        required = set(tool.json_schema.get("required") or [])  # type: ignore[arg-type]
        blocked = {
            column
            for column, argument in binding.filter_columns.items()
            if argument in required
        }
        rows: list[tuple[str, dict[str, Any]]] = []
        for row in table.rows:
            if not all(row.get(column) in known for column in blocked):
                continue
            arguments: dict[str, Any] = {}
            if binding.query_argument:
                # A widenable free-text query; any schema minLength is satisfiable.
                arguments[binding.query_argument] = _satisfying_query(tool, binding)
            for column, argument in binding.filter_columns.items():
                if argument in required:
                    arguments[argument] = row.get(column)
            if not _passes_tier3(tool, arguments):
                continue
            rows.append((table_name, row))
        return rows

    if binding.kind is ToolBindingKind.READ_FILE:
        return [("$files", {"content": content}) for content in world.files.values()]
    return []


def _satisfying_query(tool: ToolContract, binding: Any) -> str:
    """A free-text query long enough to satisfy the schema's own ``minLength``."""
    properties = tool.json_schema.get("properties") or {}
    schema = properties.get(binding.query_argument) or {}  # type: ignore[union-attr]
    minimum = schema.get("minLength", 1) if isinstance(schema, dict) else 1
    return "a" * max(1, int(minimum or 1))


def _scalars(value: Any) -> list[Any]:
    """Hashable scalars inside a stored value, including inside JSON-encoded text."""
    if isinstance(value, bool | int | float | str) or value is None:
        return [value]
    if isinstance(value, list):
        return [scalar for item in value for scalar in _scalars(item)]
    if isinstance(value, dict):
        return [scalar for item in value.values() for scalar in _scalars(item)]
    return []


# --------------------------------------------------------------------------------------
# What the task requires
# --------------------------------------------------------------------------------------


def _assertion_requirements(assertions: list[Layer2Assertion]) -> list[RequiredValue]:
    """Every literal the withheld assertions compare against."""
    required: list[RequiredValue] = []
    for assertion in assertions:
        for value, field in _predicate_literals(assertion.holds_when):
            required.append(
                RequiredValue(
                    value=value, source=f"assertion {assertion.name!r}", detail=field
                )
            )
    return required


def _predicate_literals(predicate: Predicate) -> list[tuple[Any, str]]:
    """``(value, field)`` pairs a world-state predicate compares against."""
    found: list[tuple[Any, str]] = []
    for operand in predicate.operands:
        found.extend(_predicate_literals(operand))
    if predicate.op.startswith("world_"):
        for column, value in (predicate.where or {}).items():
            found.append((value, f"{predicate.table}.{column}"))
        if predicate.op == "world_column_equals" and predicate.value is not None:
            found.append((predicate.value, f"{predicate.table}.{predicate.column}"))
    return found


def _world_generated_values(tools: list[ToolContract]) -> set[Any]:
    """Values the world itself produces, which no agent needs to obtain.

    A refund's ``status`` of ``succeeded`` is set by the world; its ``refund_id`` is generated
    by it; its ``created_at`` is the frozen clock. Requiring an agent to "know" these would
    reject every correct task.
    """
    generated: set[Any] = set()
    for tool in tools:
        generated |= set(tool.binding.literal_columns.values())
        for prefix in tool.binding.generated_id.values():
            # Ids are sequential from the prefix; the first few cover any realistic gold.
            generated |= {f"{prefix}{index:05d}" for index in range(1, 6)}
    return generated


def _gold_requirements(plan: TaskPlan, gold: list[dict[str, Any]]) -> list[RequiredValue]:
    """Gold arguments that exist somewhere in the world, and so must be readable.

    An argument value that appears in no table is the agent's own to author -- a free-text
    audit ``detail``, a caller-invented idempotency key -- and is skipped. One that *does*
    exist in the world (a ``policy_id``, an amount, an order's type) is state the agent has
    to read, and if it cannot, the gold is only replayable and not reproducible.
    """
    in_world: set[Any] = set()
    for table in plan.world.tables.values():
        for row in table.rows:
            for value in row.values():
                in_world.update(_scalars(value))

    required: list[RequiredValue] = []
    for step in gold:
        tool = str(step.get("tool") or "")
        for argument, value in (step.get("arguments") or {}).items():
            for scalar in _scalars(value):
                if scalar in in_world and scalar not in (None, True, False):
                    required.append(
                        RequiredValue(
                            value=scalar,
                            source=f"gold call {tool!r}",
                            detail=str(argument),
                        )
                    )
    return required


# --------------------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------------------


def _response_field_is_readable(plan: TaskPlan, decision_input: Any) -> bool:
    """Whether a named tool really returns a named response key, with a non-null value.

    Decided by **executing** the tool against the task's own world, not by inspecting a
    declaration. That matters more than it looks: the column closure above can only answer
    questions about *stored* values, so a decision input that production computes -- an
    aggregate, a remainder -- is invisible to it. The one this was written for,
    ``remaining_refundable_cents``, was not a column anywhere, so it could not even be
    declared, and what got declared instead was a column that happened to exist. A check that
    runs the tool cannot be fooled that way: either the key comes back with a value or it does
    not.

    A null value counts as unreadable. "The field is there but empty" leaves the agent exactly
    where an absent field does -- it still has to guess the number the rule is stated in terms
    of, and the reward still grades the guess.
    """
    import tempfile
    from pathlib import Path

    from nl2vf.compiler.faults import FaultReplayer
    from nl2vf.compiler.response_parity import probe_arguments
    from nl2vf.compiler.toolkit import dispatch
    from nl2vf.compiler.world import World

    contract = next((tool for tool in plan.tools if tool.name == decision_input.tool), None)
    if contract is None or contract.mutating:
        # A mutating tool cannot make anything decidable: the agent would have to act before
        # it could learn what the right action was.
        return False
    arguments = probe_arguments(contract, plan.world, gates={})
    if arguments is None:
        return False
    with tempfile.TemporaryDirectory(prefix="nl2vf-decide-") as scratch:
        with World.create(Path(scratch) / "world", plan.world, clock=plan.clock_iso) as live:
            response = dispatch(
                contract, arguments, world=live, faults=FaultReplayer([], {})
            )
    if not response.record.ok:
        return False
    return response.payload.get(str(decision_input.field)) is not None


def check_world_sufficiency(
    plan: TaskPlan, *, gold: list[dict[str, Any]] | None = None
) -> SufficiencyReport:
    """Prove every value the task requires is obtainable from its world through its tools.

    Args:
        plan: the compiled task, carrying its world, tool surface and withheld verifier.
        gold: the recorded gold trajectory. Passed separately because the solver-visible copy
            of a plan has it stripped; omit it to check assertions only.

    Returns:
        A :class:`SufficiencyReport`. ``sufficient`` is False when any required value is
        unreachable, and :meth:`SufficiencyReport.failure_detail` says which and why.
    """
    verifier = plan.verifier
    assertions = list(verifier.layer2_assertions) if verifier is not None else []

    closure = reachable(plan.world, plan.tools, prompt=plan.prompt)
    known = closure.values | _world_generated_values(plan.tools)

    # Decision inputs first: a task nobody can decide is broken whatever its end state.
    undecidable: list[str] = []
    for decision_input in plan.decision_inputs:
        if decision_input.kind == "clock":
            if not closure.clock_readable:
                undecidable.append(decision_input.describe())
            continue
        if decision_input.kind == "response_field":
            if not _response_field_is_readable(plan, decision_input):
                undecidable.append(decision_input.describe())
            continue
        target = (str(decision_input.table), str(decision_input.column))
        if target not in closure.fields:
            undecidable.append(decision_input.describe())

    requirements = [
        *_assertion_requirements(assertions),
        *_gold_requirements(plan, list(gold or [])),
    ]
    unreachable = [
        requirement
        for requirement in requirements
        if requirement.value is not None and requirement.value not in known
    ]
    # Deduplicate by (value, source, detail) so one missing field is reported once.
    seen: set[tuple[Any, str, str]] = set()
    unique: list[RequiredValue] = []
    for item in unreachable:
        key = (item.value, item.source, item.detail)
        if key not in seen:
            seen.add(key)
            unique.append(item)

    return SufficiencyReport(
        task_id=plan.task_id,
        sufficient=not unique and not undecidable,
        unreachable=unique,
        undecidable=undecidable,
        reachable_count=len(known),
        reachable_fields=len(closure.fields),
        clock_readable=closure.clock_readable,
        rounds=closure.rounds,
    )
