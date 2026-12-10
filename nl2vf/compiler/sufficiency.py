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

A task that fails either check is **uncompilable**
(:attr:`~nl2vf.compiler.plan.UncompilableReason.UNOBSERVABLE_GROUND_TRUTH`), not emitted
with a note. SPEC.md §7 rule 4: fix the compiler, or classify the incident.

The closure is deliberately *optimistic* about what the agent can do -- a search tool is
assumed able to return any row in its table, because an agent can widen a query. Optimism is
the safe direction here: it can only ever let a solvable task through, never reject one that
was fine. A pessimistic closure would refuse compilable incidents.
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
    "RequiredValue",
    "SufficiencyReport",
    "check_world_sufficiency",
    "reachable_values",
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
    reachable_count: int = 0
    rounds: int = 0

    def failure_detail(self) -> str:
        """A message that names the values and says why this is fatal."""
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


def reachable_values(
    world: WorldSpec,
    tools: list[ToolContract],
    *,
    prompt: str,
) -> tuple[set[Any], int]:
    """Every scalar an agent could obtain, and how many rounds it took to converge.

    Returns ``(values, rounds)``. Membership is by value, not by (table, column), because a
    withheld assertion compares against a literal and what matters is whether the agent can
    ever have seen that literal.
    """
    known: set[Any] = _free_knowledge(tools, prompt=prompt)
    readers = [tool for tool in tools if not tool.mutating]

    rounds = 0
    for rounds in range(1, MAX_CLOSURE_ROUNDS + 1):  # noqa: B007 - the count is returned
        grew = False
        for tool in readers:
            for row in _rows_readable_by(tool, world, known):
                for value in row.values():
                    for scalar in _scalars(value):
                        if scalar not in known:
                            known.add(scalar)
                            grew = True
        if not grew:
            break
    return known, rounds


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


def _rows_readable_by(
    tool: ToolContract, world: WorldSpec, known: set[Any]
) -> list[dict[str, Any]]:
    """The rows this read tool could return, given values the agent already knows."""
    binding = tool.binding
    table = world.tables.get(binding.table) if binding.table else None
    if table is None:
        return []

    if binding.kind is ToolBindingKind.READ_ONE:
        rows = [
            row
            for row in table.rows
            # Every key column's value must be something the agent could pass.
            if all(row.get(column) in known for column in binding.key_columns)
        ]
        # A READ_ONE that embeds related rows hands those over in the same response.
        for response_key, reference in binding.embed.items():
            del response_key
            related_table, _, foreign_column = reference.partition(":")
            related = world.tables.get(related_table)
            key_column = next(iter(binding.key_columns), None)
            if related is None or not foreign_column or key_column is None:
                continue
            visible = {row.get(key_column) for row in rows}
            rows = rows + [
                row for row in related.rows if row.get(foreign_column) in visible
            ]
        return rows

    if binding.kind is ToolBindingKind.SEARCH:
        # Optimistic: a free-text search can be widened, so assume any row is findable --
        # except where an optional equality filter would have to be satisfied with a value
        # the agent does not know, and even then only when the filter is *required*.
        required = set(tool.json_schema.get("required") or [])
        blocked = {
            column
            for column, argument in binding.filter_columns.items()
            if argument in required
        }
        return [
            row for row in table.rows if all(row.get(column) in known for column in blocked)
        ]

    if binding.kind is ToolBindingKind.READ_FILE:
        return [{"content": content} for content in world.files.values()]
    return []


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

    known, rounds = reachable_values(plan.world, plan.tools, prompt=plan.prompt)
    known |= _world_generated_values(plan.tools)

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
        sufficient=not unique,
        unreachable=unique,
        reachable_count=len(known),
        rounds=rounds,
    )
