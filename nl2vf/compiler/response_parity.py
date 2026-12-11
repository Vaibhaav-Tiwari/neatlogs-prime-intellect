"""Response-surface parity: is production's observable surface a subset of the compiled one?

Every other check in this package is closed over my own declarations. Sufficiency asks
whether the values *I declared* are reachable; the Tier 3 guard enforces the schema *I
copied*; the invariant-1 digest compares the surface *I emit* against production's. Each is
sound, and together they still missed three fields, because none of them asks the open
question: **does production return something my world cannot produce?**

The miss, concretely. Production's ``get_order`` returns thirteen keys when
``include_refunds`` is true and ten when it is false. The compiled tool returned ten either
way, with ``refunds`` set to ``null`` rather than omitted, and no ``refunded_cents``,
``remaining_refundable_cents`` or ``line_items`` at all. ``remaining_refundable_cents`` is the
decision input for *"never refund more than the order total"*, so the compiled task asked the
agent to respect a limit whose value its world could not state -- the same defect class as the
unobservable clock and the missing ``total_cents``, and the third instance of it.

**Why decision-input sufficiency did not catch it.** The declaration it checks could only name
a stored ``(table, column)``. ``remaining_refundable_cents`` is computed by the service and
stored nowhere, so it was *inexpressible as a decision input*. What got written instead --
``orders.total_cents``, with the rule "amount <= total minus existing refunds" -- encoded my
world's semantics (the agent does the subtraction) rather than production's observable surface
(the service hands over the remainder). That column exists and is reachable, so the check
passed, and passed *correctly*: it proved the declared input was readable. The declaration was
wrong, and a checker closed over its own declarations cannot see that. It is the same shape as
the test I once wrote asserting ``system == spec.system_prompt``: green, self-consistent, and
pinned to my belief instead of to production.

So this module inverts the direction. The reference set is **production's**, taken from a
:class:`~nl2vf.compiler.plan.ResponseSurface` pinned to the workload's own payload seam by a
drift test, and the comparison is made by *executing* the compiled tool rather than by reading
its declarations. A field nobody thought to declare as a decision input still fails here,
which is the only version of this check that would have caught a bug nobody had thought of.

Three outcomes, deliberately distinguished:

* **missing key** -- production returns it, the compiled tool does not. Blocking: the task is
  not a faithful replay, and if the field feeds a decision rule the task grades a guess.
* **undeclared key** -- the compiled tool returns something production does not. Blocking in
  the other direction: it is a capability the production agent never had, so Variant A
  measured on the compiled holdout would be measured on a different surface.
* **unobserved value** -- the key is present with a ``null`` value in every reachable row,
  because no trace in the corpus ever observed it. Not a shape divergence and not fixable by
  the compiler: it is a limit of the corpus, recorded as a degradation so it is visible in the
  ``GateReport`` rather than inferred from silence. Fabricating a plausible value would be
  strictly worse -- it would make the world *look* complete while grading against invention.
"""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.faults import FaultReplayer
from nl2vf.compiler.plan import ResponseSurface, ToolBindingKind, ToolContract, WorldSpec
from nl2vf.compiler.toolkit import dispatch
from nl2vf.compiler.world import World

__all__ = [
    "ParityFinding",
    "ResponseParityReport",
    "check_response_parity",
    "classification_disagreements",
    "probe_arguments",
]


class ParityFinding(BaseModel):
    """One divergence between production's response surface and the compiled one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: str
    kind: str = Field(
        description=(
            "'unprobed_surface' | 'unverified_element_shape' | 'missing_key' | "
            "'undeclared_key' | 'missing_element_key' | 'undeclared_element_key' | "
            "'unobserved_value'"
        )
    )
    field: str
    gates: dict[str, bool] = Field(
        default_factory=dict, description="The gate arguments in force when this was observed."
    )

    @property
    def blocking(self) -> bool:
        """Whether this finding makes the task unfaithful rather than merely degraded."""
        return self.kind in {
            "unprobed_surface",
            "unverified_element_shape",
            "missing_key",
            "undeclared_key",
            "missing_element_key",
            "undeclared_element_key",
        }

    def describe(self) -> str:
        gates = ", ".join(f"{k}={str(v).lower()}" for k, v in sorted(self.gates.items()))
        where = f" with {gates}" if gates else ""
        if self.kind == "missing_key":
            return (
                f"{self.tool} does not return {self.field!r}{where}, but production does"
            )
        if self.kind == "unverified_element_shape":
            return (
                f"{self.tool} declares element fields but no probe observed a populated "
                f"array, so its element shape was NOT verified -- and an unverified element "
                f"shape is exactly where a field production projects away survived before"
            )
        if self.kind == "unprobed_surface":
            return (
                f"{self.tool} declares a response surface but could not be probed, so NOTHING "
                f"about its payload was verified -- an empty finding list for it means 'never "
                f"looked', not 'matches production'"
            )
        if self.kind == "undeclared_element_key":
            return (
                f"{self.tool} returns {self.field!r}{where}, which production projects away. "
                f"An element field production drops but the compiled world returns is a "
                f"capability Variant A never had -- and if its contents bear on the task, it "
                f"is an answer rather than a capability"
            )
        if self.kind == "missing_element_key":
            return (
                f"{self.tool} omits {self.field!r}{where}, which production's elements carry"
            )
        if self.kind == "undeclared_key":
            return (
                f"{self.tool} returns {self.field!r}{where}, which production does not -- the "
                f"compiled agent would have a capability Variant A never had"
            )
        return (
            f"{self.tool} returns {self.field!r} as null in every reachable row: no trace in "
            f"the corpus observed it, so the world cannot state a value production always has"
        )


class ResponseParityReport(BaseModel):
    """The outcome of the parity check for one compiled task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    findings: list[ParityFinding] = Field(default_factory=list)
    checked_tools: list[str] = Field(default_factory=list)
    unpinned_tools: list[str] = Field(
        default_factory=list,
        description=(
            "Tools with no declared ResponseSurface. Reported so an unchecked surface is "
            "visible as unchecked instead of being mistaken for a checked one."
        ),
    )

    @property
    def faithful(self) -> bool:
        """Whether every checked tool's payload shape matches production's."""
        return not any(finding.blocking for finding in self.findings)

    @property
    def degradations(self) -> list[ParityFinding]:
        return [finding for finding in self.findings if not finding.blocking]

    def failure_detail(self) -> str:
        items = "; ".join(
            finding.describe() for finding in self.findings if finding.blocking
        )
        return (
            f"task {self.task_id!r} does not reproduce production's response surface: {items}. "
            f"A compiled tool whose payload differs in shape from the production tool is not a "
            f"replay of the incident, and where the missing field feeds a decision rule the "
            f"task asks the agent to respect a limit whose value its world cannot state -- so "
            f"the agent must guess and the reward grades the guess. Neither sufficiency nor "
            f"the Tier 3 guard can catch this: both are closed over the compiler's own "
            f"declarations, and this is the one check whose reference set is production's. "
            f"Extend the world or the binding to produce the field, or classify the incident."
        )


def _gate_arguments(contract: ToolContract) -> list[str]:
    surface = contract.binding.response_surface
    if surface is None:
        return []
    return sorted(set(surface.argument_conditional.values()))


def _gate_combinations(gates: list[str]) -> list[dict[str, bool]]:
    """Every combination of gate arguments, so each conditional branch is actually probed.

    Probing only the default branch is how a conditional field stays unverified in the other
    one -- which is exactly how ``refunds: null`` survived: the ``include_refunds=false`` path
    was never executed by any check.
    """
    if not gates:
        return [{}]
    return [
        dict(zip(gates, values, strict=True))
        for values in itertools.product([True, False], repeat=len(gates))
    ]


def probe_arguments(
    contract: ToolContract, world: WorldSpec, *, gates: dict[str, bool]
) -> dict[str, Any] | None:
    """Arguments that make this read tool return a real row, or None if none can.

    Reuses the sufficiency closure's own notion of which rows a tool can reach, so the two
    checks cannot disagree about what is callable.
    """
    from nl2vf.compiler.sufficiency import _passes_tier3

    binding = contract.binding
    if binding.kind is ToolBindingKind.READ_ONE:
        table = world.tables.get(str(binding.table))
        if table is None:
            return None
        for row in table.rows:
            arguments: dict[str, Any] = {
                argument: row.get(column) for column, argument in binding.key_columns.items()
            }
            if any(value is None for value in arguments.values()):
                continue
            if not _passes_tier3(contract, arguments):
                continue
            return {**arguments, **gates}
        return None
    if binding.kind is ToolBindingKind.SEARCH and binding.query_argument:
        return {binding.query_argument: _matching_query(contract, world), **gates}
    if binding.kind in {ToolBindingKind.INSERT, ToolBindingKind.APPEND_LOG}:
        return {**_synthesized_arguments(contract, world), **gates}
    return None


def _synthesized_arguments(contract: ToolContract, world: WorldSpec) -> dict[str, Any]:
    """Schema-valid arguments for a MUTATING tool, so its payload can be probed at all.

    These three tools were pinned and never verified: ``probe_arguments`` handled only
    READ_ONE and SEARCH, so ``issue_refund``, ``write_audit_log`` and ``escalate_to_human``
    were skipped and their empty finding lists read as parity. The vacuity guard surfaced it
    the moment it existed.

    Values are drawn from the world where a column exists (so a declared foreign key points
    at a real row) and synthesized from the schema otherwise -- pattern, enum, bounds and
    ``minLength`` all respected, because the Tier 3 guard is the same code path that rejects
    the probe's own arguments and silently turns the check off.

    The write lands in the throwaway world :func:`check_response_parity` builds, so probing a
    mutating tool cannot touch the task's real state.
    """
    schema = contract.json_schema
    properties = schema.get("properties") or {}
    required = list(schema.get("required") or [])
    table = world.tables.get(str(contract.binding.table))
    row = dict(table.rows[0]) if table is not None and table.rows else {}
    # A referenced row from the table the binding points INTO, for foreign keys.
    arguments: dict[str, Any] = {}
    for name in required:
        spec = properties.get(name) or {}
        if not isinstance(spec, dict):
            continue
        arguments[name] = _value_for(name, spec, row, world)
    return arguments


def _value_for(
    name: str, spec: dict[str, Any], row: dict[str, Any], world: WorldSpec
) -> Any:
    """One schema-valid value, preferring a real one from the world."""
    import re as _re

    enum = spec.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = spec.get("type")
    if kind == "integer" or kind == "number":
        minimum = spec.get("minimum", 1)
        return int(minimum) if minimum is not None else 1
    if kind == "boolean":
        return True
    # Strings: a real value from any table that has this column satisfies patterns naturally.
    pattern = spec.get("pattern")
    for candidate_table in world.tables.values():
        for candidate in candidate_table.rows:
            value = candidate.get(name)
            if isinstance(value, str) and (
                pattern is None or _re.match(str(pattern), value)
            ):
                return value
    if isinstance(row.get(name), str):
        return row[name]
    minimum_length = int(spec.get("minLength", 1) or 1)
    return "x" * max(minimum_length, 8)


def _matching_query(contract: ToolContract, world: WorldSpec) -> str:
    """A query that is schema-valid AND actually matches a seeded row.

    Both halves were wrong before, and each failure was silent. The probe passed the empty
    string, which the Tier 3 guard refuses for ``minLength`` -- so the response was an error,
    ``check_response_parity`` skipped the tool outright, and "no findings" meant "never
    looked". A planted ``resolution_hint`` in every ticket element therefore compiled
    cleanly.

    Satisfying the schema alone is not enough either: a valid-but-non-matching query returns
    an empty array, and an empty array has no elements to check, so the element comparison
    would pass for the same vacuous reason one layer down. So the token is drawn from the
    world's own searchable data.
    """
    from nl2vf.compiler.sufficiency import _satisfying_query

    binding = contract.binding
    table = world.tables.get(str(binding.table))
    if table is not None:
        properties = contract.json_schema.get("properties") or {}
        schema = properties.get(binding.query_argument) or {}
        minimum = int(schema.get("minLength", 1) or 1) if isinstance(schema, dict) else 1
        for row in table.rows:
            for column in binding.search_columns:
                value = row.get(column)
                if not isinstance(value, str):
                    continue
                for token in value.split():
                    word = token.strip(".,;:!?'\"")
                    if len(word) >= minimum:
                        return word
    return _satisfying_query(contract, binding)


def _element_findings(
    contract: ToolContract,
    surface: ResponseSurface,
    payload: dict[str, Any],
    gates: dict[str, bool],
) -> tuple[list[ParityFinding], bool]:
    """Verify the ELEMENT shape of an array-valued response, against the real elements.

    This check did not exist, and its absence was a live leak rather than a gap in coverage.
    ``data_conditional`` was *subtracted* from the top-level comparison -- treated as "names
    to ignore" -- so nothing ever looked at what an element actually carried. The compiled
    ``search_tickets`` returned each ticket's ``body``, which production projects away, and
    on the committed incident that body corroborates the damage claim the task is about.

    Verifying rather than subtracting is the whole difference: a declared element field must
    be *present in the elements*, and an element field that is NOT declared is an undeclared
    capability exactly as a top-level one would be.

    Empty arrays are skipped for the missing direction and not for the extra direction: a
    correct empty result has no elements to carry the declared fields, but it also cannot
    carry an undeclared one, so nothing is lost.
    """
    if not surface.data_conditional:
        return [], True
    declared = set(surface.data_conditional)
    findings: list[ParityFinding] = []
    saw_populated = False
    for key, value in payload.items():
        if not isinstance(value, list) or not value:
            continue
        saw_populated = True
        for element in value:
            if not isinstance(element, dict):
                continue
            present = set(element)
            for field in sorted(present - declared):
                findings.append(
                    ParityFinding(
                        tool=contract.name,
                        kind="undeclared_element_key",
                        field=f"{key}[].{field}",
                        gates=gates,
                    )
                )
            for field in sorted(declared - present):
                findings.append(
                    ParityFinding(
                        tool=contract.name,
                        kind="missing_element_key",
                        field=f"{key}[].{field}",
                        gates=gates,
                    )
                )
            break  # one populated element is enough to establish the shape
    return findings, saw_populated


def check_response_parity(
    task_id: str,
    tools: list[ToolContract],
    world: WorldSpec,
    *,
    clock_iso: str,
) -> ResponseParityReport:
    """Execute every surface-pinned read tool and compare its payload keys with production's.

    Args:
        task_id: the task being checked, for the report.
        tools: the compiled tool surface.
        world: the synthesized world spec, materialized here into a throwaway SQLite world.
        clock_iso: the task's pinned clock, so a clock-exposing tool answers deterministically.

    Returns:
        A :class:`ResponseParityReport`. ``faithful`` is False when any shape divergence was
        found; value-level gaps are reported as degradations instead.
    """
    findings: list[ParityFinding] = []
    checked: list[str] = []
    unpinned = [tool.name for tool in tools if tool.binding.response_surface is None]

    with tempfile.TemporaryDirectory(prefix="nl2vf-parity-") as scratch:
        with World.create(Path(scratch) / "world", world, clock=clock_iso) as live:
            replayer = FaultReplayer([], {})
            for contract in tools:
                surface = contract.binding.response_surface
                if surface is None:
                    continue
                observed_null: dict[str, bool] = {}
                probed_any = False
                saw_populated_array = False
                for gates in _gate_combinations(_gate_arguments(contract)):
                    arguments = probe_arguments(contract, world, gates=gates)
                    if arguments is None:
                        continue
                    response = dispatch(contract, arguments, world=live, faults=replayer)
                    if not response.record.ok:
                        continue
                    probed_any = True
                    expected = surface.expected_keys(gates=gates)
                    returned = set(response.payload)
                    # The clock field used to be DISCARDED from both sides here, on the
                    # reasoning that "a clock echo is a compiled addition the binding declares
                    # explicitly, not an undeclared capability". That exempted the one field
                    # the exemption named, so this check could not fail on it -- and it did
                    # not: `search_tickets` was given `exposes_clock_as="evaluated_as_of"`,
                    # its `response_projection` filtered the key straight back out again
                    # (`_attach_clock` runs inside `_execute`, the projection in
                    # `_shape_response` afterwards), and the compile passed while the tool
                    # declared a field it never returned. The declaration-vs-production test
                    # passed too, because that one compares declarations rather than payloads.
                    #
                    # So the clock is now PINNED rather than exempted: it is declared in the
                    # surface like every other key and compared like every other key. A
                    # binding that exposes a clock it does not deliver is a `missing_key`,
                    # which is what it has always been.
                    for field in sorted(expected - returned):
                        findings.append(
                            ParityFinding(
                                tool=contract.name,
                                kind="missing_key",
                                field=field,
                                gates=gates,
                            )
                        )
                    # `data_conditional` names ELEMENT fields of an array, so it must never
                    # be subtracted from a TOP-LEVEL comparison. Doing that was a silent
                    # exemption: any top-level key whose name happened to match an element
                    # field was waved through. Element shapes are verified separately, below,
                    # against the real array contents.
                    for field in sorted(returned - expected):
                        findings.append(
                            ParityFinding(
                                tool=contract.name,
                                kind="undeclared_key",
                                field=field,
                                gates=gates,
                            )
                        )
                    element_findings, populated = _element_findings(
                        contract, surface, response.payload, gates
                    )
                    findings += element_findings
                    saw_populated_array = saw_populated_array or populated
                    for field in sorted(expected & returned):
                        is_null = response.payload.get(field) is None
                        observed_null[field] = observed_null.get(field, True) and is_null
                if probed_any and surface.data_conditional and not saw_populated_array:
                    # The symmetric completion of `unprobed_surface`, one level down. The
                    # TOOL layer states its own coverage; without this the ELEMENT layer did
                    # not, so if the probe's query ever stopped matching, `_element_findings`
                    # returned nothing and the report said faithful=True with element shape
                    # unverified AND unrecorded. Declaring `data_conditional` and never
                    # observing a populated array is "never looked", not "matches".
                    findings.append(
                        ParityFinding(
                            tool=contract.name,
                            kind="unverified_element_shape",
                            field="(no populated array observed)",
                        )
                    )
                if probed_any:
                    checked.append(contract.name)
                    findings += [
                        ParityFinding(tool=contract.name, kind="unobserved_value", field=field)
                        for field, always_null in sorted(observed_null.items())
                        if always_null
                    ]

    unprobed = sorted(
        contract.name
        for contract in tools
        if contract.binding.response_surface is not None and contract.name not in checked
    )
    for name in unprobed:
        # A pinned tool the probe could not call is NOT a clean tool. This is how a planted
        # element field compiled cleanly: the probe built arguments Tier 3 refused, the tool
        # was skipped, and an empty finding list read as parity. A check that cannot fail
        # because it was never given anything must say so.
        findings.append(
            ParityFinding(tool=name, kind="unprobed_surface", field="(whole payload)")
        )

    return ResponseParityReport(
        task_id=task_id, findings=findings, checked_tools=checked, unpinned_tools=unpinned
    )


def classification_disagreements(
    tools: list[ToolContract], published: dict[str, dict[str, str]]
) -> list[str]:
    """Where a declared surface disagrees with the workload's published conditionality map.

    ``published`` is the workload's own
    :data:`~workloads.ops_sql_agent.tools.CONDITIONAL_RETURN_FIELDS`, measured against the
    real tools by a drift test on that side. Consuming it -- rather than deciding for myself
    which fields are optional -- is the point: a guard that *guesses* which fields are
    conditional is worse than one that checks types only, because it is confidently wrong in
    whichever direction it guessed.

    Only the classification is read, never the prose: an entry is argument-conditional or it
    is data-conditional. **Which** argument gates a field is declared in the binding, because
    the published map states the condition in a sentence and parsing that sentence would be
    exactly the heuristic inference this avoids. The two are then checked against each other
    by execution in :func:`check_response_parity`, which probes both branches of every gate.
    """
    problems: list[str] = []
    for contract in tools:
        surface = contract.binding.response_surface
        entries = published.get(contract.name)
        if surface is None or entries is None:
            continue
        argument_conditional = {
            field
            for field, note in entries.items()
            if note.startswith("argument-conditional") and "[]" not in field
        }
        data_conditional = {
            field.split("[].")[-1]
            for field, note in entries.items()
            if note.startswith("data-conditional")
        }
        declared = set(surface.argument_conditional)
        if declared != argument_conditional:
            problems.append(
                f"{contract.name}: the workload publishes {sorted(argument_conditional)} as "
                f"argument-conditional, the compiled surface gates {sorted(declared)}. A field "
                f"production omits but the compiler always returns (or the reverse) is a shape "
                f"divergence in whichever branch was not probed."
            )
        gated_but_data = declared & data_conditional
        if gated_but_data:
            problems.append(
                f"{contract.name}: {sorted(gated_but_data)} is DATA-conditional upstream -- its "
                f"presence depends on whether any row came back, not on an argument -- so "
                f"gating it on an argument would reject a correct empty result."
            )
        unclassified = set(surface.data_conditional) - data_conditional
        if unclassified:
            problems.append(
                f"{contract.name}: the compiled surface treats {sorted(unclassified)} as "
                f"data-conditional, which the workload does not classify that way."
            )
    return problems
