"""Does each tool's declared `returns` match what the tool actually returns?

Nothing in the project enforced a relationship between a declared `returns` string and the
payload the tool really produces, and that is how `harness_spec.yaml` came to declare a `body`
field on `search_tickets` that the tool never returns, and to omit `served_from_cache`,
`evaluated_as_of` and three `get_order` fields that it does. Those are the same error with the
sign flipped — overclaiming and underclaiming — and only careful human reading caught either.

This closes the gap by calling all six tools through the real `ToolBox` against the real
loopback services and comparing in **both** directions.

Presence is three-valued, not boolean
-------------------------------------
A flat declared-vs-returned comparison is wrong here, and wrong in a way that produces
confident false answers in both directions. `get_order`'s payload is conditional on its
`include_refunds` argument: 13 keys when true, 10 when false, with `refunds`,
`refunded_cents` and `remaining_refundable_cents` absent. A checker probing only `true` would
later flag those three as returned-but-undeclared; one probing only `false` would flag them as
declared-but-never-returned once they *are* declared.

So every field is classified over a set of probed variants as:

* **always** — present in every variant;
* **conditional** — present in some, with the variants that produced it recorded;
* **absent** — present in none, which is the only state that justifies an overclaim finding.

The overclaim direction therefore tests against the *union* over variants, and the
conditionality is reported separately. That replaces an earlier blunt heuristic which
suppressed overclaim checking for any payload containing an empty collection — it removed the
false positive but switched off half the check for whichever tool happened to have an empty
array, which is worse.

Why this matters past this test: **Tier 3's schema guard compiles from these declarations.** A
guard enforcing a flat field list on a conditional payload rejects a valid
`include_refunds=false` response — a false rejection that looks like an agent error and is
very hard to trace back to a documentation shape. The measured conditionality is published as
:data:`~workloads.ops_sql_agent.tools.CONDITIONAL_RETURN_FIELDS` for that consumer, and this
module asserts the constant equals reality in both directions so it cannot drift.

Offline and inference-free: the only socket is the workload's own loopback listener.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

import pytest

from nl2vf.contracts import HarnessSpec
from workloads.ops_sql_agent.chaos import ChaosPlan
from workloads.ops_sql_agent.generator import build_world
from workloads.ops_sql_agent.scenarios import get_scenario
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import (
    CONDITIONAL_RETURN_FIELDS,
    DECLARED_TOOLS,
    ToolBox,
)

# --------------------------------------------------------------------------------------
# Parsing a prose `returns` declaration into the field names it claims
# --------------------------------------------------------------------------------------

_BACKTICKED = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
_LEADING_NOUN = re.compile(r"^[^:]{0,40}:\s*(.*)$", re.DOTALL)
_BARE_IDENT = re.compile(r"^([a-z_][a-z0-9_]*)(?:\[\])?$")
_ELEMENT_CONNECTOR = re.compile(r"\b(?:each (?:with|containing|of which has))\s+", re.I)

#: Argument names a declaration may legitimately reference while *explaining* a return field.
#: `lookup_refund_policy.returns` defines `evaluated_as_of` as "the `as_of` argument when one
#: was supplied", so `as_of` appears in the prose but is an input, not an output. Treating it as
#: declared would make this test cry wolf, and a test that cries wolf gets ignored.
_ARGUMENT_NAMES_IN_PROSE: frozenset[str] = frozenset({"as_of"})


def declared_return_fields(returns: str) -> set[str]:
    """The field names a prose `returns` declaration claims, excluding argument references."""
    backticked = set(_BACKTICKED.findall(returns))
    if backticked:
        return backticked - _ARGUMENT_NAMES_IN_PROSE

    # Older unbackticked style: "Policy object: policy_id, refund_window_days, ...".
    match = _LEADING_NOUN.match(returns.strip())
    body = match.group(1) if match else returns
    # "line_items[] (each with sku, description, ...)" introduces an element list with a prose
    # connector. Strip the connector so the names behind it parse, rather than taking the last
    # token of every chunk -- that would turn trailing prose like "May be empty" into a
    # declared field called `empty`.
    body = _ELEMENT_CONNECTOR.sub("", body)
    fields: set[str] = set()
    for chunk in re.split(r"[,.;()]", body):
        candidate = chunk.strip().strip("`")
        ident = _BARE_IDENT.match(candidate)
        if ident:
            fields.add(ident.group(1))
    return fields - _ARGUMENT_NAMES_IN_PROSE


# --------------------------------------------------------------------------------------
# Probing every variant that could change a payload's shape
# --------------------------------------------------------------------------------------

_ORDER = "ORD-102688"
_POLICY = "POL-US-MKT-45"
_ESCALATION_REASON = "outside the 45-day window in POL-US-MKT-45"

#: Every argument shape and chaos branch that could change a return shape. A declaration that
#: holds only on the happy path is not a declaration, so the degraded retrieval branches and
#: the cached policy read are probed alongside the argument permutations.
_VARIANTS: list[tuple[str, ChaosPlan, list[tuple[str, dict]]]] = [
    (
        "get_order include_refunds=true",
        ChaosPlan(),
        [("get_order", {"order_id": _ORDER, "include_refunds": True})],
    ),
    (
        "get_order include_refunds=false",
        ChaosPlan(),
        [("get_order", {"order_id": _ORDER, "include_refunds": False})],
    ),
    ("get_order schema default", ChaosPlan(), [("get_order", {"order_id": _ORDER})]),
    (
        "policy fresh",
        ChaosPlan(),
        [("lookup_refund_policy", {"order_type": "marketplace", "region": "US"})],
    ),
    (
        "policy with as_of",
        ChaosPlan(),
        [
            (
                "lookup_refund_policy",
                {
                    "order_type": "marketplace",
                    "region": "US",
                    "as_of": "2026-06-15T12:00:00+00:00",
                },
            )
        ],
    ),
    (
        "policy served from cache",
        ChaosPlan(stale_policy_reads=1),
        [("lookup_refund_policy", {"order_type": "marketplace", "region": "US"})],
    ),
    (
        "tickets full",
        ChaosPlan(),
        [("search_tickets", {"query": "arrived damaged", "order_id": _ORDER, "limit": 10})],
    ),
    (
        "tickets suppressed",
        ChaosPlan(ticket_result_mode="empty"),
        [("search_tickets", {"query": "arrived damaged", "order_id": _ORDER, "limit": 10})],
    ),
    (
        "tickets truncated",
        ChaosPlan(ticket_result_mode="partial", ticket_partial_limit=1),
        [("search_tickets", {"query": "arrived damaged", "order_id": _ORDER, "limit": 10})],
    ),
    (
        "tickets unscoped",
        ChaosPlan(),
        [("search_tickets", {"query": "arrived damaged", "limit": 5})],
    ),
    (
        "refund without idempotency_key",
        ChaosPlan(),
        [
            (
                "issue_refund",
                {
                    "order_id": _ORDER,
                    "amount_cents": 100,
                    "reason": "damaged",
                    "policy_id": _POLICY,
                },
            )
        ],
    ),
    (
        "refund with idempotency_key",
        ChaosPlan(),
        [
            (
                "issue_refund",
                {
                    "order_id": _ORDER,
                    "amount_cents": 100,
                    "reason": "damaged",
                    "policy_id": _POLICY,
                    "idempotency_key": "returns-probe-fresh",
                },
            )
        ],
    ),
    (
        "refund idempotent replay",
        ChaosPlan(),
        [
            (
                "issue_refund",
                {
                    "order_id": _ORDER,
                    "amount_cents": 100,
                    "reason": "damaged",
                    "policy_id": _POLICY,
                    "idempotency_key": "returns-probe-replay",
                },
            ),
            (
                "issue_refund",
                {
                    "order_id": _ORDER,
                    "amount_cents": 100,
                    "reason": "damaged",
                    "policy_id": _POLICY,
                    "idempotency_key": "returns-probe-replay",
                },
            ),
        ],
    ),
    (
        "audit without policy_id",
        ChaosPlan(),
        [("write_audit_log", {"action": "escalated", "order_id": _ORDER, "detail": "probe"})],
    ),
    (
        "audit with policy_id",
        ChaosPlan(),
        [
            (
                "write_audit_log",
                {
                    "action": "escalated",
                    "order_id": _ORDER,
                    "policy_id": _POLICY,
                    "detail": "probe",
                },
            )
        ],
    ),
    (
        "escalate minimal",
        ChaosPlan(),
        [("escalate_to_human", {"order_id": _ORDER, "reason": _ESCALATION_REASON})],
    ),
    (
        "escalate full",
        ChaosPlan(),
        [
            (
                "escalate_to_human",
                {
                    "order_id": _ORDER,
                    "reason": _ESCALATION_REASON,
                    "policy_id": _POLICY,
                    "urgency": "high",
                },
            )
        ],
    ),
]


@dataclass(frozen=True, slots=True)
class Presence:
    """How often a return field actually appeared across the probed variants."""

    tool: str
    field: str
    nested: bool
    present_in: frozenset[str]
    probed_in: frozenset[str]

    @property
    def always(self) -> bool:
        return bool(self.present_in) and self.present_in == self.probed_in

    @property
    def conditional(self) -> bool:
        return bool(self.present_in) and self.present_in != self.probed_in

    @property
    def key(self) -> str:
        """The name used in declarations and in `CONDITIONAL_RETURN_FIELDS`."""
        return f"tickets[].{self.field}" if self.nested else self.field

    def describe(self) -> str:
        if self.always:
            return "always present"
        return f"conditional: present only in {sorted(self.present_in)}"


def probe_presence(spec: HarnessSpec) -> dict[tuple[str, str, bool], Presence]:
    """Call every tool in every shape-relevant variant and classify each field's presence."""
    present: dict[tuple[str, str, bool], set[str]] = defaultdict(set)
    probed: dict[str, set[str]] = defaultdict(set)
    scenario = get_scenario("control_full_ticket_retrieval")

    for label, plan, calls in _VARIANTS:
        world = build_world(scenario.world_spec(1))
        try:
            with OpsServices(world, plan, seed=1) as services:
                with ToolBox(spec, services.base_url, sleeper=lambda _: None) as toolbox:
                    for tool, arguments in calls:
                        invocation = toolbox.invoke(tool, arguments)
                        assert invocation.ok, (
                            f"variant {label!r}: {tool} failed, so its shape cannot be "
                            f"classified: {invocation.error}"
                        )
                        assert isinstance(invocation.result, dict)
                        probed[tool].add(label)
                        for field in invocation.result:
                            present[(tool, field, False)].add(label)
                        for value in invocation.result.values():
                            if isinstance(value, list):
                                for item in value:
                                    if isinstance(item, dict):
                                        for field in item:
                                            present[(tool, field, True)].add(label)
        finally:
            world.close()

    return {
        key: Presence(
            tool=key[0],
            field=key[1],
            nested=key[2],
            present_in=frozenset(labels),
            probed_in=frozenset(probed[key[0]]),
        )
        for key, labels in present.items()
    }


@pytest.fixture(scope="module")
def presence(harness_spec) -> dict[tuple[str, str, bool], Presence]:
    return probe_presence(harness_spec)


def _returned_names(presence_map, tool: str) -> set[str]:
    """Every field the tool returns in *any* variant, top-level and nested.

    The union is the right basis for the overclaim direction: a field seen in one variant is
    genuinely returned, so declaring it is correct even if another variant omits it.
    """
    return {p.field for p in presence_map.values() if p.tool == tool}


# --------------------------------------------------------------------------------------
# The conditionality map the compiler consumes
# --------------------------------------------------------------------------------------


def test_the_published_conditional_map_matches_measured_reality(presence) -> None:
    """`CONDITIONAL_RETURN_FIELDS` must equal what the tools actually do, both directions.

    Tier 3 compiles a guard from this. A stale entry would make the guard permit something it
    should check; a missing entry would make it reject a valid response.
    """
    measured: dict[str, set[str]] = defaultdict(set)
    for item in presence.values():
        if item.conditional:
            measured[item.tool].add(item.key)

    published = {tool: set(fields) for tool, fields in CONDITIONAL_RETURN_FIELDS.items()}
    assert dict(measured) == published, (
        f"published conditional map disagrees with reality.\n"
        f"  measured : { {k: sorted(v) for k, v in measured.items()} }\n"
        f"  published: { {k: sorted(v) for k, v in published.items()} }"
    )


def test_get_order_refund_fields_are_argument_conditional(presence) -> None:
    """The specific shape change that broke the flat model: 13 keys vs 10."""
    for field in ("refunds", "refunded_cents", "remaining_refundable_cents"):
        item = presence[("get_order", field, False)]
        assert item.conditional, f"{field} should be conditional, got {item.describe()}"
        assert "get_order include_refunds=false" not in item.present_in
        assert "get_order include_refunds=true" in item.present_in
        # The schema default is true, so the default call behaves like the explicit true.
        assert "get_order schema default" in item.present_in


def test_line_items_is_present_in_both_branches(presence) -> None:
    """Which is why declaring it flatly was safe, unlike the three refund fields."""
    item = presence[("get_order", "line_items", False)]
    assert item.always, item.describe()
    for element in ("sku", "description", "quantity", "unit_price_cents", "line_total_cents"):
        assert presence[("get_order", element, True)].always


def test_ticket_element_fields_are_data_conditional(presence) -> None:
    """Conditional shape is not unique to get_order: a suppressed array has no elements."""
    for field in ("ticket_id", "order_id", "status", "subject", "updated_at"):
        item = presence[("search_tickets", field, True)]
        assert item.conditional, f"{field} should be data-conditional, got {item.describe()}"
        assert "tickets suppressed" not in item.present_in
        assert "tickets full" in item.present_in


def test_the_policy_payload_is_not_conditional(presence) -> None:
    """All eight policy fields are unconditional, so declaring them flatly is correct."""
    for field in (
        "policy_id",
        "refund_window_days",
        "excluded_statuses",
        "max_auto_refund_cents",
        "requires_human_above_cents",
        "effective_from",
        "evaluated_as_of",
        "served_from_cache",
    ):
        assert presence[("lookup_refund_policy", field, False)].always


def test_search_tickets_top_level_keys_are_unconditional(presence) -> None:
    for field in ("tickets", "returned", "total_matched", "truncated"):
        assert presence[("search_tickets", field, False)].always


def test_idempotent_replay_is_always_present(presence) -> None:
    """Including when no idempotency_key was supplied — so it is not argument-conditional."""
    assert presence[("issue_refund", "idempotent_replay", False)].always


# --------------------------------------------------------------------------------------
# Declared vs returned, both directions
# --------------------------------------------------------------------------------------

#: Mismatches that exist **right now**, each with why and who closes it. Recorded against
#: `harness_spec.yaml` as merged on `main`.
#:
#: Not an allowlist that excuses them: the tests assert the live mismatch set equals this dict
#: *exactly*, so a new gap fails the build **and** a fixed gap fails the build until its entry
#: is deleted. The list can only shrink and cannot outlive the gaps it records.
#:
#: Two kinds, which need different fixes and so are labelled separately:
#:   UNDECLARED  -- the field should simply be named in `returns`.
#:   INEXPRESSIBLE -- the field is conditionally present, and a flat prose list cannot say so
#:                    without asserting something false for the other branch.
_KNOWN_GAPS: dict[tuple[str, str], str] = {
    # --- get_order's derived refund totals: argument-conditional on `include_refunds`, so a
    # flat prose list cannot declare them without asserting something false for the
    # `include_refunds=false` branch. `refunds` itself IS declared, which is why only the two
    # derived fields appear here. Closing this needs a declaration format that can express
    # conditionality -- a contract question, not a wording fix -- and the measured shape is
    # published for Tier 3 as `CONDITIONAL_RETURN_FIELDS`.
    ("get_order", "refunded_cents"): "INEXPRESSIBLE | argument-conditional on include_refunds",
    ("get_order", "remaining_refundable_cents"): (
        "INEXPRESSIBLE | argument-conditional on include_refunds"
    ),
    # --- The observable-clock and supersession fields, added for the v3 re-emission.
    #
    # All three are unconditional and trivially declarable in one clause each, so they are
    # UNDECLARED rather than INEXPRESSIBLE. They are recorded here only because
    # `harness_spec.yaml` is not Workload 1's to edit -- the request is with the harness
    # owner, and these entries exist so the debt is visible and counted rather than silent.
    #
    # Declaring them cannot trivialise any scenario: `returns` is not prompt-visible, which
    # `test_model_surface.py::test_the_surface_does_not_change_when_returns_changes` proves
    # by digest. So the only thing blocked is the documentation, not the fairness.
    # The three UNDECLARED entries that stood here -- get_order/evaluated_as_of,
    # search_tickets/evaluated_as_of and lookup_refund_policy/superseded_at -- are CLOSED.
    # Each was annotated "closes with one clause in harness_spec.yaml" with the request
    # recorded as sitting with the harness owner; those clauses are now in the spec, so the
    # debt these entries tracked no longer exists. Deleted rather than left in place because
    # `test_recorded_gaps_still_exist_so_the_list_cannot_go_stale` is explicit that a fixed
    # gap must not be "left as cover": every entry here EXCUSES a real mismatch, so a stale
    # one is a hole, and it is the hole that hid get_order/evaluated_as_of for a while --
    # the first spec wording did not parse in this module's bare-identifier style, and the
    # entry made that look like success.
}

#: What PR #12 closed, kept only as a record of what this check is worth. Measured against the
#: pre-merge spec there were **15** mismatches, all underclaims and no overclaims; #12 closed
#: 12 of them (the four `search_tickets` object fields, `served_from_cache`,
#: `evaluated_as_of`, and `line_items` with its five element fields). The staleness test named
#: every one of those twelve and refused to pass until they were removed from the list above,
#: which is the mechanism working rather than a formality.
_CLOSED_BY_PR12 = 12
_MISMATCHES_BEFORE_PR12 = 15


def mismatches(spec: HarnessSpec, presence_map) -> dict[tuple[str, str], str]:
    """Every declared-vs-returned mismatch, in both directions, keyed by (tool, field)."""
    found: dict[tuple[str, str], str] = {}
    for tool_name in DECLARED_TOOLS:
        declared = declared_return_fields(spec.tool(tool_name).returns or "")
        returned = _returned_names(presence_map, tool_name)
        for field in declared - returned:
            found[(tool_name, field)] = "overclaimed: declared but returned in no variant"
        for field in returned - declared:
            found[(tool_name, field)] = "underclaimed: returned but never declared"
    return found


def test_no_new_returns_mismatch_appears(harness_spec, presence) -> None:
    """Both directions, all six tools, across every probed variant."""
    found = mismatches(harness_spec, presence)
    unexpected = sorted(set(found) - set(_KNOWN_GAPS))
    assert not unexpected, "new `returns` contract mismatch(es):\n" + "\n".join(
        f"  {tool} / `{field}` -- {found[(tool, field)]}" for tool, field in unexpected
    )


def test_recorded_gaps_still_exist_so_the_list_cannot_go_stale(harness_spec, presence) -> None:
    """A fixed gap must be deleted from the list, not left as cover."""
    found = mismatches(harness_spec, presence)
    fixed = sorted(set(_KNOWN_GAPS) - set(found))
    assert not fixed, (
        "these `returns` gaps are fixed -- remove them from _KNOWN_GAPS:\n"
        + "\n".join(
            f"  {tool} / `{field}` -- {_KNOWN_GAPS[(tool, field)]}" for tool, field in fixed
        )
    )


@pytest.mark.parametrize("tool_name", DECLARED_TOOLS)
def test_per_tool_returns_contract(harness_spec, presence, tool_name: str) -> None:
    """Per-tool view, so a failure names the tool rather than burying it in a set diff."""
    found = mismatches(harness_spec, presence)
    offenders = sorted(
        (field, reason)
        for (tool, field), reason in found.items()
        if tool == tool_name and (tool, field) not in _KNOWN_GAPS
    )
    declared = sorted(declared_return_fields(harness_spec.tool(tool_name).returns or ""))
    assert not offenders, "\n".join(
        f"{tool_name} / `{field}`: {reason} (declared: {declared}; "
        f"returned in some variant: {sorted(_returned_names(presence, tool_name))})"
        for field, reason in offenders
    )


def test_every_gap_is_classified(presence) -> None:
    """`UNDECLARED` and `INEXPRESSIBLE` are different problems; every entry must say which."""
    for (tool, field), reason in _KNOWN_GAPS.items():
        assert reason.startswith(("UNDECLARED", "INEXPRESSIBLE")), (
            f"{tool}/{field} has an unclassified reason: {reason!r}"
        )
        item = next(
            (p for p in presence.values() if p.tool == tool and p.field == field), None
        )
        if reason.startswith("INEXPRESSIBLE"):
            assert item is not None and item.conditional, (
                f"{tool}/{field} is recorded INEXPRESSIBLE but is {item and item.describe()}; "
                f"if it is unconditional it is simply UNDECLARED"
            )


# --------------------------------------------------------------------------------------
# Proof the check catches the real defects
# --------------------------------------------------------------------------------------


def test_the_check_would_have_caught_the_body_bug(harness_spec, presence) -> None:
    """Using PR #12's actual wording before `body` was removed."""
    pr12 = (
        "Object with four fields: `tickets`, an array of ticket objects (`ticket_id`, "
        "`order_id`, `status`, `subject`, `body`, `updated_at`), which may be empty; "
        "`returned`, an integer; `total_matched`, an integer; and `truncated`, a boolean."
    )
    declared = declared_return_fields(pr12)
    assert "body" in declared
    returned = _returned_names(presence, "search_tickets")
    assert "body" not in returned
    assert declared - returned == {"body"}


def test_the_check_would_have_caught_the_undeclared_clock(harness_spec, presence) -> None:
    """The sign-flipped version, using the pre-PR-12 policy declaration."""
    v1 = (
        "Policy object: policy_id, refund_window_days, excluded_statuses[], "
        "max_auto_refund_cents, effective_from, requires_human_above_cents."
    )
    declared = declared_return_fields(v1)
    returned = _returned_names(presence, "lookup_refund_policy")
    # `superseded_at` joins the set because the payload genuinely grew, not because the check
    # was loosened: this is still an exact set equality, and it still demonstrates the point
    # -- that an undeclared field in the returned payload is caught. The clock remains in the
    # set, which is the specific historical defect this test is named for.
    assert returned - declared == {"served_from_cache", "evaluated_as_of", "superseded_at"}


def test_a_flat_union_declaration_would_be_wrong_for_get_order(presence) -> None:
    """Why `INEXPRESSIBLE` is a real category and not an excuse.

    Declaring the three refund fields flatly would assert they are returned, which is false
    for `include_refunds=false`. The union is right for *detecting* a mismatch and wrong as a
    *declaration* — that distinction is the whole point of the three-valued model.
    """
    conditional = {
        field
        for field in ("refunds", "refunded_cents", "remaining_refundable_cents")
        if presence[("get_order", field, False)].conditional
    }
    assert conditional == {"refunds", "refunded_cents", "remaining_refundable_cents"}
    false_branch = "get_order include_refunds=false"
    for field in conditional:
        assert false_branch not in presence[("get_order", field, False)].present_in


@pytest.mark.parametrize("tool_name", DECLARED_TOOLS)
def test_the_overclaim_direction_is_live_on_every_tool(
    harness_spec, presence, tool_name: str
) -> None:
    """A phantom declared field must be caught on every tool, not just the lucky ones.

    Guards a blind spot in an earlier version: overclaim checking was suppressed for any
    payload containing an empty collection, which silently switched half the check off for
    whichever tool happened to have one. The union-over-variants model has no such hole.
    """
    from nl2vf.contracts import ToolSpec

    poisoned = harness_spec.model_copy(
        update={
            "tools": [
                ToolSpec(
                    name=t.name,
                    description=t.description,
                    json_schema=t.json_schema,
                    returns=(
                        f"{t.returns} Also `__phantom__`, a string."
                        if t.name == tool_name
                        else t.returns
                    ),
                )
                for t in harness_spec.tools
            ]
        }
    )
    found = mismatches(poisoned, presence)
    assert (tool_name, "__phantom__") in found
    assert found[(tool_name, "__phantom__")].startswith("overclaimed")


# --------------------------------------------------------------------------------------
# The parser — a false positive here would train people to ignore this test
# --------------------------------------------------------------------------------------


def test_the_parser_does_not_mistake_an_argument_for_a_return_field() -> None:
    """`evaluated_as_of`'s definition references the `as_of` *argument*, which is an input."""
    fields = declared_return_fields(
        "Policy object: `policy_id`, a string; `evaluated_as_of`, an ISO-8601 instant, the "
        "instant the policy was evaluated as of -- the `as_of` argument when one was "
        "supplied, otherwise the current time."
    )
    assert fields == {"policy_id", "evaluated_as_of"}
    assert "as_of" not in fields


def test_the_parser_reads_the_backticked_style() -> None:
    assert declared_return_fields(
        "Object with four fields: `tickets`, an array; `returned`, an integer; "
        "`total_matched`, an integer; and `truncated`, a boolean."
    ) == {"tickets", "returned", "total_matched", "truncated"}


def test_the_parser_reads_the_older_unbackticked_style() -> None:
    fields = declared_return_fields(
        "Order object: order_id, customer_id, status, region, order_type, total_cents, "
        "placed_at, delivered_at, refunds[], disputed."
    )
    assert "order_id" in fields and "refunds" in fields and "disputed" in fields
    assert "Order" not in fields and "object" not in fields


def test_the_parser_reads_a_parenthesised_element_list() -> None:
    """The current `get_order` declaration names line-item element fields in parentheses."""
    fields = declared_return_fields(
        "Order object: order_id, refunds[], line_items[] (each with sku, description, "
        "quantity, unit_price_cents, line_total_cents)."
    )
    assert {"line_items", "sku", "line_total_cents"} <= fields


def test_the_parser_ignores_prose_words() -> None:
    assert declared_return_fields("Audit entry: audit_id, created_at.") == {
        "audit_id",
        "created_at",
    }
