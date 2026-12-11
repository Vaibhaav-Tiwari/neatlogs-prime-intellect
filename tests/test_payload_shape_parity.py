"""Compiled tool payload shapes, pinned to production's ACTUAL payloads.

This is the fifth instance of one failure, and the first one checked the right way from the
start. Prompt surfaces, exemplars, validators+retry, payload guidance — in each case the
compiler held a *generative* model of production (it rendered the surface, it built the
payload) and the check validated that output against **its own declarations**. Such a check
passes whenever the compiler is self-consistent, which it always is.

So the reference set here is not a list anyone wrote down. It is obtained by calling the six
tools through production's **real** ``ToolBox`` against its **real** services, using the
workload's own ``probe_presence`` harness — the same measurement that produces
``CONDITIONAL_RETURN_FIELDS``. One measurement, two consumers. If production's payload
changes, this goes red without anybody remembering to update a constant.

That choice is the whole point and it is deliberate rather than convenient: a second
implementation of "what production returns" is exactly the artefact whose drift caused the
other four instances. The surfaces that never broke in this project are the ones that
delegate — ``render_model_surface`` for the prompt, ``ValidatorRegistry`` and
``RetryExecutor`` for the guardrails, the dispatcher's own ``validate_arguments`` for the
sufficiency closure. One implementation cannot disagree with itself.

**Known gap, closing visibly.** Before this module, one of six tools (``get_order``) declared
a :class:`~nl2vf.compiler.plan.ResponseSurface`, so ``check_response_parity``'s compile-time
allowlist covered one tool and the other five fell back to the payload-neutrality vocabulary
scan — which an auditor defeated with a paraphrased imperative under a novel key that passed
all 1109 tests. Each declared surface converts one tool from "scanned for suspicious words"
to "refused unless it matches production", and the ``tool_response_shape_unverified``
degradation names the remainder in the emitted manifest until the set is empty.

Uses the workload's loopback services, as its own returns-contract tests do: an in-process
HTTP thread, no external network, no inference, no container.

Owner: Agent 3 (Subsystems C and D).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from nl2vf.compiler.plan import TaskPlan
from tests.conftest import REPO_ROOT


@pytest.fixture(scope="module")
def production_shapes() -> dict[str, dict[str, set[str]]]:
    """``{tool: {"always": {...}, "conditional": {...}}}`` measured from production itself.

    Imported from the workload's returns-contract harness rather than reimplemented. It
    stands up the real services and calls the real ``ToolBox``, so what comes back is what a
    production agent is handed -- not what this repository believes it would be handed.
    """
    from nl2vf.harness import load_harness_spec
    from tests.ops_sql_agent.test_returns_contract import probe_presence

    spec = load_harness_spec(REPO_ROOT / "harness_spec.yaml")
    presence = probe_presence(spec)

    shapes: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {
            "always": set(),
            "conditional": set(),
            "element_conditional": set(),
            "element_always": set(),
        }
    )
    for item in presence.values():
        if item.nested:
            # Element fields of an array. These used to be SKIPPED outright, which is how the
            # ticket `body` survived: the top-level comparison never looked inside the array
            # and nothing else did either.
            #
            # Split by production's OWN classification rather than lumped, because the two
            # kinds are genuinely different and conflating them is a misclassification the
            # compiler refuses: `search_tickets` elements are data-conditional (present only
            # for tickets actually returned), while `get_order`'s line-item elements are
            # ALWAYS present. Declaring the latter as data-conditional disagreed with the
            # published map and `classification_disagreements` rejected the package -- which
            # is that guard working.
            bucket = "element_conditional" if item.conditional else "element_always"
            shapes[item.tool][bucket].add(item.field)
            continue
        bucket = "always" if item.always else "conditional"
        shapes[item.tool][bucket].add(item.field)
    return dict(shapes)


@pytest.fixture(scope="module")
def compiled_plans() -> list[TaskPlan]:
    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert paths, "no compiled taskset is committed"
    return [TaskPlan.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]


def _declared(plan: TaskPlan, tool: str):
    return plan.tool(tool).binding.response_surface


def test_production_exposes_all_six_tools_to_the_probe(production_shapes) -> None:
    """Guard the reference set itself: a probe that silently covered fewer tools would
    make every comparison below vacuously true for the ones it missed."""
    assert set(production_shapes) == {
        "get_order",
        "lookup_refund_policy",
        "search_tickets",
        "issue_refund",
        "write_audit_log",
        "escalate_to_human",
    }, sorted(production_shapes)
    for tool, shape in production_shapes.items():
        assert shape["always"], f"{tool} reported no always-present field; probe is broken"


@pytest.mark.parametrize(
    "tool",
    [
        "get_order",
        "lookup_refund_policy",
        "search_tickets",
        "issue_refund",
        "write_audit_log",
        "escalate_to_human",
    ],
)
def test_every_tool_declares_a_response_surface(compiled_plans, tool: str) -> None:
    """Every tool must be pinned. An unpinned one is refused only by a word scan."""
    for plan in compiled_plans:
        assert _declared(plan, tool) is not None, (
            f"{tool} declares no ResponseSurface in {plan.task_id}, so check_response_parity "
            f"cannot refuse a divergent payload for it and the only remaining guard is the "
            f"payload-neutrality vocabulary scan -- which a paraphrased imperative under a "
            f"novel key passes"
        )


@pytest.mark.parametrize(
    "tool",
    [
        "get_order",
        "lookup_refund_policy",
        "search_tickets",
        "issue_refund",
        "write_audit_log",
        "escalate_to_human",
    ],
)
def test_the_declared_surface_equals_productions_measured_shape(
    compiled_plans, production_shapes, tool: str
) -> None:
    """The declaration must match what production actually returns, field for field.

    Both directions matter and they fail differently. A field production returns and the
    compiled tool omits means the solver is denied something its production counterpart had;
    a field the compiled tool returns and production does not means compiled Variant A is
    measured on a surface production's Variant A never saw. §6 compares those two numbers.
    """
    expected = production_shapes[tool]
    for plan in compiled_plans:
        surface = _declared(plan, tool)
        if surface is None:
            pytest.fail(f"{tool} is unpinned; see the declaration test")
        declared_always = set(surface.always)
        declared_conditional = set(surface.argument_conditional)

        assert declared_always == expected["always"], (
            f"{tool} always-present fields differ from production's measured payload.\n"
            f"  production declares : {sorted(expected['always'])}\n"
            f"  compiled declares   : {sorted(declared_always)}\n"
            f"  missing from compiled: {sorted(expected['always'] - declared_always)}\n"
            f"  extra in compiled    : {sorted(declared_always - expected['always'])}"
        )
        assert declared_conditional == expected["conditional"], (
            f"{tool} conditional fields differ from production's measured payload.\n"
            f"  production : {sorted(expected['conditional'])}\n"
            f"  compiled   : {sorted(declared_conditional)}"
        )


def test_the_declared_element_shape_equals_productions_measured_elements(
    compiled_plans, production_shapes
) -> None:
    """Array ELEMENT fields, compared against the probe's measured elements.

    Nothing checked these. The parity test skipped nested entries, and
    ``check_response_parity`` *subtracted* ``data_conditional`` from the top-level comparison
    rather than verifying it -- so the declared element names were treated as "ignore these"
    and the real elements were never inspected. The compiled ``search_tickets`` returned each
    ticket's ``body``, which production reads for relevance and projects away, and on the
    committed incident that body reads 'Photos attached; outer box was flattened in transit.'
    -- corroboration of the damage claim on the task whose refund reason is ``damaged``.

    The data was already measured by the probe. This is the comparison that was missing.
    """
    for tool, shape in production_shapes.items():
        for plan in compiled_plans:
            surface = _declared(plan, tool)
            assert surface is not None, tool
            declared = set(surface.data_conditional)
            assert declared == shape["element_conditional"], (
                f"{tool} data-conditional element fields differ from production's measured "
                f"elements.\n"
                f"  production : {sorted(shape['element_conditional'])}\n"
                f"  compiled   : {sorted(declared)}\n"
                f"  extra in compiled: {sorted(declared - shape['element_conditional'])}\n"
                f"An element field production projects away but the compiled world returns is "
                f"a capability Variant A never had -- and where its contents bear on the "
                f"task, it is an answer rather than a capability."
            )


def test_always_present_element_fields_are_either_produced_or_recorded_as_unobserved(
    compiled_plans, production_shapes
) -> None:
    """``get_order``'s line-item elements are ALWAYS present in production. Mine are not.

    This is the other half of the element question, and it must not be answered by
    misclassifying the fields as data-conditional -- the compiler rejects that, correctly,
    because the published map does not classify them that way.

    The honest position: no trace in the corpus observed a line item, so the compiled world
    returns ``line_items`` as null. That is a limit of the evidence, not a shape the compiler
    chose, and it has to be *recorded* rather than declared away. So this asserts the parity
    report says so, which is what puts it in the emitted manifest.
    """
    from nl2vf.compiler.response_parity import check_response_parity

    always_element = {
        tool: fields for tool, fields in
        ((t, s["element_always"]) for t, s in production_shapes.items()) if fields
    }
    assert "get_order" in always_element, (
        "production's get_order should report always-present line-item elements; if not, the "
        "probe changed and this test needs rereading rather than deleting"
    )

    plan = compiled_plans[0]
    report = check_response_parity(
        plan.task_id, plan.tools, plan.world, clock_iso=plan.clock_iso
    )
    unobserved = {finding.field for finding in report.degradations}
    assert "line_items" in unobserved, (
        f"the compiled world cannot produce line items and the parity report does not record "
        f"it as unobserved; recorded degradations: {sorted(unobserved)}. An absence the "
        f"evidence forces must be disclosed, not silently declared compliant."
    )


def test_the_emitted_elements_match_production_when_the_array_is_POPULATED(
    compiled_plans, production_shapes
) -> None:
    """And the actual emitted elements, not just the declaration -- on a MATCHING query.

    Declaring the right element names is not the same as returning them. This dispatches
    ``search_tickets`` with a query that really matches, because a query that matches nothing
    makes every element assertion pass for the wrong reason -- which is exactly how the
    ``body`` leak survived three guards.
    """
    import tempfile

    from nl2vf.compiler.faults import FaultReplayer
    from nl2vf.compiler.toolkit import dispatch
    from nl2vf.compiler.world import World

    expected = production_shapes["search_tickets"]["element_conditional"]
    plan = compiled_plans[0]
    with tempfile.TemporaryDirectory() as scratch:
        with World.create(Path(scratch) / "w", plan.world, clock=plan.clock_iso) as world:
            response = dispatch(
                plan.tool("search_tickets"),
                {"query": "crushed", "order_id": "ORD-100482"},
                world=world,
                faults=FaultReplayer([], {}),
            )
    tickets = response.payload.get("tickets") or []
    assert tickets, (
        "the query matched nothing, so this test proves nothing about element shape -- the "
        "vacuity that let the `body` leak through"
    )
    actual = set(tickets[0])
    assert actual == expected, (
        f"emitted ticket elements differ from production's.\n"
        f"  production: {sorted(expected)}\n"
        f"  emitted   : {sorted(actual)}\n"
        f"  extra     : {sorted(actual - expected)}"
    )


def test_an_unverified_element_shape_blocks_rather_than_reporting_faithful(
    compiled_plans,
) -> None:
    """Declaring element fields and never observing a populated array must BLOCK.

    The symmetric completion of ``unprobed_surface``, one level down. That finding made the
    TOOL layer state its own coverage; without this one the ELEMENT layer did not, so if the
    probe's query ever stopped matching, ``_element_findings`` returned nothing and the report
    said ``faithful=True`` with element shape unverified *and unrecorded*.

    This family has now produced six instances on this project, each one layer below where
    the previous fix landed: the neutrality probe's empty array, the parity probe's
    schema-refused query, three mutating tools never probed at all, and this. The pattern is
    always the same -- a check that cannot fail because it was never handed anything -- so it
    is closed symmetrically here rather than waiting for the seventh.

    Forced by monkeypatching the probe's query to something that matches nothing, which is
    exactly the condition the auditor demonstrated.
    """
    import nl2vf.compiler.response_parity as parity

    plan = compiled_plans[0]
    original = parity._matching_query
    try:
        parity._matching_query = lambda contract, world: "zzzznevermatches"  # noqa: ARG005
        report = parity.check_response_parity(
            plan.task_id, plan.tools, plan.world, clock_iso=plan.clock_iso
        )
    finally:
        parity._matching_query = original

    kinds = {finding.kind for finding in report.findings if finding.blocking}
    assert "unverified_element_shape" in kinds, (
        f"a never-matching probe left the element shape unverified without blocking; "
        f"findings were {[(f.kind, f.tool) for f in report.findings]}"
    )
    assert not report.faithful, (
        "the report claimed faithful=True while no populated array was ever observed, which "
        "is 'never looked' reported as 'matches production'"
    )
    # Coverage is still published, which is the point of taking checked_tools directly
    # rather than inferring coverage from an absence of findings.
    assert len(report.checked_tools) == 6, sorted(report.checked_tools)

    # And with the real probe it passes, so the block above is not unconditional.
    clean = parity.check_response_parity(
        plan.task_id, plan.tools, plan.world, clock_iso=plan.clock_iso
    )
    assert clean.faithful, [(f.kind, f.field) for f in clean.findings]


def test_the_published_conditional_map_agrees_with_the_probe(production_shapes) -> None:
    """The compiler consumes ``CONDITIONAL_RETURN_FIELDS``; it must match the same probe.

    Workload 1 asserts this on its side too. Checking it here as well is not duplication:
    it establishes that the constant this compiler reads and the measurement this test
    compares against are the same fact, so a disagreement cannot hide in the gap between
    two suites.
    """
    from workloads.ops_sql_agent.tools import CONDITIONAL_RETURN_FIELDS

    for tool, shape in production_shapes.items():
        published = {
            field
            for field, note in CONDITIONAL_RETURN_FIELDS.get(tool, {}).items()
            if "[]" not in field and note.startswith("argument-conditional")
        }
        assert published == shape["conditional"], (
            f"{tool}: CONDITIONAL_RETURN_FIELDS publishes {sorted(published)} as "
            f"argument-conditional, the probe measured {sorted(shape['conditional'])}"
        )


# --------------------------------------------------------------------------------------
# The clock field: pinned, not exempted
# --------------------------------------------------------------------------------------


def test_a_declared_clock_field_is_actually_returned(compiled_plans) -> None:
    """A tool that declares ``exposes_clock_as`` must put the key in the real payload.

    Every other test in this module compares DECLARATIONS against production. That is the
    right reference set, but it cannot see a tool whose declaration is honest and whose
    payload is not -- and that gap was real, not hypothetical. ``search_tickets`` was given
    ``exposes_clock_as="evaluated_as_of"`` and declared it on the surface, while its
    ``response_projection`` silently deleted the key again: ``_attach_clock`` runs inside
    ``_execute`` and the projection is applied afterwards in ``_shape_response``, where it
    acts as a filter. The compile passed, this module's comparison passed, and
    ``check_response_parity`` passed because it discarded this exact field from both sides
    of its own comparison as "a compiled addition".

    So the clock is dispatched for real here. A declared decision input the solver cannot
    read is the failure mode the whole module exists to prevent, and it reached the point of
    being checked by nothing.
    """
    import tempfile

    from nl2vf.compiler.faults import FaultReplayer
    from nl2vf.compiler.response_parity import probe_arguments
    from nl2vf.compiler.toolkit import dispatch
    from nl2vf.compiler.world import World

    checked: list[tuple[str, str]] = []
    for plan in compiled_plans:
        clock_tools = [t for t in plan.tools if t.binding.exposes_clock_as]
        assert clock_tools, (
            f"{plan.task_id} exposes the clock through no tool at all; the world's clock is a "
            f"decision input and a task that cannot report it grades a guess"
        )
        with tempfile.TemporaryDirectory(prefix="nl2vf-clock-") as scratch:
            with World.create(Path(scratch) / "world", plan.world, clock=plan.clock_iso) as live:
                replayer = FaultReplayer([], {})
                for contract in clock_tools:
                    key = contract.binding.exposes_clock_as
                    assert key is not None
                    arguments = probe_arguments(contract, plan.world, gates={})
                    assert arguments is not None, (
                        f"{contract.name} could not be probed, so this assertion would pass "
                        f"without measuring anything"
                    )
                    response = dispatch(contract, arguments, world=live, faults=replayer)
                    assert response.record.ok, f"{contract.name} probe errored: {response.payload}"
                    assert key in response.payload, (
                        f"{contract.name} declares exposes_clock_as={key!r} but the dispatched "
                        f"payload does not contain it: {sorted(response.payload)}. The clock "
                        f"was attached and then filtered out again, so the solver cannot read "
                        f"the instant its policy rule is stated in terms of."
                    )
                    assert response.payload[key] == plan.clock_iso, (
                        f"{contract.name} returned {key}={response.payload[key]!r}, which is "
                        f"not the task's pinned clock {plan.clock_iso!r}; a clock that is not "
                        f"the frozen one makes the task non-deterministic"
                    )
                    checked.append((plan.task_id, contract.name))

    assert len(checked) >= 3 * len(compiled_plans), (
        f"expected all three READ tools to expose the clock on every task, measured "
        f"{len(checked)} pairs across {len(compiled_plans)} task(s): {checked}"
    )


def test_a_projection_that_would_delete_the_clock_is_refused() -> None:
    """``ToolBinding`` must refuse ``exposes_clock_as`` outside its own projection.

    The configuration that shipped past three checks is rejected at construction now, so the
    trap cannot be re-entered by anyone adding a clock to a projected tool.
    """
    from nl2vf.compiler.plan import ResponseSurface, ToolBinding, ToolBindingKind

    with pytest.raises(ValueError, match="attached and then deleted"):
        ToolBinding(
            kind=ToolBindingKind.SEARCH,
            table="tickets",
            search_columns=["subject"],
            query_argument="query",
            exposes_clock_as="evaluated_as_of",
            response_projection=("tickets", "returned"),
            response_surface=ResponseSurface(
                always=("tickets", "returned", "evaluated_as_of"),
            ),
        )


def test_an_undeclared_clock_field_is_refused() -> None:
    """A clock the surface does not declare is the state that made it uncomparable."""
    from nl2vf.compiler.plan import ResponseSurface, ToolBinding, ToolBindingKind

    with pytest.raises(ValueError, match="must list it in `always`"):
        ToolBinding(
            kind=ToolBindingKind.READ_ONE,
            table="orders",
            key_columns={"order_id": "order_id"},
            exposes_clock_as="evaluated_as_of",
            response_surface=ResponseSurface(always=("order_id",)),
        )
