"""Invariant 1 as an executable property: the model-facing surface, pinned from both ends.

SPEC.md §3 invariant 1 says the production agent and the compiled ``Harness`` consume one
``harness_spec.yaml`` with zero manual translation. That was previously a convention, and it
broke: ``_tool_description`` appended ``"Returns: {returns}"`` to the solver-visible
description with a docstring asserting production did the same. It does not.

Two properties here, and they pin the invariant from opposite directions:

**Equality** -- the compiled surface must equal what the production workload renders from the
same spec. That half imports Workload 1's ``render_model_surface`` seam and is skipped until
it is on ``main``. It deliberately does **not** reconstruct production's renderer: a test
that reproduces what it *thinks* production does can drift from production independently and
would then pass while the real surfaces diverge -- the same bug wearing a green test.

**Sensitivity** -- a ``returns`` edit must NOT move the surface digest, while a description,
schema or system-prompt edit MUST. This half needs nothing but our own rendering, so it runs
now, and it is the half that actually catches the divergence: a compiler that appends
``returns`` fails it immediately. Workload 1's seam asserts the same sensitivity on their
side, so the property is checked at both ends rather than assumed to meet in the middle.
"""

from __future__ import annotations

import pytest

from nl2vf.compiler.surface import (
    harness_model_facing_surface,
    model_facing_surface,
    surface_digest,
)
from nl2vf.harness import load_harness_spec
from tests.conftest import REPO_ROOT

HARNESS = load_harness_spec(REPO_ROOT / "harness_spec.yaml")


# --------------------------------------------------------------------------------------
# Sensitivity: what may and may not move the digest
# --------------------------------------------------------------------------------------


def test_editing_returns_does_not_change_the_model_facing_digest() -> None:
    """``returns`` is documentation and Tier 3 input, never a prompt surface.

    This is the test that fails the moment anything appends ``returns`` to the description.
    Verified to fail against the pre-fix rendering before being accepted -- a guard that has
    never been observed failing is not yet known to be a guard.
    """
    baseline = surface_digest(harness_model_facing_surface(HARNESS))

    edited_tools = [
        tool.model_copy(
            update={
                "returns": (
                    "COMPLETELY REWRITTEN: now also returns served_from_cache and "
                    "evaluated_as_of, plus a long explanation nobody should ever see."
                )
            }
        )
        if tool.name == "lookup_refund_policy"
        else tool
        for tool in HARNESS.tools
    ]
    edited = HARNESS.model_copy(update={"tools": edited_tools})

    assert edited.tool("lookup_refund_policy").returns != HARNESS.tool(
        "lookup_refund_policy"
    ).returns, "the fixture must actually change `returns`, or this test proves nothing"
    assert surface_digest(harness_model_facing_surface(edited)) == baseline, (
        "editing `returns` moved the model-facing digest, so it is reaching the solver. "
        "It must not: production's tool definition is {name, description, input_schema} "
        "and never carries `returns`, so a compiled Variant A that sees it is not the "
        "baseline §6 measures on the compiled holdout."
    )


@pytest.mark.parametrize("surface", ["system_prompt", "description", "json_schema"])
def test_editing_a_real_prompt_surface_does_change_the_digest(surface: str) -> None:
    """The other half: a digest insensitive to everything would pass vacuously.

    Invariant 1 enumerates the shared surfaces, and each of these is one of them -- so an
    edit to any must be visible, or the digest is not measuring the thing it claims to.
    """
    baseline = surface_digest(harness_model_facing_surface(HARNESS))

    if surface == "system_prompt":
        edited = HARNESS.model_copy(
            update={"system_prompt": HARNESS.system_prompt + "\n\nAn added instruction."}
        )
    else:
        update = (
            {"description": "A different description."}
            if surface == "description"
            else {
                "json_schema": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                    "additionalProperties": False,
                }
            }
        )
        edited = HARNESS.model_copy(
            update={
                "tools": [
                    tool.model_copy(update=update) if tool.name == "get_order" else tool
                    for tool in HARNESS.tools
                ]
            }
        )

    assert surface_digest(harness_model_facing_surface(edited)) != baseline, (
        f"editing {surface} did not change the model-facing digest, so the digest is not "
        f"actually covering a surface invariant 1 names as shared"
    )


def test_the_surface_carries_exactly_the_production_keys() -> None:
    """``{name, description, input_schema}`` and nothing more.

    A fourth key would be something the compiled solver is told and production's is not,
    whatever it happened to contain.
    """
    surface = harness_model_facing_surface(HARNESS)
    assert set(surface) == {"system", "tools"}
    for tool in surface["tools"]:
        assert set(tool) == {"name", "description", "input_schema"}, (
            f"unexpected key(s) {sorted(set(tool) - {'name', 'description', 'input_schema'})} "
            f"in the model-facing tool definition"
        )
    # Deliberately NOT `"returns" not in repr(surface)`: several descriptions legitimately
    # use the word (search_tickets' own text begins "Full-text search ... Returns a possibly
    # empty or partial array"), so that check fails on correct output. The precise property
    # is that no tool's declared `returns` VALUE appears in what the solver is shown.
    for tool in HARNESS.tools:
        rendered = next(t for t in surface["tools"] if t["name"] == tool.name)
        assert tool.returns, f"{tool.name} declares no returns; adjust this test"
        assert tool.returns not in rendered["description"], (
            f"{tool.name}'s declared `returns` text appears in its model-facing "
            f"description, so the solver is being told something production never tells it"
        )


def test_tool_order_is_part_of_the_surface() -> None:
    """Reordering the YAML's tools is a real change the model can see, so it must show up."""
    baseline = surface_digest(harness_model_facing_surface(HARNESS))
    reordered = HARNESS.model_copy(update={"tools": list(reversed(HARNESS.tools))})
    assert surface_digest(harness_model_facing_surface(reordered)) != baseline


# --------------------------------------------------------------------------------------
# Equality against production's own renderer (awaits PR #14)
# --------------------------------------------------------------------------------------


def _production_surface(spec):
    """Production's renderer, or ``None`` until the seam is on ``main``."""
    try:
        from workloads.ops_sql_agent.agent import render_model_surface
    except ImportError:
        return None
    return render_model_surface(spec)


def test_the_compiled_surface_equals_what_production_renders() -> None:
    """Invariant 1's equality half, against production's own code path.

    Compares the compiled plan's declared surface with ``render_model_surface(spec)``. The
    comparison is on the **declared** schema, which is what production sends to the model
    and what the Tier 3 guard enforces. The MCP-*advertised* schema is a separate artefact
    -- ``verifiers`` offers no way to hand MCP a literal JSON Schema, so it is derived from a
    Python signature and gains a ``title`` per property while losing
    ``additionalProperties: false``. Claiming byte-identity there would be false in exactly
    the way the ``returns`` docstring was false; that delta is bounded semantically instead,
    by ``unexpected_schema_divergence``, which refuses to emit a package whose advertised
    types, patterns, enums, bounds or required list differ from the declared ones.
    """
    production = _production_surface(HARNESS)
    if production is None:
        pytest.skip(
            "workloads.ops_sql_agent.agent.render_model_surface is not available yet "
            "(PR #14). The sensitivity tests above cover the `returns` divergence "
            "meanwhile; this asserts equality against production's own renderer, and is "
            "deliberately not reconstructed here -- a reconstructed expectation can drift "
            "from production and pass while the surfaces diverge."
        )
    compiled = harness_model_facing_surface(HARNESS)
    assert compiled == production, (
        "the compiled model-facing surface differs from what production renders from the "
        "same harness_spec.yaml (SPEC.md §3 invariant 1)"
    )
    assert surface_digest(compiled) == surface_digest(production)


def test_an_emitted_package_renders_the_same_surface_as_the_harness() -> None:
    """The surface survives compilation: plan in, same bytes out.

    Guards the step between ``harness_spec.yaml`` and the emitted ``plans/*.json`` -- the
    place a translation could creep in even with the renderer correct.
    """
    from nl2vf.compiler.plan import TaskPlan

    packages = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert packages, "no compiled taskset is committed"
    expected = harness_model_facing_surface(HARNESS)
    for path in packages:
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        assert model_facing_surface(plan) == expected, (
            f"{path.name}'s compiled surface differs from harness_spec.yaml's"
        )
