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

from pathlib import Path

import pytest

from nl2vf.compiler.surface import (
    INVARIANT1_SURFACES,
    enforced_surface,
    harness_enforced_surface,
    harness_invariant1_surface,
    harness_model_facing_surface,
    model_facing_surface,
    surface_digest,
    uncarried_surfaces,
)
from nl2vf.harness import load_harness_spec
from tests.conftest import REPO_ROOT

HARNESS = load_harness_spec(REPO_ROOT / "harness_spec.yaml")


def _production_system(spec):
    """Production's own system renderer -- never a reimplementation of it."""
    from workloads.ops_sql_agent.agent import render_model_surface

    return str(render_model_surface(spec)["system"])


def _surface(spec):
    """Our model-facing surface for ``spec``, rendered the way production renders it."""
    return harness_model_facing_surface(spec, render_system=_production_system)


# --------------------------------------------------------------------------------------
# Sensitivity: what may and may not move the digest
# --------------------------------------------------------------------------------------


def test_editing_returns_does_not_change_the_model_facing_digest() -> None:
    """``returns`` is documentation and Tier 3 input, never a prompt surface.

    This is the test that fails the moment anything appends ``returns`` to the description.
    Verified to fail against the pre-fix rendering before being accepted -- a guard that has
    never been observed failing is not yet known to be a guard.
    """
    baseline = surface_digest(_surface(HARNESS))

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
    assert surface_digest(_surface(edited)) == baseline, (
        "editing `returns` moved the model-facing digest, so it is reaching the solver. "
        "It must not: production's tool definition is {name, description, input_schema} "
        "and never carries `returns`, so a compiled Variant A that sees it is not the "
        "baseline §6 measures on the compiled holdout."
    )


def test_editing_returns_does_not_change_the_compiled_digest() -> None:
    """The same property on the COMPILED side, which is where the bug actually lived.

    The harness-side test above cannot catch the ``returns`` append, and finding that out was
    worth more than the test itself. ``harness_model_facing_surface`` reads ``tool.description``
    straight off the spec, so it never calls :func:`tool_description` -- the one function that
    did the appending. Restoring the bug leaves that test green and fails only here.

    So the guard for the exact divergence it was written for was not exercising the code path
    that produced it: a test that passes for a reason unrelated to the property it names. This
    one mutates ``returns`` on a compiled :class:`ToolContract` and digests the surface through
    the compiled renderer, which is the path a solver's tool list is actually built from.
    """
    from nl2vf.compiler.plan import TaskPlan

    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert paths, "no compiled taskset is committed"
    plan = TaskPlan.model_validate_json(paths[0].read_text(encoding="utf-8"))
    baseline = surface_digest(model_facing_surface(plan))

    edited_tools = [
        contract.model_copy(
            update={
                "returns": (
                    "COMPLETELY REWRITTEN: also returns served_from_cache and evaluated_as_of, "
                    "plus remediation hints no production agent is ever shown."
                )
            }
        )
        if contract.name == "lookup_refund_policy"
        else contract
        for contract in plan.tools
    ]
    edited = plan.model_copy(update={"tools": edited_tools})

    assert edited.tool("lookup_refund_policy").returns != plan.tool(
        "lookup_refund_policy"
    ).returns, "the fixture must actually change `returns`, or this test proves nothing"
    assert surface_digest(model_facing_surface(edited)) == baseline, (
        "editing a compiled tool's `returns` moved the model-facing digest, so the compiler "
        "is putting it in front of the solver again"
    )


@pytest.mark.parametrize(
    "surface", ["system_prompt", "description", "json_schema", "exemplars"]
)
def test_editing_a_real_prompt_surface_does_change_the_digest(surface: str) -> None:
    """The other half: a digest insensitive to everything would pass vacuously.

    Invariant 1 enumerates the shared surfaces, and each of these is one of them -- so an
    edit to any must be visible, or the digest is not measuring the thing it claims to.
    """
    baseline = surface_digest(_surface(HARNESS))

    if surface == "system_prompt":
        edited = HARNESS.model_copy(
            update={"system_prompt": HARNESS.system_prompt + "\n\nAn added instruction."}
        )
    elif surface == "exemplars":
        # Exemplars are a shared surface invariant 1 names and Variant B3 co-evolves, and
        # production renders them into the system text. Omitting them is exactly the
        # divergence this file caught, so an exemplar edit MUST move the digest -- otherwise
        # B3's exemplar mutations would be invisible on the compiled holdout.
        edited = HARNESS.model_copy(
            update={
                "exemplars": [
                    exemplar.model_copy(update={"situation": "A different situation."})
                    if index == 0
                    else exemplar
                    for index, exemplar in enumerate(HARNESS.exemplars)
                ]
            }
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

    assert surface_digest(_surface(edited)) != baseline, (
        f"editing {surface} did not change the model-facing digest, so the digest is not "
        f"actually covering a surface invariant 1 names as shared"
    )


def test_the_surface_carries_exactly_the_production_keys() -> None:
    """``{name, description, input_schema}`` and nothing more.

    A fourth key would be something the compiled solver is told and production's is not,
    whatever it happened to contain.
    """
    surface = _surface(HARNESS)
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
    baseline = surface_digest(_surface(HARNESS))
    reordered = HARNESS.model_copy(update={"tools": list(reversed(HARNESS.tools))})
    assert surface_digest(_surface(reordered)) != baseline


# --------------------------------------------------------------------------------------
# Equality against production's own renderer (awaits PR #14)
# --------------------------------------------------------------------------------------


def test_the_compiled_surface_equals_what_production_renders() -> None:
    """Invariant 1's equality half, against production's own renderer.

    This is the test that earned its place: on its first run it failed, and not on the
    ``returns`` divergence it was written for. Production's system surface is
    ``spec.system_prompt`` **plus a rendered "# Worked examples" section built from
    ``spec.exemplars``** -- 6181 characters against the 1741 the compiler was emitting. The
    compiled Variant A was missing the few-shot exemplars that invariant 1 names as a shared
    surface and that Variant B3 co-evolves, so compiled Baseline A was weaker than
    production's (inflating B3's apparent headroom) and B3's exemplar mutations would have
    had no effect on the compiled holdout at all.

    A reconstructed expectation would not have caught it: asserting
    ``system == spec.system_prompt`` looks obviously right and is wrong. Comparing against
    production's own code path is the whole point.

    The comparison is on the **declared** schema, which is what production sends and what
    Tier 3 enforces. The MCP-*advertised* schema is a separate artefact -- ``verifiers``
    offers no way to hand MCP a literal JSON Schema, so it is derived from a Python
    signature and gains a ``title`` per property while losing ``additionalProperties:
    false``. Claiming byte-identity there would be false in the same way the ``returns``
    docstring was false; that delta is bounded semantically by
    ``unexpected_schema_divergence`` instead.
    """
    from workloads.ops_sql_agent.agent import render_model_surface

    production = render_model_surface(HARNESS)
    compiled = _surface(HARNESS)
    assert compiled == production, (
        "the compiled model-facing surface differs from what production renders from the "
        "same harness_spec.yaml (SPEC.md §3 invariant 1)"
    )
    assert surface_digest(compiled) == surface_digest(production)


# --------------------------------------------------------------------------------------
# All FIVE surfaces, not four
# --------------------------------------------------------------------------------------


def _compiled_plans():
    """The COMMITTED plans, which are the artifact an installed taskset actually serves."""
    from nl2vf.compiler.plan import TaskPlan

    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert paths, "no compiled taskset is committed"
    return [
        (path, TaskPlan.model_validate_json(path.read_text(encoding="utf-8")))
        for path in paths
    ]


def _freshly_compiled_plans():
    """The same property, bound to a FRESH compile instead of the committed artifact.

    Both are needed, and the distinction is a weakness an auditor named. The committed-plan
    tests go red only *after* recompiling, so a stale artifact can mask a compiler that has
    stopped carrying a surface: delete the field from the compiler and the committed plans
    still have it, so the test stays green until someone recompiles. That is a weaker
    guarantee than the other three invariant-1 surfaces have, which are compared against
    production's renderer directly.

    These fixtures close it by compiling in-process, so the assertion is about what the
    compiler *does now*. The committed-artifact versions stay, because they are what an
    installed package serves and they catch the opposite failure -- a correct compiler whose
    emitted artifact was never regenerated.
    """
    import tempfile

    from nl2vf.compiler.fixtures import FIXTURE_HOLDOUT_LOCK, ops_sql_incident_bundle
    from nl2vf.compiler.pipeline import compile_incident
    from nl2vf.compiler.plan import GradingProfile, TaskPlan

    with tempfile.TemporaryDirectory(prefix="nl2vf-fresh-") as scratch:
        outcome = compile_incident(
            ops_sql_incident_bundle(),
            harness=HARNESS,
            out_dir=Path(scratch),
            holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
            profile=GradingProfile.SHARED_WORKSPACE,
            research_log=None,
        )
        assert outcome.package_dir is not None
        return [
            (path.name, TaskPlan.model_validate_json(path.read_text(encoding="utf-8")))
            for path in sorted(Path(outcome.package_dir).glob("*/plans/*.json"))
        ]


FRESH_PLANS = _freshly_compiled_plans()


@pytest.mark.parametrize("name_and_plan", FRESH_PLANS, ids=lambda item: item[0])
def test_a_freshly_compiled_task_carries_all_five_surfaces(name_and_plan) -> None:
    """The compiler, not the artifact. Red the moment the compiler stops carrying a surface.

    Without this, removing ``pre_tool_validators=...`` from the compiler would leave every
    invariant-1 test green until someone happened to recompile -- and "recompile before
    trusting the test" is not a property.
    """
    name, plan = name_and_plan
    missing = uncarried_surfaces(plan)
    assert not missing, f"freshly compiled {name} omits invariant-1 surface(s): {missing}"


@pytest.mark.parametrize("name_and_plan", FRESH_PLANS, ids=lambda item: item[0])
def test_a_freshly_compiled_tasks_enforced_surfaces_equal_the_artifact(name_and_plan) -> None:
    """And byte-for-byte against ``harness_spec.yaml``, from the compiler's live output."""
    name, plan = name_and_plan
    assert enforced_surface(plan) == harness_enforced_surface(HARNESS), (
        f"freshly compiled {name}'s enforced surfaces differ from harness_spec.yaml"
    )


@pytest.mark.parametrize("name_and_plan", FRESH_PLANS, ids=lambda item: item[0])
def test_a_freshly_compiled_tasks_shown_surface_equals_productions(name_and_plan) -> None:
    """The SHOWN surfaces, also bound to a fresh compile rather than the committed artifact.

    This closes the last corner of the stale-artifact mask. The byte-identity test below
    reads ``compiled_tasksets/``, so a change to the system-prompt renderer stays invisible
    until someone recompiles -- the identical weakness an auditor identified for the two
    enforced surfaces, still open for the other three. Both halves are needed: that one
    proves the shipped artifact is right, this one proves the compiler is.

    Measured consequence: with this in place, deleting the recipe's exemplar renderer fails
    four tests rather than three. The missing fourth was not a miscount on anyone's part --
    it was a guard that did not exist.
    """
    name, plan = name_and_plan
    from workloads.ops_sql_agent.agent import render_model_surface

    assert model_facing_surface(plan) == render_model_surface(HARNESS), (
        f"freshly compiled {name}'s model-facing surface differs from what production "
        f"renders from the same harness_spec.yaml"
    )
    assert "# Worked examples" in plan.system_prompt, (
        f"freshly compiled {name} omits the rendered exemplars, so Variant B3's exemplar "
        f"mutations would be inert on the compiled holdout"
    )


def test_the_guard_covers_every_surface_invariant_1_enumerates() -> None:
    """The guard must be *about* five surfaces, not four plus an omission.

    Meta-check on the test file itself, and it is here because the omission was invisible
    exactly where it mattered: every assertion in this module compared what the model is
    SHOWN, and the two missing surfaces are the two the model is never shown. A comparison
    cannot fail on a field it does not read, so four-of-five looked identical to five-of-five
    from inside the test.
    """
    assert set(INVARIANT1_SURFACES) == {
        "system_prompt",
        "tool_schemas_and_descriptions",
        "pre_tool_validators",
        "retry_policy",
        "exemplars",
    }, "the enumerated surfaces no longer match SPEC.md §3 invariant 1"


@pytest.mark.parametrize("path_and_plan", _compiled_plans(), ids=lambda item: item[0].name)
def test_every_compiled_task_carries_all_five_invariant_1_surfaces(path_and_plan) -> None:
    """No invariant-1 surface may reach the compiled task not at all.

    Written to FAIL first, and it did: both ``pre_tool_validators`` and ``retry_policy`` were
    uncarried, so compiled Variant A ran without production's five deterministic guardrails
    and without its declared retry behaviour. That is a weaker baseline than production's --
    the third instance of the same defect after the exemplar omission -- and it silently
    disables half of Variant B3's mutation space, since B3 co-evolves those two surfaces and
    an inert mutation surface makes B3 look barely better than B2 for a mechanical reason.

    Loud by construction: :func:`uncarried_surfaces` names what is missing, so an unsupported
    surface is a red test rather than an undisclosed asymmetry.
    """
    path, plan = path_and_plan
    missing = uncarried_surfaces(plan)
    assert not missing, (
        f"{path.name} carries {len(INVARIANT1_SURFACES) - len(missing)} of "
        f"{len(INVARIANT1_SURFACES)} invariant-1 surfaces; missing: {missing}"
    )


@pytest.mark.parametrize("path_and_plan", _compiled_plans(), ids=lambda item: item[0].name)
def test_the_enforced_surfaces_equal_the_harness_artifact(path_and_plan) -> None:
    """And byte-for-byte, like the shown ones -- not merely present.

    A carried-but-paraphrased validator is the ``returns`` bug again: it would look carried
    and enforce something production does not. The comparison is on the serialized contracts
    models, so a changed error string, a flipped ``blocking`` or a different ``max_attempts``
    all fail.
    """
    path, plan = path_and_plan
    assert enforced_surface(plan) == harness_enforced_surface(HARNESS), (
        f"{path.name}'s enforced invariant-1 surfaces differ from harness_spec.yaml"
    )


@pytest.mark.parametrize("surface", ["pre_tool_validators", "retry_policy"])
def test_editing_an_enforced_surface_changes_the_full_digest(surface: str) -> None:
    """Sensitivity for the two new surfaces, in both directions.

    Without this the five-surface digest could carry them and still not measure them, which
    is the failure mode that let four-of-five pass as complete.
    """
    baseline = surface_digest(harness_invariant1_surface(HARNESS, render_system=_production_system))

    if surface == "pre_tool_validators":
        edited = HARNESS.model_copy(
            update={
                "pre_tool_validators": [
                    validator.model_copy(update={"blocking": not validator.blocking})
                    if index == 0
                    else validator
                    for index, validator in enumerate(HARNESS.pre_tool_validators)
                ]
            }
        )
    else:
        edited = HARNESS.model_copy(
            update={
                "retry_policy": HARNESS.retry_policy.model_copy(
                    update={"max_attempts": HARNESS.retry_policy.max_attempts + 1}
                )
            }
        )

    assert surface_digest(
        harness_invariant1_surface(edited, render_system=_production_system)
    ) != baseline, (
        f"editing {surface} did not move the five-surface digest, so the digest is not "
        f"covering a surface invariant 1 names as shared -- which is how two of them stayed "
        f"uncarried with every test green"
    )


def test_the_emitted_package_carries_productions_surface_byte_for_byte() -> None:
    """And the artifact on disk, not just the renderer.

    Guards the step between ``harness_spec.yaml`` and the emitted ``plans/*.json`` -- the
    place a translation can creep in even with both renderers correct. This is what proves
    an installed taskset puts production's surface in front of the solver.
    """

    from nl2vf.compiler.plan import TaskPlan
    from workloads.ops_sql_agent.agent import render_model_surface

    production = render_model_surface(HARNESS)
    plans = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert plans, "no compiled taskset is committed"
    for path in plans:
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        compiled = model_facing_surface(plan)
        assert compiled == production, (
            f"{path.name}'s compiled model-facing surface differs from production's"
        )
        assert "# Worked examples" in compiled["system"], (
            "the compiled system prompt omits the rendered exemplars, so Variant B3's "
            "exemplar mutations would be invisible on the compiled holdout"
        )
