"""The model-facing surface seam (SPEC.md §3 invariant 1).

`render_model_surface(spec)` is the production definition of Variant A's inference-time
surface: exactly what an episode shows the model, rendered from `harness_spec.yaml` with no
HTTP, no server and no client lifecycle. A compiled `verifiers` Harness must match it
byte-for-byte, and it exists so that test can compare against the *real* production rendering
rather than a reconstruction of it — a reconstruction would pass while the real surface
diverged, which is the bug being guarded against.

The delegation is itself under test. Two code paths that each render the same surface will
drift, so `ToolBox.definitions()` must call the shared renderer rather than duplicate it.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from nl2vf.contracts import ToolSpec
from workloads.ops_sql_agent.agent import render_model_surface, render_system_prompt
from workloads.ops_sql_agent.chaos import ChaosPlan
from workloads.ops_sql_agent.generator import build_world
from workloads.ops_sql_agent.scenarios import get_scenario
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import ToolBox, render_tool_definitions


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------
# Shape and purity
# --------------------------------------------------------------------------------------


def test_the_surface_is_system_plus_tools(harness_spec) -> None:
    surface = render_model_surface(harness_spec)
    assert set(surface) == {"system", "tools"}
    assert surface["system"] == render_system_prompt(harness_spec)
    assert [tool["name"] for tool in surface["tools"]] == [t.name for t in harness_spec.tools]


def test_exactly_three_fields_reach_the_model(harness_spec) -> None:
    """`returns` must not appear. It is documentation, not a prompt surface (§3 invariant 1)."""
    for tool in render_model_surface(harness_spec)["tools"]:
        assert set(tool) == {"name", "description", "input_schema"}


def test_returns_prose_is_absent_from_the_whole_surface(harness_spec) -> None:
    """The regression guard for the divergence this seam was built to close.

    The compiled harness used to append `Returns: ...` to the model-facing description on the
    stated belief that production showed it. Production does not, and must not start to: that
    text is where `served_from_cache` and `evaluated_as_of` are defined, and putting it in
    front of the model would trivialise the stale-cache scenario.
    """
    blob = json.dumps(render_model_surface(harness_spec), sort_keys=True)
    declared = [tool.returns for tool in harness_spec.tools if tool.returns]
    assert declared, "the harness declares returns prose; this test is only meaningful if so"
    for returns in declared:
        assert returns not in blob
    assert "Returns:" not in blob


def test_the_surface_is_json_serialisable_and_hashable(harness_spec) -> None:
    """Two renderings have to be comparable and hashable for a byte-identity test."""
    surface = render_model_surface(harness_spec)
    assert json.loads(json.dumps(surface, sort_keys=True)) == surface
    assert _digest(surface) == _digest(render_model_surface(harness_spec))


def test_rendering_is_pure_and_needs_no_world(harness_spec) -> None:
    """No base_url, no HTTP client, no server — the whole reason the seam exists."""
    first = render_model_surface(harness_spec)
    second = render_model_surface(harness_spec)
    assert first == second


def test_mutating_the_surface_cannot_corrupt_the_loaded_spec(harness_spec) -> None:
    surface = render_model_surface(harness_spec)
    surface["tools"][0]["input_schema"]["properties"]["__injected__"] = {"type": "string"}
    clean = render_model_surface(harness_spec)
    assert "__injected__" not in clean["tools"][0]["input_schema"]["properties"]
    assert "__injected__" not in harness_spec.tools[0].json_schema["properties"]


# --------------------------------------------------------------------------------------
# Delegation — the guard the orchestrator required
# --------------------------------------------------------------------------------------


def test_toolbox_definitions_delegate_to_the_shared_renderer(harness_spec, services) -> None:
    """`ToolBox.definitions()` must call the shared renderer, not duplicate it."""
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        from_toolbox = toolbox.definitions()
    from_renderer = render_tool_definitions(harness_spec)
    assert from_toolbox == from_renderer


def test_toolbox_definitions_agree_with_the_surface(harness_spec, services) -> None:
    """The two public entry points must describe the same tools, field for field."""
    with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
        definitions = toolbox.definitions()
    surface = render_model_surface(harness_spec)
    assert [
        {"name": d.name, "description": d.description, "input_schema": d.input_schema}
        for d in definitions
    ] == surface["tools"]


def test_delegation_is_structural_not_coincidental(harness_spec, services) -> None:
    """Patching the shared renderer must change what ToolBox hands the model.

    If `definitions()` ever re-renders independently, this fails — which is the point. Equal
    outputs alone would not prove delegation; two duplicated implementations are equal right
    up until one is edited.
    """
    import workloads.ops_sql_agent.tools as tools_module

    sentinel = [
        tools_module.ToolDefinition(
            name="get_order", description="SENTINEL", input_schema={"type": "object"}
        )
    ]
    original = tools_module.render_tool_definitions
    try:
        tools_module.render_tool_definitions = lambda spec: sentinel
        with ToolBox(harness_spec, services.base_url, sleeper=lambda _: None) as toolbox:
            assert toolbox.definitions() == sentinel
    finally:
        tools_module.render_tool_definitions = original


def test_what_an_episode_actually_sends_matches_the_surface(harness_spec) -> None:
    """End-to-end: the agent's real inference call carries exactly this surface.

    Guards the seam against the subtler failure — that `render_model_surface` is correct but
    the agent loop sends something else.
    """
    from workloads.ops_sql_agent.agent import OpsAgent
    from workloads.ops_sql_agent.llm import ScriptedLLMClient, say

    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, ChaosPlan(), seed=1) as running:
            with ToolBox(harness_spec, running.base_url, sleeper=lambda _: None) as toolbox:
                llm = ScriptedLLMClient(steps=[say("no action needed")])
                OpsAgent(spec=harness_spec, toolbox=toolbox, llm=llm).run(scenario.user_turns)
                sent_system, _ = llm.calls[0]
                sent_tools = toolbox.definitions()
    finally:
        world.close()

    surface = render_model_surface(harness_spec)
    assert sent_system == surface["system"]
    assert [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        for t in sent_tools
    ] == surface["tools"]


# --------------------------------------------------------------------------------------
# Sensitivity — a byte-identity test is worthless if the surface ignores the spec
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "mutate"),
    [
        ("system_prompt", lambda s: s.model_copy(update={"system_prompt": "SENTINEL"})),
        (
            "tool description",
            lambda s: s.model_copy(
                update={
                    "tools": [
                        ToolSpec(
                            name=t.name,
                            description=("SENTINEL" if t.name == "get_order" else t.description),
                            json_schema=t.json_schema,
                            returns=t.returns,
                        )
                        for t in s.tools
                    ]
                }
            ),
        ),
        (
            "tool schema",
            lambda s: s.model_copy(
                update={
                    "tools": [
                        ToolSpec(
                            name=t.name,
                            description=t.description,
                            json_schema=(
                                {**t.json_schema, "title": "SENTINEL"}
                                if t.name == "get_order"
                                else t.json_schema
                            ),
                            returns=t.returns,
                        )
                        for t in s.tools
                    ]
                }
            ),
        ),
    ],
)
def test_the_surface_changes_when_a_prompt_visible_field_changes(
    harness_spec, field: str, mutate
) -> None:
    before = _digest(render_model_surface(harness_spec))
    after = _digest(render_model_surface(mutate(harness_spec)))
    assert before != after, f"the surface ignored a change to {field}"


def test_the_surface_does_not_change_when_returns_changes(harness_spec) -> None:
    """The other half of sensitivity, and the whole resolution of the divergence.

    `returns` is not prompt-visible, so editing it must leave the surface byte-identical. This
    is what made PR #12's declarations provably unable to trivialise any scenario.
    """
    mutated = harness_spec.model_copy(
        update={
            "tools": [
                ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    json_schema=tool.json_schema,
                    returns="COMPLETELY DIFFERENT RETURNS PROSE",
                )
                for tool in harness_spec.tools
            ]
        }
    )
    assert [t.returns for t in mutated.tools] != [t.returns for t in harness_spec.tools]
    assert _digest(render_model_surface(mutated)) == _digest(render_model_surface(harness_spec))
