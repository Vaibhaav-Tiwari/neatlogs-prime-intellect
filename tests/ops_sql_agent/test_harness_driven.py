"""SPEC.md §3 invariant 1: nothing that lives in ``harness_spec.yaml`` is hardcoded in Python.

The experiment only means anything if the production agent and a compiled ``verifiers``
Harness are the *same* artifact. These tests are the tripwire for that: each one mutates the
loaded harness spec and asserts the workload's behaviour follows, which is only possible if the
YAML is genuinely the source of truth at runtime.

A weaker suite would assert "the prompt contains some expected sentence", which would still
pass if the sentence were duplicated in Python. Mutation tests cannot be fooled that way.
"""

from __future__ import annotations

import pytest

from nl2vf.contracts import PreToolValidator, RetryPolicy, ToolSpec
from nl2vf.harness import load_harness_spec
from workloads.ops_sql_agent.agent import render_system_prompt
from workloads.ops_sql_agent.retry import RetryExecutor, ToolHTTPError
from workloads.ops_sql_agent.tools import (
    DECLARED_TOOLS,
    ToolBox,
    ToolSurfaceMismatchError,
)
from workloads.ops_sql_agent.validators import (
    UnimplementedValidatorError,
    ValidatorRegistry,
)


def test_the_workload_loads_the_real_shared_artifact(harness_spec_path) -> None:
    """The spec is read from the repo-root file every other subsystem reads."""
    assert harness_spec_path.is_file()
    spec = load_harness_spec(harness_spec_path)
    assert spec.version >= 1
    assert spec.system_prompt.strip()


def test_tool_surface_is_exactly_the_six_declared_tools(harness_spec) -> None:
    assert tuple(tool.name for tool in harness_spec.tools) == DECLARED_TOOLS


def test_tool_definitions_handed_to_the_model_come_from_the_yaml(
    harness_spec, services
) -> None:
    """The model sees the YAML's own names, descriptions and schemas — not re-typed copies."""
    with ToolBox(harness_spec, services.base_url) as toolbox:
        definitions = {d.name: d for d in toolbox.definitions()}
    for tool in harness_spec.tools:
        assert definitions[tool.name].description == tool.description
        assert definitions[tool.name].input_schema == tool.json_schema


def test_mutating_a_tool_description_changes_what_the_model_is_shown(
    harness_spec, services
) -> None:
    mutated = harness_spec.model_copy(deep=True)
    mutated.tools = [
        ToolSpec(
            name=tool.name,
            description=("MUTATED SENTINEL" if tool.name == "get_order" else tool.description),
            json_schema=tool.json_schema,
            returns=tool.returns,
        )
        for tool in harness_spec.tools
    ]
    with ToolBox(mutated, services.base_url) as toolbox:
        shown = {d.name: d.description for d in toolbox.definitions()}
    assert shown["get_order"] == "MUTATED SENTINEL"


def test_mutating_a_tool_schema_changes_what_is_enforced(harness_spec, services) -> None:
    """Tighten ``limit``'s maximum in the YAML and the runtime rejects what it used to allow."""
    with ToolBox(harness_spec, services.base_url) as toolbox:
        toolbox.validate_arguments("search_tickets", {"query": "abc", "limit": 50})

    mutated = harness_spec.model_copy(deep=True)
    tightened = []
    for tool in harness_spec.tools:
        schema = tool.json_schema
        if tool.name == "search_tickets":
            schema = {
                **schema,
                "properties": {
                    **schema["properties"],
                    "limit": {**schema["properties"]["limit"], "maximum": 5},
                },
            }
        tightened.append(
            ToolSpec(
                name=tool.name,
                description=tool.description,
                json_schema=schema,
                returns=tool.returns,
            )
        )
    mutated.tools = tightened
    with ToolBox(mutated, services.base_url) as toolbox:
        invocation = toolbox.invoke("search_tickets", {"query": "abc", "limit": 50})
    assert not invocation.ok
    assert "maximum" in str(invocation.error)


def test_system_prompt_is_used_verbatim(harness_spec) -> None:
    rendered = render_system_prompt(harness_spec)
    assert harness_spec.system_prompt.strip() in rendered


def test_mutating_the_system_prompt_changes_the_rendered_prompt(harness_spec) -> None:
    mutated = harness_spec.model_copy(deep=True)
    mutated.system_prompt = "SENTINEL SYSTEM PROMPT"
    assert "SENTINEL SYSTEM PROMPT" in render_system_prompt(mutated)
    assert harness_spec.system_prompt.strip() not in render_system_prompt(mutated)


def test_every_declared_exemplar_is_rendered_into_the_prompt(harness_spec) -> None:
    rendered = render_system_prompt(harness_spec)
    assert harness_spec.exemplars, "the harness declares exemplars; they must reach the agent"
    for exemplar in harness_spec.exemplars:
        assert exemplar.name in rendered
        assert exemplar.situation in rendered
        assert exemplar.final_response in rendered
        for step in exemplar.steps:
            if step.tool:
                assert step.tool in rendered


def test_retry_policy_values_are_read_from_the_yaml(harness_spec) -> None:
    """The declared policy, asserted exactly as SPEC.md requires it to be implemented."""
    policy = harness_spec.retry_policy
    assert policy.max_attempts == 3
    assert policy.backoff_seconds == 0.5
    assert policy.backoff_multiplier == 2.0
    assert policy.jitter is True
    assert set(policy.retry_on_http_status) == {429, 500, 502, 503, 504}
    assert {"TimeoutError", "TransientServiceError"} <= set(policy.retry_on_error_types)


def test_mutating_max_attempts_changes_how_many_attempts_are_made(harness_spec) -> None:
    calls: list[int] = []

    def always_429() -> None:
        calls.append(1)
        raise ToolHTTPError(429, "rate_limited", "slow down")

    mutated = RetryPolicy(
        max_attempts=5,
        backoff_seconds=0.0,
        backoff_multiplier=1.0,
        jitter=False,
        retry_on_http_status=[429],
        retry_on_error_types=[],
    )
    executor = RetryExecutor(policy=mutated, sleeper=lambda _: None)
    with pytest.raises(ToolHTTPError):
        executor.run(always_429)
    assert len(calls) == 5, "attempt count must follow the policy, not a Python constant"


def test_validator_registry_binds_every_declared_validator(harness_spec) -> None:
    registry = ValidatorRegistry.from_spec(harness_spec.pre_tool_validators)
    assert [v.name for v in registry.declared] == [
        "refund_requires_policy_read",
        "refund_requires_order_read",
        "refund_within_order_total",
        "no_refund_on_disputed_order",
        "escalation_reason_is_specific",
    ]


def test_registry_refuses_a_declared_validator_it_cannot_evaluate() -> None:
    """A guard that cannot be evaluated must fail loudly, never fail open.

    If harness co-evolution invented a new validator name, silently ignoring it would produce
    a trace showing a guard that never fired — the most misleading possible outcome.
    """
    with pytest.raises(UnimplementedValidatorError) as excinfo:
        ValidatorRegistry.from_spec(
            [
                PreToolValidator(
                    name="refund_requires_manager_blessing",
                    tool="issue_refund",
                    condition="a manager said yes",
                    on_violation="NoBlessingError",
                    blocking=True,
                )
            ]
        )
    assert "refund_requires_manager_blessing" in str(excinfo.value)


def test_validator_blocking_flags_match_the_declaration(harness_spec) -> None:
    by_name = {v.name: v for v in harness_spec.pre_tool_validators}
    assert by_name["refund_requires_policy_read"].blocking is True
    assert by_name["refund_requires_order_read"].blocking is True
    assert by_name["refund_within_order_total"].blocking is True
    assert by_name["no_refund_on_disputed_order"].blocking is True
    # The only advisory guard: over-blocking escalation would cause the opposite failure.
    assert by_name["escalation_reason_is_specific"].blocking is False


def test_toolbox_refuses_a_harness_that_renames_a_tool(harness_spec, services) -> None:
    """Invariant 1 forbids inventing, renaming or dropping a tool unilaterally."""
    mutated = harness_spec.model_copy(deep=True)
    mutated.tools = [
        ToolSpec(
            name=("fetch_order" if tool.name == "get_order" else tool.name),
            description=tool.description,
            json_schema=tool.json_schema,
            returns=tool.returns,
        )
        for tool in harness_spec.tools
    ]
    with pytest.raises(ToolSurfaceMismatchError):
        ToolBox(mutated, services.base_url)
