"""Harness artifact tests (SPEC.md §3 invariant 1).

The committed ``harness_spec.yaml`` is the single artifact both production and the compiled
``verifiers`` Harness consume, and optimizers rewrite it mechanically. So these tests pin
byte-stability of the round-trip and the provenance stamping that makes a mutation chain
auditable.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nl2vf.contracts import (
    SCHEMA_VERSION,
    Exemplar,
    ExemplarStep,
    HarnessSpec,
    OptimizerId,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)
from nl2vf.harness import (
    bump_version,
    dump_harness_spec,
    dumps_harness_spec,
    load_harness_spec,
    loads_harness_spec,
    mutate_harness_spec,
)

MUTATED_AT = datetime(2026, 11, 6, 8, 30, tzinfo=UTC)


def minimal_spec() -> HarnessSpec:
    return HarnessSpec(
        system_prompt="You are a careful ops agent.\nAlways read the policy first.",
        tools=[
            ToolSpec(
                name="get_order",
                description="Read one order by id.",
                json_schema={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
            )
        ],
        pre_tool_validators=[
            PreToolValidator(
                name="order_id_present",
                tool="get_order",
                condition="arguments.order_id is a non-empty string",
                on_violation="MissingOrderIdError: order_id is required.",
            )
        ],
        retry_policy=RetryPolicy(max_attempts=3, retry_on_http_status=[429, 503]),
        exemplars=[
            Exemplar(
                name="retry_after_429",
                situation="The first call is rate limited.",
                user_input="Where is my order ORD-100482?",
                steps=[
                    ExemplarStep(
                        tool="get_order",
                        arguments={"order_id": "ORD-100482"},
                        observation="HTTP 429 rate_limited.",
                        thought="Transient.\nRetry the identical call.",
                    )
                ],
                final_response="Your order ORD-100482 is out for delivery.",
            )
        ],
    )


# --------------------------------------------------------------------------------------
# The committed artifact
# --------------------------------------------------------------------------------------


def test_committed_harness_spec_loads_and_is_a_usable_skeleton(repo_root: Path) -> None:
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    # Not `== SCHEMA_VERSION`: the artifact records the version it was WRITTEN with, which is
    # the whole point of the field, so it legitimately lags the code after a minor bump. What
    # must hold is that the major versions agree -- a major bump invalidates the artifact.
    assert spec.schema_version
    assert spec.schema_version.split(".")[0] == SCHEMA_VERSION.split(".")[0], (
        f"harness_spec.yaml was written with schema {spec.schema_version}, which is "
        f"major-incompatible with the current {SCHEMA_VERSION}; regenerate it"
    )
    assert spec.version >= 1
    assert "\n" in spec.system_prompt, "the production system prompt should be a real prompt"
    assert spec.tools, "harness must declare the production tools"
    assert spec.pre_tool_validators, "harness must declare deterministic pre-tool guardrails"
    assert spec.exemplars, "harness must carry failure-recovery exemplars"
    assert spec.retry_policy.retry_on_http_status, "retry policy must cover transient faults"
    for tool in spec.tools:
        assert tool.json_schema.get("type") == "object"
        assert "properties" in tool.json_schema
    assert spec.tool("get_order").description


def test_committed_harness_spec_is_already_in_canonical_form(repo_root: Path) -> None:
    path = repo_root / "harness_spec.yaml"
    original = path.read_text(encoding="utf-8")
    assert dumps_harness_spec(loads_harness_spec(original)) == original, (
        "harness_spec.yaml drifted from canonical form; re-dump it with "
        "nl2vf.harness.dump_harness_spec so optimizer writebacks produce clean diffs"
    )


# --------------------------------------------------------------------------------------
# Byte-stable round-trip
# --------------------------------------------------------------------------------------


def test_round_trip_is_byte_stable(tmp_path: Path) -> None:
    spec = minimal_spec()
    path = dump_harness_spec(spec, tmp_path / "harness_spec.yaml")
    first = path.read_text(encoding="utf-8")

    reloaded = load_harness_spec(path)
    assert reloaded == spec

    dump_harness_spec(reloaded, path)
    assert path.read_text(encoding="utf-8") == first
    assert dumps_harness_spec(load_harness_spec(path)) == first


def test_round_trip_is_byte_stable_with_provenance(tmp_path: Path) -> None:
    evolved = mutate_harness_spec(
        minimal_spec(),
        mutated_by=OptimizerId.B2_VF_GEPA,
        system_prompt="Evolved prompt.\nRead the policy, then retry transient faults.",
        notes="generation 4 pareto winner",
        mutated_at=MUTATED_AT,
    )
    path = dump_harness_spec(evolved, tmp_path / "harness_spec.yaml")
    first = path.read_text(encoding="utf-8")
    assert load_harness_spec(path) == evolved
    dump_harness_spec(load_harness_spec(path), path)
    assert path.read_text(encoding="utf-8") == first


def test_multiline_strings_use_literal_block_scalars(tmp_path: Path) -> None:
    text = dumps_harness_spec(minimal_spec())
    assert "system_prompt: |-\n" in text
    assert "  You are a careful ops agent.\n" in text
    assert "\\n" not in text, "multi-line prompts must not be emitted as escaped one-liners"


def test_keys_are_emitted_in_contract_order_not_alphabetically() -> None:
    text = dumps_harness_spec(minimal_spec(), header=False)
    order = [
        match.group(1)
        for match in (re.match(r"^([a-z_]+):", line) for line in text.splitlines())
        if match is not None
    ]
    assert order == [
        "schema_version",
        "version",
        "system_prompt",
        "tools",
        "pre_tool_validators",
        "retry_policy",
        "exemplars",
        "provenance",
    ]


def test_ambiguous_scalars_survive_as_strings(tmp_path: Path) -> None:
    """A trace id like '1.0' or 'true' must not come back as a float or a bool."""
    spec = minimal_spec()
    spec.exemplars[0].source_neatlogs_trace_id = "1.0"
    path = dump_harness_spec(spec, tmp_path / "harness_spec.yaml")
    assert "source_neatlogs_trace_id: '1.0'" in path.read_text(encoding="utf-8")
    assert load_harness_spec(path).exemplars[0].source_neatlogs_trace_id == "1.0"


def test_load_rejects_a_non_mapping_document(tmp_path: Path) -> None:
    path = tmp_path / "harness_spec.yaml"
    path.write_text("- not\n- a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        load_harness_spec(path)


def test_load_reports_a_missing_artifact_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="invariant 1"):
        load_harness_spec(tmp_path / "absent.yaml")


def test_load_rejects_an_unknown_key(tmp_path: Path) -> None:
    path = dump_harness_spec(minimal_spec(), tmp_path / "harness_spec.yaml")
    path.write_text(path.read_text(encoding="utf-8") + "temperature: 0.7\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="temperature"):
        load_harness_spec(path)


# --------------------------------------------------------------------------------------
# Contract-level harness validation
# --------------------------------------------------------------------------------------


def test_duplicate_tool_names_are_rejected() -> None:
    spec = minimal_spec()
    with pytest.raises(ValidationError, match="duplicate tool names"):
        HarnessSpec.model_validate(
            {**spec.model_dump(mode="python"), "tools": [spec.tools[0], spec.tools[0]]}
        )


def test_validators_cannot_reference_an_undeclared_tool() -> None:
    spec = minimal_spec()
    with pytest.raises(ValidationError, match="undeclared tools"):
        HarnessSpec.model_validate(
            {
                **spec.model_dump(mode="python"),
                "pre_tool_validators": [
                    PreToolValidator(
                        name="ghost",
                        tool="issue_refund",
                        condition="x",
                        on_violation="y",
                    )
                ],
            }
        )


def test_wildcard_validators_are_allowed() -> None:
    spec = minimal_spec()
    widened = HarnessSpec.model_validate(
        {
            **spec.model_dump(mode="python"),
            "pre_tool_validators": [
                PreToolValidator(
                    name="all", tool="*", condition="args validate", on_violation="nope"
                )
            ],
        }
    )
    assert widened.pre_tool_validators[0].tool == "*"


def test_unknown_tool_lookup_raises_key_error() -> None:
    with pytest.raises(KeyError, match="issue_refund"):
        minimal_spec().tool("issue_refund")


# --------------------------------------------------------------------------------------
# Versioning & provenance
# --------------------------------------------------------------------------------------


def test_bump_version_records_parent_and_optimizer() -> None:
    parent = minimal_spec()
    child = bump_version(
        parent,
        mutated_by=OptimizerId.B3_HARNESS_COEVO,
        notes="accepted onto the pareto frontier",
        rationale="incident fix rate +0.12, control retention unchanged",
        mutated_at=MUTATED_AT,
    )
    assert child.version == parent.version + 1
    assert child.provenance is not None
    assert child.provenance.mutated_by is OptimizerId.B3_HARNESS_COEVO
    assert child.provenance.parent_version == parent.version
    assert child.provenance.mutated_at == MUTATED_AT
    assert child.provenance.notes == "accepted onto the pareto frontier"
    assert parent.provenance is None, "bump_version must not mutate its input"
    assert parent.version == 1


def test_bump_version_defaults_to_now() -> None:
    before = datetime.now(UTC)
    child = bump_version(minimal_spec(), mutated_by=OptimizerId.B2_VF_GEPA)
    assert child.provenance is not None
    assert before <= child.provenance.mutated_at <= datetime.now(UTC)


def test_mutate_applies_all_four_surfaces_and_bumps_once() -> None:
    parent = minimal_spec()
    new_tool = ToolSpec(
        name="issue_refund",
        description="Issue a refund against an order.",
        json_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "amount_cents": {"type": "integer"}},
            "required": ["order_id", "amount_cents"],
            "additionalProperties": False,
        },
    )
    child = mutate_harness_spec(
        parent,
        mutated_by=OptimizerId.B3_HARNESS_COEVO,
        system_prompt="Read the policy first.\nThen act.",
        tools=[parent.tools[0], new_tool],
        pre_tool_validators=[
            *parent.pre_tool_validators,
            PreToolValidator(
                name="refund_needs_policy",
                tool="issue_refund",
                condition="a policy was read for this order",
                on_violation="PolicyNotReadError",
            ),
        ],
        retry_policy=RetryPolicy(max_attempts=4, retry_on_http_status=[429, 500, 503]),
        exemplars=parent.exemplars,
        mutated_at=MUTATED_AT,
    )
    assert child.version == 2
    assert [t.name for t in child.tools] == ["get_order", "issue_refund"]
    assert child.retry_policy.max_attempts == 4
    assert child.system_prompt.startswith("Read the policy first.")
    assert child.provenance is not None
    assert child.provenance.parent_version == 1

    # The parent object is untouched, so an optimizer can keep the Pareto predecessor around.
    assert parent.version == 1
    assert [t.name for t in parent.tools] == ["get_order"]
    assert parent.retry_policy.max_attempts == 3


def test_mutate_inherits_unspecified_surfaces() -> None:
    parent = minimal_spec()
    child = mutate_harness_spec(
        parent,
        mutated_by=OptimizerId.B2_VF_GEPA,
        system_prompt="Only the prompt changed.",
        mutated_at=MUTATED_AT,
    )
    assert child.tools == parent.tools
    assert child.pre_tool_validators == parent.pre_tool_validators
    assert child.retry_policy == parent.retry_policy
    assert child.exemplars == parent.exemplars


def test_mutate_rejects_a_no_op_mutation() -> None:
    with pytest.raises(ValueError, match="without any mutation"):
        mutate_harness_spec(minimal_spec(), mutated_by=OptimizerId.B2_VF_GEPA)


def test_mutate_revalidates_the_result() -> None:
    parent = minimal_spec()
    # Dropping get_order orphans the validator that guards it.
    with pytest.raises(ValidationError, match="undeclared tools"):
        mutate_harness_spec(parent, mutated_by=OptimizerId.B3_HARNESS_COEVO, tools=[])


def test_mutation_chain_is_auditable_through_versions() -> None:
    v1 = minimal_spec()
    v2 = mutate_harness_spec(
        v1,
        mutated_by=OptimizerId.B1_BRIEF_PATCH,
        system_prompt="v2 prompt.\n",
        mutated_at=MUTATED_AT,
    )
    v3 = mutate_harness_spec(
        v2, mutated_by=OptimizerId.B2_VF_GEPA, system_prompt="v3 prompt.\n", mutated_at=MUTATED_AT
    )
    assert [v1.version, v2.version, v3.version] == [1, 2, 3]
    assert v3.provenance is not None
    assert v3.provenance.parent_version == 2
    assert v3.provenance.mutated_by is OptimizerId.B2_VF_GEPA
    assert v2.provenance is not None
    assert v2.provenance.mutated_by is OptimizerId.B1_BRIEF_PATCH
