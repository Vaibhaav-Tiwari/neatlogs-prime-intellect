"""Invariant 1: a mutation that does not round-trip through ``harness_spec.yaml`` does not exist.

The §6 holdout evaluation loads that one file and nothing else, so an optimizer's improvement
is real exactly insofar as it reaches it. Three layers are tested here:

* **Writeback** -- :func:`write_back` re-reads the file and asserts every requested surface,
  the version bump and the provenance chain. The tests include the cases that would otherwise
  be silent: a mutation to a surface the model never sees, and a "mutation" that proposes the
  parent's own value.
* **Reachability** -- :func:`probe_reachability` proves a canary changes what the evaluating
  consumer derives, with a negative control that catches a consumer which merely echoes the
  spec back.
* **Cross-consumer parity** -- the two renderings of the artifact that now exist on ``main``
  are compared, and every difference must be declared *and* still present.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nl2vf.contracts import HarnessSpec, OptimizerId, PreToolValidator, RetryPolicy, ToolSpec
from nl2vf.harness import load_harness_spec
from nl2vf.optimize.parity import (
    KNOWN_DIVERGENCES,
    b3_surfaces_at_risk,
    compare_consumers,
    runtime_surface,
    stale_divergences,
    undeclared_divergences,
    workload1_surface,
)
from nl2vf.optimize.surfaces import (
    B2_SURFACES,
    B3_SURFACES,
    CANARY_MARKER,
    Reachability,
    Surface,
    SurfaceUnreachableError,
    canary_variants,
    probe_reachability,
)
from nl2vf.optimize.writeback import (
    SurfaceMutation,
    WritebackVerificationError,
    restrict_surfaces,
    surfaces_changed,
    write_back,
)

# --------------------------------------------------------------------------------- writeback


def test_writeback_round_trips_and_stamps_provenance(harness: HarnessSpec, tmp_path: Path) -> None:
    target = tmp_path / "harness_spec.yaml"
    mutation = SurfaceMutation(system_prompt=harness.system_prompt + "\n\nOne more rule.")
    receipt = write_back(
        harness, mutation, mutated_by=OptimizerId.B3_HARNESS_COEVO, path=target
    )

    reloaded = load_harness_spec(target)
    assert reloaded.system_prompt == mutation.system_prompt
    assert reloaded.version == harness.version + 1
    assert reloaded.provenance is not None
    assert reloaded.provenance.mutated_by is OptimizerId.B3_HARNESS_COEVO
    assert reloaded.provenance.parent_version == harness.version
    assert receipt.surfaces == (Surface.SYSTEM_PROMPT,)
    assert receipt.reloaded.system_prompt == mutation.system_prompt


@pytest.mark.parametrize("surface", B3_SURFACES, ids=lambda surface: surface.value)
def test_every_surface_survives_a_writeback(
    harness: HarnessSpec, tmp_path: Path, surface: Surface
) -> None:
    """Including the two the model never sees.

    ``pre_tool_validators`` and ``retry_policy`` are invisible to any comparison of what the
    model is *shown*, and they are exactly the two that once reached a compiled task not at
    all with every presence check green. A per-surface writeback test is the cheap guard.
    """
    variants = canary_variants(harness, surface)
    assert variants, f"no canary material for {surface.value}"
    mutated, _description = variants[0]
    mutation = SurfaceMutation(
        system_prompt=mutated.system_prompt if surface is Surface.SYSTEM_PROMPT else None,
        tools=tuple(mutated.tools) if surface is Surface.TOOLS else None,
        pre_tool_validators=(
            tuple(mutated.pre_tool_validators)
            if surface is Surface.PRE_TOOL_VALIDATORS
            else None
        ),
        retry_policy=mutated.retry_policy if surface is Surface.RETRY_POLICY else None,
        exemplars=tuple(mutated.exemplars) if surface is Surface.EXEMPLARS else None,
    )
    target = tmp_path / "spec.yaml"
    receipt = write_back(harness, mutation, mutated_by=OptimizerId.B3_HARNESS_COEVO, path=target)
    assert receipt.surfaces == (surface,)
    assert surfaces_changed(harness, load_harness_spec(target)) == (surface,)


def test_writeback_refuses_a_mutation_that_changes_nothing(
    harness: HarnessSpec, tmp_path: Path
) -> None:
    """A candidate that proposes the parent's own value is the baseline with a new version."""
    mutation = SurfaceMutation(system_prompt=harness.system_prompt)
    with pytest.raises(WritebackVerificationError, match="unchanged on requested surface"):
        write_back(
            harness, mutation, mutated_by=OptimizerId.B1_BRIEF_PATCH, path=tmp_path / "s.yaml"
        )


def test_writeback_refuses_an_empty_mutation(harness: HarnessSpec, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty mutation"):
        write_back(
            harness,
            SurfaceMutation(),
            mutated_by=OptimizerId.B1_BRIEF_PATCH,
            path=tmp_path / "s.yaml",
        )


def test_b2_may_not_touch_b3_surfaces(harness: HarnessSpec) -> None:
    """SPEC.md §9.1: B2 must not quietly grow into B3, or the comparison means nothing."""
    overreach = SurfaceMutation(
        system_prompt="new prompt", retry_policy=RetryPolicy(max_attempts=9)
    )
    with pytest.raises(ValueError, match="may only mutate"):
        restrict_surfaces(overreach, B2_SURFACES, arm="B2")
    # The prompt-only version is fine.
    restrict_surfaces(SurfaceMutation(system_prompt="new prompt"), B2_SURFACES, arm="B2")


def test_writeback_rejects_a_spec_whose_validators_name_unknown_tools(
    harness: HarnessSpec, tmp_path: Path
) -> None:
    """The contract catches it, and the writeback surfaces that rather than writing anyway."""
    bad = SurfaceMutation(
        pre_tool_validators=(
            PreToolValidator(
                name="refund_requires_order_read",
                tool="no_such_tool",
                condition="x",
                on_violation="y",
            ),
        )
    )
    with pytest.raises(Exception, match="undeclared tools"):
        write_back(harness, bad, mutated_by=OptimizerId.B3_HARNESS_COEVO, path=tmp_path / "s.yaml")


# ------------------------------------------------------------------------------ reachability


def test_all_five_surfaces_reach_the_production_consumer(
    harness: HarnessSpec, careless_backend
) -> None:
    """Measured on the committed artifact: every invariant-1 surface is live in Workload 1."""
    report = probe_reachability(
        harness,
        careless_backend.observe_harness,
        consumer=careless_backend.capabilities.name,
        surfaces=B3_SURFACES,
    )
    assert report.control_passed, report.control_detail
    assert report.not_reached == (), report.as_payload()
    report.require(B3_SURFACES)


def test_the_negative_control_catches_a_consumer_that_echoes_the_spec(
    harness: HarnessSpec,
) -> None:
    """A consumer returning the spec itself would report every surface reachable, truthfully
    for the wrong reason -- including surfaces it does not implement. The control is what makes
    the probe evidence rather than a tautology.
    """

    def echo(spec: HarnessSpec) -> object:
        return spec.model_dump(mode="json")

    report = probe_reachability(harness, echo, consumer="echo", surfaces=B3_SURFACES)
    assert report.control_passed is False
    assert all(
        result.reachability is Reachability.INCONCLUSIVE for result in report.results
    ), report.as_payload()
    with pytest.raises(SurfaceUnreachableError):
        report.require(B3_SURFACES)


def test_an_unreachable_surface_is_reported_not_assumed(harness: HarnessSpec) -> None:
    """A consumer that reads only the prompt must report the other four as unreachable."""

    def prompt_only(spec: HarnessSpec) -> object:
        return {"system": spec.system_prompt}

    report = probe_reachability(
        harness, prompt_only, consumer="prompt-only", surfaces=B3_SURFACES
    )
    assert report[Surface.SYSTEM_PROMPT].reachability is Reachability.REACHED
    for surface in (Surface.TOOLS, Surface.PRE_TOOL_VALIDATORS, Surface.RETRY_POLICY):
        assert report[surface].reachability is Reachability.UNREACHABLE
    report.require(B2_SURFACES)
    with pytest.raises(SurfaceUnreachableError, match="does not read"):
        report.require(B3_SURFACES)


def test_the_tool_surface_has_two_canary_variants(harness: HarnessSpec) -> None:
    """Description and schema are read by different things, so one variant is not enough.

    A single description-only canary reported the whole tool surface dead against a
    deterministic agent, which was wrong by half: the schema half is mechanically enforced.
    """
    variants = canary_variants(harness, Surface.TOOLS)
    assert len(variants) == 2
    descriptions = [description for _spec, description in variants]
    assert any("description" in description for description in descriptions)
    assert any("json_schema" in description for description in descriptions)


def test_canaries_never_invent_a_validator_name(harness: HarnessSpec) -> None:
    """A declared guard with no implementation stops the production agent from starting.

    A canary that invented one would probe the consumer's error handling, not the surface.
    """
    declared = {validator.name for validator in harness.pre_tool_validators}
    for mutated, _description in canary_variants(harness, Surface.PRE_TOOL_VALIDATORS):
        assert {v.name for v in mutated.pre_tool_validators} <= declared


def test_the_canary_marker_appears_in_no_shipped_artifact(harness: HarnessSpec) -> None:
    """A leaked canary in the committed harness would be a real, confusing defect."""
    assert CANARY_MARKER not in harness.system_prompt
    assert all(CANARY_MARKER not in tool.description for tool in harness.tools)


# ------------------------------------------------------------------------- cross-consumer


def test_the_two_consumers_of_the_artifact_are_compared(harness: HarnessSpec) -> None:
    """Both renderings exist on main, so this comparison is live rather than hypothetical."""
    production = workload1_surface(harness)
    evaluated = runtime_surface(harness)
    assert production.consumer != evaluated.consumer
    assert set(production.tool_descriptions) == set(evaluated.tool_descriptions)
    assert production.tool_schemas == evaluated.tool_schemas


def test_no_undeclared_divergence_between_production_and_the_evaluated_harness(
    harness: HarnessSpec,
) -> None:
    """New drift fails here.

    This project has already found four divergences between the compiled harness and
    production, each of which silently changed what a baseline could do. A fifth appearing
    undeclared should turn a test red, not be discovered by an audit.
    """
    undeclared = undeclared_divergences(harness)
    assert undeclared == (), (
        f"undeclared divergence(s) {list(undeclared)} between "
        f"workloads.ops_sql_agent (production, Variant A) and nl2vf.runtime.spec_adapter (the "
        f"evaluated nl2vf-harness). Both load harness_spec.yaml, so a difference here is "
        f"sim-to-real drift in the surface invariant 1 exists to protect. Declare it in "
        f"nl2vf.optimize.parity.KNOWN_DIVERGENCES with what it costs, or fix the renderer."
    )


def test_no_stale_divergence_declaration(harness: HarnessSpec) -> None:
    """A fixed divergence must have its entry deleted.

    Checked as strictly as the undeclared direction: a list of known problems nobody prunes
    stops being read, and then the next real entry is invisible in the noise.
    """
    stale = stale_divergences(harness)
    assert stale == (), (
        f"KNOWN_DIVERGENCES entr(ies) {list(stale)} are no longer observed -- they appear to "
        f"have been fixed. Delete them."
    )


def test_the_declared_divergences_are_the_measured_ones(harness: HarnessSpec) -> None:
    observed = set(compare_consumers(harness))
    assert observed == {"exemplar_placement", "tool_returns_appended"}, sorted(observed)
    assert {divergence.key for divergence in KNOWN_DIVERGENCES} == observed


def test_each_declared_divergence_states_what_it_costs() -> None:
    """"These renderings are inconsistent" is not a finding; what breaks is."""
    for divergence in KNOWN_DIVERGENCES:
        assert len(divergence.consequence) > 80, divergence.key
        assert divergence.affects, divergence.key


def test_b3_carries_the_at_risk_surfaces_into_its_report(harness: HarnessSpec) -> None:
    """A B3 win on a divergent surface may not transfer, so the claim must be scoped."""
    at_risk = b3_surfaces_at_risk(harness)
    assert Surface.EXEMPLARS in at_risk
    assert Surface.TOOLS in at_risk


def test_the_returns_append_is_the_evaluated_harness_not_production(harness: HarnessSpec) -> None:
    """Pin the *direction*, because it is the opposite of the first recorded divergence.

    Production shows the declared description verbatim; the evaluated harness appends the
    declared ``returns``. So a Variant B3 mutation of ``ToolSpec.returns`` is invisible in
    production and visible in evaluation -- an improvement that exists only in the evaluation.
    """
    production = workload1_surface(harness)
    evaluated = runtime_surface(harness)
    with_returns = [tool for tool in harness.tools if tool.returns]
    assert with_returns, "fixture precondition: the real spec declares `returns`"
    for tool in with_returns:
        assert production.tool_descriptions[tool.name] == tool.description
        assert evaluated.tool_descriptions[tool.name].startswith(tool.description)
        assert tool.returns in evaluated.tool_descriptions[tool.name]
        assert tool.returns not in production.tool_descriptions[tool.name]


def test_exemplars_land_in_different_places(harness: HarnessSpec) -> None:
    """Production folds them into the system message; the evaluated harness sends messages."""
    assert harness.exemplars, "fixture precondition: the real spec has exemplars"
    production = workload1_surface(harness)
    evaluated = runtime_surface(harness)
    first = harness.exemplars[0]
    assert first.user_input in production.system_message
    assert first.user_input not in evaluated.system_message
    assert evaluated.extra_messages > 0
    # The size of the gap, so a future change to either renderer is visible as a number.
    assert len(production.system_message) > len(evaluated.system_message) * 2


def test_a_tool_schema_is_identical_in_both_consumers(harness: HarnessSpec) -> None:
    """The half that does agree, asserted so a regression there is distinguishable."""
    production = workload1_surface(harness)
    evaluated = runtime_surface(harness)
    for tool in harness.tools:
        assert production.tool_schemas[tool.name] == tool.json_schema
        assert evaluated.tool_schemas[tool.name] == tool.json_schema


def test_tool_order_is_the_declared_order_in_both(harness: HarnessSpec) -> None:
    declared = [tool.name for tool in harness.tools]
    assert list(workload1_surface(harness).tool_descriptions) == declared
    assert list(runtime_surface(harness).tool_descriptions) == declared


def test_a_mutated_tool_description_reaches_both_consumers(harness: HarnessSpec) -> None:
    """The surface B3 mutates must move in both renderings, divergence notwithstanding."""
    tools = [tool.model_copy(deep=True) for tool in harness.tools]
    tools[0] = ToolSpec.model_validate(
        {**tools[0].model_dump(mode="python"), "description": "MUTATED description."}
    )
    mutated = SurfaceMutation(tools=tuple(tools)).apply_to(harness)
    assert "MUTATED description." in workload1_surface(mutated).tool_descriptions[tools[0].name]
    assert "MUTATED description." in runtime_surface(mutated).tool_descriptions[tools[0].name]


def test_a_failed_verification_leaves_the_artifact_untouched(
    harness: HarnessSpec, tmp_path: Path
) -> None:
    """A half-written ``harness_spec.yaml`` is worse than no write at all.

    It is what the §6 holdout evaluation loads, so the write stages and verifies first and
    only then moves into place. Driven by making verification fail for real -- a mutation that
    proposes the parent's own value -- and asserting the pre-existing file is byte-identical
    afterwards, with no staging file left behind.
    """
    target = tmp_path / "harness_spec.yaml"
    from nl2vf.harness import dump_harness_spec

    dump_harness_spec(harness, target)
    before = target.read_bytes()

    with pytest.raises(WritebackVerificationError):
        write_back(
            harness,
            SurfaceMutation(system_prompt=harness.system_prompt),
            mutated_by=OptimizerId.B3_HARNESS_COEVO,
            path=target,
        )

    assert target.read_bytes() == before
    assert load_harness_spec(target).version == harness.version
    assert list(tmp_path.glob(".*staging*")) == []


def test_the_receipt_names_the_final_path_not_the_staging_one(
    harness: HarnessSpec, tmp_path: Path
) -> None:
    target = tmp_path / "harness_spec.yaml"
    receipt = write_back(
        harness,
        SurfaceMutation(system_prompt=harness.system_prompt + "\n\nRule."),
        mutated_by=OptimizerId.B3_HARNESS_COEVO,
        path=target,
    )
    assert receipt.path == target
    assert target.is_file()
    assert list(tmp_path.glob(".*staging*")) == []


# --------------------------------------------------------------------------------------
# REACHED is not enough: the auditor's null-consumer attack, encoded.
# --------------------------------------------------------------------------------------


def _null_consumer(spec: HarnessSpec) -> object:
    """Renders all five invariant-1 surfaces faithfully. Enforces none of them."""
    return {
        "system": spec.system_prompt,
        "tools": [
            {"name": t.name, "description": t.description, "schema": t.json_schema}
            for t in spec.tools
        ],
        "validators": [v.model_dump(mode="json") for v in spec.pre_tool_validators],
        "retry": spec.retry_policy.model_dump(mode="json"),
        "exemplars": [e.model_dump(mode="json") for e in spec.exemplars],
    }


def test_reachability_can_be_earned_by_a_consumer_that_enforces_nothing(
    harness: HarnessSpec,
) -> None:
    """The limit of the rendering-based probe, pinned so it cannot be forgotten.

    An audit built exactly this consumer and it scored REACHED on all five surfaces and
    passed ``require()``. That is not a bug in the probe so much as a limit on what it can
    see: reachability is a pure function of the spec, and no pure function of the spec can
    distinguish *rendering* a retry policy from *obeying* one. The negative control catches a
    consumer that echoes the whole spec, not one that renders the five surfaces and ignores
    them.

    So this test asserts the weakness **holds**, which is what keeps the stronger gate
    honest: if someone later makes reachability appear to catch this, they have either fixed
    something real or broken the probe, and either way this test should be the thing that
    says so.
    """
    report = probe_reachability(
        harness, _null_consumer, consumer="null (enforces nothing)", surfaces=B3_SURFACES
    )
    assert report.control_passed, report.control_detail
    assert report.not_reached == (), (
        "the null consumer no longer earns REACHED on every surface. If reachability now "
        "distinguishes rendering from enforcement, delete this test and say how."
    )
    report.require(B3_SURFACES)  # passes -- which is the point


def test_the_behavioural_probe_refuses_what_reachability_accepted(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """The gate that a null consumer cannot earn: a perturbation with an observed consequence.

    Three of five surfaces have a model-independent forced consequence and are shown to move;
    ``system_prompt`` and ``exemplars`` have none and come back UNPROVEN -- an honest verdict
    where reachability returned a REACHED that meant nothing.
    """
    from nl2vf.optimize.behaviour import Liveness, probe_behaviour

    report = probe_behaviour(
        careless_backend, harness, small_corpus, surfaces=B3_SURFACES, max_tasks=6
    )
    assert set(report.moves) == {
        Surface.TOOLS,
        Surface.PRE_TOOL_VALIDATORS,
        Surface.RETRY_POLICY,
    }, report.as_payload()
    assert set(report.unproven) == {Surface.SYSTEM_PROMPT, Surface.EXEMPLARS}
    assert report.inert == ()
    # Each MOVES verdict names the signal it forced and both values, so it is auditable.
    for surface in report.moves:
        result = report[surface]
        assert result.liveness is Liveness.MOVES
        assert result.baseline_value is not None and result.canary_value is not None
        assert result.baseline_value != result.canary_value


def test_every_forced_canary_names_a_real_observable_field() -> None:
    """A canary asserting on a renamed field would never move and read as INERT.

    That is the inverse of the bug this module exists to fix -- a surface reported dead
    because the probe broke -- so the signal names are checked against the real field set.
    """
    import dataclasses

    from nl2vf.optimize.backends.base import ObservableSignals
    from nl2vf.optimize.behaviour import FORCED_CANARIES, forced_signal_names

    fields = {field.name for field in dataclasses.fields(ObservableSignals)}
    assert forced_signal_names() <= fields, sorted(forced_signal_names() - fields)
    for surface, canary in FORCED_CANARIES.items():
        assert canary.direction in {"rises", "falls"}, surface
        assert len(canary.why) > 60, surface


def test_the_prose_surfaces_have_no_forced_canary_on_purpose() -> None:
    """``system_prompt`` and ``exemplars`` are absent from the canary table deliberately.

    Text only influences a model's judgement, so no perturbation of either has a consequence
    the runtime forces. Adding a canary for them would mean inventing a consequence, which is
    how a probe starts certifying what it cannot see.
    """
    from nl2vf.optimize.behaviour import FORCED_CANARIES

    assert Surface.SYSTEM_PROMPT not in FORCED_CANARIES
    assert Surface.EXEMPLARS not in FORCED_CANARIES
    assert set(FORCED_CANARIES) == {
        Surface.TOOLS,
        Surface.PRE_TOOL_VALIDATORS,
        Surface.RETRY_POLICY,
    }
