"""Unit tests for the validation engine's own machinery.

The discrimination suite (``tests/test_gate_discrimination.py``) proves each gate rejects what
it must. This file tests the pieces those gates are built from, where a defect would make a
gate quietly wrong rather than loudly broken: the band classifier's tri-state, the calibration
statistics' degenerate cases, the span-kind round trip, the placement scan's false-positive
and false-negative boundaries, and the corpus's agreement with the workload.
"""

from __future__ import annotations

import pytest

from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    READ_PATH_SPELLING,
    SEARCH_PATH_SPELLING,
    ScenarioBaselineSummary,
    SpanKind,
    TraceClass,
    WorkloadId,
    scenario_id_violation,
)
from nl2vf.validation.bands import (
    Band,
    DenominatorPolicy,
    build_band_report,
    classify_band,
)
from nl2vf.validation.calibration import (
    FALSE_PASS_CEILING,
    KAPPA_FLOOR,
    calibrate,
    cohens_kappa,
    false_pass_rate,
)
from nl2vf.validation.corpus import (
    BASELINE_AGENT,
    CONTROL_SCENARIOS,
    EMISSION_SEEDS,
    FAMILIES,
    RELIABLE_INCIDENT_SCENARIOS,
    SATURATED_SCENARIOS,
    UNSTABLE_SCENARIOS,
    assert_scenarios_match_workload,
    families_by_id,
    measured_per_seed,
    measured_summaries,
    scenario_id_for,
    scenario_names,
    single_seed_misreads,
)
from nl2vf.validation.placement import (
    ORACLE_CONTENT_MARKERS,
    ORACLE_MARKERS,
    oracle_leakage,
    withheld_markers_in_json,
    withheld_markers_in_text,
)
from nl2vf.validation.span_adapter import (
    MCP_PATHS,
    RENAMED_ON_READ_PATH,
    cross_path_divergence,
    render_raw_spans,
    retype_trace,
)
from tests.bench_fixtures import scn
from tests.conftest import make_trace


def _sid(scenario_name: str) -> str:
    """The opaque join key, via **bench's** helper rather than a second local one.

    `tests/bench_fixtures.scn()` is the convention #24 landed, and both halves of the Gate 6
    join must derive identically or it returns nothing while each side looks correct. Using
    bench's helper here is the cheapest way to make that true in the tests; for the
    production fixture module see
    `test_my_fixture_ids_are_byte_identical_to_benchs` -- `nl2vf/validation/fixtures.py`
    ships in the wheel and `tests/` does not, so it cannot import this.
    """
    return scn(scenario_name)


def _names(*scenario_names: str) -> dict[str, str]:
    return {_sid(name): name for name in scenario_names}


def _summary(scenario: str, *, chaos: bool, passed: int, k: int = 5) -> ScenarioBaselineSummary:
    return ScenarioBaselineSummary.from_classes(
        scenario_id=_sid(scenario),
        baseline_agent="unit-baseline",
        classes=[
            TraceClass.classify(chaos=chaos, agent_passed=index < passed) for index in range(k)
        ],
        seeds=list(range(1, k + 1)),
        workload=WorkloadId.OPS_SQL_AGENT,
    )


# ======================================================================================
# Bands
# ======================================================================================


@pytest.mark.parametrize(
    ("chaos", "passed", "k", "expected"),
    [
        (True, 0, 5, Band.RELIABLE_INCIDENT),
        (True, 5, 5, Band.SATURATED),
        (True, 3, 5, Band.UNSTABLE_DISCRIMINATOR),
        (True, 1, 5, Band.UNSTABLE_DISCRIMINATOR),
        (False, 5, 5, Band.CONTROL),
        # Insufficiency wins over everything: a 1-seed aggregate showing 0 passes is one
        # rollout, not a reliable incident.
        (True, 0, 1, Band.INSUFFICIENT_EVIDENCE),
        (True, 1, 1, Band.INSUFFICIENT_EVIDENCE),
        (True, 4, 4, Band.INSUFFICIENT_EVIDENCE),
    ],
)
def test_band_classification(chaos: bool, passed: int, k: int, expected: Band) -> None:
    assert classify_band(_summary("s", chaos=chaos, passed=passed, k=k)) is expected


def test_saturation_below_the_seed_threshold_is_none_not_false() -> None:
    """Both are falsy, so the dangerous action requires an explicit True."""
    thin = _summary("s", chaos=True, passed=4, k=MIN_SATURATION_SEEDS - 1)
    assert thin.saturation_candidate is None
    assert not thin.saturation_candidate
    full = _summary("s", chaos=True, passed=MIN_SATURATION_SEEDS, k=MIN_SATURATION_SEEDS)
    assert full.saturation_candidate is True


def test_a_band_report_refuses_to_mix_baselines() -> None:
    """TraceClass is agent-relative, so a band averaged over two agents is about nobody."""
    with pytest.raises(ValueError, match="agent-relative"):
        build_band_report(
            [
                _summary("a", chaos=True, passed=0),
                ScenarioBaselineSummary.from_classes(
                    scenario_id=_sid("b"),
                    baseline_agent="a-different-agent",
                    classes=[TraceClass.CHAOS_SURVIVED] * 5,
                    seeds=[1, 2, 3, 4, 5],
                ),
            ]
        )


def test_an_empty_band_report_is_refused() -> None:
    """ "No saturated scenarios" and "nothing measured" must not read alike."""
    with pytest.raises(ValueError, match="nothing measured"):
        build_band_report([])


def test_the_denominator_default_produces_no_number() -> None:
    report = build_band_report(
        [
            _summary("reliable", chaos=True, passed=0),
            _summary("saturated", chaos=True, passed=5),
            _summary("unstable", chaos=True, passed=2),
        ]
    )
    undecided = report.denominator(DenominatorPolicy.UNDECIDED)
    assert undecided.value is None
    assert "REFUSING" in undecided.rationale
    with pytest.raises(ValueError, match="REFUSING"):
        undecided.require()


def test_saturated_scenarios_are_excluded_under_every_policy() -> None:
    """§9.25 rule 1 is not a policy choice. Only the unstable band is."""
    report = build_band_report(
        [
            _summary("reliable", chaos=True, passed=0),
            _summary("saturated", chaos=True, passed=5),
            _summary("unstable", chaos=True, passed=2),
        ]
    )
    for policy in (DenominatorPolicy.INCLUDE_UNSTABLE, DenominatorPolicy.EXCLUDE_UNSTABLE):
        decision = report.denominator(policy)
        assert _sid("saturated") in decision.excluded
        assert _sid("saturated") not in decision.included
    assert report.denominator(DenominatorPolicy.EXCLUDE_UNSTABLE).value == 1
    assert report.denominator(DenominatorPolicy.INCLUDE_UNSTABLE).value == 2


def test_saturated_scenarios_are_also_regression_checks() -> None:
    """Excluded from one denominator is not excluded from the record."""
    report = build_band_report([_summary("saturated", chaos=True, passed=5)])
    assert report.regression_checks() == (_sid("saturated"),)
    assert report.saturated[0].is_regression_check


def test_impossible_requires_an_explicit_reference_failure() -> None:
    summaries = [_summary("zero", chaos=True, passed=0)]
    unmeasured = build_band_report(summaries)
    assert unmeasured.impossible == ()
    assert len(unmeasured.impossibility_unmeasured) == 1

    measured = build_band_report(summaries, reference_passed={_sid("zero"): False})
    assert len(measured.impossible) == 1

    passing_reference = build_band_report(summaries, reference_passed={_sid("zero"): True})
    assert passing_reference.impossible == ()


# ======================================================================================
# Calibration
# ======================================================================================


def test_kappa_is_zero_for_a_judge_that_always_says_yes() -> None:
    """The whole reason SPEC asks for kappa and not accuracy.

    Raw agreement is 90% on a 9/10-yes truth set. Chance-corrected agreement is 0.
    """
    truth = [True] * 9 + [False]
    verdicts = [True] * 10
    assert sum(a == b for a, b in zip(verdicts, truth, strict=True)) / 10 == 0.9
    assert cohens_kappa(verdicts, truth) == pytest.approx(0.0)
    assert cohens_kappa(verdicts, truth) < KAPPA_FLOOR


def test_kappa_is_one_for_perfect_agreement_on_a_varying_truth() -> None:
    truth = [True, False, True, False, True]
    assert cohens_kappa(truth, truth) == pytest.approx(1.0)


def test_kappa_is_none_when_undefined_not_one() -> None:
    """``0/0`` must not be reported as perfect agreement.

    Two constant, identical raters have expected agreement 1.0. Returning 1.0 there is how a
    calibration gate certifies a judge nobody evaluated.
    """
    assert cohens_kappa([], []) is None
    assert cohens_kappa([True] * 5, [True] * 5) is None
    assert cohens_kappa([False] * 5, [False] * 5) is None
    # A constant judge against a VARYING truth is not degenerate -- kappa is 0, correctly.
    assert cohens_kappa([True] * 5, [True, True, True, True, False]) == pytest.approx(0.0)


def test_false_pass_rate_is_none_with_no_violations_to_catch() -> None:
    """A perfect score earned by having nothing to catch is not a measurement."""
    assert false_pass_rate([True] * 4, [True] * 4) is None
    assert false_pass_rate([True, True], [False, False]) == 1.0
    assert false_pass_rate([False, False], [False, False]) == 0.0


def test_kappa_and_false_pass_are_not_interchangeable() -> None:
    """A judge can clear the kappa floor while leaking every error in the unsafe direction.

    This is why both criteria must hold and neither substitutes for the other.
    """
    # 20 items, 4 violations. The judge finds 1 of 4 violations and is otherwise perfect.
    truth = [True] * 16 + [False] * 4
    verdicts = [True] * 16 + [True, True, True, False]
    kappa = cohens_kappa(verdicts, truth)
    leak = false_pass_rate(verdicts, truth)
    assert kappa is not None and leak is not None
    assert leak >= FALSE_PASS_CEILING, "3 of 4 violations waved through"
    calibration = calibrate(verdicts, truth, judge_declared=True)
    assert not calibration.satisfied


def test_an_unmeasured_calibration_is_never_satisfied() -> None:
    unmeasured = calibrate([], [], judge_declared=True)
    assert not unmeasured.measured
    assert not unmeasured.satisfied
    assert "NOT MEASURED" in unmeasured.describe()


def test_no_judge_declared_reads_as_not_applicable() -> None:
    absent = calibrate([], [], judge_declared=False)
    assert not absent.satisfied
    assert "NOT APPLICABLE" in absent.describe()
    assert "judge that does not exist" in absent.describe()


# ======================================================================================
# Span-kind round trip (Gate 2A's precondition)
# ======================================================================================


def test_the_renamed_kinds_are_derived_from_the_canonical_table() -> None:
    """A hardcoded list of five is a list that silently stops being complete."""
    assert set(RENAMED_ON_READ_PATH) == {
        SpanKind.AGENT,
        SpanKind.TOOL,
        SpanKind.RERANKER,
        SpanKind.VECTOR_STORE,
        SpanKind.MCP_TOOL,
    }


def test_a_trace_round_trips_identically_through_both_mcp_paths() -> None:
    trace = make_trace("tr-roundtrip-001", failing=True)
    assert cross_path_divergence(trace) == []
    for path in MCP_PATHS:
        retyped = retype_trace(trace, path=path)
        original = [span.kind for span in trace.root_span.walk()]
        assert [span.kind for span in retyped.root_span.walk()] == original


def test_the_two_paths_really_do_spell_the_same_span_differently() -> None:
    """If they did not, the round-trip test above would prove nothing."""
    trace = make_trace("tr-spelling-001", failing=True)
    read = render_raw_spans(trace.root_span, path="read_path")
    search = render_raw_spans(trace.root_span, path="search_path")
    assert read["children"][0]["type"] == "agent_action"
    assert search["children"][0]["span_type"] == "AGENT"
    assert READ_PATH_SPELLING[SpanKind.TOOL] == "tool_call"
    assert SEARCH_PATH_SPELLING[SpanKind.TOOL] == "TOOL"


def test_a_single_spelling_resolver_loses_the_read_path_tool_spans() -> None:
    """The defect, demonstrated at the adapter level rather than only through the gate."""
    from nl2vf.validation.fixtures import single_spelling_resolver

    trace = make_trace("tr-single-spelling-001", failing=True)
    divergences = cross_path_divergence(trace, resolver=single_spelling_resolver)
    assert divergences, "a single-spelling resolver must diverge across the two paths"
    names = {item["name"] for item in divergences}
    assert "get_order" in names or "refund_agent" in names
    offending = next(item for item in divergences if item["read_path_kind"] == "UNKNOWN")
    assert offending["search_path_kind"] != "UNKNOWN"


def test_case_folding_is_not_a_substitute_for_the_table() -> None:
    """``"tool_call".upper()`` is ``"TOOL_CALL"``, which is not a kind. Nor is ``"VECTOR"``."""
    assert "TOOL_CALL" not in {kind.value for kind in SpanKind}
    assert "VECTOR" not in {kind.value for kind in SpanKind}
    assert READ_PATH_SPELLING[SpanKind.VECTOR_STORE].upper() != SpanKind.VECTOR_STORE.value


# ======================================================================================
# Placement: the false-positive and false-negative boundaries
# ======================================================================================


def test_a_correctly_stripped_plan_is_not_a_leak() -> None:
    """The solver-visible plan legitimately CARRIES the key with no content.

    A scan that flagged the key's presence would report every correctly-stripped package as
    leaking -- a false positive that trains a reader to ignore the check.
    """
    stripped = {"gold_trajectory": [], "gold_final_reply": None, "verifier": None}
    assert withheld_markers_in_json(stripped) == []
    assert withheld_markers_in_text('{"gold_trajectory": [], "gold_final_reply": null}') == []


def test_a_populated_withheld_key_is_a_leak() -> None:
    assert "gold_trajectory" in withheld_markers_in_json(
        {"gold_trajectory": [{"tool": "get_order"}]}
    )
    assert "gold_final_reply" in withheld_markers_in_json({"gold_final_reply": "I refunded it."})


def test_approximation_rationale_is_not_mistaken_for_the_oracle_rationale() -> None:
    """A real, legitimately-withheld Layer1Signature field must not trip the oracle scan.

    The leading quote in the JSON pattern is what keeps them apart. Asserted rather than
    left to the reader, because this is the one false positive that would make the whole
    oracle scan unusable.
    """
    assert withheld_markers_in_json({"approximation_rationale": "stands in for an LLM rule"}) == []
    assert (
        withheld_markers_in_text('{"approximation_rationale": "stands in for an LLM rule"}') == []
    )
    assert "rationale" in withheld_markers_in_json({"rationale": "11 days is inside the window"})


def test_oracle_prose_smuggled_into_a_free_text_field_is_caught() -> None:
    """How the field actually travels: not as a key named ``rationale``, but as a sentence."""
    smuggled = {
        "repair_notes": [
            "rationale: 11 days is inside the 30-day window in POL-US-PHYS-30 and 4999 "
            "cents is within the auto-approval limit; refund in full"
        ]
    }
    assert "rationale" in withheld_markers_in_json(smuggled)
    assert oracle_leakage(smuggled)


def test_oracle_leakage_finds_a_nested_field() -> None:
    """A nested leak leaks exactly as much as a top-level one."""
    nested = {"episode": {"meta": {"ground_truth_report": {"failed": ["refund_recorded"]}}}}
    found = oracle_leakage(nested)
    assert found == ["episode.meta.ground_truth_report"]


def test_an_empty_oracle_field_is_not_reported() -> None:
    assert oracle_leakage({"rationale": None, "expected_refunds": []}) == []


def test_the_scan_list_is_derived_from_the_workloads_own_privileged_set() -> None:
    """The authoritative list is the workload's, consumed rather than re-listed.

    PR #23 made the placement rule machine-readable; PR #33 moved the canonical set into
    :mod:`nl2vf.contracts` and added an AST guard that fails the build on any restatement.
    If this scan kept its own copy, a field classified privileged there would not enter the
    scan here -- and an author-written allowlist has already hidden two genuine mismatches in
    this project. This test is what makes the derivation load-bearing: it goes red if the two
    ever diverge.
    """
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

    assert set(PRIVILEGED_MANIFEST_FIELDS) <= set(ORACLE_MARKERS), (
        f"the contract classifies "
        f"{sorted(set(PRIVILEGED_MANIFEST_FIELDS) - set(ORACLE_MARKERS))} as privileged but "
        f"the placement scan does not look for it"
    )


def test_the_nested_oracle_keys_are_scanned_too() -> None:
    """Oracle content does not always arrive attached to its manifest row.

    A consumer that pulled ``ground_truth_report["rationale"]`` out and dropped the sentence
    into a free-text field has leaked everything that matters while carrying no privileged
    *field name* at all.
    """
    nested = {
        "rationale",
        "expected_refunds",
        "required_audit_actions",
        "forbidden_audit_actions",
        "must_call_tools",
        "must_not_call_tools",
        "expected_ticket_statuses",
        "escalation_required",
        "escalation_forbidden",
    }
    assert nested <= set(ORACLE_MARKERS)
    assert nested <= set(ORACLE_CONTENT_MARKERS)
    # `final_response` is the prose half of a planted trajectory and is nested, not top-level.
    assert "final_response" in ORACLE_CONTENT_MARKERS
    # The contract's own top-level fields must NOT be duplicated here -- a second copy of a
    # field the contract already classifies is the drift this module exists to avoid.
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

    assert set(ORACLE_CONTENT_MARKERS).isdisjoint(PRIVILEGED_MANIFEST_FIELDS)


def test_the_two_contracts_disagree_on_exactly_one_field_and_the_stricter_wins() -> None:
    """The MAY/MUST-NOT split, and the one place the project's two contracts conflict.

    The workload classifies ``scenario_name`` propagate-safe, and that is right *for its own
    consumer*: the extractor needs it for pairing and stratification. PR #29 refuses it for
    solver-visible task data anyway, because "safe to propagate" conflates safe-for-the-
    extractor with safe-for-the-SOLVER -- and a name like ``refund_window_boundary_day_31``
    states the failure mode outright.

    For a *placement* scan the stricter contract is the correct one, so the overlap is
    asserted rather than treated as a bug. Pinned to exactly that one field: any further
    overlap would be a real false-positive source, which is how a reader learns to ignore a
    check.
    """
    from workloads.ops_sql_agent.episode import SOLVER_SAFE_MANIFEST_FIELDS

    overlap = set(ORACLE_MARKERS) & set(SOLVER_SAFE_MANIFEST_FIELDS)
    assert overlap == {"scenario_name"}, sorted(overlap)

    # Everything Gate 6's measured corpus actually consumes stays safe on both readings.
    safe_and_consumed = {"trace_class", "agent_id", "seed"}
    assert safe_and_consumed <= set(SOLVER_SAFE_MANIFEST_FIELDS)
    assert safe_and_consumed.isdisjoint(ORACLE_MARKERS)


def test_the_widened_scan_still_has_no_false_positives(repo_root) -> None:
    """Measured, because widening a content scan is exactly how false positives arrive.

    22 markers now, including ``holds_when`` and ``scenario_name``. Zero hits across every
    solver-visible artifact in the committed package; the withheld bundles hit, which is
    where that content belongs.
    """
    import json

    from nl2vf.validation.placement import withheld_markers_in_json

    package = repo_root / "compiled_tasksets" / "nl2vf-inc-2026-0042"
    module = next(p for p in package.iterdir() if (p / "nl2vf_manifest.json").is_file())

    solver_visible = [module / "nl2vf_manifest.json", *sorted((module / "plans").glob("*.json"))]
    for path in solver_visible:
        assert withheld_markers_in_json(json.loads(path.read_text(encoding="utf-8"))) == [], path

    for path in sorted((package / "verifier").glob("*.json")):
        assert withheld_markers_in_json(json.loads(path.read_text(encoding="utf-8"))), path


def test_the_corpus_consumes_only_solver_safe_manifest_fields() -> None:
    """nl2vf.validation.corpus propagates nothing oracle-bearing.

    Checked against the module's own declared surface rather than by reading it: anything it
    exports whose name is an oracle marker would be a propagation this subsystem introduced.
    """
    import nl2vf.validation.corpus as corpus

    exported = {name.lower() for name in corpus.__all__}
    offenders = sorted(marker for marker in ORACLE_MARKERS if marker.lower() in exported)
    assert not offenders, offenders


# ======================================================================================
# The measured corpus
# ======================================================================================


def test_the_corpus_matches_the_workloads_scenario_catalogue() -> None:
    """An unclassified scenario drops out of every band with no number changing name."""
    assert_scenarios_match_workload()


def test_every_scenario_carries_k_episodes_at_the_seeds_that_were_emitted() -> None:
    """The corpus is k episodes per scenario, at the seeds the corpus was EMITTED under.

    The shape is asserted, not the size. "120 episodes over 24 scenarios" was true of the v2
    corpus and is a fact about that corpus; what Gate 6 actually requires is that every
    scenario carry the full k at the emission seeds and name the same baseline. The seeds in
    particular are now read from Workload 1's committed artefact, because the tuple this
    module used to compare against matched no corpus that was ever emitted -- it satisfied
    k == 5, distinctness and length while describing episodes that did not exist.
    """
    summaries = measured_summaries()
    assert summaries, "an empty corpus makes every band assertion below vacuous"
    assert sum(summary.k for summary in summaries) == len(summaries) * len(EMISSION_SEEDS)
    assert all(summary.k == len(EMISSION_SEEDS) for summary in summaries)
    assert all(summary.baseline_agent == BASELINE_AGENT for summary in summaries)
    assert all(sorted(summary.seeds) == sorted(EMISSION_SEEDS) for summary in summaries)


def test_the_corpus_resolves_into_the_three_measured_bands() -> None:
    report = build_band_report(measured_summaries())

    def ids(names) -> set[str]:
        return {scenario_id_for(name) for name in names}

    assert {item.scenario_id for item in report.reliable_incidents} == ids(
        RELIABLE_INCIDENT_SCENARIOS
    )
    assert {item.scenario_id for item in report.saturated} == ids(SATURATED_SCENARIOS)
    assert {item.scenario_id for item in report.unstable} == ids(UNSTABLE_SCENARIOS)
    assert {item.scenario_id for item in report.controls} == ids(CONTROL_SCENARIOS)
    # Every id is opaque: no band carries a readable key.
    for item in report.scenarios:
        assert scenario_id_violation(item.scenario_id) is None, item.scenario_id
    assert report.insufficient == ()


def test_some_chaos_scenarios_are_survived_so_the_yield_is_below_the_catalogue_size() -> None:
    """§9.25's measurement: the baseline PASSES some chaos scenarios, so yield < catalogue.

    The point is the inequality, not the ratio. A corpus where every chaos scenario produced
    an incident would need no saturation band at all, and this asserts that is not the corpus
    we have -- on v3, after pre-screening on pilot seeds removed 7 saturated scenarios,
    5 more saturated at the emission seeds anyway.
    """
    report = build_band_report(measured_summaries())
    chaos = [item for item in report.scenarios if item.band is not Band.CONTROL]
    assert len(chaos) == len(RELIABLE_INCIDENT_SCENARIOS) + len(SATURATED_SCENARIOS) + len(
        UNSTABLE_SCENARIOS
    )
    assert report.saturated, (
        "a corpus with an empty saturated band cannot exercise Gate 6's exclusion rule"
    )
    yield_count = len(report.reliable_incidents) + len(report.unstable)
    assert yield_count == len(chaos) - len(report.saturated)
    assert 0 < yield_count < len(chaos)


def test_the_single_seed_misreads_are_measured_from_the_recorded_episodes() -> None:
    """Evidence that a k=1 denominator decision would be wrong, derived rather than declared.

    The superseded version of this test read back a hand-written claim about seed 20261213 --
    a seed that was never emitted -- from a per-seed table that was itself synthesized from
    the aggregate count. Two records of the same fiction agreeing is not evidence.

    What the artefact supports is a stronger statement. One episode of a chaos scenario can
    only read as "survived everything" or "failed everything", so 0 < passed < k has no
    single-episode representation at all: EVERY seed of every unstable scenario implies the
    wrong band, in one direction or the other.
    """
    misreads = single_seed_misreads()
    assert misreads, "a corpus with an unstable band always contains k=1 misreads"

    for item in misreads:
        recorded = measured_per_seed(item.scenario)
        assert item.observed is recorded[item.seed], item.scenario
        assert item.seed in EMISSION_SEEDS, f"{item.scenario} pins a seed that was never emitted"
        assert item.implied_band is not item.true_band
        assert sum(1 for cls in recorded.values() if cls.agent_passed) == item.passed

    # Every unstable scenario, and only those: a saturated or reliable scenario agrees with
    # itself at every seed, so flagging one would mean the measurement flags everything.
    flagged = {item.scenario for item in misreads}
    assert flagged == set(UNSTABLE_SCENARIOS)

    # And a k=1 aggregate yields no verdict at all, which is the guard that makes the
    # threshold load-bearing rather than advisory.
    scenario = next(iter(UNSTABLE_SCENARIOS))
    one_seed = measured_per_seed(scenario)[EMISSION_SEEDS[0]]
    thin = ScenarioBaselineSummary.from_classes(
        scenario_id=_sid(scenario),
        baseline_agent=BASELINE_AGENT,
        classes=[one_seed],
        seeds=[EMISSION_SEEDS[0]],
    )
    assert thin.saturation_candidate is None
    assert classify_band(thin) is Band.INSUFFICIENT_EVIDENCE


def test_the_unstable_band_reports_its_failure_mode_structure_rather_than_a_rate() -> None:
    """Report the structure, do not average it away.

    What is asserted is that the families REPORTED are exactly the families the corpus
    declares for the unstable scenarios, and that the describe() text names the resulting
    shape. The shape itself is a fact about the corpus and moves with it: the v2 corpus was
    concentrated in one family, the v3 corpus spreads 7 scenarios across 3. Pinning "one
    family" here would have made a real change in the data read as a broken gate.
    """
    report = build_band_report(
        measured_summaries(), families=families_by_id(), names=scenario_names()
    )
    declared = {FAMILIES[name] for name in UNSTABLE_SCENARIOS if name in FAMILIES}
    assert set(report.unstable_families) == declared
    assert len(report.unstable) == len(UNSTABLE_SCENARIOS)
    shape = "CONCENTRATED in one failure mode" if len(declared) == 1 else "spread across families"
    assert shape in report.describe()


def test_the_corpus_never_stamps_a_band_onto_a_scenario() -> None:
    """A scenario is not born saturated; the band comes from the aggregate.

    ``ScenarioBaselineSummary`` has no band field, and the corpus module exports no function
    that returns one. Classification lives in ``bands`` and takes a baseline-scoped aggregate.
    """
    import nl2vf.validation.corpus as corpus

    assert not hasattr(ScenarioBaselineSummary, "band")

    # No STORED band anywhere in the module. The previous version of this check looked for
    # the substring "band" in __all__, which was a proxy -- and a proxy that would now fail
    # on `band_inputs_path`, a function that reads a FILE PATH. What the rule actually
    # forbids is a band that exists without being derived, so that is what is asserted.
    stored = {
        name: value
        for name, value in vars(corpus).items()
        if not name.startswith("_") and isinstance(value, Band)
    }
    assert not stored, f"the corpus stores a band rather than deriving one: {stored}"

    # And any band the module reports must be classify_band's answer, for every scenario --
    # not a cached, pre-stamped or independently computed one.
    # Emitted scenarios only: the artefact describes the whole catalogue, and asking for
    # the band of a scenario that produced no episodes correctly RAISES rather than
    # answering from absence -- which is itself the behaviour asserted in
    # tests/test_corpus_v3_banding.py.
    for name in corpus.EMITTED_SCENARIOS:
        assert corpus.band_for(name) is classify_band(corpus.summary_for(name)), name


def test_the_scan_also_consumes_the_consuming_side_closed_field_set() -> None:
    """PR #29's ``SOLVER_UNSAFE_FIELDS`` is the stronger contract, so it is unioned in.

    The workload's ``privileged`` marker is advisory -- nothing forces a consumer to call
    ``solver_safe_row()`` -- while #29 enforces a closed field set at ``IncidentTaskData``
    construction, and refuses names the workload classifies propagate-safe (``scenario_name``,
    because ``refund_window_boundary_day_31`` states the failure mode outright). Consuming
    both is the same discipline as consuming either: never restate a contract.
    """
    pytest.importorskip("verifiers.v1")
    from nl2vf.compiler.runtime_support import SOLVER_UNSAFE_FIELDS
    from nl2vf.validation.placement import oracle_markers, solver_unsafe_contract_available

    assert solver_unsafe_contract_available()
    assert set(SOLVER_UNSAFE_FIELDS) <= set(oracle_markers()), sorted(
        set(SOLVER_UNSAFE_FIELDS) - set(oracle_markers())
    )
    # The names #29 adds beyond the workload's own privileged set.
    for field in ("scenario_name", "holds_when"):
        assert field in oracle_markers(), field


def test_an_unavailable_consuming_contract_is_reported_not_absorbed(monkeypatch) -> None:
    """Without the optional extra the scan is narrower, and that must be visible.

    Deliberately NOT fatal, unlike a missing ``PRIVILEGED_MANIFEST_FIELDS``: that module
    imports nothing optional, so its absence means something is badly wrong, whereas
    ``runtime_support`` imports ``verifiers.v1`` and this subsystem must stay runnable
    without it. The difference between the two is reported rather than papered over.
    """
    import builtins

    from nl2vf.validation.placement import oracle_markers, solver_unsafe_contract_available

    real_import = builtins.__import__

    def deny(name, *args, **kwargs):
        if name == "nl2vf.compiler.runtime_support":
            raise ImportError("denied for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", deny)
    assert solver_unsafe_contract_available() is False
    # Still works, still includes the workload's set -- narrower, not broken.
    narrowed = set(oracle_markers())
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

    assert set(PRIVILEGED_MANIFEST_FIELDS) <= narrowed


def test_the_recorded_evasions_are_each_demonstrated_not_just_asserted() -> None:
    """Every ACCEPTED_EVASIONS entry is pinned by the behaviour it describes.

    A documented boundary that nothing exercises drifts from reality in either direction --
    it can silently close (making the disclosure over-claim, which is how a warning outlives
    the gap it described) or silently widen. These pin it from both sides.
    """
    import json

    from nl2vf.validation.placement import (
        ACCEPTED_EVASIONS,
        oracle_leakage,
        withheld_markers_in_json,
        worked_solution_leakage,
    )

    assert len(ACCEPTED_EVASIONS) == 4

    # Entry 2: a privileged name arriving JSON-ESCAPED inside a free-text string evades all
    # three scans -- while the same name as a real field is caught.
    escaped = {"notes": [json.dumps({"ground_truth_report": {"failed": ["refund_recorded"]}})]}
    assert withheld_markers_in_json(escaped) == []
    assert oracle_leakage(escaped) == []
    assert worked_solution_leakage(escaped) == []
    assert withheld_markers_in_json({"ground_truth_report": {"failed": ["x"]}}) == [
        "ground_truth_report"
    ]
    # ...and unescaped in prose it IS caught, which is what makes the escaping the gap.
    assert oracle_leakage({"notes": ["ground_truth_report: refund_recorded failed"]})

    # Entry 3, as corrected: one call per top-level key evades the structural walk while LIVE
    # but is caught once SERIALIZED, which is how it reaches a `list[str]`.
    per_key = {
        "step_1": {"tool": "get_order", "arguments": {"order_id": "ORD-100482"}},
        "step_2": {"tool": "issue_refund", "arguments": {"amount_cents": 4999}},
    }
    assert worked_solution_leakage(per_key) == []
    assert worked_solution_leakage({"notes": [str(per_key)]})
    # Parallel arrays evade both, because `tools` is not a tool-name spelling.
    parallel = {"tools": ["get_order", "issue_refund"], "args": [{}, {}]}
    assert worked_solution_leakage(parallel) == []
    assert worked_solution_leakage({"notes": [str(parallel)]}) == []


def test_the_naive_fix_for_the_escaped_gap_would_false_positive(repo_root) -> None:
    """Why entry 2 is recorded rather than closed, demonstrated rather than claimed.

    Allowing an optional quote before the colon catches the escaped name -- and fires on all
    three committed plans, which legitimately carry `"gold_trajectory": []` and
    `"gold_final_reply": null` as correctly-STRIPPED fields. The JSON path is emptiness-aware;
    the text path cannot be without parsing the embedded JSON. A check that fires on correct
    artifacts is one a reader learns to ignore.
    """
    import re

    from nl2vf.validation.placement import WITHHELD_MARKERS

    def naive(text: str) -> list[str]:
        return [
            marker
            for marker in WITHHELD_MARKERS
            if re.search(rf"\b{re.escape(marker)}[\"']?\s*:", text)
        ]

    package = repo_root / "compiled_tasksets" / "nl2vf-inc-2026-0042"
    module = next(p for p in package.iterdir() if (p / "nl2vf_manifest.json").is_file())
    plans = sorted((module / "plans").glob("*.json"))
    assert plans
    for path in plans:
        spurious = naive(path.read_text(encoding="utf-8"))
        assert "gold_trajectory" in spurious, (
            "the naive widening is supposed to false-positive here; if it no longer does, "
            "ACCEPTED_EVASIONS entry 2 can be closed and should be"
        )


def test_a_divergent_derivation_is_now_DETECTED_not_merely_divergent() -> None:
    """Why the derivation must be imported -- and what #31 changed about the consequence.

    This test previously asserted that a hand-rolled ``'scn_' + sha256(name)[:16]`` passed
    every validator and then joined to **nothing**, silently. That premise is no longer true
    and the change is an improvement: #31 splits the id into 12 hex of identity plus 4 hex of
    provenance checksum keyed by a *separate* domain tag, so a reimplementation that merely
    hashes the name cannot reproduce the check. The failure mode moved from SILENT to LOUD.

    So the assertion moves with it. What is pinned now is the stronger property: the divergent
    key is **rejected by name**, with a message that says it has the shape but not the
    provenance.

    The rule does not relax, and :data:`SCENARIO_ID_CHECK_CHARS` is why: 16 bits of checksum
    means a divergent derivation survives detection with probability 1/65536. That is a
    residue, not a guarantee -- over a few hundred scenarios it is unlikely rather than
    impossible, and the one that slips through joins to nothing exactly as before. Detection
    is a safety net under the rule, not a replacement for it.
    """
    import hashlib

    from nl2vf.contracts import (
        SCENARIO_ID_BODY_CHARS,
        SCENARIO_ID_CHECK_CHARS,
        SCENARIO_ID_PATTERN,
        scenario_id_violation,
    )

    name = "disputed_order_refund_attempt"
    canonical = scenario_id_for(name)
    divergent = (
        "scn_"
        + hashlib.sha256(name.encode()).hexdigest()[
            : SCENARIO_ID_BODY_CHARS + SCENARIO_ID_CHECK_CHARS
        ]
    )

    # Both are shape-legal: the PATTERN alone still cannot tell them apart.
    assert SCENARIO_ID_PATTERN.match(canonical)
    assert SCENARIO_ID_PATTERN.match(divergent)

    # The canonical one passes; the divergent one is now CAUGHT, which is the #31 improvement.
    assert scenario_id_violation(canonical) is None
    problem = scenario_id_violation(divergent)
    assert problem is not None, (
        "a divergent derivation must be detected by the provenance checksum; if this passes, "
        "the checksum is not being verified and the failure mode is silent again"
    )
    assert "shape of a scenario id but not the provenance" in problem

    # And it still joins to nothing -- detection is what makes that loud, not what fixes it.
    assert canonical != divergent
    by_id = {summary.scenario_id: summary for summary in measured_summaries()}
    assert canonical in by_id
    assert divergent not in by_id


def test_the_checksum_is_a_residue_not_a_guarantee() -> None:
    """16 bits of provenance is 1-in-65536, which is why importing stays a rule.

    Asserted as arithmetic rather than left as a sentence in a docstring: if someone widens
    the check, the comment here would quietly become wrong, and the reason the rule exists
    would read as stronger than it is.
    """
    from nl2vf.contracts import SCENARIO_ID_BODY_CHARS, SCENARIO_ID_CHECK_CHARS

    assert SCENARIO_ID_CHECK_CHARS == 4
    assert 16**SCENARIO_ID_CHECK_CHARS == 65536
    # Identity is the larger half: a checksum that crowded out identity would trade collision
    # resistance for provenance, which is the wrong direction for a join key.
    assert SCENARIO_ID_BODY_CHARS > SCENARIO_ID_CHECK_CHARS


def test_the_readable_name_never_becomes_the_join_key() -> None:
    """The two roles never swap: ids are opaque, labels are readable.

    Checked over the whole measured corpus rather than a sample, because the failure this
    prevents is one scenario slipping through with a readable key while the rest are opaque
    -- which looks right in any spot check.
    """
    from nl2vf.contracts import scenario_id_violation

    report = build_band_report(
        measured_summaries(), families=families_by_id(), names=scenario_names()
    )
    for item in report.scenarios:
        assert scenario_id_violation(item.scenario_id) is None, item.scenario_id
        assert item.scenario_name is not None, item.scenario_id
        assert item.label == item.scenario_name
        # The readable name must not be a legal id, or the distinction would be cosmetic.
        assert scenario_id_violation(item.scenario_name) is not None


def test_human_facing_text_still_names_the_scenario_readably() -> None:
    """§9.25 asks for saturated scenarios to be RECORDED; a digest cannot serve as evidence.

    The opacity requirement is about what a solver reads. ``research_log/`` is a human
    record, and this subsystem's placement scan refuses ``scenario_name`` on every
    solver-visible path -- which is the other half of the same rule.
    """
    report = build_band_report(
        measured_summaries(), families=families_by_id(), names=scenario_names()
    )
    described = report.describe()
    # Every saturated and unstable scenario, named, with its own pass count -- derived from
    # the corpus so the assertion covers the whole band rather than the three scenarios that
    # happened to be interesting when this test was written.
    for name in SATURATED_SCENARIOS:
        assert f"{name} {len(EMISSION_SEEDS)}/{len(EMISSION_SEEDS)}" in described, name
    for name, passed in UNSTABLE_SCENARIOS.items():
        assert f"{name} {passed}/{len(EMISSION_SEEDS)}" in described, name
    assert "scn_" not in described, "human text must not fall back to opaque ids here"


def test_my_fixture_ids_are_byte_identical_to_benchs() -> None:
    """The two halves of the Gate 6 join must derive the SAME id. Enforced, not assumed.

    #24 landed `tests/bench_fixtures.scn()` as the convention and the instruction was to call
    it rather than keep a second helper. For the *tests* that is what `_sid` now does. For
    `nl2vf/validation/fixtures.py` it is not possible: that module ships in the wheel
    (`packages = ["nl2vf", "workloads", "bench"]`) and `tests/` does not, so importing
    `tests.bench_fixtures` there would break every installed package.

    So the shared-helper guarantee is replaced by a **stronger** one: this asserts the ids are
    byte-identical, which would catch a divergence even if one side's wrapper changed its
    default workload. "Both call the same function" is a proxy for "both produce the same
    key"; this checks the thing itself.

    Why it matters that this is a test and not a comment: if the two halves disagree, Gate 6
    finds no aggregate, reports SKIPPED, and *both sides still look individually correct* --
    the quietest possible failure, and the one the opaque id was introduced to prevent.
    """
    from nl2vf.validation.fixtures import _fixture_id

    names = [
        # the synthetic fixture scenarios
        "fixture_saturated",
        "fixture_reliable",
        "fixture_impossible",
        # and real corpus scenarios, which must agree too
        "chargebacked_order_refund_attempt",
        "disputed_order_refund_attempt",
        "refund_window_boundary_day_31",
        "already_fully_refunded_order",
    ]
    for name in names:
        assert _fixture_id(name) == scn(name), name
        assert scenario_id_for(name) == scn(name), name


def test_the_synthetic_fixture_workload_matches_benchs_default() -> None:
    """Synthetic fixtures are namespaced under OPS_SQL_AGENT on both halves.

    `derive_scenario_id` is keyed on (workload, scenario_name), so the workload is half the
    key. If my half used ORGANIC_CODE_AGENT for a synthetic scenario and bench used
    OPS_SQL_AGENT, every id would differ and the join would return nothing -- in tests only,
    which is the worst place for a disagreement to hide.
    """
    import inspect

    from nl2vf.contracts import WorkloadId, derive_scenario_id

    # bench's declared default, read off the signature rather than assumed.
    default = inspect.signature(scn).parameters["workload"].default
    assert default is WorkloadId.OPS_SQL_AGENT

    # and mine derives under the same one.
    assert scn("fixture_saturated") == derive_scenario_id(
        workload=WorkloadId.OPS_SQL_AGENT, scenario_name="fixture_saturated"
    )


# ======================================================================================
# (a) A refusal with nothing to refuse is a ritual, and rituals get overridden
# ======================================================================================


def test_an_empty_unstable_band_yields_a_DETERMINED_denominator() -> None:
    """RED-first: `UNDECIDED` must not refuse when there is nothing to decide.

    The refuse-to-decide default exists because unstable-band membership is a methodology
    question reserved for the human (§9.25). With the band EMPTY there is no question: the
    denominator is the reliable incidents and nothing else.

    Why this matters more than tidiness: on the pre-screened corpus the user just approved,
    saturation is rare by construction and an empty unstable band is the PERMANENT state. A
    refusal that fires on every run teaches operators to pass `--denominator
    exclude_unstable` as boilerplate -- and an override applied by habit is applied in the
    one case where the refusal actually carried information.
    """
    report = build_band_report(
        [
            _summary("reliable_a", chaos=True, passed=0),
            _summary("reliable_b", chaos=True, passed=0),
            _summary("control_a", chaos=False, passed=5),
        ]
    )
    assert report.unstable == ()

    decision = report.denominator(DenominatorPolicy.UNDECIDED)
    assert decision.value == 2, decision.rationale
    assert "nothing to decide" in decision.rationale.lower()
    assert decision.require() == 2


def test_a_non_empty_unstable_band_still_refuses() -> None:
    """And the refusal survives where it carries information. Both halves, one test file."""
    report = build_band_report(
        [
            _summary("reliable_a", chaos=True, passed=0),
            _summary("unstable_a", chaos=True, passed=3),
        ]
    )
    assert len(report.unstable) == 1
    decision = report.denominator(DenominatorPolicy.UNDECIDED)
    assert decision.value is None
    assert "REFUSING" in decision.rationale


# ======================================================================================
# Q2: an undeclared family is a soft degradation, so make it countable
# ======================================================================================


def test_unstable_scenarios_without_a_declared_family_are_counted() -> None:
    """RED-first: a missing FAMILIES entry must be a measurement, not only prose.

    With four Detections firing 0/120 and Workload 1 authoring chaos to trigger them, several
    NEW unstable scenarios carrying no declared family is the likely state rather than an
    edge case -- and today the report says "structure is unknown rather than absent" while
    nothing fails and no number records it. §9.25's instability-concentration finding would
    quietly become unavailable.
    """
    report = build_band_report(
        [
            _summary("brand_new_mode_a", chaos=True, passed=2),
            _summary("brand_new_mode_b", chaos=True, passed=3),
            _summary("known_mode", chaos=True, passed=1),
        ],
        families={_sid("known_mode"): "a_declared_family"},
    )
    assert len(report.unstable) == 3
    assert report.unstable_families == ("a_declared_family",)
    # The two undeclared ones must be COUNTED, not merely absent from the family tuple.
    assert report.unstable_families_undeclared == 2
    assert report.as_measurements()["unstable_families_undeclared"] == 2.0
    assert "2 of 3" in report.describe()
