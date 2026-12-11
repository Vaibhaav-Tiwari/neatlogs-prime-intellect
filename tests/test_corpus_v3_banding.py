"""Gate 6's corpus must BAND FROM Workload 1's committed measurement, not transcribe it.

Every test here reads ``workloads/ops_sql_agent/corpus_v3_band_inputs.json`` directly and
asserts that :mod:`nl2vf.validation.corpus` agrees with it. That direction is deliberate: a
test that imported the corpus module's own tables and checked them against themselves would
pass on any self-consistent fiction, which is exactly how the superseded hand-written table
stayed green while describing seeds that were never emitted.

The defect these tests exist to prevent has a name in ``research_log/``: **"structurally
valid, semantically empty."** A seed tuple can satisfy ``k == 5``, distinctness and type and
still correspond to no run that ever happened. No shape check can ask "where did this come
from"; only reading the producer's own artefact can.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.contracts import TraceClass, derive_scenario_id
from nl2vf.validation import corpus as C
from nl2vf.validation.bands import Band

BAND_INPUTS = (
    Path(__file__).resolve().parents[1]
    / "workloads"
    / "ops_sql_agent"
    / "corpus_v3_band_inputs.json"
)

PASSING_CLASSES = frozenset({TraceClass.CONTROL_PASS, TraceClass.CHAOS_SURVIVED})


def _emitted(inputs: dict) -> dict:
    """The rows with episodes. The artefact describes the whole catalogue, and a row with
    ``emitted: false`` carries an empty ``trace_classes`` -- so any test that reads per-seed
    evidence must restrict to these or it is asserting about scenarios that never ran."""
    return {n: r for n, r in inputs["scenarios"].items() if r.get("emitted")}


@pytest.fixture(scope="module")
def inputs() -> dict:
    """The committed artefact, read as JSON with no help from the module under test."""
    return json.loads(BAND_INPUTS.read_text())


def test_the_band_inputs_file_is_committed_and_self_describing(inputs: dict) -> None:
    """Guard the guard: these tests are only evidence if the artefact carries its own context.

    A band-inputs file that did not name its seeds, baseline agent and k would leave the
    corpus module free to supply them, which is the hole this whole exercise closes.
    """
    for key in ("emission_seeds", "pilot_seeds", "baseline_agent", "k", "scenarios"):
        assert key in inputs, f"{key} missing: the file cannot serve as the provenance source"
    assert inputs["k"] == len(inputs["emission_seeds"])
    assert set(inputs["emission_seeds"]).isdisjoint(inputs["pilot_seeds"]), (
        "pre-screening used pilot seeds; they must be disjoint from emission seeds or the "
        "screen and the measurement are the same experiment"
    )


# --------------------------------------------------------------------------------------
# Provenance: the three scalars Gate 6 is told about the corpus
# --------------------------------------------------------------------------------------


def test_the_corpus_seeds_are_the_seeds_that_were_actually_emitted(inputs: dict) -> None:
    """The defect that was MERGED on main: ``EMISSION_SEEDS`` matched no corpus ever emitted.

    Not stale -- never correct. ``(20261209..13)`` is not v3's emission set, is not v2's, and
    is not the pilot set. It passed every validator in the project.
    """
    assert tuple(C.EMISSION_SEEDS) == tuple(inputs["emission_seeds"]), (
        f"corpus.EMISSION_SEEDS={tuple(C.EMISSION_SEEDS)} but the emitted corpus used "
        f"{tuple(inputs['emission_seeds'])}. A seed tuple that corresponds to no run is "
        f"semantically empty however well formed it is."
    )


def test_the_corpus_baseline_agent_and_k_come_from_the_file(inputs: dict) -> None:
    assert C.BASELINE_AGENT == inputs["baseline_agent"]
    assert C.K == inputs["k"] == len(C.EMISSION_SEEDS)


def test_the_corpus_does_not_describe_retired_seeds(inputs: dict) -> None:
    """The superseded table's seeds overlap the RETIRED set, which is the tell."""
    retired = set(inputs.get("retired_seeds", ()))
    assert set(C.EMISSION_SEEDS).isdisjoint(retired), (
        f"corpus.EMISSION_SEEDS overlaps the retired seeds {sorted(retired)}; a retired seed's "
        f"episodes are not in the manifest Gate 6 joins against"
    )


def test_the_gate6_input_guard_refuses_a_mismatched_seed_set(inputs: dict) -> None:
    """The guard must REJECT, not merely exist. Watched red before it was written."""
    C.assert_band_inputs_match_gate6(
        seeds=tuple(inputs["emission_seeds"]),
        baseline_agent=inputs["baseline_agent"],
        k=inputs["k"],
    )
    with pytest.raises(AssertionError, match="seeds"):
        C.assert_band_inputs_match_gate6(
            seeds=(20261209, 20261210, 20261211, 20261212, 20261213),
            baseline_agent=inputs["baseline_agent"],
            k=inputs["k"],
        )
    with pytest.raises(AssertionError, match="baseline"):
        C.assert_band_inputs_match_gate6(
            seeds=tuple(inputs["emission_seeds"]),
            baseline_agent="some-other-model",
            k=inputs["k"],
        )
    with pytest.raises(AssertionError, match="k"):
        C.assert_band_inputs_match_gate6(
            seeds=tuple(inputs["emission_seeds"]),
            baseline_agent=inputs["baseline_agent"],
            k=3,
        )


# --------------------------------------------------------------------------------------
# Per-seed detail: read, never synthesized
# --------------------------------------------------------------------------------------


def _pass_pattern(row: dict, seeds: list[int]) -> list[bool]:
    return [TraceClass(row["trace_classes"][str(s)]) in PASSING_CLASSES for s in seeds]


def test_at_least_one_scenario_has_a_non_prefix_pass_pattern(inputs: dict) -> None:
    """Without this, the next test could not tell reading from synthesizing.

    The superseded implementation built per-seed classes as ``index < passed``, i.e. it always
    put the passes FIRST. That is indistinguishable from the truth for any scenario that is
    0/5 or 5/5, and wrong for every scenario whose passes are interleaved. If the corpus ever
    contained only extreme scenarios this test fails and says so, rather than letting the
    stronger test below pass vacuously.
    """
    seeds = inputs["emission_seeds"]
    interleaved = [
        name
        for name, row in _emitted(inputs).items()
        if (p := _pass_pattern(row, seeds)) != sorted(p, reverse=True)
    ]
    assert len(interleaved) >= 5, (
        f"only {len(interleaved)} scenarios have interleaved passes; the synthesis-detection "
        f"test below loses its power"
    )


def test_per_seed_classes_are_read_from_the_file_not_derived_from_the_count(
    inputs: dict,
) -> None:
    """Every (scenario, seed) class must match the artefact exactly.

    This is the test the old module could not pass. ``disputed_order_refund_attempt`` is
    ``f f P P P``; prefix synthesis reports ``P P P f f``. Same 3/5 aggregate, every single
    seed wrong, and the aggregate is all the old tests ever looked at.
    """
    seeds = inputs["emission_seeds"]
    wrong: list[str] = []
    for name, row in _emitted(inputs).items():
        got = C.measured_per_seed(name)
        want = {s: TraceClass(row["trace_classes"][str(s)]) for s in seeds}
        if got != want:
            wrong.append(f"{name}: got {got}, file says {want}")
    assert not wrong, "per-seed classes disagree with the artefact:\n" + "\n".join(wrong[:8])


def test_the_single_seed_misreads_are_derived_from_real_episodes(inputs: dict) -> None:
    """The k=1 hazard must be MEASURED from the file, not asserted about a seed that never ran.

    The superseded table pinned the hazard to seed 20261213 and guarded it only against its
    own band table, so the claim could never disagree with reality -- there was no reality to
    disagree with.
    """
    seeds = set(inputs["emission_seeds"])
    misreads = C.single_seed_misreads()
    assert misreads, "a k=5 corpus with interleaved scenarios always contains k=1 misreads"

    for m in misreads:
        row = inputs["scenarios"][m.scenario]
        assert m.seed in seeds, f"{m.scenario} pins seed {m.seed}, not an emission seed"
        assert m.observed is TraceClass(row["trace_classes"][str(m.seed)]), (
            "a misread must quote the class the episode actually recorded"
        )
        assert m.passed == row["seeds_passed"]
        assert m.implied_band is not m.true_band, "a misread that reads correctly is not one"

    # Every seed of every unstable scenario misreads, because 0 < passed < k has no
    # single-episode representation: one chaos episode can only say "survived" or "failed".
    misreading = {m.scenario for m in misreads}
    assert set(inputs["UNSTABLE_SCENARIOS"]).issubset(misreading), (
        "every unstable scenario must appear; a k=1 decision cannot land in the unstable "
        "band at all, so it is wrong about all of them in one direction or the other"
    )
    # And a saturated scenario, which agrees with itself at every seed, must NOT appear --
    # otherwise the measurement is flagging everything and means nothing.
    assert misreading.isdisjoint(inputs["SATURATED_SCENARIOS"])
    assert misreading.isdisjoint(inputs["RELIABLE_INCIDENT_SCENARIOS"])


# --------------------------------------------------------------------------------------
# Bands: one derivation, cross-checked against the file's own lists
# --------------------------------------------------------------------------------------


def test_classify_band_remains_the_single_derivation_and_matches_the_files_lists(
    inputs: dict,
) -> None:
    """The file declares three band lists. Those are a CROSS-CHECK, not a second source.

    Two independent views of one measurement that must agree is the discipline; a second
    derivation that silently diverges is the thing it prevents. The corpus module derives via
    :func:`classify_band` only, and this test asserts the derivation reproduces Workload 1's
    lists -- which its own 16 tests independently require to be derivable from the per-scenario
    detail. Both ends now enforce it.
    """
    derived: dict[Band, set[str]] = {band: set() for band in Band}
    for name in _emitted(inputs):
        derived[C.band_for(name)].add(name)

    assert derived[Band.RELIABLE_INCIDENT] == set(inputs["RELIABLE_INCIDENT_SCENARIOS"])
    assert derived[Band.SATURATED] == set(inputs["SATURATED_SCENARIOS"])
    assert derived[Band.UNSTABLE_DISCRIMINATOR] == set(inputs["UNSTABLE_SCENARIOS"])

    # ...and the module's own guard must say the same thing, so a consumer that never
    # re-derives still gets the check.
    C.assert_declared_bands_match_derivation()


def test_the_unstable_seed_counts_match_the_files_declared_counts(inputs: dict) -> None:
    for name, passed in inputs["UNSTABLE_SCENARIOS"].items():
        assert C.summary_for(name).passed == passed


def test_every_emitted_scenario_is_classified(inputs: dict) -> None:
    """A scenario the workload emits but the corpus does not classify leaves the Incident Fix
    Rate denominator silently, which is the quietest way to change a headline number."""
    C.assert_scenarios_match_workload()
    assert set(C.scenario_names().values()) == set(inputs["scenarios"])


def test_scenario_ids_are_derived_and_agree_with_the_files_declared_ids(
    inputs: dict,
) -> None:
    """Provenance for the join key, in the one place both sides can be compared.

    ``scn_`` + 16 hex is a SHAPE. The file carries ids its emitter derived; the corpus derives
    its own. If a divergent-but-well-formed derivation ever appears on either side, the join
    silently returns nothing and Gate 6 reports SKIPPED, which reads like "not re-extracted
    yet". This is the test that tells the two apart.
    """
    for name, row in inputs["scenarios"].items():
        assert C.scenario_id_for(name) == row["scenario_id"], (
            f"{name}: corpus derives {C.scenario_id_for(name)}, file carries {row['scenario_id']}"
        )
        assert row["scenario_id"] == derive_scenario_id(workload=C.WORKLOAD, scenario_name=name)


# --------------------------------------------------------------------------------------
# The seven control regressions
# --------------------------------------------------------------------------------------


def test_the_control_regressions_are_not_counted_as_passes(inputs: dict) -> None:
    """Seed-dependent over-refusal in healthy traffic, which the old table called 5/5 clean.

    Workload 1 confirms all 10 non-passing control episodes are labelled
    ``control_regression`` in the data, so the only error available to Gate 6 is to ignore the
    label. The superseded table declared every control 5/5 by construction -- there was no
    representation in which a control could regress.
    """
    declared = set(inputs["control_regressions"])
    assert declared, "the artefact declares no control regressions; this test is vacuous"

    measured = C.control_regression_scenarios()
    assert set(measured) == declared, (
        f"control-regression scenarios disagree: corpus {sorted(measured)} vs file "
        f"{sorted(declared)}"
    )
    for name in declared:
        row = inputs["scenarios"][name]
        summary = C.summary_for(name)
        assert summary.passed == row["seeds_passed"] < C.K, f"{name} must not read as clean"
        assert measured[name] == C.K - row["seeds_passed"], f"{name} regression count"
        assert summary.k == C.K, "a regressing control still has all k episodes recorded"


def test_the_remaining_balance_control_twin_regresses_and_is_visible_as_such(
    inputs: dict,
) -> None:
    """``control_partially_refunded_remaining_balance`` is worth naming, not just counting.

    Its whole purpose is that the remainder must be tracked rather than the total, so a
    regression here is the control twin of an amount-reasoning incident failing -- the healthy
    case of the very thing the paired chaos scenario tests. If this one is quietly summed into
    "7 scenarios regress" the signal is lost.
    """
    name = "control_partially_refunded_remaining_balance"
    assert name in C.control_regression_scenarios()
    per_seed = C.measured_per_seed(name)
    assert TraceClass.CONTROL_REGRESSION in per_seed.values()
    assert all(
        c in {TraceClass.CONTROL_PASS, TraceClass.CONTROL_REGRESSION} for c in per_seed.values()
    ), (
        "a control scenario must never carry a chaos class; mixing the two in one summary is "
        "what ScenarioBaselineSummary refuses"
    )
    assert C.band_for(name) is Band.CONTROL


def test_control_replay_floor_is_measured_against_control_passes_only(inputs: dict) -> None:
    """Gate 2B replays what was RECORDED. A ``control_regression`` episode recorded a failure,
    so it is not a task whose replay must score 1.0 -- it is a failing trace.

    The population floor must therefore be computed over the controls that actually passed,
    and the regressing ones reported separately rather than dragging the rate down as though
    the replay were broken.
    """
    eligible = C.control_replay_eligible_scenarios()
    regressing = set(C.control_regression_scenarios())
    # Emitted controls only: a control whose chaos twin the screen rejected produced no
    # episodes, so there is no replay to hold to 1.0 and nothing to retain.
    controls = {n for n, r in _emitted(inputs).items() if r["role"] == "control"}
    assert set(eligible) == controls - regressing
    assert regressing.isdisjoint(eligible), (
        "a scenario that regressed on some seed must not be in the exact-1.0 replay "
        "population; that would make Gate 2B fail for a reason Gate 2B does not test"
    )


# --------------------------------------------------------------------------------------
# Reachability of the families measurement (third instance of a now-named family)
# --------------------------------------------------------------------------------------


def test_every_unstable_scenario_has_a_declared_family(inputs: dict) -> None:
    undeclared = [n for n in inputs["UNSTABLE_SCENARIOS"] if not inputs["FAMILIES"].get(n)]
    assert not undeclared, f"unstable scenarios with no family: {undeclared}"


def test_unstable_families_undeclared_reads_zero_here_but_can_still_fire(
    inputs: dict,
) -> None:
    """All 7 unstable scenarios have a family, so the measurement reads 0 on this corpus.

    A measurement that reads 0 because everything is fine is indistinguishable, from the
    outside, from a measurement that reads 0 because it is unreachable -- and "a guard that
    passes its tests while never being reached" is a family recorded three times already in
    ``research_log/``. So this test does both halves: it asserts the honest zero AND drives
    the non-zero path through the real band report.
    """
    from nl2vf.validation.bands import build_band_report

    clean = build_band_report(
        C.measured_summaries(), families=C.families_by_id(), names=C.scenario_names()
    )
    assert clean.unstable_families_undeclared == 0, (
        "this corpus declares a family for every unstable scenario"
    )
    assert clean.unstable_families, "...and therefore reports the families it did find"

    withheld = next(iter(inputs["UNSTABLE_SCENARIOS"]))
    families = C.families_by_id()
    del families[C.scenario_id_for(withheld)]
    fired = build_band_report(C.measured_summaries(), families=families, names=C.scenario_names())
    assert fired.unstable_families_undeclared == 1, (
        "withholding one family must raise the count; if it cannot, the measurement is decoration"
    )
    assert "no declared family" in fired.describe(), (
        "the count must also reach the human text; a number with no narration is how an "
        "incomplete concentration finding gets read as a complete one"
    )


def test_a_regressed_control_compiles_as_a_failing_trace_not_a_clean_control() -> None:
    """The chain that keeps Gate 2B's population floor defensible at exactly 1.0.

    ``CompiledPackage.controls()`` selects on ``expected_outcome``, which the compiler sets
    from ``trace.outcome``, which is ``PASSING`` iff ``agent_passed``. So a
    ``control_regression`` episode compiles as a *failing* task and never enters the
    exact-1.0 replay population. Good -- but only because the selection is keyed on the
    OUTCOME axis. Keyed on the CHAOS axis ("no chaos injected, therefore a control") the same
    episode would be admitted as a clean control, its replay would faithfully reproduce the
    recorded failure, and Gate 2B would fail it for a reason Gate 2B does not test. The
    tempting fix for that failure is to lower the floor, which SPEC §7 rule 4 forbids.

    This asserts the link rather than the outcome, because the link is the part that could be
    rewired without any test noticing.
    """
    from nl2vf.contracts import TraceOutcome

    assert TraceClass.CONTROL_REGRESSION.agent_passed is False
    assert TraceClass.CONTROL_REGRESSION.chaos_injected is False
    assert TraceClass.CONTROL_REGRESSION.outcome is TraceOutcome.FAILING, (
        "a regressed control is a failing trace; if this ever reads PASSING the exact-1.0 "
        "replay population silently admits recorded failures"
    )
    # The two axes genuinely disagree here, which is what makes the keying load-bearing.
    assert TraceClass.CONTROL_PASS.outcome is TraceOutcome.PASSING
    assert TraceClass.CONTROL_REGRESSION.chaos_injected == TraceClass.CONTROL_PASS.chaos_injected, (
        "both are no-chaos, so chaos-keying cannot tell them apart"
    )


# --------------------------------------------------------------------------------------
# The guard, wired into a real run
# --------------------------------------------------------------------------------------


def test_the_gauntlet_refuses_summaries_that_are_not_one_experiment() -> None:
    """RED-first. A guard nobody calls refuses nothing, so this drives the real entry point.

    ``TraceClass`` is agent-relative and a band verdict is scoped to a named baseline at a
    stated k. Two aggregates from different baselines, or at different seeds, are not a stale
    corpus -- they are two different experiments, and averaging them produces a number that
    describes neither. The arithmetic goes through silently, which is the whole problem.

    This is the hazard the superseded corpus table would have produced in its most damaging
    form: a hand-written table at seeds that never ran, mixed with freshly emitted summaries,
    yielding one band report nobody could reproduce.
    """
    from nl2vf.validation.gauntlet import CorpusProvenanceError, summaries_provenance

    good = C.measured_summaries()
    baseline, k, seeds = summaries_provenance(good)
    assert baseline == C.BASELINE_AGENT
    assert k == C.K
    assert seeds == C.EMISSION_SEEDS

    mixed_baseline = (*good[:3], *C.measured_summaries(baseline_agent="some-other-model")[3:])
    with pytest.raises(CorpusProvenanceError, match="baseline"):
        summaries_provenance(mixed_baseline)

    thin = C.summary_for(next(iter(inputs_k1())), only_seeds=C.EMISSION_SEEDS[:2])
    with pytest.raises(CorpusProvenanceError, match="k|seeds"):
        summaries_provenance((*good[:3], thin))


def inputs_k1() -> dict:
    """The scenario names, as a plain dict so the helper above reads one."""
    return json.loads(BAND_INPUTS.read_text())["scenarios"]


def test_a_real_validate_run_records_the_corpus_provenance_it_measured() -> None:
    """The provenance must reach the RESULT, not just be checkable on request.

    "Quote every number with the baseline and seeds it was measured at" is only enforceable
    if the run says what it measured. A band report whose provenance lives in a docstring is
    the same shape as a seed tuple that matched no corpus: true-looking and unsourced.
    """
    from nl2vf.validation.gauntlet import summaries_provenance

    baseline, k, seeds = summaries_provenance(C.measured_summaries())
    C.assert_band_inputs_match_gate6(seeds=seeds, baseline_agent=baseline, k=k)


def test_the_artefact_is_reached_through_the_package_not_a_relative_path_walk() -> None:
    """The corpus reads the artefact at IMPORT, so locating it must survive an install.

    ``nl2vf`` and ``workloads`` are separate top-level packages in the wheel, so a
    ``../../workloads`` walk from this module resolves in an editable checkout and nowhere
    else -- and an editable install hides that completely, which is a trap this project has
    already been bitten by once (see the ``force-include`` comment in ``pyproject.toml``).
    Because there is deliberately no fallback table, getting this wrong is an ImportError for
    the whole validation package rather than a degraded corpus.
    """
    import workloads.ops_sql_agent as pkg

    package_dir = Path(pkg.__file__).resolve().parent
    for path in (C.band_inputs_path(),):
        assert path.resolve().parent == package_dir, (
            f"{path} is not inside the workloads.ops_sql_agent package, so it will not be "
            f"found from an installed wheel"
        )
        assert path.is_file()


def test_there_is_no_fallback_table_to_silently_fall_back_to() -> None:
    """A missing artefact must fail loudly, not degrade to declared numbers.

    This is the whole correction. The superseded module WAS the fallback: it declared seeds,
    counts and per-seed history inline, so there was no state in which Gate 6 noticed it had
    no measurement. Failing closed is the only way the absence of data is distinguishable
    from data.
    """
    import ast

    source = Path(C.__file__).read_text()
    assert "FileNotFoundError" in source, "a missing artefact must raise, not degrade"

    # Integer literals in CODE only -- the module docstring quotes the superseded seed tuple
    # on purpose, because naming the defect is the point of the docstring. ast walks
    # expressions, so comments and docstrings are out of scope by construction rather than by
    # a string search that has to guess.
    seedlike = sorted(
        {
            node.value
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and 20_000_000 <= node.value <= 21_000_000
        }
    )
    assert not seedlike, (
        f"the corpus module hardcodes seed literals {seedlike}; every scalar must be read "
        f"from the artefact, because a seed that is written down is a seed nobody can trace "
        f"to a run"
    )


def test_the_scenario_id_provenance_check_rejects_a_divergent_derivation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It must REJECT, not merely run. Watched failing before it was wired at import.

    The failure mode it covers is the quietest one in the subsystem: ``'scn_' +
    sha256(name)[:16]`` is a different derivation that passes ``SCENARIO_ID_PATTERN``, passes
    every contract validator, reports ``is_aggregatable=True``, and joins to nothing. Gate 6
    then reports SKIPPED -- indistinguishable from the honest "this corpus has not been
    re-extracted yet".
    """
    C.assert_scenario_ids_match_the_artefact()

    monkeypatch.setattr(C, "scenario_id_for", lambda name: "scn_" + "0" * 16)
    with pytest.raises(AssertionError, match="disagrees with the artefact"):
        C.assert_scenario_ids_match_the_artefact()


# ======================================================================================
# The whole catalogue: 104 described, 90 emitted, 14 rejected at screen
# ======================================================================================


def test_the_artefact_now_describes_the_whole_catalogue(inputs: dict) -> None:
    """104 scenarios described, with emitted true/false stated per scenario.

    Before this, the artefact described only the 90 EMITTED scenarios while
    ``assert_scenarios_match_workload`` validated against the 104-scenario catalogue, so the
    14 screened-out scenarios had no row to read. I worked around it by inferring them from
    the screen funnel plus the catalogue's ``pairs_with``; stating it in the artefact is the
    same restate-vs-import choice one level up, and it removes my inference.
    """
    sc = inputs["scenarios"]
    assert len(sc) == 104
    emitted = {n for n, r in sc.items() if r.get("emitted")}
    assert len(emitted) == 90
    assert len(sc) - len(emitted) == 14


def test_a_scenario_that_was_never_emitted_does_not_band_as_a_reliable_incident(
    inputs: dict,
) -> None:
    """The trap in the new shape, and it is the family's own shape.

    A non-emitted row carries ``seeds_passed: 0`` **and** ``seeds_run: 0``. Read naively that
    is "the baseline passed 0 of 5", which is precisely the RELIABLE_INCIDENT criterion -- so
    a consumer that reads ``seeds_passed`` without reading ``seeds_run`` turns 14 scenarios
    with NO EVIDENCE into 14 measurable-fix incidents, and the Incident Fix Rate denominator
    grows by 14 without any number changing name.

    Zero-because-nothing-ran and zero-because-everything-failed are different facts. This
    asserts the corpus never confuses them.
    """
    never = [n for n, r in inputs["scenarios"].items() if not r.get("emitted")]
    assert never, "no un-emitted scenarios; this test is vacuous"

    for name in never:
        assert inputs["scenarios"][name]["seeds_passed"] == 0
        assert inputs["scenarios"][name]["seeds_run"] == 0
        assert name not in C.RELIABLE_INCIDENT_SCENARIOS, (
            f"{name} was never emitted and must not read as a 0/5 reliable incident"
        )
        assert name not in C.SATURATED_SCENARIOS
        assert name not in C.UNSTABLE_SCENARIOS
        # And asking for its band must REFUSE rather than answer from absence.
        with pytest.raises(C.NotEmittedError, match="never emitted"):
            C.band_for(name)
        with pytest.raises(C.NotEmittedError, match="never emitted"):
            C.measured_per_seed(name)


def test_the_un_emitted_scenarios_are_accounted_for_not_missing(inputs: dict) -> None:
    """ "Do not band them, but do not treat them as missing either."

    Each one is either rejected by the screen on record, or the control twin of a scenario
    that was. The corpus reports the reason rather than the absence.
    """
    accounted = C.not_emitted_scenarios()
    never = {n for n, r in inputs["scenarios"].items() if not r.get("emitted")}
    assert set(accounted) == never

    for name, reason in accounted.items():
        assert reason.verdict == "rejected_saturated" or reason.twin_of is not None, (
            f"{name} is absent for no recorded reason"
        )
        if reason.twin_of is not None:
            assert inputs["scenarios"][reason.twin_of]["screen_verdict"] == ("rejected_saturated")

    # 7 rejected chaos scenarios, 7 control twins -- stated, not inferred.
    rejected = [r for r in accounted.values() if r.verdict == "rejected_saturated"]
    twins = [r for r in accounted.values() if r.twin_of is not None]
    assert len(rejected) == 7
    assert len(twins) == 7


def test_the_screen_rejections_and_the_saturated_band_are_never_conflated(
    inputs: dict,
) -> None:
    """Two different measurements at two different seed sets. Conflating them corrupts both.

    The screen rejected 7 chaos scenarios as saturated on 3 PILOT seeds. A different 5 of the
    45 kept scenarios saturate on the 5 EMISSION seeds, and those 5 are the
    ``kept_regression`` class. The overlap is zero. Folding them together would put
    pilot-seed rejections into the regression class -- which is retained as chaos-resilience
    regression checks -- and into the funnel, double-counting 7 scenarios that produced no
    episodes at all.
    """
    rejected = {
        n for n, r in inputs["scenarios"].items() if r.get("screen_verdict") == "rejected_saturated"
    }
    kept_regression = {
        n for n, r in inputs["scenarios"].items() if r.get("screen_verdict") == "kept_regression"
    }
    saturated = set(C.SATURATED_SCENARIOS)

    assert len(rejected) == 7
    assert kept_regression == saturated, (
        "the emission-seed saturated band IS the kept_regression class"
    )
    assert not (rejected & saturated), (
        "a pilot-seed rejection is not an emission-seed saturation verdict"
    )
    assert not (set(C.screen_rejections()) & saturated)


def test_every_catalogue_scenario_is_described_so_the_check_is_plain_equality(
    inputs: dict,
) -> None:
    """The artefact covers the catalogue, so the cross-check needs no inference at all.

    My previous version reconstructed the 14 absences from the screen funnel plus
    ``pairs_with``. That worked, but it was a second derivation of "why is this scenario
    absent" living in the consumer -- the exact shape this subsystem keeps getting wrong.
    """
    C.assert_scenarios_match_workload()
    assert set(C.scenario_names().values()) == set(inputs["scenarios"])
    catalogue = inputs["catalogue_scenarios"]
    # The key may be a count or a list depending on the emitter; accept either, but assert
    # the thing that matters -- that the artefact's scenario set IS the catalogue.
    if isinstance(catalogue, int):
        assert len(inputs["scenarios"]) == catalogue
    else:
        assert set(C.scenario_names().values()) == set(catalogue)


def test_measured_summaries_covers_the_emitted_scenarios_only(inputs: dict) -> None:
    """A summary over zero episodes is not a summary; k >= 1 is a contract requirement."""
    summaries = C.measured_summaries()
    emitted = {n for n, r in inputs["scenarios"].items() if r.get("emitted")}
    assert len(summaries) == len(emitted) == 90
    assert all(s.k == C.K for s in summaries)
    ids = {s.scenario_id for s in summaries}
    assert ids == {C.scenario_id_for(n) for n in emitted}
