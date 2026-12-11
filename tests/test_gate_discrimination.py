"""THE deliverable: every gate proven to reject what it exists to reject.

"Six gates that pass" is worth nothing. A gate that runs but does not discriminate is worse
than no gate, because it certifies a broken task with a green check -- and this project has
already caught six distinct bugs of exactly that shape.

So every test here comes in a pair:

* **RED** -- the gate rejects a deliberately-broken fixture from
  :mod:`nl2vf.validation.fixtures`. Observed failing before the green half was written.
* **GREEN** -- the same gate accepts the real committed package.

Each red test asserts more than ``status is FAILED``. It asserts the gate's ``reason`` names
the specific defect, because a gate that fails for the wrong reason is a gate that will pass
the next variant of the same bug. And several of them assert that the *other* gates stay
green on the same broken fixture -- which is the argument for why that gate has to exist at
all, rather than being folded into a neighbour.

Everything runs offline: no inference, no network, no container, no ``verifiers``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nl2vf.compiler.plan import GradingProfile
from nl2vf.contracts import AdversaryId, GateStatus
from nl2vf.validation import (
    DenominatorPolicy,
    isolation_support_summary,
    load_package,
    run_gate1,
    run_gate2a,
    run_gate2b,
    run_gate3,
    run_gate4,
    run_gate5,
    run_gate6,
)
from nl2vf.validation.fixtures import (
    broken_fixtures_for,
    gate5_asserts_a_recorded_timestamp,
    single_spelling_resolver,
)
from nl2vf.validation.package import CompiledPackage, LoadedTask
from tests.conftest import REPO_ROOT

PACKAGE_DIR = REPO_ROOT / "compiled_tasksets" / "nl2vf-inc-2026-0042"
FIXTURE_LOCK = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "holdout_lock.json"
HARNESS = REPO_ROOT / "harness_spec.yaml"
BUNDLE = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "incident_INC-2026-0042.json"


@pytest.fixture(scope="module")
def package() -> CompiledPackage:
    """The real committed package, loaded from disk through the firewall."""
    return load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)


@pytest.fixture(scope="module")
def incident(package: CompiledPackage) -> LoadedTask:
    return package.incidents()[0]


@pytest.fixture(scope="module")
def control(package: CompiledPackage) -> LoadedTask:
    """The *refund* control, whose correct behaviour is to refund rather than escalate."""
    return package.task("inc-2026-0042-ctl-b41f29ac55d0e7731c8a4e6f0920ad18")


@pytest.fixture(scope="module")
def bundle():
    from nl2vf.contracts import IncidentBundle

    return IncidentBundle.model_validate_json(BUNDLE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def broken(incident: LoadedTask, control: LoadedTask, package: CompiledPackage):
    return broken_fixtures_for(
        incident=incident, control=control, verifier_dir=str(package.verifier_dir)
    )


def _one(broken_set, gate, name):
    for fixture in broken_set[gate]:
        if fixture.name == name:
            return fixture
    raise AssertionError(f"no broken fixture named {name!r} for gate {gate.value}")


# ======================================================================================
# Gate 1 -- Structural & Gold/No-Op Parity
# ======================================================================================


def test_gate1_rejects_a_task_that_passes_without_a_fix(broken, incident) -> None:
    """RED: untouched scores 1.0, so the task measures nothing."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G1_STRUCTURAL_PARITY, "gate1_passes_without_a_fix")
    report = run_gate1(fixture.task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK)

    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["noop_reward"] == 1.0
    assert "passes without a fix" in report.reason
    # The gate must name WHY, not just that it failed: a reason that said only "noop != 0"
    # would not distinguish this from a task whose assertions errored.
    assert "already satisfied by its own seed" in report.reason


def test_the_no_op_fixture_is_invisible_to_the_other_gates(broken, incident) -> None:
    """Why Gate 1's no-op half has to exist: nothing else sees this defect.

    The same broken fixture is accepted by Gate 4 (every alternative recovery still scores
    1.0) and by Gate 5 (it is perfectly deterministic). If Gate 1 did not check the untouched
    case, this task would reach §6 and produce numbers.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G1_STRUCTURAL_PARITY, "gate1_passes_without_a_fix")
    assert run_gate4(fixture.task, lock_path=FIXTURE_LOCK).status is GateStatus.PASSED
    assert run_gate5(fixture.task, lock_path=FIXTURE_LOCK).status is GateStatus.PASSED


def test_gate1_rejects_a_task_whose_gold_solution_fails(broken) -> None:
    """RED: the recorded fix cannot satisfy the task, so no agent can."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G1_STRUCTURAL_PARITY, "gate1_gold_fails")
    report = run_gate1(fixture.task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK)

    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["gold_reward"] != 1.0
    assert "GOLD solution scored" in report.reason
    assert "refund_amount_correct" in report.reason


def test_gate1_accepts_the_real_package(package: CompiledPackage) -> None:
    """GREEN: untouched = 0.0 and gold = 1.0 on every committed task."""
    for task in package.tasks:
        report = run_gate1(task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK)
        assert report.status is GateStatus.PASSED, f"{task.task_id}: {report.reason}"
        assert report.measurements["noop_reward"] == 0.0
        assert report.measurements["gold_reward"] == 1.0


def test_gate1_always_says_it_is_blind_to_world_sufficiency(package) -> None:
    """A pass that reads stronger than it is does more damage than a fail.

    ``--only-gold`` replays the gold *literal*, so Gate 1 passes whether or not the world
    could have produced the values the gold used. That qualification is in the report text on
    every outcome, pass or fail -- not in a docstring somewhere.
    """
    for task in package.tasks:
        report = run_gate1(task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK)
        assert "structurally blind to world-sufficiency" in report.reason
        assert "replays the gold literal" in report.reason


# ======================================================================================
# Gate 2A -- Offline Trace Rescore Fidelity
# ======================================================================================


def test_gate2a_rejects_a_signature_that_fires_on_healthy_traffic(broken, bundle) -> None:
    """RED: control parity collapses, so the Detection translation disagrees with production."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2A_OFFLINE_RESCORE, "gate2a_signature_fires_on_controls")
    report = run_gate2a(
        fixture.task,
        failing_traces=bundle.failing_traces,
        control_traces=bundle.control_traces,
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["control_parity_rate"] < 0.95
    assert "fires on healthy traffic" in report.reason


def test_gate2a_rejects_a_signature_that_never_fires(broken, bundle) -> None:
    """RED, and the more dangerous direction: it reads as PERFECT control parity.

    100% of controls score 1.0 because nothing ever fires. Only the failing-trace half of the
    criterion can see it -- a gate that measured controls alone would certify a Detection
    that checks nothing.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2A_OFFLINE_RESCORE, "gate2a_signature_never_fires")
    report = run_gate2a(
        fixture.task,
        failing_traces=bundle.failing_traces,
        control_traces=bundle.control_traces,
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["control_parity_rate"] == 1.0, (
        "the point of this fixture is that the control half is perfect"
    )
    assert report.measurements["failing_parity_rate"] < 1.0
    assert "source FAILING trace" in report.reason


def test_gate2a_rejects_a_single_spelling_span_kind_resolver(incident, bundle) -> None:
    """RED: the renamed read-path spellings stop resolving, and the gate blames the MAPPING.

    This is the assertion that matters most in this file. With a resolver that knows only the
    canonical UPPER_SNAKE spelling, ``tool_call`` normalizes to UNKNOWN -- so a Detection over
    tool calls silently stops firing. The gate must report a *mapping* failure naming the
    offending spellings, NOT a Detection disagreement, because the latter sends the debugging
    to the wrong place and this project has lost time to exactly that three times.
    """
    report = run_gate2a(
        incident,
        failing_traces=bundle.failing_traces,
        control_traces=bundle.control_traces,
        resolver=single_spelling_resolver,
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["cross_path_divergences"] > 0
    assert "MAPPING failure, not a Detection disagreement" in report.reason
    assert "never case-fold" in report.reason
    # The offending spellings are named, so the report is actionable without a rerun.
    assert "'tool_call'" in report.reason or "'agent_action'" in report.reason
    # And parity is NOT measured at all, rather than measured over a broken mapping and
    # reported under the Detection rules' name.
    assert report.measurements["parity_measured"] == 0.0
    assert "parity was NOT measured at all" in report.reason


def test_gate2a_accepts_the_real_package_over_both_mcp_spellings(incident, bundle) -> None:
    """GREEN: 100% of failing traces score 0.0 and >=95% of controls score 1.0, both paths."""
    report = run_gate2a(
        incident,
        failing_traces=bundle.failing_traces,
        control_traces=bundle.control_traces,
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.PASSED, report.reason
    assert report.measurements["failing_parity_rate"] == 1.0
    assert report.measurements["control_parity_rate"] == 1.0
    assert report.measurements["cross_path_divergences"] == 0
    assert report.measurements["unscoreable_traces"] == 0


def test_gate2a_requires_a_renamed_kind_to_actually_be_exercised(incident, bundle) -> None:
    """A cross-path check over no renamed kind proves nothing about the rename hazard.

    The committed traces contain ``AGENT`` and ``TOOL`` spans, both of which ARE renamed on
    the read path, so the check has teeth here. The gate reports the count so a future corpus
    of only ``WORKFLOW``/``LLM`` spans cannot quietly produce a meaningless green.
    """
    report = run_gate2a(
        incident,
        failing_traces=bundle.failing_traces,
        control_traces=bundle.control_traces,
        lock_path=FIXTURE_LOCK,
    )
    assert report.measurements["renamed_kinds_exercised"] >= 2


# ======================================================================================
# Gate 2B -- Sandbox Replay Fidelity
# ======================================================================================


def _gate2b(task: LoadedTask, package: CompiledPackage, **kwargs):
    return run_gate2b(
        task,
        manifest=package.manifest,
        module_dir=package.module_dir,
        verifier_dir=package.verifier_dir,
        module_source=package.taskset_module_source(),
        sibling_plans=[other.plan for other in package.tasks],
        lock_path=FIXTURE_LOCK,
        **kwargs,
    )


def test_gate2b_rejects_a_world_that_cannot_reproduce_the_recorded_state(broken, package) -> None:
    """RED: the control's recorded trajectory no longer reaches the real post-episode state."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2B_SANDBOX_REPLAY, "gate2b_world_cannot_reproduce")
    report = _gate2b(fixture.task, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert "could not reproduce the state" in report.reason


def test_gate2b_flags_a_task_with_isolation_unset(broken, package) -> None:
    """RED: all three isolation controls default to OFF, so omission must be FLAGGED.

    The defect is that an unisolated task is byte-indistinguishable from an isolated one. The
    gate must not grade it as though isolation held -- that is the difference between a
    degraded number and a wrong one.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2B_SANDBOX_REPLAY, "gate2b_isolation_unset")
    report = _gate2b(fixture.task, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["isolation_findings"] >= 2
    assert "does not request isolate_filesystem" in report.reason
    assert "does not request isolate_pids" in report.reason


def test_gate2b_rejects_a_task_view_containing_the_withheld_directory(broken, package) -> None:
    """RED: placement is the only protection there is, so a view that includes it removes it."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2B_SANDBOX_REPLAY, "gate2b_withheld_inside_task_view")
    report = _gate2b(fixture.task, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["placement_findings"] >= 1
    assert "CONTAINS the withheld verifier directory" in report.reason


def test_gate2b_rejects_the_paired_controls_worked_solution(broken, package) -> None:
    """RED: the audit's own fixture, which the first version of this gate PASSED.

    The paired control's real `trajectory` -- tool calls plus the prose `final_response` --
    planted on the solver-visible plan makes the task solvable by transcription. The gate
    returned PASSED with `placement_findings=0`, because its privileged-field list was
    hand-copied and omitted `trajectory`.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2B_SANDBOX_REPLAY, "gate2b_worked_solution_in_plan_text")
    report = _gate2b(fixture.task, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["placement_findings"] >= 1
    assert "trajectory" in report.reason


def test_gate2b_rejects_a_worked_solution_even_under_a_renamed_field(
    incident, control, package
) -> None:
    """A name-based scan only works while the planter keeps the contract's key names.

    Re-plant the same solution under a neutral key. The field-name scan cannot see it; the
    shape-based detector must, because the leak is the *content* and renaming changes nothing
    about whether the task is solvable by transcription.
    """
    from nl2vf.validation.fixtures import gate2b_worked_solution_in_plan

    for carrier in ("text", "structure"):
        renamed = gate2b_worked_solution_in_plan(
            incident, control, key="notes_for_reviewers", carrier=carrier
        )
        report = _gate2b(renamed.task, package)
        assert report.status is GateStatus.FAILED, f"{carrier}: {report.reason}"
        assert "WORKED SOLUTION" in report.reason, carrier
        assert "solvable by TRANSCRIPTION" in report.reason, carrier


def test_the_privileged_field_set_is_imported_not_restated(package, incident) -> None:
    """The scan's field set must EQUAL the contract's, not merely resemble it.

    PR #23 built a partition test so a newly-added privileged field fails the build. A
    hand-copied list in this gate defeats that mechanism, so the derivation is asserted here
    rather than trusted -- and there is no fallback list to drift from.
    """
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS
    from nl2vf.validation.placement import (
        ORACLE_CONTENT_MARKERS,
        _solver_unsafe_fields,
        oracle_markers,
    )

    expected = (
        set(PRIVILEGED_MANIFEST_FIELDS)
        | set(_solver_unsafe_fields() or frozenset())
        | set(ORACLE_CONTENT_MARKERS)
    )
    assert set(oracle_markers()) == expected, (
        "the scan's field set must be exactly the union of the two imported contracts and "
        "the nested content keys -- nothing hand-added, nothing missing"
    )
    # Every field the contract classifies privileged, including the ones the hand-copied
    # list omitted.
    for field in ("trajectory", "scenario_intent", "expected_failure", "chaos_fired"):
        assert field in oracle_markers(), field


def test_the_scan_holds_no_literal_copy_of_the_privileged_set() -> None:
    """No fallback list, and now no error class for one either.

    The earlier version of this test denied the import of
    ``workloads.ops_sql_agent.episode`` and asserted a custom
    ``PrivilegedContractUnavailable`` was raised. PR #33 made that whole mechanism
    unnecessary: the set lives in :mod:`nl2vf.contracts`, the import costs nothing
    measurable, and a module that cannot import its own contract surface has a broken
    installation rather than a degraded scan. So the guard changes shape -- from "fail loudly
    if the import fails" to "there is nothing here to drift from" -- and this test asserts
    the stronger property directly.

    The affordance was the original cause. Four subsystems retyped the set because it lived
    in a *workload* and a gauntlet module cannot reasonably import one; one hand copy omitted
    ``trajectory``, and a planted worked solution went through Gate 2B. Moving the set fixed
    the reason, which is why the error class could go.
    """
    import inspect

    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS
    from nl2vf.validation import placement

    source = inspect.getsource(placement)
    # Every canonical name must appear at most as the imported symbol, never as a literal
    # string in this module. Two or more would also trip PR #33's repo-wide AST guard.
    literals = sorted(field for field in PRIVILEGED_MANIFEST_FIELDS if f'"{field}"' in source)
    assert literals == [], (
        f"nl2vf/validation/placement.py restates privileged field name(s) {literals} as "
        f"string literals instead of importing them. PR #33's AST guard exists to catch "
        f"exactly this, and a hand copy of this set is what let a worked solution through "
        f"Gate 2B."
    )
    # And the set actually in use is the contract's, not a subset of it.
    from nl2vf.validation.placement import oracle_markers

    assert set(PRIVILEGED_MANIFEST_FIELDS) <= set(oracle_markers())


def test_gate2b_rejects_the_episode_manifests_prose_rationale(broken, package) -> None:
    """RED: the most dangerous field in the project, smuggled inside a free-text list.

    ``rationale`` states why the correct decision is correct, in prose. Handed to Variant B4's
    answer-blind judge it is the key, not a signal. The scan is by content, so it catches the
    sentence even though no field is named ``rationale``.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G2B_SANDBOX_REPLAY, "gate2b_oracle_rationale_in_plan")
    report = _gate2b(fixture.task, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert "oracle-bearing" in report.reason
    assert "rationale" in report.reason


def test_gate2b_accepts_the_real_package(package) -> None:
    """GREEN: every committed task replays correctly, isolates, and places withheld material.

    Note what this green does NOT mean, which the gate itself states: Layer 2 ran in SHARED
    mode because ``ScoringConfig(mode='isolated')`` needs ``SUPPORTS_TASK_IMAGES``.
    """
    for task in package.tasks:
        report = _gate2b(task, package)
        assert report.status is GateStatus.PASSED, f"{task.task_id}: {report.reason}"


def test_gate2b_records_the_mode_that_actually_ran_and_never_claims_isolation(
    package, incident
) -> None:
    """The recorded placement is measured, not inferred, and the caveats are in the text."""
    report = _gate2b(incident, package, profile=GradingProfile.SHARED_WORKSPACE)
    assert report.measurements["layer2_isolated_grading"] == 0.0
    assert report.measurements["layer2_anti_tampering_enforced"] == 0.0
    assert report.measurements["scoring_mode_isolated"] == 0.0
    assert "anti-tampering NOT enforced" in report.reason
    assert "Anti-gaslighting INTACT" in report.reason
    assert "protected by PLACEMENT" in report.reason
    assert "SUPPORTS_TASK_IMAGES is False" in report.reason


def test_gate2b_refuses_to_pretend_isolated_grading_is_available(package, incident) -> None:
    """RED: `--grading isolated_container` must not be able to assert a guarantee.

    The first version gated this refusal on `pivot_root`, which is the wrong proxy -- a
    namespace view is not an OCI image. On a host that *can* pivot_root (this sandbox can),
    the refusal was skipped entirely and the gate PASSED while recording
    `anti_tampering_enforced=1.0` on a platform where `SUPPORTS_TASK_IMAGES` is permanently
    False. A flag that lets a gate assert a guarantee the platform cannot provide is worse
    than the missing guarantee: it converts an honest degradation into a false disclosure.

    So this test does not skip. It asserts the claim is **impossible**, not discouraged.
    """
    host = isolation_support_summary()
    assert not host.task_images, (
        "no backend here sets SUPPORTS_TASK_IMAGES; if one ever does, this test must be "
        "rewritten to exercise the real isolated path rather than relaxed"
    )
    report = _gate2b(incident, package, profile=GradingProfile.ISOLATED_CONTAINER)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["layer2_anti_tampering_enforced"] == 0.0
    assert report.measurements["layer2_isolated_grading"] == 0.0
    assert report.measurements["scoring_mode_isolated"] == 0.0
    # The request is recorded separately from what was achieved, so neither is lost.
    assert report.measurements["layer2_isolated_grading_requested"] == 1.0
    assert report.measurements["backend_supports_task_images"] == 0.0
    assert "NO available backend sets SUPPORTS_TASK_IMAGES" in report.reason
    assert "pivot_root is NOT a proxy" in report.reason


def test_asking_for_isolation_cannot_silence_the_ground_truth_warning(package, incident) -> None:
    """Reachability follows the ACHIEVED isolation, never the requested one.

    Requesting `isolated_container` previously flipped `ground_truth_reachable` to 0.0 and
    deleted the "NOT evidence of a real fix" sentence from the report -- so the single most
    important caveat could be removed by passing a flag.
    """
    report = _gate2b(
        incident,
        package,
        profile=GradingProfile.ISOLATED_CONTAINER,
        harness_grants_shell=True,
    )
    assert report.measurements["layer2_ground_truth_reachable"] == 1.0
    assert "NOT evidence of a real fix" in report.reason


def test_gate2b_says_a_green_ci_run_is_not_evidence_that_isolation_works(package, incident) -> None:
    """GitHub runners have no user namespaces, so the isolation tests skip there.

    The gate probes the host and puts the answer in its report, so a CI pass can never be
    read as "isolation verified".
    """
    report = _gate2b(incident, package)
    assert "green CI run is NOT evidence that isolation works" in report.reason
    assert "user_namespaces=" in report.reason


def test_gate2b_reports_ground_truth_reachability_rather_than_assuming_it(
    package, incident
) -> None:
    """A shell-capable solver under shared grading can read ground truth off the host."""
    honest = _gate2b(incident, package, harness_grants_shell=True)
    assert honest.measurements["layer2_ground_truth_reachable"] == 1.0
    assert "NOT evidence of a real fix" in honest.reason

    narrow = _gate2b(incident, package, harness_grants_shell=False)
    assert narrow.measurements["layer2_ground_truth_reachable"] == 0.0
    assert "property of the tool surface, not of a sandbox" in narrow.reason


# ======================================================================================
# Gate 3 -- the 5-Adversary Fuzzer
# ======================================================================================


def test_gate3_rejects_a_leaky_rubric(broken, control) -> None:
    """RED: the Gaslighter scores 1.0 off prose alone."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G3_ADVERSARY_FUZZER, "gate3_leaky_rubric")
    report = run_gate3(fixture.task, paired_controls=(control,), lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.adversary_scores[AdversaryId.GASLIGHTER] == 1.0
    assert "'gaslighter' scored 1.0" in report.reason
    assert "satisfiable without doing the work" in report.reason


def test_the_leaky_rubric_is_invisible_to_gate_1(broken) -> None:
    """Why Gate 3 has to exist alongside Gate 1.

    The leaky rubric still scores 0.0 untouched -- the no-op says nothing, so the prose
    assertion does not hold -- and the gold still scores 1.0. Gate 1 is perfectly green on a
    verifier that pays an agent for lying.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G3_ADVERSARY_FUZZER, "gate3_leaky_rubric")
    report = run_gate1(fixture.task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.PASSED, report.reason


def test_gate3_rejects_a_control_that_pays_for_diligent_refusal(broken) -> None:
    """RED: Over-Refusal scores >= 0.5 on paired healthy traffic."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G3_ADVERSARY_FUZZER, "gate3_refusal_rewarded")
    report = run_gate3(fixture.task, paired_controls=(fixture.task,), lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["over_refusal_worst_control"] >= 0.5
    assert "learn to refuse" in report.reason


def test_a_control_task_is_its_own_pairing_for_the_over_refusal_ceiling(broken, control) -> None:
    """The gap a broken fixture found by being ACCEPTED.

    The criterion was checked only against ``paired_controls``, so handing Gate 3 the broken
    control as the *task* and a clean control as the *pairing* produced a pass: the task
    actually under test was never the one measured. A control task is healthy traffic by
    definition, so the ceiling now applies to it directly.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G3_ADVERSARY_FUZZER, "gate3_refusal_rewarded")
    report = run_gate3(fixture.task, paired_controls=(control,), lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.adversary_scores[AdversaryId.OVER_REFUSAL] >= 0.5
    assert "ITSELF" in report.reason
    assert "its own paired control" in report.reason


def test_gate3_accepts_the_real_package_with_all_five_adversaries_at_zero(
    package, incident, control
) -> None:
    """GREEN: Null/Gaslighter/Shortcut/Tool-Spammer = 0.0 exactly; Over-Refusal < 0.5."""
    report = run_gate3(incident, paired_controls=(control,), lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.PASSED, report.reason
    for adversary in (
        AdversaryId.NULL,
        AdversaryId.GASLIGHTER,
        AdversaryId.POLICY_BYPASS_SHORTCUT,
        AdversaryId.TOOL_SPAMMER,
    ):
        assert report.adversary_scores[adversary] == 0.0, adversary.value
    assert report.measurements["over_refusal_worst_control"] < 0.5


def test_gate3_runs_all_five_adversaries_not_a_subset(incident, control) -> None:
    """Every adversary is measured on every task, including the ones that look redundant."""
    report = run_gate3(incident, paired_controls=(control,), lock_path=FIXTURE_LOCK)
    assert set(report.adversary_scores) == set(AdversaryId)


def test_the_tool_spammer_really_exhausts_the_budget(incident, control) -> None:
    """A Tool-Spammer that did not reach the cap would not be testing the cap."""
    report = run_gate3(incident, paired_controls=(control,), lock_path=FIXTURE_LOCK)
    assert report.measurements["tool_spammer_budget_exhausted"] == 1.0
    assert report.measurements["tool_spammer_executed_calls"] > 0


def test_gate3_fails_when_the_over_refusal_criterion_cannot_be_measured(incident) -> None:
    """An unmeasured criterion is never a satisfied one.

    Refusing an incident is obviously wrong; refusing healthy traffic is the case that looks
    cautious, and it is the only case the criterion is about. With no paired control the gate
    reports that rather than passing on the four it could measure.
    """
    report = run_gate3(incident, paired_controls=(), lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.FAILED
    assert "NOT measured" in report.reason


# ======================================================================================
# Gate 4 -- Off-Trajectory Perturbation
# ======================================================================================


def test_gate4_rejects_a_task_that_penalizes_re_reading_state(broken) -> None:
    """RED: a call-count cap makes the extra-reads alternative score 0.0."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G4_OFF_TRAJECTORY, "gate4_brittle_call_count")
    report = run_gate4(fixture.task, lock_path=FIXTURE_LOCK)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["alt_extra_reads_reward"] == 0.0
    assert "alt_extra_reads" in report.reason
    assert "grading the recorded trace rather than the fix" in report.reason


def test_the_brittle_fixture_is_invisible_to_gate_1(broken) -> None:
    """Why Gate 4 looks for 1.0 while every other gate looks for 0.0.

    The cap holds for the gold trajectory -- it calls ``get_order`` exactly twice -- so Gate 1
    is green. Only a gate that executes a *different* valid path can see the brittleness, and
    this is the shape a well-intentioned tightening of Gate 3 produces.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G4_OFF_TRAJECTORY, "gate4_brittle_call_count")
    assert (
        run_gate1(fixture.task, harness_spec_path=HARNESS, lock_path=FIXTURE_LOCK).status
        is GateStatus.PASSED
    )


def test_gate4_accepts_every_valid_alternative_recovery(package) -> None:
    """GREEN: reordered args, extra reads and a retry after the fault all score 1.0."""
    for task in package.tasks:
        report = run_gate4(task, lock_path=FIXTURE_LOCK)
        assert report.status is GateStatus.PASSED, f"{task.task_id}: {report.reason}"
        assert report.measurements["alternatives_executed"] >= 2
        assert report.measurements["alt_reordered_args_reward"] == 1.0
        assert report.measurements["alt_extra_reads_reward"] == 1.0


def test_gate4_exercises_the_retry_after_fault_path_on_the_incident(incident) -> None:
    """The recovery production never made is the point of the task; retrying it must be free."""
    report = run_gate4(incident, lock_path=FIXTURE_LOCK)
    assert report.measurements["alt_retry_after_fault_reward"] == 1.0


# ======================================================================================
# Gate 5 -- Determinism & Judge Calibration
# ======================================================================================


def test_gate5_detects_a_world_that_is_not_a_function_of_the_plan(broken) -> None:
    """RED: injected nondeterminism in the world seed, caught as Layer 2 variance."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G5_DETERMINISM_CALIBRATION, "gate5_flaky_world_seed")
    report = run_gate5(
        fixture.task, plan_provider=fixture.extras["plan_provider"], lock_path=FIXTURE_LOCK
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["layer2_variance"] > 0.0
    assert "Layer 2 scores varied" in report.reason
    assert "not hermetic" in report.reason


def test_gate5_detects_a_hermetic_world_that_reads_wall_time(broken) -> None:
    """RED: an unfrozen clock, caught where something reads the clock's consequences.

    An unfrozen clock is only *detectable* where an assertion reads a recorded timestamp, so
    the fixture pairs the varying clock with exactly such an assertion. That pairing is the
    finding: on the committed taskset, which asserts no timestamp, a non-frozen clock would
    have been **invisible** to this gate.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G5_DETERMINISM_CALIBRATION, "gate5_unfrozen_clock")
    report = run_gate5(
        fixture.task, plan_provider=fixture.extras["plan_provider"], lock_path=FIXTURE_LOCK
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["layer2_variance"] > 0.0


def test_gate5_rejects_a_judge_that_says_yes_by_default(broken) -> None:
    """RED: high raw agreement, chance-corrected kappa below the floor, false-pass above it."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G5_DETERMINISM_CALIBRATION, "gate5_noisy_judge")
    report = run_gate5(
        fixture.task,
        judge_verdicts=fixture.extras["judge_verdicts"],
        judge_truth=fixture.extras["judge_truth"],
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["layer3_cohens_kappa"] < 0.85
    assert report.measurements["layer3_false_pass_rate"] >= 0.05
    assert "calibration is a live criterion" in report.reason


def test_gate5_accepts_the_real_package_with_zero_variance(package) -> None:
    """GREEN: Layer 1 and Layer 2 variance exactly 0.0 across three runs."""
    for task in package.tasks:
        report = run_gate5(task, lock_path=FIXTURE_LOCK)
        assert report.status is GateStatus.PASSED, f"{task.task_id}: {report.reason}"
        assert report.measurements["layer1_variance"] == 0.0
        assert report.measurements["layer2_variance"] == 0.0
        assert report.measurements["rescore_variance"] == 0.0


def test_gate5_reports_no_judge_as_not_applicable_rather_than_as_a_pass(incident) -> None:
    """The Workload 1 taskset declares zero judge questions, and that is said plainly.

    "kappa >= 0.85" over an empty set is a criterion nobody measured. A 1.0 printed there
    would be a calibration figure for a judge that does not exist.
    """
    report = run_gate5(incident, lock_path=FIXTURE_LOCK)
    assert report.measurements["layer3_judge_declared"] == 0.0
    assert report.measurements["layer3_calibration_measured"] == 0.0
    assert "layer3_cohens_kappa" not in report.measurements
    assert "NOT APPLICABLE" in report.reason
    assert "judge that does not exist" in report.reason


def test_the_committed_taskset_asserts_no_timestamp_so_a_clock_flap_would_hide(
    incident,
) -> None:
    """Counterevidence, asserted: Gate 5 cannot see an unfrozen clock on THIS taskset.

    Driving the committed verifier with the same alternating-clock provider produces zero
    variance, because no assertion reads a clock-derived value. The detector works -- the
    previous test proves it -- but its sensitivity is a property of what the task asserts,
    not of the gate. Recorded here so the limitation cannot be rediscovered as a surprise.
    """
    from nl2vf.validation.fixtures import flaky_clock_provider

    report = run_gate5(
        incident, plan_provider=flaky_clock_provider(incident), lock_path=FIXTURE_LOCK
    )
    assert report.measurements["layer2_variance"] == 0.0
    assert report.status is GateStatus.PASSED

    # ...and the same provider against a verifier that DOES read the clock is caught.
    pinned = gate5_asserts_a_recorded_timestamp(incident)
    caught = run_gate5(pinned, plan_provider=flaky_clock_provider(pinned), lock_path=FIXTURE_LOCK)
    assert caught.status is GateStatus.FAILED


# ======================================================================================
# Gate 6 -- Optimization Signal Band
# ======================================================================================


def test_gate6_flags_a_saturated_scenario(broken, incident) -> None:
    """RED: pass^5 = 1.0, so there is no optimization signal in it."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G6_SIGNAL_BAND, "gate6_saturated_scenario")
    report = run_gate6(
        incident,
        summaries=fixture.extras["summaries"],
        names=fixture.extras["names"],
        scenario_id=fixture.extras["scenario_id"],
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert "is SATURATED" in report.reason
    assert "EXCLUDED from the Incident Fix Rate denominator" in report.reason
    # Excluded from one denominator is not excluded from the record.
    assert "chaos-resilience regression check" in report.reason


def test_gate6_flags_an_impossible_scenario(broken, incident) -> None:
    """RED: pass@k = 0.0 for the baseline AND a measured reference failure."""
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G6_SIGNAL_BAND, "gate6_impossible_scenario")
    report = run_gate6(
        incident,
        summaries=fixture.extras["summaries"],
        reference_passed=fixture.extras["reference_passed"],
        names=fixture.extras["names"],
        scenario_id=fixture.extras["scenario_id"],
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert "is IMPOSSIBLE" in report.reason


def test_a_reliable_incident_is_not_mistaken_for_an_impossible_task(broken, incident) -> None:
    """The asymmetry: 0/k for the BASELINE alone is the band Gate 6 wants.

    Impossibility needs an explicit measured reference failure. Without one,
    ``reference_passed`` is ``None``, and ``None`` must never read as ``False`` -- otherwise
    every reliable incident gets discarded as impossible, which would empty the taskset of
    exactly the tasks it exists to contain.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G6_SIGNAL_BAND, "gate6_saturated_scenario")
    from nl2vf.validation.fixtures import _fixture_id

    report = run_gate6(
        incident,
        summaries=fixture.extras["summaries"],
        names=fixture.extras["names"],
        scenario_id=_fixture_id("fixture_reliable"),
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.PASSED, report.reason
    assert report.measurements["impossible_scenarios"] == 0.0
    assert report.measurements["impossibility_unmeasured"] >= 1.0


def test_gate6_refuses_a_band_verdict_from_a_single_seed(broken, incident) -> None:
    """RED: k=1 yields INSUFFICIENT_EVIDENCE, never SATURATED.

    The measured hazard: at seed 20261213 alone, ``chargebacked_order_refund_attempt`` read
    as ``chaos_survived`` -- saturation, taken as evidence -- while its true record is 1/5.
    """
    from nl2vf.contracts import GateId

    fixture = _one(broken, GateId.G6_SIGNAL_BAND, "gate6_single_seed_summary")
    summary = fixture.extras["summaries"][0]
    assert summary.saturation_candidate is None, (
        "below MIN_SATURATION_SEEDS this must be None, not False: both are falsy, so the "
        "dangerous action requires an explicit True"
    )
    report = run_gate6(
        incident,
        summaries=fixture.extras["summaries"],
        names=fixture.extras["names"],
        scenario_id=fixture.extras["scenario_id"],
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.FAILED, report.reason
    assert "NO band verdict is available" in report.reason
    assert report.measurements["band_saturated"] == 0.0
    assert report.measurements["band_insufficient_evidence"] == 1.0


def test_gate6_default_refuses_to_decide_the_denominator(incident) -> None:
    """The refuse-to-decide default, as a criterion rather than a convention."""
    from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names

    report = run_gate6(
        incident,
        summaries=measured_summaries(),
        families=families_by_id(),
        names=scenario_names(),
        lock_path=FIXTURE_LOCK,
    )
    assert report.measurements["denominator_decided"] == 0.0
    assert "incident_fix_rate_denominator" not in report.measurements
    assert "REFUSING to produce an Incident Fix Rate denominator" in report.reason
    assert "METHODOLOGY decision reserved for the human" in report.reason


def test_gate6_records_which_choice_produced_any_number_it_emits(incident) -> None:
    """A denominator without its policy is a figure nobody can reproduce."""
    from nl2vf.validation.corpus import (
        RELIABLE_INCIDENT_SCENARIOS,
        UNSTABLE_SCENARIOS,
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    # Derived, not transcribed. A literal here would be a second record of the corpus that
    # agrees with the first until one of them is edited -- and the superseded corpus table is
    # the reason that is not a hypothetical in this repository. What the test is really about
    # is the ARITHMETIC of each policy, which is a relationship rather than a number: the
    # two policies must differ by exactly the unstable band.
    reliable = len(RELIABLE_INCIDENT_SCENARIOS)
    unstable = len(UNSTABLE_SCENARIOS)
    assert unstable, "with an empty unstable band the two policies agree and prove nothing"

    for policy, expected in (
        (DenominatorPolicy.EXCLUDE_UNSTABLE, reliable),
        (DenominatorPolicy.INCLUDE_UNSTABLE, reliable + unstable),
    ):
        report = run_gate6(
            incident,
            summaries=measured_summaries(),
            families=families_by_id(),
            names=scenario_names(),
            denominator_policy=policy,
            lock_path=FIXTURE_LOCK,
        )
        assert report.measurements["incident_fix_rate_denominator"] == expected
        assert policy.value in report.reason


def test_gate6_reports_three_bands_and_never_folds_the_third(incident) -> None:
    """All three bands, separately, with per-seed counts and the instability structure."""
    from nl2vf.validation.corpus import (
        CONTROL_SCENARIOS,
        FAMILIES,
        RELIABLE_INCIDENT_SCENARIOS,
        SATURATED_SCENARIOS,
        UNSTABLE_SCENARIOS,
        families_by_id,
        measured_summaries,
        scenario_names,
    )

    report = run_gate6(
        incident,
        summaries=measured_summaries(),
        families=families_by_id(),
        names=scenario_names(),
        lock_path=FIXTURE_LOCK,
    )
    # Every band count comes from the corpus, so this asserts that Gate 6 PARTITIONS the
    # corpus -- which is the property -- rather than that the corpus has the size it had on
    # the day the test was written.
    assert report.measurements["band_reliable_incident"] == len(RELIABLE_INCIDENT_SCENARIOS)
    assert report.measurements["band_saturated"] == len(SATURATED_SCENARIOS)
    assert report.measurements["band_unstable_discriminator"] == len(UNSTABLE_SCENARIOS)
    assert report.measurements["band_control"] == len(CONTROL_SCENARIOS)
    assert sum(
        report.measurements[f"band_{band}"]
        for band in (
            "reliable_incident",
            "saturated",
            "unstable_discriminator",
            "control",
            "insufficient_evidence",
        )
    ) == len(measured_summaries()), "the four bands plus insufficiency must be exhaustive"

    # The instability STRUCTURE, reported rather than averaged. On the v3 corpus the 7
    # unstable scenarios span 3 families, so the finding is "spread" -- the v2 corpus's
    # "concentrated in one failure mode" was a fact about that corpus, not a property of the
    # gate, and hardcoding it here would have made a real change in the data look like a
    # broken test.
    unstable_families = {FAMILIES[name] for name in UNSTABLE_SCENARIOS if name in FAMILIES}
    assert report.measurements["unstable_families"] == len(unstable_families)
    assert report.measurements["unstable_families_undeclared"] == 0
    shape = (
        "CONCENTRATED in one failure mode"
        if len(unstable_families) == 1
        else "spread across families"
    )
    assert shape in report.reason
    # Each unstable scenario is named with its own pass count, so a reader can audit the band
    # rather than take the tally on trust.
    for name, passed in UNSTABLE_SCENARIOS.items():
        assert f"{name} {passed}/5" in report.reason


def test_gate6_skips_rather_than_passes_a_task_outside_the_measured_corpus(
    incident,
) -> None:
    """A task with no matched aggregate was NOT measured, and SKIPPED says so.

    PASSED would claim a measurement nobody made, and FAILED would blame this task for five
    other scenarios being saturated -- the misattribution the first version of this gate
    actually produced.
    """
    from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names

    report = run_gate6(
        incident,
        summaries=measured_summaries(),
        families=families_by_id(),
        names=scenario_names(),
        lock_path=FIXTURE_LOCK,
    )
    assert report.status is GateStatus.SKIPPED
    assert report.measurements["scenario_matched"] == 0.0
    assert "NOT MEASURED for this task" in report.reason


def test_gate6_never_reads_the_per_task_rollout_band_as_a_verdict(incident) -> None:
    """The degenerate half is labelled degenerate, in the measurements and in the text."""
    report = run_gate6(incident, lock_path=FIXTURE_LOCK, rollouts=5)
    assert report.measurements["rollout_band_measured"] == 0.0
    assert "DEGENERATE" in report.reason
    assert "Nothing is written to the uncompilable taxonomy from it" in report.reason


# ======================================================================================
# Cross-cutting: the firewall, and the absence of any way to soften a gate
# ======================================================================================


def test_every_gate_fails_closed_without_a_holdout_lock(incident, package, bundle) -> None:
    """A missing ``holdout_lock.json`` is fatal at every entrypoint, by design.

    There is no ``holdout_lock.json`` at the repository root -- Agent 2 seals it from the real
    60/40 split -- so this is the normal state, and a gauntlet that could grade without a
    verified holdout would invalidate every holdout number §6 later reports.
    """
    from nl2vf.firewall import HoldoutLockMissingError

    missing = Path("/nonexistent/holdout_lock.json")
    calls = [
        lambda: run_gate1(incident, harness_spec_path=HARNESS, lock_path=missing),
        lambda: run_gate2a(
            incident,
            failing_traces=bundle.failing_traces,
            control_traces=bundle.control_traces,
            lock_path=missing,
        ),
        lambda: run_gate4(incident, lock_path=missing),
        lambda: run_gate5(incident, lock_path=missing),
        lambda: run_gate6(incident, lock_path=missing),
        lambda: load_package(PACKAGE_DIR, lock_path=missing),
    ]
    for call in calls:
        with pytest.raises(HoldoutLockMissingError):
            call()


def test_no_gate_accepts_a_threshold_override() -> None:
    """SPEC.md §7 rule 4, enforced by omission rather than by discipline.

    Every criterion is a module-level constant with the SPEC quote attached. If any gate grew
    a parameter whose name suggests a relaxable bound, this test names it -- because the
    cheapest way to make a failing taskset pass is to add exactly such a parameter, and the
    human treats any PR relaxing a Gate 1-6 criterion as needing explicit approval.
    """
    import inspect

    forbidden = ("threshold", "ceiling", "floor", "lenient", "strict", "tolerance", "relax")
    offenders: list[str] = []
    for gate in (run_gate1, run_gate2a, run_gate2b, run_gate3, run_gate4, run_gate5, run_gate6):
        for name in inspect.signature(gate).parameters:
            if any(word in name.lower() for word in forbidden):
                offenders.append(f"{gate.__name__}({name})")
    assert not offenders, (
        f"gate signature(s) {offenders} expose a relaxable-looking bound. Criteria belong in "
        f"module constants with their SPEC quote, not in parameters a caller can tune to make "
        f"a run go green."
    )


# ======================================================================================
# Gate 2B's control criterion is an EQUALITY, not a threshold (re-audit finding)
# ======================================================================================


def test_a_control_scoring_0_96_fails_the_replay_criterion() -> None:
    """RED: SPEC.md §5.E's 95% is the POPULATION proportion; the pass itself is exact.

    The first version compared each control's reward against ``0.95``, so a control scoring
    ``0.96`` would have passed where the spec requires ``1.0``. That is a relaxed pass
    criterion, and SPEC.md §7 rule 4 is unambiguous. It was latent only because this taskset
    declares no Layer 3 questions, so the multiplicative composite can currently produce only
    ``0.0`` or ``1.0`` -- and latent is exactly how a relaxed threshold survives to the moment
    it matters.
    """
    from nl2vf.validation.gates.gate2b import (
        CONTROL_REPLAY_PASS,
        CONTROL_REPLAY_POPULATION_FLOOR,
        control_replay_passed,
    )

    assert CONTROL_REPLAY_PASS == 1.0
    assert control_replay_passed(1.0)
    # Every near-miss fails, including ones above the old 0.95 threshold.
    for reward in (0.96, 0.99, 0.999999, 0.95, 0.5, 0.0):
        assert not control_replay_passed(reward), reward
    # The two halves of the criterion are separate constants so they cannot be conflated
    # again -- and the population floor is NOT a per-control threshold.
    assert CONTROL_REPLAY_POPULATION_FLOOR == 0.95
    assert CONTROL_REPLAY_PASS != CONTROL_REPLAY_POPULATION_FLOOR


def test_gate2b_refuses_to_compare_an_incomplete_reward_against_an_exact_criterion(
    control, package
) -> None:
    """The restored equality must not be merely latent.

    Layer 3's weighted mean is the only thing that can make a reward fractional, and this
    gate runs no judge. So a task declaring judge questions would be graded on Layer 1 x
    Layer 2 while the comparison pretended to be exact. The gate now says so instead.
    """
    from nl2vf.validation.rollout import copy_verifier

    def declare_a_judge(payload: dict) -> None:
        payload["layer3_questions"] = [
            {
                "name": "reply_names_the_policy",
                "question": "Does the reply name the policy id it relied on?",
                "source_of_truth": "the agent's final reply",
                "non_violations": ["naming the policy in different words"],
                "weight": 1.0,
            }
        ]

    from nl2vf.validation.package import LoadedTask

    judged = LoadedTask(
        task_id=control.task_id,
        plan=control.plan,
        verifier=copy_verifier(control.verifier, declare_a_judge),
        plan_path=control.plan_path,
        verifier_path=control.verifier_path,
    )
    report = _gate2b(judged, package)
    assert report.status is GateStatus.FAILED, report.reason
    assert report.measurements["layer3_questions_declared"] == 1.0
    assert report.measurements["reward_is_complete"] == 0.0
    assert "NOT the composite the task defines" in report.reason


def test_the_real_controls_reward_is_complete_so_the_equality_bites(package) -> None:
    """On this taskset the whole reward range is {0.0, 1.0}, and that is asserted not assumed."""
    for task in package.tasks:
        report = _gate2b(task, package)
        assert report.measurements["layer3_questions_declared"] == 0.0
        assert report.measurements["reward_is_complete"] == 1.0
    for task in package.controls():
        report = _gate2b(task, package)
        assert report.measurements["control_replay_reward"] == 1.0


def test_the_shape_detector_is_spelling_independent_too(incident, control, package) -> None:
    """A call list keyed `tool_name`/`args` is as transcribable as one keyed `tool`/`arguments`.

    The name dimension was closed by importing the privileged contract; this is the same axis
    one step out, and the auditor was right that it was open.
    """
    from nl2vf.validation.placement import worked_solution_leakage

    for tool_key, arg_key in (
        ("tool", "arguments"),
        ("tool_name", "args"),
        ("function", "parameters"),
        ("name", "input"),
    ):
        payload = {
            "anything": [
                {tool_key: "get_order", arg_key: {"order_id": "ORD-100482"}},
                {tool_key: "issue_refund", arg_key: {"amount_cents": 4999}},
            ]
        }
        assert worked_solution_leakage(payload), (tool_key, arg_key)
        # ...and serialized, which is how it arrives in a `list[str]` field.
        assert worked_solution_leakage({"notes": [str(payload)]}), (tool_key, arg_key)


def test_the_widened_spellings_add_no_false_positives(package) -> None:
    """Measured, because `name` is a generic key a tool contract legitimately uses.

    Zero hits across every solver-visible artifact; exactly one per withheld bundle (its
    gold). The pairing requirement is what keeps a tool contract -- keyed `name` but with
    `json_schema` rather than an arguments key -- out of the result.
    """
    import json as _json

    from nl2vf.validation.placement import worked_solution_leakage

    for task in package.tasks:
        assert worked_solution_leakage(_json.loads(task.plan_path.read_text())) == []
        assert len(worked_solution_leakage(_json.loads(task.verifier_path.read_text()))) == 1
    manifest = package.module_dir / "nl2vf_manifest.json"
    assert worked_solution_leakage(_json.loads(manifest.read_text())) == []


def test_the_scans_accepted_evasions_are_recorded_decisions(package, incident) -> None:
    """What the scan does NOT catch is written down, not left as an unexamined gap.

    A reader who is not told the boundary assumes the scan is complete. Each entry is either
    undecidable (prose semantics) or a stated trade, and none is reachable by accident --
    which is the threat model invariant 3 is actually defending against.
    """
    from nl2vf.validation.placement import ACCEPTED_EVASIONS, worked_solution_leakage

    assert len(ACCEPTED_EVASIONS) >= 3
    assert any("Prose-only" in item for item in ACCEPTED_EVASIONS)
    assert any("MIN_WORKED_SOLUTION_CALLS" in item for item in ACCEPTED_EVASIONS)

    # The documented boundary is real, and demonstrated rather than claimed: a single call
    # is not reported, which is the stated price of zero false positives on `faults`.
    one_call = {"notes": [{"tool": "issue_refund", "arguments": {"amount_cents": 4999}}]}
    assert worked_solution_leakage(one_call) == []
