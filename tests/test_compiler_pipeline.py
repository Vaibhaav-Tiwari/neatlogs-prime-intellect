"""The compile pipeline: the firewall, honest refusals, repairs, and what lands on disk.

The emitted package's *layout* is tested here as carefully as its behaviour, because the
invariant-3 boundary is a fact about which directory a file is in. A test that only checked
scores would not notice the withheld assertions moving inside the installable wheel.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.compiler.emit import (
    module_name_for,
    package_name_for,
    taskset_class_name_for,
)
from nl2vf.compiler.fixtures import (
    FIXTURE_DIR,
    FIXTURE_HOLDOUT_LOCK,
    INCIDENT_ID,
    JUDGE_INCIDENT_ID,
    RESERVED_HOLDOUT_ID,
    judge_detection_bundle,
    ops_sql_incident_bundle,
    write_fixture_artifacts,
)
from nl2vf.compiler.pipeline import (
    REPAIRS,
    compile_incident,
    gate_report_measurements,
    gate_report_reason,
    taxonomy_entry,
)
from nl2vf.compiler.plan import (
    CompileStatus,
    GradingProfile,
    TaskPlan,
    UncompilableReason,
)
from nl2vf.contracts import GateId, GateReport, GateStatus, IncidentBundle, TaskSpec
from nl2vf.firewall import HoldoutLeakageError, HoldoutLockMissingError, write_holdout_lock
from nl2vf.harness import load_harness_spec
from tests.conftest import REPO_ROOT

HARNESS = load_harness_spec(REPO_ROOT / "harness_spec.yaml")


def _compile(bundle: IncidentBundle, tmp_path: Path, **kwargs):
    kwargs.setdefault("holdout_lock_path", FIXTURE_HOLDOUT_LOCK)
    kwargs.setdefault("out_dir", tmp_path / "compiled")
    kwargs.setdefault("research_log", tmp_path / "iterations.jsonl")
    return compile_incident(bundle, harness=HARNESS, **kwargs)


# --------------------------------------------------------------------------------------
# Invariant 2: the holdout firewall
# --------------------------------------------------------------------------------------


def test_firewall_fails_closed_without_a_lock(tmp_path: Path) -> None:
    """No lock never means 'no holdout to protect'."""
    with pytest.raises(HoldoutLockMissingError):
        _compile(
            ops_sql_incident_bundle(),
            tmp_path,
            holdout_lock_path=tmp_path / "absent.json",
            research_log=None,
        )
    assert not (tmp_path / "compiled").exists(), "nothing may be emitted before the check"


def test_firewall_raises_before_any_input_is_read(tmp_path: Path) -> None:
    """A leaked id is fatal, and nothing is compiled.

    Checked by emitting nothing: the firewall call is the first statement in
    ``compile_incident``, so a leak cannot be discovered after a package exists.
    """
    bundle = ops_sql_incident_bundle()
    leaking = tmp_path / "leak.json"
    write_holdout_lock([bundle.failing_traces[0].trace_id], leaking)
    with pytest.raises(HoldoutLeakageError) as caught:
        _compile(bundle, tmp_path, holdout_lock_path=leaking, research_log=None)
    assert bundle.failing_traces[0].trace_id in caught.value.leaked_trace_ids
    assert "compile_incident" in str(caught.value), "the error must name the entrypoint"
    assert not (tmp_path / "compiled").exists()


def test_control_trace_ids_are_checked_too(tmp_path: Path) -> None:
    """The firewall sees the *full* id set, controls included.

    A holdout control leaking into the compile split is just as invalidating as a holdout
    incident, and ``all_trace_ids()`` is what makes that structural.
    """
    bundle = ops_sql_incident_bundle()
    leaking = tmp_path / "leak.json"
    write_holdout_lock([bundle.control_traces[0].trace_id], leaking)
    with pytest.raises(HoldoutLeakageError):
        _compile(bundle, tmp_path, holdout_lock_path=leaking, research_log=None)


def test_the_fixture_lock_protects_nothing_real() -> None:
    """Guard against the fixture lock being mistaken for the project's holdout."""
    lock = json.loads(FIXTURE_HOLDOUT_LOCK.read_text(encoding="utf-8"))
    assert lock["holdout_trace_ids"] == [RESERVED_HOLDOUT_ID]
    assert "FIXTURE LOCK" in lock["note"]
    assert not (REPO_ROOT / "holdout_lock.json").exists(), (
        "the project's real holdout_lock.json is Agent 2's to seal; if it now exists, this "
        "test should start asserting that the compiler uses it rather than the fixture lock"
    )


# --------------------------------------------------------------------------------------
# Honest refusal
# --------------------------------------------------------------------------------------


def test_an_llm_evaluated_detection_makes_the_incident_uncompilable(tmp_path: Path) -> None:
    """A Detection with no deterministic translation is refused, not quietly dropped.

    Dropping it would leave a Layer 1 that never fires, which reads as *perfect* Gate 2A
    parity while checking nothing -- the most expensive silent pass available.
    """
    outcome = _compile(judge_detection_bundle(), tmp_path)
    assert outcome.status is CompileStatus.UNCOMPILABLE
    assert outcome.uncompilable_reason is UncompilableReason.DETECTION_NOT_TRANSLATABLE
    assert outcome.package is None and outcome.package_dir is None
    assert "PREFLIGHT §9.11" in outcome.detail
    assert not any((tmp_path / "compiled").glob("*")) if (tmp_path / "compiled").exists() else True


def test_a_refusal_is_written_into_the_research_log(tmp_path: Path) -> None:
    log = tmp_path / "iterations.jsonl"
    _compile(judge_detection_bundle(), tmp_path, research_log=log)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["status"] == "uncompilable"
    assert rows[0]["incident_id"] == JUDGE_INCIDENT_ID
    assert "REFUSED" in rows[0]["counterevidence"]


def test_the_research_log_is_append_only(tmp_path: Path) -> None:
    """Two attempts give two rows; the first is never rewritten."""
    log = tmp_path / "iterations.jsonl"
    _compile(judge_detection_bundle(), tmp_path, research_log=log)
    first = log.read_text(encoding="utf-8")
    _compile(ops_sql_incident_bundle(), tmp_path, research_log=log)
    after = log.read_text(encoding="utf-8")
    assert after.startswith(first), "an earlier row was modified"
    assert len(after.splitlines()) == 2


def test_taxonomy_entry_matches_the_documented_template(tmp_path: Path) -> None:
    bundle = judge_detection_bundle()
    outcome = _compile(bundle, tmp_path)
    entry = taxonomy_entry(outcome, bundle, failed_gate=GateId.G2A_OFFLINE_RESCORE)
    for field in (
        f"### {JUDGE_INCIDENT_ID}",
        "- **Workload:** `ops_sql_agent`",
        "- **Failed gate:** 2A",
        "- **Source trace receipts:**",
        "- **Category:** `detection-production-disagreement`",
        "- **What would make it compilable:**",
    ):
        assert field in entry, field
    template = (REPO_ROOT / "research_log" / "uncompilable_taxonomy.md").read_text(
        encoding="utf-8"
    )
    for heading in ("**Workload:**", "**Failed gate:**", "**Category:**"):
        assert heading in template


def test_a_successful_compile_still_records_counterevidence(tmp_path: Path) -> None:
    """SPEC.md §7 rule 3 is satisfied by computation, not by a field someone may fill in."""
    log = tmp_path / "iterations.jsonl"
    outcome = _compile(ops_sql_incident_bundle(), tmp_path, research_log=log)
    assert outcome.status is CompileStatus.COMPILED
    row = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert "NOT enforced" in row["counterevidence"]
    assert "hand-written fixture traces" in row["counterevidence"]
    assert row["layer1_cost_free"] is True


# --------------------------------------------------------------------------------------
# What lands on disk, and the invariant-3 boundary
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def emitted(tmp_path_factory) -> tuple[Path, Path]:
    """Compile once; return ``(package_root, module_dir)``."""
    out = tmp_path_factory.mktemp("emitted")
    outcome = compile_incident(
        ops_sql_incident_bundle(),
        harness=HARNESS,
        out_dir=out,
        holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
        research_log=None,
    )
    assert outcome.package is not None and outcome.package_dir is not None
    root = Path(outcome.package_dir)
    return root, root / outcome.package.module_name


def test_withheld_material_is_outside_the_installable_wheel(emitted) -> None:
    """``verifier/`` must be a sibling of the module, never inside it.

    The rootless sandbox isolates the network only, so a shell-capable solver shares the
    host filesystem. Inside the wheel, the withheld assertions would sit at a stable,
    published path any solver could reach with ``import <module>; <module>.__file__``.
    """
    root, module_dir = emitted
    assert (root / "verifier").is_dir()
    assert (root / "verifier" / "private_tests.py").is_file()
    assert not (module_dir / "verifier").exists()
    assert not (module_dir / "private_tests.py").exists()

    wheel_packages = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'packages = ["{module_dir.name}"]' in wheel_packages, (
        "the wheel target must name only the module directory, or `verifier/` would be "
        "installed alongside it"
    )

    # Nothing inside the wheel may contain an assertion or the gold trajectory.
    for path in module_dir.rglob("*"):
        if not path.is_file():
            continue
        body = path.read_text(encoding="utf-8", errors="ignore")
        assert "layer2_assertions" not in body or path.name.endswith(".json") is False or (
            json.loads(body).get("verifier") is None
        ), f"{path} inside the wheel mentions withheld assertions"


def test_the_solver_visible_plan_has_its_withheld_half_explicitly_nulled(emitted) -> None:
    """``"verifier": null`` is visible in the file, not merely a missing key."""
    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["verifier"] is None
        assert payload["withheld_stripped"] is True
        assert payload["gold_trajectory"] == []
        assert payload["gold_final_reply"] is None
        # And it still validates as a TaskPlan, which is what the tool server loads.
        plan = TaskPlan.model_validate(payload)
        assert plan.tools and plan.world.tables
        with pytest.raises(ValueError, match="solver-visible plan"):
            plan.withheld()


def test_the_package_layout_follows_the_verified_template(emitted) -> None:
    """Flat layout, exactly one exported Taskset, module name from the taskset id."""
    root, module_dir = emitted
    assert (root / "pyproject.toml").is_file()
    assert (root / "README.md").is_file()
    assert not (root / "src").exists(), "flat layout, not src/ (PREFLIGHT §4.1)"

    init = (module_dir / "__init__.py").read_text(encoding="utf-8")
    assert "__all__" in init, "the module must define __all__ or loading fails"
    taskset = (module_dir / "taskset.py").read_text(encoding="utf-8")
    assert taskset.count("class ") == 1, "exactly one Taskset subclass may be exported"
    assert "PACKAGE_DIR" in taskset
    assert 'COMPILED_GRADING_PROFILE = "shared_workspace"' in taskset
    assert module_dir.name == module_name_for(root.name)


def test_the_manifest_records_how_the_package_grades(emitted) -> None:
    root, module_dir = emitted
    manifest = json.loads((module_dir / "nl2vf_manifest.json").read_text(encoding="utf-8"))
    assert manifest["grading_profile"] == "shared_workspace"
    assert manifest["scoring_mode"] == "shared"
    assert manifest["engine_digest"] and manifest["harness_spec_digest"]
    assert manifest["harness_version"] == HARNESS.version
    assert len(manifest["source_neatlogs_trace_ids"]) == 3
    degraded = {record["property_name"] for record in manifest["degradations"]}
    assert "layer2_anti_tampering" in degraded
    assert "tier4_network_isolation" in degraded
    # This taskset's tool surface grants no file access, so that degradation is absent --
    # and its absence is a claim, so it is asserted rather than left implicit.
    assert "layer2_ground_truth_reachable" not in degraded


def test_every_task_carries_its_trace_receipt(emitted) -> None:
    """SPEC.md §6.5: a compiled task names the production trace it came from."""
    _, module_dir = emitted
    bundle_ids = set(ops_sql_incident_bundle().all_trace_ids())
    seen = set()
    for path in sorted((module_dir / "plans").glob("*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        assert plan.source_neatlogs_trace_id in bundle_ids
        seen.add(plan.source_neatlogs_trace_id)
    assert seen == bundle_ids


def test_the_system_prompt_is_the_harness_byte_for_byte(emitted) -> None:
    """Invariant 1: no paraphrase, no translation layer."""
    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        assert plan.system_prompt == HARNESS.system_prompt
        for tool in plan.tools:
            declared = HARNESS.tool(tool.name)
            assert tool.description == declared.description
            assert tool.json_schema == declared.json_schema
            assert tool.returns == declared.returns


def test_naming_follows_the_loader_resolution_rules() -> None:
    """``verifiers`` resolves a taskset id to a module by an exact rule; honour it."""
    assert package_name_for("INC-2026-0042") == "nl2vf-inc-2026-0042"
    assert module_name_for("nl2vf-inc-2026-0042") == "nl2vf_inc_2026_0042"
    assert module_name_for("owner/nl2vf-inc-0001@1.2.3") == "nl2vf_inc_0001"
    assert taskset_class_name_for("INC-2026-0042")[0].isupper()
    with pytest.raises(ValueError, match="module name"):
        module_name_for("9-leading-digit")


# --------------------------------------------------------------------------------------
# TaskSpec, and the contract field the compiler cannot fill
# --------------------------------------------------------------------------------------


def test_task_specs_are_valid_and_name_the_blocked_field(tmp_path: Path) -> None:
    """``artifact_paths`` is empty *and* the reason travels with the outcome.

    ``nl2vf.contracts.ARTIFACT_ROOT`` is ``/workspace/artifacts``, which SPEC.md §9.2
    corrected to ``vf.ARTIFACTS_DIR`` (``/logs/artifacts``). Writing the real path raises;
    writing the wrong one would record a location no runtime uses. So the field is left
    empty and the omission is declared, rather than looking like "no artifacts declared".
    """
    outcome = _compile(ops_sql_incident_bundle(), tmp_path)
    assert outcome.task_specs
    for payload in outcome.task_specs:
        spec = TaskSpec.model_validate(payload)
        assert spec.artifact_paths == []
        assert spec.private_test_paths == ["verifier/private_tests.py"]
        assert spec.source_neatlogs_trace_id
        assert spec.reward_layers
    blocked = outcome.blocked_contract_fields
    assert "TaskSpec.artifact_paths" in blocked
    assert "vf.ARTIFACTS_DIR" in blocked["TaskSpec.artifact_paths"]
    assert "§9.20" in blocked["TaskSpec.artifact_paths"]


# --------------------------------------------------------------------------------------
# The GateReport facts Agent 4 needs
# --------------------------------------------------------------------------------------


def test_gate_report_measurements_say_whether_a_pass_means_anything(tmp_path: Path) -> None:
    outcome = _compile(ops_sql_incident_bundle(), tmp_path)
    reachable = gate_report_measurements(outcome, harness_grants_shell=True)
    assert reachable["layer2_ground_truth_reachable"] == 1.0
    assert reachable["layer2_anti_tampering_enforced"] == 0.0
    assert "not evidence of a real fix" in gate_report_reason(
        outcome, harness_grants_shell=True
    )

    unreachable = gate_report_measurements(outcome, harness_grants_shell=False)
    assert unreachable["layer2_ground_truth_reachable"] == 0.0
    assert "not reachable by the solver" in gate_report_reason(
        outcome, harness_grants_shell=False
    )

    # They are plain floats, so they drop straight into GateReport.measurements.
    report = GateReport(
        task_id="t",
        gate=GateId.G2B_SANDBOX_REPLAY,
        status=GateStatus.PASSED,
        attempt=1,
        reason=gate_report_reason(outcome),
        measurements=reachable,
    )
    assert report.measurements["layer2_ground_truth_reachable"] == 1.0


def test_isolated_profile_clears_the_reachability_degradations(tmp_path: Path) -> None:
    outcome = _compile(
        ops_sql_incident_bundle(), tmp_path, profile=GradingProfile.ISOLATED_CONTAINER
    )
    assert outcome.package is not None
    assert outcome.package.scoring_mode == "isolated"
    measurements = gate_report_measurements(outcome, harness_grants_shell=True)
    assert measurements["layer2_anti_tampering_enforced"] == 1.0
    assert measurements["layer2_ground_truth_reachable"] == 0.0
    # And it is honestly labelled as an unexercised path.
    assert any(
        record.property_name == "isolated_grading_unverified"
        for record in outcome.degradations
    )


# --------------------------------------------------------------------------------------
# Repairs (SPEC.md §5.E, and §7 rule 4)
# --------------------------------------------------------------------------------------


def test_repairs_never_cover_the_gates_that_cannot_be_repaired() -> None:
    """2A, 5 and 6 have no automated repair, and their absence is deliberate.

    An automated 2A "repair" would be the compiler tuning a Detection signature until it
    agreed with the production labels -- fitting the measurement. 5 and 6 are worse: moving
    ``pass@k`` into a band is choosing the result.
    """
    assert GateId.G2A_OFFLINE_RESCORE not in REPAIRS
    assert GateId.G5_DETERMINISM_CALIBRATION not in REPAIRS
    assert GateId.G6_SIGNAL_BAND not in REPAIRS
    assert set(REPAIRS.values()) == {
        "strengthen_tool_execution",
        "generalize_call_ordering",
        "widen_world_seed",
    }


def test_a_gate_1_failure_adds_a_mutating_tool_assertion(tmp_path: Path) -> None:
    """The Gate 1 repair strictly *adds* a condition; nothing is weakened."""
    bundle = ops_sql_incident_bundle()
    first = _compile(bundle, tmp_path, out_dir=tmp_path / "a")
    assert first.package is not None
    before = _assertion_names(Path(first.package_dir), first.package.module_name)

    report = GateReport(
        task_id="t",
        gate=GateId.G1_STRUCTURAL_PARITY,
        status=GateStatus.FAILED,
        attempt=1,
        reason="the untouched task already passes",
    )
    second = _compile(
        bundle, tmp_path, out_dir=tmp_path / "b", attempt=2, prior_gate_reports=[report]
    )
    assert second.status is CompileStatus.COMPILED
    assert second.repairs_applied == ["strengthen_tool_execution"]
    assert second.package is not None
    after = _assertion_names(Path(second.package_dir), second.package.module_name)
    for task_id, names in before.items():
        assert names < after[task_id], "the repair must add, never replace"
        assert after[task_id] - names == {"a_mutating_tool_succeeded"}


def test_an_unrepairable_gate_failure_is_classified_rather_than_retried(tmp_path: Path) -> None:
    """No repair exists for Gate 2A, so attempt 2 classifies instead of guessing."""
    report = GateReport(
        task_id="t",
        gate=GateId.G2A_OFFLINE_RESCORE,
        status=GateStatus.FAILED,
        attempt=1,
        reason="the Detection translation disagrees with production labels",
    )
    outcome = _compile(
        ops_sql_incident_bundle(), tmp_path, attempt=2, prior_gate_reports=[report]
    )
    assert outcome.status is CompileStatus.UNCOMPILABLE
    assert outcome.uncompilable_reason is UncompilableReason.DETECTION_NOT_TRANSLATABLE
    assert "no repair" in outcome.detail
    assert "§7 rule 4" in outcome.detail


def _assertion_names(package_root: Path, module_name: str) -> dict[str, set[str]]:
    from nl2vf.compiler.plan import VerifierBundle

    out: dict[str, set[str]] = {}
    for path in sorted((package_root / "verifier").glob("*.json")):
        if path.name == "private_tests.py":
            continue
        bundle = VerifierBundle.model_validate_json(path.read_text(encoding="utf-8"))
        out[path.stem] = {assertion.name for assertion in bundle.layer2_assertions}
    return out


# --------------------------------------------------------------------------------------
# The committed fixture artifacts
# --------------------------------------------------------------------------------------


def test_committed_fixture_bundles_match_the_module(tmp_path: Path) -> None:
    """The committed JSON is what the documented `nl2vf compile` reads; drift must fail.

    Without this, the Python fixtures and the files on disk could diverge and the CLI path
    an auditor runs would be exercising something nobody tested.
    """
    written = write_fixture_artifacts(tmp_path)
    for regenerated in written:
        committed = FIXTURE_DIR / regenerated.name
        assert committed.is_file(), (
            f"{committed} is missing; run `python -m nl2vf.compiler.fixtures`"
        )
        if regenerated.name == "holdout_lock.json":
            # created_at is pinned in write_fixture_artifacts, so this compares exactly too.
            assert json.loads(committed.read_text()) == json.loads(regenerated.read_text())
        else:
            assert committed.read_text(encoding="utf-8") == regenerated.read_text(
                encoding="utf-8"
            ), f"{committed.name} drifted from nl2vf.compiler.fixtures"


def test_committed_bundles_are_valid_incident_bundles() -> None:
    for path in sorted(FIXTURE_DIR.glob("incident_*.json")):
        bundle = IncidentBundle.model_validate_json(path.read_text(encoding="utf-8"))
        assert bundle.failing_traces
        assert bundle.incident_id in {INCIDENT_ID, JUDGE_INCIDENT_ID}


def test_the_repository_ships_a_compiled_taskset() -> None:
    """``compiled_tasksets/`` must hold a real emitted package, not a placeholder.

    A compiler that emits a package nobody has executed is not a deliverable, so the
    committed artifact is checked for the structure `vf-validate` actually needs.
    """
    root = REPO_ROOT / "compiled_tasksets"
    packages = [path for path in root.iterdir() if path.is_dir()] if root.is_dir() else []
    assert packages, "no compiled taskset is committed"
    for package in packages:
        module = package / module_name_for(package.name)
        assert (module / "taskset.py").is_file()
        assert (module / "__init__.py").is_file()
        assert (module / "nl2vf_manifest.json").is_file()
        assert list((module / "plans").glob("*.json"))
        assert (package / "verifier" / "private_tests.py").is_file()
        assert not (module / "verifier").exists()


def test_the_staged_assertion_script_is_byte_identical_to_the_tested_module() -> None:
    """``private_tests.py`` must be the module the offline tests cover, not a copy of it.

    One implementation, two invocation modes. If these ever diverge, the tests would be
    covering code the grader does not run.
    """
    import nl2vf.rewards.withheld as withheld

    source = Path(withheld.__file__).read_bytes()
    for package in (REPO_ROOT / "compiled_tasksets").iterdir():
        if package.is_dir():
            staged = package / "verifier" / "private_tests.py"
            assert staged.read_bytes() == source, f"{staged} drifted from nl2vf.rewards.withheld"
