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
from nl2vf.compiler.engine import engine_digest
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
    degradations_for,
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
from nl2vf.compiler.recipes.ops_sql_agent import OPS_TABLES
from nl2vf.compiler.synthesize import harness_digest
from nl2vf.contracts import (
    GateId,
    GateReport,
    GateStatus,
    IncidentBundle,
    SplitName,
    TaskSpec,
)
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
    """Written as a canonical IterationRecord, with the compiler fields queryable.

    One shared schema for one shared append-only file (invariant 7); the compiler-specific
    fields live in `details` as DATA rather than flattened into prose, because Agent 4's
    repair loop reads `status`/`uncompilable_reason` programmatically.
    """
    from nl2vf.research_log import read_iterations

    log = tmp_path / "iterations.jsonl"
    _compile(judge_detection_bundle(), tmp_path, research_log=log)
    records = read_iterations(log)
    assert len(records) == 1
    record = records[0]
    assert record.event == "compile_attempt"
    assert record.details["status"] == "uncompilable"
    assert record.details["incident_id"] == JUDGE_INCIDENT_ID
    assert record.details["uncompilable_reason"] == "detection-production-disagreement"
    assert "REFUSED" in record.counterevidence
    assert {s.value for s in record.subsystems} == {"compiler", "rewards"}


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
    from nl2vf.research_log import read_iterations

    log = tmp_path / "iterations.jsonl"
    outcome = _compile(ops_sql_incident_bundle(), tmp_path, research_log=log)
    assert outcome.status is CompileStatus.COMPILED
    record = read_iterations(log)[0]
    assert "NOT enforced" in record.counterevidence
    assert "hand-written fixture traces" in record.counterevidence
    assert record.details["layer1_cost_free"] is True
    assert record.delta_metrics["layer1_cost_free"] == 1.0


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
        assert {tool.name for tool in plan.tools} == {tool.name for tool in HARNESS.tools}
        assert set(plan.world.tables) == set(OPS_TABLES)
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
    # RECOMPUTED and compared, not asserted truthy. A digest that is present but wrong is
    # worse than an absent one: it asserts provenance that does not hold, and a truthiness
    # check cannot tell the two apart -- so a manifest whose digest went stale against a
    # changed harness would pass while claiming to pin a revision it was not built from.
    assert manifest["harness_spec_digest"] == harness_digest(HARNESS), (
        f"manifest harness_spec_digest {manifest['harness_spec_digest'][:8]} does not match "
        f"the digest recomputed from harness_spec.yaml ({harness_digest(HARNESS)[:8]}). The "
        f"package was compiled against a different harness revision than the one on disk, so "
        f"its invariant-1 provenance claim is false. Recompile."
    )
    assert manifest["engine_digest"] == engine_digest(), (
        "manifest engine_digest does not match the engine on disk, so a plan compiled by a "
        "different interpreter version is being presented as current"
    )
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
    """Invariant 1: no paraphrase, no translation layer.

    Compared against **production's rendering**, not against ``spec.system_prompt``. This
    test asserted the latter until the byte-identity check proved it wrong: production
    appends a rendered "# Worked examples" section built from ``spec.exemplars``, so the
    bare prompt is 1741 characters against production's 6181 and the compiled solver was
    never shown the exemplars that invariant 1 names as shared and Variant B3 co-evolves.
    """
    from workloads.ops_sql_agent.agent import render_model_surface

    expected_system = str(render_model_surface(HARNESS)["system"])
    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        assert plan.system_prompt == expected_system
        assert "# Worked examples" in plan.system_prompt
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


def test_task_specs_record_the_real_artifact_paths(tmp_path: Path) -> None:
    """``artifact_paths`` now records the real paths, derived from the contract constant.

    Before PR #8, ``ARTIFACT_ROOT`` hardcoded ``/workspace/artifacts`` while SPEC.md §9.2
    had corrected invariant 5 to ``vf.ARTIFACTS_DIR``, so ``TaskSpec`` rejected the real
    path and the field had to be left empty with the omission declared. That is resolved.
    """
    outcome = _compile(ops_sql_incident_bundle(), tmp_path)
    assert outcome.task_specs
    from nl2vf.contracts import ARTIFACT_ROOT

    assert ARTIFACT_ROOT == "/logs/artifacts", (
        "PR #8 derives ARTIFACT_ROOT from vf.ARTIFACTS_DIR; if this regresses, the paths "
        "below would record a location no runtime uses"
    )
    for payload in outcome.task_specs:
        spec = TaskSpec.model_validate(payload)
        # The shared-workspace profile collects nothing: the grader shares the solver's
        # filesystem and /logs is not creatable on a subprocess host. Empty here is a
        # statement about the PROFILE, not about the contract.
        assert spec.artifact_paths == []
        assert spec.private_test_paths == ["verifier/private_tests.py"]
        assert spec.source_neatlogs_trace_id
        assert spec.reward_layers
    # `artifact_paths` is no longer blocked: PR #8 removed the reason it had to be empty.
    assert "TaskSpec.artifact_paths" not in outcome.blocked_contract_fields
    # What may still be recorded here is the invariant-1 schema-fidelity check NOT having
    # run, which happens in the base environment because deriving the advertised MCP schema
    # needs `verifiers` -- and `verifiers` lives in a separate virtualenv (it is
    # transitively incompatible with `neatlogs` over protobuf). Recorded rather than
    # skipped silently: a check that quietly did not run looks exactly like one that passed.
    try:
        import verifiers.v1  # noqa: F401
    except ImportError:
        assert set(outcome.blocked_contract_fields) == {"invariant_1_schema_fidelity"}
        assert "tools/verifiers_env.sh" in outcome.blocked_contract_fields[
            "invariant_1_schema_fidelity"
        ]
    else:
        assert outcome.blocked_contract_fields == {}

    # And the isolated profile, where the world must cross into a fresh grader, records the
    # real path -- derived from the contract constant, never a literal.
    isolated = _compile(
        ops_sql_incident_bundle(),
        tmp_path,
        out_dir=tmp_path / "iso",
        profile=GradingProfile.ISOLATED_CONTAINER,
    )
    paths = {
        path for payload in isolated.task_specs for path in payload["artifact_paths"]
    }
    assert paths == {f"{ARTIFACT_ROOT}/nl2vf"}
    assert all(p.startswith("/logs/artifacts/") for p in paths)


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
    """2A, 2B, 5 and 6 have no automated repair, and their absence is deliberate.

    An automated 2A "repair" would be the compiler tuning a Detection signature until it
    agreed with the production labels -- fitting the measurement. 5 and 6 are worse: moving
    ``pass@k`` into a band is choosing the result. 2B's former ``widen_world_seed`` repair is
    gone: it never ran (``extract_world`` replaced ``spec.rows`` wholesale, discarding it),
    and seeding rows no trace observed would be fabricating world state. A world missing the
    state an incident turns on is now refused at compile time by the sufficiency check.
    """
    assert GateId.G2A_OFFLINE_RESCORE not in REPAIRS
    assert GateId.G2B_SANDBOX_REPLAY not in REPAIRS
    assert GateId.G5_DETERMINISM_CALIBRATION not in REPAIRS
    assert GateId.G6_SIGNAL_BAND not in REPAIRS
    assert set(REPAIRS.values()) == {
        "strengthen_tool_execution",
        "generalize_call_ordering",
    }


def test_no_repair_name_is_dead_code() -> None:
    """Every name in ``REPAIRS`` must be applied by ``_apply_repairs``.

    A repair that is named but never applied reads as though the mitigation exists -- which
    is precisely how the deleted ``widen_world_seed`` hid a broken world for a whole review
    cycle.
    """
    import inspect

    from nl2vf.compiler import pipeline

    source = inspect.getsource(pipeline._apply_repairs)
    for name in sorted(set(REPAIRS.values())):
        assert f'"{name}"' in source, f"repair {name!r} is declared but never applied"
    with pytest.raises(ValueError, match="unknown repair"):
        pipeline._apply_repairs(object(), ["not_a_repair"])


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


def test_the_gate_report_and_the_manifest_cannot_disclose_different_degradations(
    emitted,
) -> None:
    """The GateReport and the emitted manifest must list the SAME degradations.

    They did not. Degradations were assembled twice -- once in ``emit`` for the manifest, once
    in ``pipeline.degradations_for`` for the ``GateReport`` -- and had already diverged: four
    records in the report, two in the manifest. The two missing from the artifact were the
    retry-recovery limit and the reachable-ground-truth caveat, i.e. present where the author
    looks and absent where the reader does. That is the same failure as a field computed and
    never published, one layer up.

    Both now come from one assembly point, and this is the test that keeps it that way: two
    sites agree right up until one is edited, which is exactly how this happened. Comparing
    the *rendered* sets rather than asserting "both call the same function" means a future
    re-divergence fails here even if someone reintroduces a second assembly path.
    """
    root, module_dir = emitted
    manifest = json.loads((module_dir / "nl2vf_manifest.json").read_text(encoding="utf-8"))
    from_manifest = {record["property_name"] for record in manifest["degradations"]}

    plans = [
        TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted((module_dir / "plans").glob("*.json"))
    ]
    from_report = {
        record.property_name
        for record in degradations_for(
            GradingProfile.SHARED_WORKSPACE,
            tool_surface_grants_file_access=plans[0].tool_surface_grants_file_access,
            plans=plans,
        )
    }

    assert from_manifest == from_report, (
        f"the GateReport and the manifest disclose different degradations.\n"
        f"  only in the gate report : {sorted(from_report - from_manifest)}\n"
        f"  only in the manifest    : {sorted(from_manifest - from_report)}\n"
        f"A caveat that reaches one and not the other is half a disclosure, and the half that "
        f"matters is the artifact an operator installs."
    )
    assert from_manifest, "a package that discloses nothing at all is the other failure mode"


def test_the_committed_package_was_compiled_against_the_harness_on_disk() -> None:
    """The COMMITTED manifest's provenance must still hold, not just a fresh compile's.

    The fresh-compile check above cannot fail: it digests the same harness it just compiled
    from. The artifact that goes stale is the committed one -- a harness revision landing on
    main (``version: 2`` -> ``3``, as PR #17 did) leaves
    ``compiled_tasksets/`` claiming a digest it was not built from, and the old assertion was
    ``assert manifest["harness_spec_digest"]``, which a wrong-but-present digest satisfies.

    A digest that is present but wrong is worse than an absent one. An absent one says "no
    provenance claim"; a wrong one asserts a claim that does not hold, and invariant 1's whole
    purpose is that a harness mutated by B2/B3 without recompiling is *detectable* rather than
    silently divergent. So this recomputes and compares, and the remedy when it fails is to
    recompile -- never to update the expected digest.
    """
    manifests = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/nl2vf_manifest.json"))
    assert manifests, "no compiled taskset is committed"
    expected = harness_digest(HARNESS)
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["harness_spec_digest"] == expected, (
            f"{path.relative_to(REPO_ROOT)} records harness_spec_digest "
            f"{manifest['harness_spec_digest'][:8]} but harness_spec.yaml on disk digests to "
            f"{expected[:8]} (version {HARNESS.version}). The committed package was compiled "
            f"against a different harness revision, so its invariant-1 provenance claim is "
            f"false and its model-facing surface may differ from production's. Recompile with "
            f"`nl2vf compile`; do NOT update an expected digest to match."
        )
        assert manifest["harness_version"] == HARNESS.version, (
            f"{path.relative_to(REPO_ROOT)} records harness_version "
            f"{manifest['harness_version']}, on-disk harness is {HARNESS.version}"
        )


def _major(version: str) -> str:
    """The major component of a ``schema_version``, e.g. ``"1.4.0"`` -> ``"1"``."""
    return version.split(".", 1)[0]


def _comparable(raw: str) -> dict:
    """A bundle as a dict with every nested ``schema_version`` reduced to its MAJOR part.

    Normalising only that one field, and only to its major component, is what keeps this
    test's own stated purpose intact -- see the caller's docstring for why that purpose was
    quietly self-defeating before.
    """
    payload = IncidentBundle.model_validate_json(raw).model_dump(mode="json")

    def walk(node: object) -> None:
        if isinstance(node, dict):
            version = node.get("schema_version")
            if isinstance(version, str):
                node["schema_version"] = _major(version)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return payload


def test_committed_fixture_bundles_match_the_module(tmp_path: Path) -> None:
    """The committed JSON is what the documented `nl2vf compile` reads; drift must fail.

    Without this, the Python fixtures and the files on disk could diverge and the CLI path an
    auditor runs would be exercising something nobody tested.

    **Compared as validated models, not as bytes.** Byte-comparing a whole serialized
    contract model makes every *additive* contract change -- a new optional field on
    ``TokenUsage``, say -- fail here, which trains people to regenerate goldens reflexively
    and stops the test meaning anything. Model equality still catches the drift this test
    exists for (a changed id, a dropped span, an altered payload) while tolerating a field
    being added that neither file sets.

    **And `schema_version` is normalised to its major component, because the mitigation above
    did not cover the version bump that accompanies every additive change.** A new field is
    tolerated by model equality; the ``SCHEMA_VERSION`` bump that ships with it is not,
    because that is a recorded field whose *value* differs on every nested node. So this test
    failed on each additive contract change, and the cheapest repair each time was to
    regenerate the fixtures -- precisely the reflex the model comparison exists to prevent.
    The guard defeated itself on a schedule. Normalising the minor and patch components fixes
    that at the cause; regenerating would have treated the symptom and repeated next bump.

    A **major** bump still fails, and should: within a major version the serialized shape is
    compatible, so a fixture recorded under 1.3.0 still means what it meant under 1.4.0. A
    2.x bump is a different claim about the data and the fixture genuinely needs rebuilding.

    The holdout lock is the exception and is compared byte-for-byte: its SHA-256 digest over
    the frozen split is the whole point of the file, so a byte difference there is exactly
    what must fail.
    """
    written = write_fixture_artifacts(tmp_path)
    for regenerated in written:
        committed = FIXTURE_DIR / regenerated.name
        assert committed.is_file(), (
            f"{committed} is missing; run `python -m nl2vf.compiler.fixtures`"
        )
        if regenerated.name == "holdout_lock.json":
            assert committed.read_text(encoding="utf-8") == regenerated.read_text(
                encoding="utf-8"
            ), "the holdout lock is digest-checked, so it must match byte for byte"
            continue

        committed_raw = committed.read_text(encoding="utf-8")
        regenerated_raw = regenerated.read_text(encoding="utf-8")
        committed_major = _major(
            IncidentBundle.model_validate_json(committed_raw).schema_version
        )
        current_major = _major(
            IncidentBundle.model_validate_json(regenerated_raw).schema_version
        )
        assert committed_major == current_major, (
            f"{committed.name} was recorded under schema major version {committed_major} and "
            f"the contracts are now {current_major}. A major bump is a different claim about "
            f"the data, so the fixture does need rebuilding: run "
            f"`python -m nl2vf.compiler.fixtures`."
        )
        assert _comparable(committed_raw) == _comparable(regenerated_raw), (
            f"{committed.name} drifted from nl2vf.compiler.fixtures. `schema_version` is "
            f"normalised to its major component, so this is a REAL difference -- a changed "
            f"id, a dropped span, an altered payload -- and not a version bump. Do not "
            f"regenerate to make it pass without reading the diff."
        )


def test_the_fixture_comparison_still_catches_real_drift(tmp_path: Path) -> None:
    """Normalising `schema_version` must not blind the guard to what it exists for.

    A tolerance added to stop spurious failures is only safe if the real failures still land,
    so this mutates a regenerated bundle in three ways the test must catch -- and checks that
    a pure minor-version bump is tolerated, which is the case that was breaking it.
    """
    import json

    written = write_fixture_artifacts(tmp_path)
    bundle_path = next(p for p in written if p.name.startswith("incident_"))
    raw = bundle_path.read_text(encoding="utf-8")
    baseline = _comparable(raw)

    payload = json.loads(raw)
    # A minor bump everywhere: must be TOLERATED (this is the case that self-defeated).
    def bump(node: object) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("schema_version"), str):
                node["schema_version"] = "1.99.7"
            for value in node.values():
                bump(value)
        elif isinstance(node, list):
            for item in node:
                bump(item)

    bumped = json.loads(raw)
    bump(bumped)
    assert _comparable(json.dumps(bumped)) == baseline, (
        "a pure minor/patch version bump must not register as drift"
    )

    # The EXACT reported scenario: the committed fixture recorded under 1.3.0 while the
    # contracts have moved to 1.4.0, so the two sides differ asymmetrically on five nested
    # nodes. This is what was failing, and tolerating it is the whole fix.
    def set_version(node: object, version: str) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("schema_version"), str):
                node["schema_version"] = version
            for value in node.values():
                set_version(value, version)
        elif isinstance(node, list):
            for item in node:
                set_version(item, version)

    old_side, new_side = json.loads(raw), json.loads(raw)
    set_version(old_side, "1.3.0")
    set_version(new_side, "1.4.0")
    assert _comparable(json.dumps(old_side)) == _comparable(json.dumps(new_side)), (
        "a committed fixture at 1.3.0 must still match a regeneration at 1.4.0; this is the "
        "asymmetry that failed on every additive contract change"
    )

    # A changed id: must be CAUGHT.
    changed = json.loads(raw)
    changed["incident_id"] = "INC-9999-9999"
    assert _comparable(json.dumps(changed)) != baseline, "a changed incident id must be drift"

    # A dropped trace: must be CAUGHT.
    dropped = json.loads(raw)
    dropped["control_traces"] = dropped["control_traces"][:-1]
    assert _comparable(json.dumps(dropped)) != baseline, "a dropped trace must be drift"

    # A major bump: must be CAUGHT by the major-version assertion in the test above.
    assert _major("2.0.0") != _major(payload["schema_version"])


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


# --------------------------------------------------------------------------------------
# The seeded world: solvable, complete, and referentially intact
# --------------------------------------------------------------------------------------


def _rows(module_dir: Path, table: str, task_substring: str = "-inc-") -> list[dict]:
    path = next(
        p for p in sorted((module_dir / "plans").glob("*.json")) if task_substring in p.stem
    )
    return json.loads(path.read_text(encoding="utf-8"))["world"]["tables"][table]["rows"]


def test_the_incident_order_is_fully_seeded(emitted) -> None:
    """The exact PR #7 regression: ORD-100482 must not be a key with every field NULL.

    The incident's own ``get_order`` errored, so the failing trace recorded only the
    *arguments* of the call. A ``setdefault``-per-row merge therefore seeded
    ``{order_id: "ORD-100482"}`` and discarded the paired control that carried the order's
    total, type and region -- leaving the withheld assertion's ``amount_cents == 4999``
    reachable from nowhere.

    This test fails on that exact state, which is the point of writing it as field-level
    assertions rather than a row count.
    """
    _, module_dir = emitted
    orders = {row["order_id"]: row for row in _rows(module_dir, "orders")}
    assert "ORD-100482" in orders, "the incident's subject order is not in the world at all"
    subject = orders["ORD-100482"]
    for field, expected in (
        ("total_cents", 4999),
        ("order_type", "physical"),
        ("region", "US"),
        ("status", "delivered"),
    ):
        assert subject.get(field) == expected, (
            f"orders.ORD-100482.{field} is {subject.get(field)!r}, expected {expected!r}. "
            f"A NULL here means the withheld assertions require values the agent cannot "
            f"read, so the task measures memorization rather than repair."
        )


def test_no_seeded_row_is_a_bare_primary_key(emitted) -> None:
    """A row with a key and nothing else is the shape the regression produced.

    Generalizes the test above: no table may hold a row whose only non-null column is its
    primary key, because such a row answers a lookup with nothing an agent can act on.
    """
    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        world = json.loads(path.read_text(encoding="utf-8"))["world"]["tables"]
        for name, spec in world.items():
            keys = set(spec["primary_key"])
            for row in spec["rows"]:
                populated = {
                    column for column, value in row.items() if value is not None
                } - keys
                assert populated, (
                    f"{path.stem}: {name} row {row} has no non-null column beyond its "
                    f"primary key, so reading it teaches the agent nothing"
                )


def test_the_world_has_referential_integrity(emitted) -> None:
    """Every foreign-key-ish value points at a row that exists.

    A ticket for an order the world does not hold, or a policy a refund cites that was never
    seeded, would let an agent read a dangling reference and be graded on following it.
    """
    _, module_dir = emitted
    references = {("tickets", "order_id"): ("orders", "order_id")}
    for path in sorted((module_dir / "plans").glob("*.json")):
        world = json.loads(path.read_text(encoding="utf-8"))["world"]["tables"]
        for (table, column), (target, target_column) in references.items():
            targets = {row.get(target_column) for row in world[target]["rows"]}
            for row in world[table]["rows"]:
                value = row.get(column)
                if value is not None:
                    assert value in targets, (
                        f"{path.stem}: {table}.{column}={value!r} references a missing "
                        f"{target}.{target_column}"
                    )


def test_every_required_value_is_reachable_from_the_emitted_world(emitted) -> None:
    """Run the sufficiency check against the package as emitted, not an in-memory plan."""
    from nl2vf.compiler.plan import VerifierBundle
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    root, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        solver_plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        bundle = VerifierBundle.model_validate_json(
            (root / "verifier" / f"{path.stem}.json").read_text(encoding="utf-8")
        )
        rejoined = solver_plan.model_copy(
            update={
                "verifier": bundle.verifier_plan(),
                "withheld_stripped": False,
                "gold_trajectory": bundle.gold_trajectory,
                "gold_final_reply": bundle.gold_final_reply,
            }
        )
        report = check_world_sufficiency(rejoined, gold=bundle.gold_trajectory)
        assert report.sufficient, report.failure_detail()


def test_sufficiency_catches_a_missing_order_total(emitted) -> None:
    """Unit-level proof, independent of how the world happened to be built.

    Strips ``total_cents`` from the subject order and checks the report names ``4999``. This
    is the regression written as a property of the checker, so it holds even if the
    extraction path changes again.
    """
    from nl2vf.compiler.plan import VerifierBundle
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    root, module_dir = emitted
    path = next(p for p in sorted((module_dir / "plans").glob("*.json")) if "-inc-" in p.stem)
    plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
    bundle = VerifierBundle.model_validate_json(
        (root / "verifier" / f"{path.stem}.json").read_text(encoding="utf-8")
    )
    orders = plan.world.tables["orders"]
    crippled = plan.model_copy(
        update={
            "verifier": bundle.verifier_plan(),
            "withheld_stripped": False,
            "world": plan.world.model_copy(
                update={
                    "tables": {
                        **plan.world.tables,
                        "orders": orders.model_copy(
                            update={
                                "rows": [
                                    {**row, "total_cents": None}
                                    if row["order_id"] == "ORD-100482"
                                    else row
                                    for row in orders.rows
                                ]
                            }
                        ),
                    }
                }
            ),
        }
    )
    report = check_world_sufficiency(crippled, gold=bundle.gold_trajectory)
    assert not report.sufficient
    # Nulling the order total breaks BOTH checks, which is the honest result: 4999 is a
    # value the assertions compare against AND a decision input the pre-tool validator
    # needs. The reported message is the decision-input one, because a task nobody can
    # decide is broken whatever its end state.
    assert 4999 in {item.value for item in report.unreachable}
    assert any("orders.total_cents" in item for item in report.undecidable)
    assert "cannot be decided from observations" in report.failure_detail()

    # With the decision inputs removed, the end-state failure is what remains -- and it is
    # the message that names memorization, which is the hazard end-state sufficiency exists
    # to catch.
    end_state_only = crippled.model_copy(update={"decision_inputs": []})
    report = check_world_sufficiency(end_state_only, gold=bundle.gold_trajectory)
    assert not report.sufficient and report.decidable
    assert "memorization" in report.failure_detail()


def test_an_insufficient_world_is_refused_at_compile_time(tmp_path: Path) -> None:
    """Compilation must refuse, not emit with a warning (SPEC.md §7 rule 4).

    Builds a bundle whose only successful read of the subject order has been removed, which
    is how the audited state arose, and checks the compiler classifies it rather than
    emitting a task solvable only from the gold literal.
    """
    bundle = ops_sql_incident_bundle()
    control = bundle.control_traces[0]
    agent_span = control.root_span.children[0]
    without_the_read = [
        span
        for span in agent_span.children
        if not (span.name == "get_order" and span.inputs.get("order_id") == "ORD-100482")
    ]
    crippled = bundle.model_copy(
        update={
            "control_traces": [
                control.model_copy(
                    update={
                        "root_span": control.root_span.model_copy(
                            update={
                                "children": [
                                    agent_span.model_copy(
                                        update={"children": without_the_read}
                                    )
                                ]
                            }
                        )
                    }
                ),
                bundle.control_traces[1],
            ]
        }
    )
    outcome = _compile(crippled, tmp_path)
    assert outcome.status is CompileStatus.UNCOMPILABLE
    assert outcome.uncompilable_reason is UncompilableReason.UNOBSERVABLE_GROUND_TRUTH
    assert outcome.package is None
    # And it is a classification, not a crash: a batch compile keeps going.
    assert "ORD-100482" in outcome.detail or "total_cents" in outcome.detail


# --------------------------------------------------------------------------------------
# Invariant 2 coverage: EVERY public entrypoint, not just the one we remembered
# --------------------------------------------------------------------------------------


def _entrypoints():
    """Every public compiler entrypoint that reads trace inputs, as callables.

    Each is invoked with a holdout-leaking lock and with no lock at all. Listing them here
    rather than testing one is the whole point: the PR #7 audit compiled a holdout id through
    `synthesize_tasks`, which was public, exported, documented -- and unguarded.
    """
    from nl2vf.compiler.emit import emit_package
    from nl2vf.compiler.recipes import recipe_for
    from nl2vf.compiler.recipes.ops_sql_agent import OPS_TOOL_BINDINGS
    from nl2vf.compiler.synthesize import (
        extract_faults,
        extract_world,
        synthesize_tasks,
        tool_contracts,
    )

    bundle = ops_sql_incident_bundle()
    contracts = tool_contracts(HARNESS, OPS_TOOL_BINDINGS)

    def _synthesize(lock_path):
        synthesize_tasks(
            bundle,
            harness=HARNESS,
            recipe=recipe_for(bundle, holdout_lock_path=FIXTURE_HOLDOUT_LOCK),
            split=SplitName.COMPILE,
            holdout_lock_path=lock_path,
        )

    def _extract_world(lock_path):
        extract_world(
            bundle, tables=OPS_TABLES, contracts=contracts, holdout_lock_path=lock_path
        )

    def _extract_faults(lock_path):
        extract_faults(bundle.failing_traces[0], holdout_lock_path=lock_path)

    def _recipe_for(lock_path):
        recipe_for(bundle, holdout_lock_path=lock_path)

    def _emit(lock_path, tmp):
        plans = synthesize_tasks(
            bundle,
            harness=HARNESS,
            recipe=recipe_for(bundle, holdout_lock_path=FIXTURE_HOLDOUT_LOCK),
            split=SplitName.COMPILE,
            holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
        )
        emit_package(
            plans,
            out_dir=tmp,
            profile=GradingProfile.SHARED_WORKSPACE,
            nl2vf_version="test",
            holdout_lock_path=lock_path,
        )

    return {
        "compile_incident": lambda lock_path, tmp: compile_incident(
            bundle,
            harness=HARNESS,
            out_dir=tmp,
            holdout_lock_path=lock_path,
            research_log=None,
        ),
        "synthesize_tasks": lambda lock_path, tmp: _synthesize(lock_path),
        "extract_world": lambda lock_path, tmp: _extract_world(lock_path),
        "extract_faults": lambda lock_path, tmp: _extract_faults(lock_path),
        "recipe_for": lambda lock_path, tmp: _recipe_for(lock_path),
        "emit_package": _emit,
    }


@pytest.mark.parametrize("name", sorted(_entrypoints()))
def test_every_entrypoint_raises_on_a_holdout_id(name: str, tmp_path: Path) -> None:
    """Compiling a holdout trace id must raise at every public entrypoint."""
    bundle = ops_sql_incident_bundle()
    leaking = tmp_path / f"leak-{name}.json"
    write_holdout_lock([bundle.failing_traces[0].trace_id], leaking)
    with pytest.raises(HoldoutLeakageError) as caught:
        _entrypoints()[name](leaking, tmp_path / f"out-{name}")
    assert bundle.failing_traces[0].trace_id in caught.value.leaked_trace_ids
    assert caught.value.context, f"{name} must name itself in the firewall context"


@pytest.mark.parametrize("name", sorted(_entrypoints()))
def test_every_entrypoint_fails_closed_without_a_lock(name: str, tmp_path: Path) -> None:
    """A missing lock must raise at every public entrypoint. 'No lock' never means 'no holdout'."""
    with pytest.raises(HoldoutLockMissingError):
        _entrypoints()[name](tmp_path / "absent.json", tmp_path / f"out-{name}")


def test_the_entrypoint_list_covers_everything_public_that_reads_traces() -> None:
    """Guard against a new public entrypoint being added without firewall coverage.

    Any public function in the compiler whose signature takes an ``IncidentBundle`` or a
    ``ForensicTrace`` has to appear in ``_entrypoints()`` above, or the next unguarded
    entrypoint goes unnoticed exactly as ``synthesize_tasks`` did.
    """
    import inspect

    from nl2vf.compiler import emit, pipeline, recipes, synthesize
    from nl2vf.compiler.recipes import ops_sql_agent

    covered = set(_entrypoints())
    # Recipe factories are reached through recipe_for, which is covered.
    exempt = {"ops_sql_agent_recipe", "append_iteration", "append_note", "taxonomy_entry"}
    for module in (synthesize, recipes, emit, pipeline, ops_sql_agent):
        for name, function in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(function):
                continue
            if function.__module__ != module.__name__:
                continue
            annotations = inspect.signature(function).parameters
            reads_traces = any(
                getattr(param.annotation, "__name__", str(param.annotation))
                in {"IncidentBundle", "ForensicTrace"}
                for param in annotations.values()
            )
            if reads_traces and name not in exempt:
                assert name in covered, (
                    f"{module.__name__}.{name} reads trace inputs but is not in the "
                    f"firewall-coverage list; add it to _entrypoints() and guard it "
                    f"(SPEC.md §3 invariant 2 applies to EVERY entrypoint)"
                )


# --------------------------------------------------------------------------------------
# Decision-input sufficiency and the Tier 3-respecting closure
# --------------------------------------------------------------------------------------


def test_the_clock_is_a_declared_decision_input(emitted) -> None:
    """Every compiled task must declare ``now`` as a decision input and prove it readable."""
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        names = {item.name for item in plan.decision_inputs}
        assert "now" in names, f"{path.stem} does not declare the clock as a decision input"
        assert {"orders.total_cents", "policies.refund_window_days"} <= names
        report = check_world_sufficiency(plan)
        assert report.clock_readable, f"{path.stem}: no read tool exposes the clock"
        assert report.decidable, report.failure_detail()


def test_an_unobservable_clock_makes_the_task_uncompilable(emitted) -> None:
    """Remove the clock's read path and compilation must refuse.

    This is the defect written as a property. Before the fix the clock was reachable only
    through the mutating tools, which is exactly the state this reconstructs: the agent
    would have to act before it could learn the date it was deciding on.
    """
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    _, module_dir = emitted
    path = next(p for p in sorted((module_dir / "plans").glob("*.json")) if "-inc-" in p.stem)
    plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))

    blinded = plan.model_copy(
        update={
            "tools": [
                tool.model_copy(
                    update={
                        "binding": tool.binding.model_copy(
                            update={"exposes_clock_as": None, "clock_argument": None}
                        )
                    }
                )
                for tool in plan.tools
            ]
        }
    )
    report = check_world_sufficiency(blinded)
    assert not report.sufficient
    assert not report.decidable
    assert not report.clock_readable
    assert any("clock" in item for item in report.undecidable)
    detail = report.failure_detail()
    assert "DECISION INPUTS" in detail
    assert "INVERTS" in detail


def test_a_mutating_tool_may_not_be_the_clocks_read_path() -> None:
    """Exposing the clock through a mutation is rejected at construction.

    It would satisfy a naive "is the clock exposed?" check while leaving the decision
    undecidable, which is the shape of the original bug.
    """
    from nl2vf.compiler.plan import ToolBinding, ToolBindingKind

    with pytest.raises(ValueError, match="MUTATING"):
        ToolBinding(
            kind=ToolBindingKind.INSERT,
            table="refunds",
            column_arguments={"order_id": "order_id"},
            exposes_clock_as="created_at",
        )
    with pytest.raises(ValueError, match="tells nobody"):
        ToolBinding(
            kind=ToolBindingKind.READ_ONE,
            table="policies",
            key_columns={"policy_id": "policy_id"},
            clock_argument="as_of",
        )


def test_a_missing_decision_input_field_makes_the_task_uncompilable(emitted) -> None:
    """A decision input whose column holds no readable value is refused.

    ``orders.total_cents`` is both an assertion value and a decision input (the pre-tool
    validator bounds the refund by the order total). Nulling it must fail on *both* counts,
    and the decision-input message is the one reported, because an undecidable task is
    broken whatever its end state.
    """
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    _, module_dir = emitted
    path = next(p for p in sorted((module_dir / "plans").glob("*.json")) if "-inc-" in p.stem)
    plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
    orders = plan.world.tables["orders"]
    crippled = plan.model_copy(
        update={
            "world": plan.world.model_copy(
                update={
                    "tables": {
                        **plan.world.tables,
                        "orders": orders.model_copy(
                            update={
                                "rows": [
                                    {**row, "total_cents": None} for row in orders.rows
                                ]
                            }
                        ),
                    }
                }
            )
        }
    )
    report = check_world_sufficiency(crippled)
    assert not report.decidable
    assert any("orders.total_cents" in item for item in report.undecidable)


def test_the_closure_respects_the_tier_3_boundary_guard(emitted) -> None:
    """A row whose key the declared schema rejects is NOT reachable.

    The latent secondary from the re-audit. ``get_order``'s schema requires
    ``^ORD-[0-9]{6,}$``, so ``ORD-99`` and ``LEGACY-7`` can never be fetched -- every call
    is refused by Tier 3 before it reaches the world. A closure that called those rows
    reachable would be more permissive than the real tools, which reintroduces the very bug
    it exists to prevent and adds confidence to it.

    The check shares :func:`nl2vf.compiler.schema_guard.validate_arguments` with the
    dispatcher rather than restating the rules, so the two cannot drift apart.
    """
    from nl2vf.compiler.sufficiency import reachable

    _, module_dir = emitted
    path = next(p for p in sorted((module_dir / "plans").glob("*.json")) if "-inc-" in p.stem)
    plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
    orders = plan.world.tables["orders"]

    smuggled = plan.model_copy(
        update={
            "prompt": plan.prompt + " Also check ORD-99 and LEGACY-7 please.",
            "world": plan.world.model_copy(
                update={
                    "tables": {
                        **plan.world.tables,
                        "orders": orders.model_copy(
                            update={
                                "rows": [
                                    *orders.rows,
                                    {"order_id": "ORD-99", "total_cents": 111},
                                    {"order_id": "LEGACY-7", "total_cents": 222},
                                ]
                            }
                        ),
                    }
                }
            ),
        }
    )
    closure = reachable(smuggled.world, smuggled.tools, prompt=smuggled.prompt)
    # Both ids are in the prompt, so a schema-blind closure would reach their rows.
    assert "ORD-99" in closure.values and "LEGACY-7" in closure.values
    assert 111 not in closure.values, (
        "ORD-99 does not match get_order's ^ORD-[0-9]{6,}$ pattern, so Tier 3 rejects every "
        "call for it and its row is unreachable; the closure must agree with the real tool"
    )
    assert 222 not in closure.values
    # The legitimate order is still reachable, so this is not just rejecting everything.
    assert 4999 in closure.values


def test_the_closure_converges_within_the_turn_budget(emitted) -> None:
    """A decision needing more dependent reads than the turn budget is not decidable."""
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    _, module_dir = emitted
    for path in sorted((module_dir / "plans").glob("*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        report = check_world_sufficiency(plan)
        assert 0 < report.rounds <= 24, (
            f"{path.stem}: the read closure took {report.rounds} dependent rounds, which "
            f"exceeds the task's turn budget -- an agent could not perform them all"
        )
        assert report.reachable_fields > 0


def test_a_recorded_evaluated_as_of_must_match_the_pinned_clock(tmp_path: Path) -> None:
    """Forward compatibility for when the corpus starts carrying ``evaluated_as_of``.

    The fixture corpus does not carry it (it predates Workload 1 exposing it), so this
    constructs the case. A world pinned to a clock that contradicts the recorded evaluation
    instant would reproduce a time-bounded decision production never faced, silently.
    """
    bundle = ops_sql_incident_bundle()
    control = bundle.control_traces[0]
    agent_span = control.root_span.children[0]
    rewritten = [
        span.model_copy(
            update={"outputs": {**span.outputs, "evaluated_as_of": "2027-06-01T00:00:00+00:00"}}
        )
        if span.name == "lookup_refund_policy"
        else span
        for span in agent_span.children
    ]
    contradicting = bundle.model_copy(
        update={
            "control_traces": [
                control.model_copy(
                    update={
                        "root_span": control.root_span.model_copy(
                            update={
                                "children": [
                                    agent_span.model_copy(update={"children": rewritten})
                                ]
                            }
                        )
                    }
                ),
                bundle.control_traces[1],
            ]
        }
    )
    outcome = _compile(contradicting, tmp_path)
    assert outcome.status is CompileStatus.UNCOMPILABLE
    assert outcome.uncompilable_reason is UncompilableReason.NON_REPRODUCIBLE_WORLD
    assert "evaluated_as_of" in outcome.detail


def test_the_fixture_corpus_does_not_yet_carry_evaluated_as_of() -> None:
    """Records the corpus state the re-audit asked about, as an executable fact.

    The compiler synthesizes ``evaluated_as_of`` from the pinned clock within the tool's own
    declared "Defaults to now" semantics, so it does not depend on the traces carrying it.
    When the workload re-emits traces that do, this test goes red -- which is the signal to
    switch from synthesizing the value to cross-checking it (the guard for that already
    exists, see the test above).
    """
    for path in sorted(FIXTURE_DIR.glob("incident_*.json")):
        assert "evaluated_as_of" not in path.read_text(encoding="utf-8"), (
            f"{path.name} now carries evaluated_as_of; the corpus has been re-emitted, so "
            f"the compiler should cross-check it against the pinned clock rather than "
            f"synthesizing it"
        )


def _note_record(**overrides: object) -> object:
    """A minimal canonical ``IterationRecord`` for id tests, content varied by the caller."""
    from nl2vf.contracts import IterationRecord, Subsystem

    fields: dict[str, object] = {
        "iteration_id": "agent3-open_assumption",
        "agent": "Agent 3",
        "subsystems": [Subsystem.COMPILER],
        "event": "open_assumption",
        "bottleneck": "a bottleneck",
        "baseline": "a baseline",
        "delta": "a delta",
        "counterevidence": "counterevidence",
    }
    fields.update(overrides)
    return IterationRecord(**fields)  # type: ignore[arg-type]


def test_the_note_id_ignores_when_and_depends_only_on_what() -> None:
    """Two records differing ONLY in ``recorded_at`` must collapse to one id.

    This is the property that made the id worth changing, and it is the one a ``uuid4``
    suffix fails: appending the same observation twice -- a re-run script, a retried
    invocation -- produced two records that no consumer could tell were one note. A test
    that only checked the ids were *distinct and well-formed* (which is what #37 was
    labelled on) passes against ``uuid4`` too, so it cannot be the test for this.
    """
    from datetime import UTC, datetime, timedelta

    from nl2vf.compiler.pipeline import _with_unique_id

    when = datetime(2026, 12, 11, 10, 32, 26, 694938, tzinfo=UTC)
    earlier = _with_unique_id(_note_record(recorded_at=when))
    later = _with_unique_id(_note_record(recorded_at=when + timedelta(minutes=2)))

    assert earlier.recorded_at != later.recorded_at, (
        "the two records must genuinely differ in recorded_at, or this test proves nothing"
    )
    assert earlier.iteration_id == later.iteration_id, (
        f"the same note appended at two times got two ids ({earlier.iteration_id} vs "
        f"{later.iteration_id}); the id is time-dependent, so a genuine duplicate is "
        f"indistinguishable from two separate observations"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("delta", "a different delta"),
        ("counterevidence", "different counterevidence"),
        ("bottleneck", "a different bottleneck"),
        ("baseline", "a different baseline"),
        ("details", {"incident_id": "other"}),
        ("delta_metrics", {"k": 5.0}),
    ],
)
def test_the_note_id_separates_notes_that_differ_in_content(field: str, value: object) -> None:
    """Collapsing on time must not collapse on substance.

    Parametrized over every field a note actually varies in, because a digest taken over
    too narrow a payload would merge two different observations into one id -- silently
    losing one of them to any consumer that keys on the id.
    """
    from nl2vf.compiler.pipeline import _with_unique_id

    baseline_id = _with_unique_id(_note_record()).iteration_id
    varied_id = _with_unique_id(_note_record(**{field: value})).iteration_id
    assert baseline_id != varied_id, (
        f"two notes differing in {field} share the id {baseline_id}; the digest does not "
        f"cover that field, so one note would be mistaken for a duplicate of the other"
    )


def test_the_note_id_is_a_pure_function_of_content() -> None:
    """Same input, same output -- the reproducibility that makes the id a key at all.

    Asserted directly rather than inferred from the collapse test, because a digest that
    drew on process state (a ``uuid4``, a PID, a clock) could still collapse two records
    built in one call while differing across runs.
    """
    from nl2vf.compiler.pipeline import _with_unique_id

    ids = {_with_unique_id(_note_record()).iteration_id for _ in range(5)}
    assert len(ids) == 1, f"the id is not reproducible from content alone: {sorted(ids)}"


def test_append_note_writes_one_id_for_one_note_through_the_real_path(tmp_path: Path) -> None:
    """End to end on ``append_note`` itself: the same note twice, one id; a changed note, two.

    The unit tests above exercise ``_with_unique_id`` directly. This one goes through the
    public append path, so it also pins that ``append_note`` actually applies it -- the
    wiring, not just the function.
    """
    from nl2vf.compiler.pipeline import append_note

    log = tmp_path / "iterations.jsonl"
    note = {
        "event": "open_assumption",
        "detail": "a detail",
        "counterevidence": "counterevidence",
        "bottleneck": "a bottleneck",
        "baseline": "a baseline",
    }
    append_note(path=log, **note)  # type: ignore[arg-type]
    append_note(path=log, **note)  # type: ignore[arg-type]
    append_note(path=log, **{**note, "detail": "a different detail"})  # type: ignore[arg-type]

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
    assert len(records) == 3, "every append must still be recorded; the log is append-only"
    ids = [record["iteration_id"] for record in records]
    assert ids[0] == ids[1], (
        f"the same note appended twice produced two ids ({ids[0]}, {ids[1]}); a consumer "
        f"cannot tell the duplicate from a second observation"
    )
    assert ids[2] not in {ids[0]}, (
        f"a note with different content reused the id {ids[2]}; one of the two observations "
        f"would be read as a duplicate of the other"
    )
    assert ids[0].startswith("agent3-open_assumption-"), (
        f"the readable base must survive the digest, so the id stays greppable: {ids[0]}"
    )
    digest = ids[0].rsplit("-", 1)[1]
    assert len(digest) == 12 and all(c in "0123456789abcdef" for c in digest), (
        f"expected a 12-char lowercase hex digest suffix, got {digest!r}"
    )
