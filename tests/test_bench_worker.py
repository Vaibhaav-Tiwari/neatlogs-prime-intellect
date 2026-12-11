"""SPEC.md §3 invariant 1 at the bench boundary: an arm is its artifact, never code.

The failure this file guards against does not look like a failure. If an optimizer's
write-back silently no-ops, B2's snapshot is still A's, B2's "result" is a second measurement
of A, both arms plot, and the delta between them is noise presented as a finding.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pytest

from bench.worker_server import (
    LOOPBACK_HOSTS,
    BenchWorkerServer,
    RecordedExecutor,
    RolloutRequest,
    SubprocessVfExecutor,
    VariantRegistry,
    VariantSnapshot,
    VariantWorker,
    VariantWorkerError,
    build_vf_run_argv,
    model_surface_digest,
)
from nl2vf.contracts import OptimizerId, VariantId
from nl2vf.harness import dump_harness_spec, load_harness_spec, mutate_harness_spec
from tests.bench_fixtures import rollout, rollout_rows

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def base_spec_path() -> Path:
    return REPO_ROOT / "harness_spec.yaml"


def _snapshot(path: Path, *, prompt: str | None = None, bump_only: bool = False) -> Path:
    """Write a harness snapshot: optionally a real mutation, optionally a bare version bump."""
    spec = load_harness_spec(REPO_ROOT / "harness_spec.yaml")
    if bump_only:
        from nl2vf.harness import bump_version

        spec = bump_version(spec, mutated_by=OptimizerId.B2_VF_GEPA, notes="no surface change")
    elif prompt is not None:
        spec = mutate_harness_spec(spec, mutated_by=OptimizerId.B2_VF_GEPA, system_prompt=prompt)
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_harness_spec(spec, path)
    return path


# --------------------------------------------------------------------------------------
# The registry
# --------------------------------------------------------------------------------------


def test_an_arm_is_loaded_from_its_artifact(tmp_path: Path, base_spec_path: Path) -> None:
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    snapshot = registry.snapshot(VariantId.A)
    assert snapshot.spec == load_harness_spec(base_spec_path)
    assert snapshot.surface_digest == model_surface_digest(snapshot.spec)


def test_two_arms_with_byte_identical_artifacts_are_refused(base_spec_path: Path) -> None:
    with pytest.raises(VariantWorkerError, match="byte-identical artifacts"):
        VariantRegistry.from_paths({VariantId.A: base_spec_path, VariantId.B1: base_spec_path})


def test_a_bare_version_bump_does_not_make_a_second_arm(
    tmp_path: Path, base_spec_path: Path
) -> None:
    """The subtle case: a provenance stamp with no mutation renders an identical surface.

    The artifacts differ in bytes -- different version, different timestamp -- so a digest
    over the file would call them two arms. They present the model with exactly the same
    prompt, tools, guardrails and exemplars, so they are one arm measured twice.
    """
    bumped = _snapshot(tmp_path / "b2" / "harness_spec.yaml", bump_only=True)
    import hashlib

    assert hashlib.sha256(bumped.read_bytes()).hexdigest() != hashlib.sha256(
        base_spec_path.read_bytes()
    ).hexdigest()
    with pytest.raises(VariantWorkerError, match="only outside the model-facing surface"):
        VariantRegistry.from_paths({VariantId.A: base_spec_path, VariantId.B2: bumped})


def test_a_real_mutation_makes_a_distinct_arm(tmp_path: Path, base_spec_path: Path) -> None:
    evolved = _snapshot(tmp_path / "b2" / "harness_spec.yaml", prompt="Evolved policy text.")
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path, VariantId.B2: evolved})
    assert (
        registry.snapshot(VariantId.A).surface_digest
        != registry.snapshot(VariantId.B2).surface_digest
    )


def test_identical_snapshots_may_be_allowed_explicitly(base_spec_path: Path) -> None:
    registry = VariantRegistry.from_paths(
        {VariantId.A: base_spec_path, VariantId.B1: base_spec_path},
        allow_identical_snapshots=True,
    )
    assert registry.variants == [VariantId.A, VariantId.B1]


def test_the_surface_digest_ignores_provenance_and_tracks_the_four_surfaces(
    base_spec_path: Path,
) -> None:
    spec = load_harness_spec(base_spec_path)
    from nl2vf.harness import bump_version

    assert model_surface_digest(bump_version(spec, mutated_by=OptimizerId.MANUAL)) == (
        model_surface_digest(spec)
    )
    changed = mutate_harness_spec(
        spec, mutated_by=OptimizerId.B3_HARNESS_COEVO, system_prompt="different"
    )
    assert model_surface_digest(changed) != model_surface_digest(spec)


def test_a_missing_artifact_is_not_reconstructed(tmp_path: Path) -> None:
    with pytest.raises(VariantWorkerError, match="does not exist"):
        VariantRegistry.from_paths({VariantId.A: tmp_path / "absent.yaml"})


def test_an_empty_registry_is_refused() -> None:
    with pytest.raises(VariantWorkerError, match="no variant snapshots"):
        VariantRegistry.from_paths({})


def test_the_oracle_line_has_no_snapshot(base_spec_path: Path) -> None:
    with pytest.raises(VariantWorkerError, match="ORACLE_CEILING has no harness snapshot"):
        VariantRegistry.from_paths({VariantId.ORACLE_CEILING: base_spec_path})


def test_missing_arms_are_reported_not_ignored(base_spec_path: Path) -> None:
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    assert registry.missing_variants == [
        VariantId.B1,
        VariantId.B2,
        VariantId.B3,
        VariantId.B4,
    ]
    assert registry.describe()["missing_variants"] == ["B1", "B2", "B3", "B4"]


def test_an_unregistered_arm_never_falls_back_to_another(base_spec_path: Path) -> None:
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    with pytest.raises(VariantWorkerError, match="no registered harness snapshot"):
        registry.snapshot(VariantId.B3)


# --------------------------------------------------------------------------------------
# The worker's post-conditions
# --------------------------------------------------------------------------------------


def _worker(base_spec_path: Path) -> VariantWorker:
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    version = registry.snapshot(VariantId.A).harness_version
    recorded = [
        rollout(
            variant=VariantId.A,
            task_id="task.a",
            trial_index=i,
            passed=True,
            harness_version=version,
        )
        for i in range(5)
    ]
    return VariantWorker(registry, RecordedExecutor(recorded))


def test_a_rollout_is_returned_for_the_unit_that_was_requested(base_spec_path: Path) -> None:
    worker = _worker(base_spec_path)
    result = worker.run(RolloutRequest(variant=VariantId.A, task_id="task.a", trial_index=2))
    assert (result.task_id, result.trial_index) == ("task.a", 2)


def test_a_rollout_from_the_wrong_harness_revision_is_refused(base_spec_path: Path) -> None:
    """The rollout did not run the artifact this arm is defined by."""
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    stale = [
        rollout(
            variant=VariantId.A,
            task_id="task.a",
            trial_index=0,
            passed=True,
            harness_version=registry.snapshot(VariantId.A).harness_version + 7,
        )
    ]
    worker = VariantWorker(registry, RecordedExecutor(stale))
    with pytest.raises(VariantWorkerError, match="did not run the artifact"):
        worker.run(RolloutRequest(variant=VariantId.A, task_id="task.a", trial_index=0))


def test_a_recorded_miss_raises_rather_than_inventing_a_rollout(base_spec_path: Path) -> None:
    worker = _worker(base_spec_path)
    with pytest.raises(VariantWorkerError, match="Refusing to synthesize"):
        worker.run(RolloutRequest(variant=VariantId.A, task_id="task.absent", trial_index=0))


def test_duplicate_recordings_are_refused() -> None:
    duplicated = [rollout_rows()[0], rollout_rows()[0]]
    with pytest.raises(VariantWorkerError, match="two recorded rollouts"):
        RecordedExecutor(duplicated)


# --------------------------------------------------------------------------------------
# vf-run argv: the two flags whose absence costs money or voids the holdout
# --------------------------------------------------------------------------------------


def test_vf_run_argv_always_pins_the_subprocess_runtime(tmp_path: Path) -> None:
    ids = tmp_path / "holdout_ids.txt"
    ids.write_text("nltrc.a.s1\n", encoding="utf-8")
    argv = build_vf_run_argv(
        taskset_dir=tmp_path,
        env_id="ops",
        num_rollouts=5,
        include_ids_file=ids,
        model="claude-haiku-4-5-20251001",
    )
    assert argv[argv.index("--runtime.type") + 1] == "subprocess"
    assert argv[argv.index("-r") + 1] == "5"
    assert argv[argv.index("--select.include.files.ids") + 1] == str(ids)
    assert "--runtime.type" in argv, "vf-run defaults to the Prime cloud runtime"


def test_vf_run_argv_refuses_a_missing_holdout_id_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="evaluate the whole taskset"):
        build_vf_run_argv(
            taskset_dir=tmp_path,
            env_id="ops",
            num_rollouts=5,
            include_ids_file=tmp_path / "absent.txt",
            model="m",
        )


def test_vf_run_argv_refuses_zero_rollouts(tmp_path: Path) -> None:
    ids = tmp_path / "ids.txt"
    ids.write_text("x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 1"):
        build_vf_run_argv(
            taskset_dir=tmp_path, env_id="e", num_rollouts=0, include_ids_file=ids, model="m"
        )


def test_the_subprocess_executor_refuses_rather_than_fabricating(
    tmp_path: Path, base_spec_path: Path
) -> None:
    """A stub returning plausible rollouts would be strictly worse than one that refuses."""
    ids = tmp_path / "ids.txt"
    ids.write_text("x\n", encoding="utf-8")
    executor = SubprocessVfExecutor(env_id="ops", include_ids_file=ids, model="m")
    registry = VariantRegistry.from_paths({VariantId.A: base_spec_path})
    request = RolloutRequest(
        variant=VariantId.A, task_id="t", trial_index=0, taskset_dir=tmp_path
    )
    assert "--runtime.type" in executor.argv_for(registry.snapshot(VariantId.A), request)
    with pytest.raises(NotImplementedError, match="fabricated numbers"):
        executor.execute(registry.snapshot(VariantId.A), request)


# --------------------------------------------------------------------------------------
# The optional HTTP wrapper
# --------------------------------------------------------------------------------------


def test_the_server_refuses_a_non_loopback_bind(base_spec_path: Path) -> None:
    """It executes agent rollouts; off-host is an unauthenticated code-execution endpoint."""
    with pytest.raises(ValueError, match="refuses to bind"):
        BenchWorkerServer(_worker(base_spec_path), host="0.0.0.0")  # noqa: S104
    assert "127.0.0.1" in LOOPBACK_HOSTS


def test_the_server_serves_health_variants_and_rollouts(base_spec_path: Path) -> None:
    with BenchWorkerServer(_worker(base_spec_path)) as server:
        with urllib.request.urlopen(f"{server.base_url}/health", timeout=5) as response:
            assert json.loads(response.read())["status"] == "ok"
        with urllib.request.urlopen(f"{server.base_url}/variants", timeout=5) as response:
            described = json.loads(response.read())
            assert described["variants"]["A"]["surface_digest"]
            assert described["missing_variants"] == ["B1", "B2", "B3", "B4"]

        payload = json.dumps(
            {"variant": "A", "task_id": "task.a", "trial_index": 1}
        ).encode()
        request = urllib.request.Request(
            f"{server.base_url}/rollout",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            body = json.loads(response.read())
        assert body["variant"] == "A"
        assert body["trial_index"] == 1


def test_the_server_reports_an_unservable_rollout_as_422(base_spec_path: Path) -> None:
    with BenchWorkerServer(_worker(base_spec_path)) as server:
        payload = json.dumps(
            {"variant": "B3", "task_id": "task.a", "trial_index": 0}
        ).encode()
        request = urllib.request.Request(
            f"{server.base_url}/rollout",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=5)
        assert caught.value.code == 422


def test_snapshot_describe_is_receipt_shaped(base_spec_path: Path) -> None:
    snapshot: VariantSnapshot = VariantRegistry.from_paths(
        {VariantId.A: base_spec_path}
    ).snapshot(VariantId.A)
    described = snapshot.describe()
    assert described["variant"] == "A"
    assert len(described["digest"]) == 64
    assert len(described["surface_digest"]) == 64
    assert described["tool_count"] >= 1


def test_an_empty_registry_is_refused_through_the_bare_constructor_too() -> None:
    """from_paths already refused empty; the bare constructor did not.

    An empty registry makes the holdout firewall 'run' over zero arms and report success --
    this project's signature failure in a new place, alongside an `audit` that exited 0 on an
    empty directory.
    """
    with pytest.raises(VariantWorkerError, match="nothing to verify"):
        VariantRegistry({})
