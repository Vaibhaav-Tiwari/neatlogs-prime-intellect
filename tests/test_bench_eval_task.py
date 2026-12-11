"""The Neatlogs Experiments bridge: the §9.11 round mapping and the upload guard.

Runnable offline against recorded rollouts, which is the only way to test it before the OAuth
blockers clear — and the reason it is worth testing now rather than when they do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from bench.eval_task import (
    PAIRWISE_ROUNDS,
    BridgeNotConfiguredError,
    TaskInput,
    configure,
    dataset_rows,
    invocation_command,
    preflight,
    round_for,
    safe_metadata,
    task,
)
from bench.holdout import OraclePropagationError
from bench.worker_server import RecordedExecutor, VariantRegistry, VariantWorker
from nl2vf.contracts import VariantId
from tests.bench_fixtures import rollout_rows, task_rows

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configured_worker() -> VariantWorker:
    registry = VariantRegistry.from_paths(
        {VariantId.A: REPO_ROOT / "harness_spec.yaml"},
        allow_identical_snapshots=True,
    )
    version = registry.snapshot(VariantId.A).harness_version
    rollouts = [
        r.model_copy(update={"harness_version": version})
        for r in rollout_rows()
        if r.variant is VariantId.A
    ]
    worker = VariantWorker(registry, RecordedExecutor(rollouts))
    configure(worker)
    yield worker
    configure(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# The §9.11 mapping
# --------------------------------------------------------------------------------------


def test_the_five_arms_map_onto_four_ab_rounds_against_one_frozen_baseline() -> None:
    """A round has exactly two variants, so five arms cannot be one round's variants."""
    assert [m.round_label for m in PAIRWISE_ROUNDS] == [
        "A-vs-B1",
        "A-vs-B2",
        "A-vs-B3",
        "A-vs-B4",
    ]
    assert all(m.variant_a is VariantId.A for m in PAIRWISE_ROUNDS)
    assert [m.variant_b for m in PAIRWISE_ROUNDS] == [
        VariantId.B1,
        VariantId.B2,
        VariantId.B3,
        VariantId.B4,
    ]


def test_slots_are_only_ever_a_or_b() -> None:
    mapping = round_for(VariantId.B3)
    assert mapping.slot_for(VariantId.A) == "A"
    assert mapping.slot_for(VariantId.B3) == "B"
    with pytest.raises(ValueError, match="neither slot"):
        mapping.slot_for(VariantId.B1)


def test_the_oracle_ceiling_is_never_a_round_or_a_slot() -> None:
    """Slotting it as B would make the platform emit 'B wins' for a series that is not an arm."""
    with pytest.raises(ValueError, match="not an experimental arm"):
        round_for(VariantId.ORACLE_CEILING)


def test_variant_a_is_the_comparator_not_the_subject_of_a_round() -> None:
    with pytest.raises(ValueError, match="comparator in every round"):
        round_for(VariantId.A)


# --------------------------------------------------------------------------------------
# task()
# --------------------------------------------------------------------------------------


def test_the_bridge_refuses_to_run_without_a_configured_worker() -> None:
    configure(None)  # type: ignore[arg-type]
    with pytest.raises(BridgeNotConfiguredError, match="arm that never ran"):
        task({"task_id": "t", "variant": "A"})


def test_task_runs_one_rollout_and_returns_a_propagation_safe_result(
    configured_worker: VariantWorker,
) -> None:
    item = task_rows()[0]
    result = task(
        {
            "task_id": item.task_id,
            "variant": "A",
            "trial_index": 2,
            "prompt": "handle this refund",
            "scenario_id": item.scenario_id,
            "seed": item.seed,
        }
    )
    assert result["task_id"] == item.task_id
    assert result["variant"] == "A"
    assert result["ab_slot"] == "A"
    assert result["trial_index"] == 2
    assert set(result) & {"rationale", "expected_post_episode_state"} == set()


def test_the_trials_flag_supplies_the_trial_index(configured_worker: VariantWorker) -> None:
    """`--trials 5` is how k reaches the task; `context.trial` is 1-based."""

    class _Context:
        trial = 4
        expected = {"rationale": "the correct answer, in prose"}

    result = task({"task_id": task_rows()[0].task_id, "variant": "A"}, _Context())
    assert result["trial_index"] == 3


def test_task_ignores_context_expected_which_is_the_graded_answer(
    configured_worker: VariantWorker,
) -> None:
    """A task body that consulted `expected` would be scoring itself."""

    class _Context:
        trial = 1
        expected = {"rationale": "11 days is inside the 30-day window; refund in full"}
        metadata = {"ground_truth_report": {"failed": ["audit"]}}

    result = task({"task_id": task_rows()[0].task_id, "variant": "A"}, _Context())
    assert "rationale" not in str(result)
    assert "30-day window" not in str(result)


def test_a_dataset_row_missing_its_arm_is_refused(configured_worker: VariantWorker) -> None:
    with pytest.raises(ValueError, match="task_id and variant"):
        task({"task_id": "t"})


def test_task_input_round_trips_a_payload() -> None:
    parsed = TaskInput.from_payload(
        {"task_id": "t", "variant": "B2", "trial_index": 1, "prompt": "p"}
    )
    assert parsed.variant is VariantId.B2
    assert parsed.trial_index == 1


# --------------------------------------------------------------------------------------
# Nothing privileged is uploaded
# --------------------------------------------------------------------------------------


def test_dataset_rows_carry_no_oracle_bearing_field() -> None:
    rows = dataset_rows(task_rows(), variant=VariantId.B2)
    assert len(rows) == 50
    assert all(set(row) <= {
        "task_id",
        "variant",
        "trial_index",
        "prompt",
        "scenario_id",
        "seed",
        "source_neatlogs_trace_id",
    } for row in rows)


def test_safe_metadata_strips_the_oracle_from_an_episode_row() -> None:
    poisoned = {
        "scenario_name": "disputed_order_refund_attempt",
        "seed": 1001,
        "agent_id": "claude-haiku-4-5-20251001",
        "trace_class": "incident",
        "rationale": "11 days is inside the 30-day window; refund in full",
        "ground_truth_report": {"failed": ["audit"]},
    }
    safe = safe_metadata(poisoned)
    assert "rationale" not in safe
    assert safe["scenario_name"] == "disputed_order_refund_attempt"


def test_the_upload_guard_is_wired_into_dataset_rows() -> None:
    class _Leaky:
        task_id = "t"
        scenario_id = "s"
        seed = 1
        source_neatlogs_trace_id = "nltrc.s.s1"

    rows = dataset_rows([_Leaky()], variant=VariantId.A)
    rows[0]["rationale"] = "leaked later"
    with pytest.raises(OraclePropagationError):
        from bench.holdout import assert_no_oracle_fields

        assert_no_oracle_fields(rows, context="test")


# --------------------------------------------------------------------------------------
# The invocation, and what still blocks it
# --------------------------------------------------------------------------------------


def test_the_invocation_carries_every_required_option() -> None:
    argv = invocation_command(
        dataset="holdout-v1",
        label="A-vs-B3",
        form_version_id="00000000-0000-0000-0000-000000000001",
        evaluator_ids=["00000000-0000-0000-0000-000000000002"],
        trials=5,
    )
    assert argv[:4] == ["neatlogs", "evals", "run", "bench/eval_task.py"]
    assert "--form-version-id" in argv
    assert "--evaluator-id" in argv
    assert argv[argv.index("--trials") + 1] == "5"
    # Rejected on the Python path; including it would fail every invocation.
    assert "--trace-evidence" not in argv


def test_the_invocation_enforces_the_evaluator_count_bounds() -> None:
    with pytest.raises(ValueError, match="between 1 and 20"):
        invocation_command(
            dataset="d", label="l", form_version_id="f", evaluator_ids=[]
        )
    with pytest.raises(ValueError, match="between 1 and 20"):
        invocation_command(
            dataset="d", label="l", form_version_id="f", evaluator_ids=[f"e{i}" for i in range(21)]
        )


def test_preflight_names_the_human_actions_rather_than_dying_in_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("NEATLOGS_FORM_VERSION_ID", "NEATLOGS_EVALUATOR_IDS", "NEATLOGS_DATASET"):
        monkeypatch.delenv(key, raising=False)
    status = preflight()
    assert status["ready"] is False
    blockers = " ".join(status["blockers"])
    assert "--form-version-id" in blockers
    assert "local connect" in blockers
    assert "401" in blockers
    assert len(status["rounds"]) == 4
    assert "never a slot" in status["oracle_ceiling"]
    assert "UNCONFIGURED_PASS_RULE" in status["verdict_source"]
    assert status["command_when_unblocked"].startswith("neatlogs evals run")
