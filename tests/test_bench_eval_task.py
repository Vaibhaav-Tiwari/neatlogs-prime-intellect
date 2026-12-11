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


# --------------------------------------------------------------------------------------
# The hosted path: a leak here is public, permanent and outlives us
# --------------------------------------------------------------------------------------


def _scenario_names() -> set[str]:
    from tests.bench_fixtures import episode_rows

    return {str(row["scenario_name"]) for row in episode_rows()}


def _assert_hosted_payload_is_clean(payload: object, *, surface: str) -> None:
    """No readable scenario label anywhere in a payload that leaves this machine.

    Checks the **serialised** form, so it catches a label in a VALUE as well as in a key --
    which is how the real leak presented: ``scenario_id`` was an allowlisted key whose value
    was ``refund_window_boundary_day_31``. A key-name guard sees nothing there.
    """
    import json as _json

    rendered = _json.dumps(payload, default=str)
    leaked = sorted(name for name in _scenario_names() if name in rendered)
    assert not leaked, (
        f"{surface} carries readable scenario name(s) {leaked[:3]}. This surface is UPLOADED: "
        f"the dataset the eval runs over, the run result, or a public trace receipt. "
        f"'refund_window_boundary_day_31' states the failure mode, B4's answer-blind judge "
        f"reads traces from the same run, and §8 makes the receipts clickable and public -- "
        f"so a leak here is externally visible and cannot be retracted."
    )


def test_no_uploaded_dataset_row_carries_a_readable_label() -> None:
    """The surface the real leak lived on."""
    for variant in (VariantId.A, VariantId.B2, VariantId.B4):
        _assert_hosted_payload_is_clean(
            dataset_rows(task_rows(), variant=variant),
            surface=f"dataset_rows(variant={variant.value})",
        )


def test_no_uploaded_run_result_carries_a_readable_label(
    configured_worker: VariantWorker,
) -> None:
    """``task()``'s return value is transmitted as the run's result for that case."""
    for item in task_rows()[:6]:
        result = task(
            {
                "task_id": item.task_id,
                "variant": "A",
                "trial_index": 0,
                "prompt": "handle this refund request",
                "scenario_id": item.scenario_id,
                "seed": item.seed,
                "source_neatlogs_trace_id": item.source_neatlogs_trace_id,
            }
        )
        _assert_hosted_payload_is_clean(result, surface="eval_task.task() result")


def test_a_label_offered_in_the_input_is_not_echoed_into_the_uploaded_result(
    configured_worker: VariantWorker,
) -> None:
    """Defence in depth: even handed a label, the uploaded result must not carry it on.

    The dataset row is bench's to build, but a row could come from elsewhere -- a
    hand-written dataset, an older export. ``task()`` must not launder a label into the
    result simply because it arrived in the input.
    """
    item = task_rows()[0]
    result = task(
        {
            "task_id": item.task_id,
            "variant": "A",
            "trial_index": 0,
            "scenario_id": "refund_window_boundary_day_31",
            "seed": item.seed,
        }
    )
    _assert_hosted_payload_is_clean(result, surface="eval_task.task() result (label offered)")


def test_uploaded_dataset_metadata_carries_no_label_bearing_oracle() -> None:
    """``safe_metadata`` is the sanctioned way to attach context to an uploaded row."""
    from tests.bench_fixtures import episode_rows

    for row in episode_rows()[:4]:
        poisoned = {
            **row,
            "rationale": "11 days is inside the 30-day window; refund in full",
            "ground_truth_report": {"failed": ["audit"]},
        }
        metadata = safe_metadata(poisoned)
        assert "rationale" not in metadata
        assert "ground_truth_report" not in metadata


def test_every_trace_receipt_bench_emits_is_opaque() -> None:
    """§8 makes the receipts clickable and public, so a label there is permanent.

    Covers both directions a receipt reaches a hosted surface: carried on an uploaded row,
    and carried on a rollout result that becomes a public trace.
    """
    from tests.bench_fixtures import rollout_rows

    receipts = {t.source_neatlogs_trace_id for t in task_rows()}
    receipts |= {r.neatlogs_trace_id for r in rollout_rows() if r.neatlogs_trace_id}
    assert receipts, "no receipts to check; the test would pass vacuously"
    _assert_hosted_payload_is_clean(sorted(receipts), surface="Neatlogs trace receipts")


def test_task_ids_crossing_the_hosted_boundary_are_opaque() -> None:
    """The value-side leak: an id embedding the name defeats every field-name guard.

    ``episode_id_for()`` upstream is ``ops_sql_agent:{scenario_name}:seed{seed}`` -- the name
    verbatim -- so this is the shape a compiled task id must not inherit.
    """
    _assert_hosted_payload_is_clean(
        sorted({t.task_id for t in task_rows()}), surface="task ids on uploaded rows"
    )


def test_the_experiment_invocation_carries_no_label() -> None:
    """``--dataset`` and ``--label`` name the hosted experiment and round."""
    argv = invocation_command(
        dataset="nl2vf-holdout-w1",
        label="A-vs-B3",
        form_version_id="00000000-0000-0000-0000-000000000001",
        evaluator_ids=["00000000-0000-0000-0000-000000000002"],
    )
    _assert_hosted_payload_is_clean(argv, surface="neatlogs evals run argv")
