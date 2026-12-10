"""Contract surface tests: round-trip fidelity, strictness, and the encoded invariants."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from nl2vf import contracts
from nl2vf.contracts import (
    ARTIFACT_ROOT,
    ARTIFACT_ROOT_DEFAULT,
    EXPERIMENTAL_VARIANTS,
    SCHEMA_VERSION,
    AdversaryId,
    DetectionRule,
    DetectionRuleType,
    DetectionState,
    ForensicTrace,
    GateId,
    GateReport,
    GateStatus,
    HoldoutLock,
    IncidentBundle,
    RewardLayer,
    RolloutResult,
    SpanKind,
    SpanNode,
    SplitName,
    TaskSpec,
    TokenUsage,
    TraceOutcome,
    VariantId,
    VariantResult,
    WorkloadId,
)

TOP_LEVEL_MODELS = [
    ForensicTrace,
    DetectionRule,
    IncidentBundle,
    contracts.HarnessSpec,
    TaskSpec,
    GateReport,
    HoldoutLock,
    RolloutResult,
    VariantResult,
]

ALL_MODELS = [
    value
    for value in vars(contracts).values()
    if isinstance(value, type)
    and issubclass(value, BaseModel)
    and value is not contracts.NL2VFModel
    and value.__module__ == contracts.__name__
]


def task_spec(**overrides: object) -> TaskSpec:
    payload: dict[str, object] = {
        "task_id": "INC-0001::tr-fail-001",
        "incident_id": "INC-0001",
        "source_neatlogs_trace_id": "tr-fail-001",
        "split": SplitName.COMPILE,
        "workload": WorkloadId.OPS_SQL_AGENT,
        "expected_outcome": TraceOutcome.FAILING,
        "prompt": "My order ORD-100482 arrived smashed. Can I get my money back?",
        "harness_version": 1,
        "reward_layers": [RewardLayer.DETECTION_PARITY, RewardLayer.ISOLATED_STATE_ASSERTIONS],
        "toolset_name": "ops_sql_inc0001",
        "artifact_paths": [f"{ARTIFACT_ROOT}/ops.sqlite"],
    }
    payload.update(overrides)
    return TaskSpec.model_validate(payload)


# --------------------------------------------------------------------------------------
# Round-trip fidelity
# --------------------------------------------------------------------------------------


def test_forensic_trace_round_trips_through_json(failing_trace: ForensicTrace) -> None:
    payload = failing_trace.model_dump_json()
    assert ForensicTrace.model_validate_json(payload) == failing_trace


def test_incident_bundle_round_trips_through_json(incident_bundle: IncidentBundle) -> None:
    restored = IncidentBundle.model_validate_json(incident_bundle.model_dump_json())
    assert restored == incident_bundle
    assert restored.all_trace_ids() == ["tr-fail-001", "tr-pass-001"]


def test_recursive_span_tree_survives_round_trip(failing_trace: ForensicTrace) -> None:
    restored = ForensicTrace.model_validate_json(failing_trace.model_dump_json())
    kinds = [span.kind for span in restored.root_span.walk()]
    assert kinds == [
        SpanKind.WORKFLOW,
        SpanKind.AGENT,
        SpanKind.TOOL,
        SpanKind.RETRIEVER,
        SpanKind.LLM,
    ]
    tool_span = restored.root_span.children[0].children[0]
    assert tool_span.filepath == "workloads/ops_sql_agent/tools.py"
    assert tool_span.lineno == 42
    assert tool_span.error is not None
    assert tool_span.error.http_status == 429
    assert tool_span.inputs == {"order_id": "ORD-100482", "include_refunds": True}


def test_task_spec_round_trips_and_keeps_trace_receipt() -> None:
    spec = task_spec()
    restored = TaskSpec.model_validate_json(spec.model_dump_json())
    assert restored == spec
    assert restored.source_neatlogs_trace_id == "tr-fail-001"


def test_rollout_result_round_trips_enum_keyed_layer_scores() -> None:
    rollout = RolloutResult(
        rollout_id="ro-1",
        task_id="INC-0001::tr-fail-001",
        variant=VariantId.B3,
        trial_index=4,
        reward=1.0,
        passed=True,
        layer_scores={RewardLayer.DETECTION_PARITY: 1.0, RewardLayer.SEMANTIC_JUDGE: 0.75},
        cost_usd=0.0123,
        latency_ms=4210.5,
        tokens=TokenUsage(prompt_tokens=900, completion_tokens=120),
        harness_version=3,
        neatlogs_trace_id="tr-holdout-091",
    )
    payload = json.loads(rollout.model_dump_json())
    assert payload["layer_scores"] == {"1": 1.0, "3": 0.75}
    assert payload["variant"] == "B3"
    assert RolloutResult.model_validate(payload) == rollout


def test_gate_report_round_trips_adversary_scores() -> None:
    report = GateReport(
        task_id="INC-0001::tr-fail-001",
        gate=GateId.G3_ADVERSARY_FUZZER,
        status=GateStatus.FAILED,
        attempt=2,
        reason="Gaslighter scored 0.4: Layer 2 assertions were not wired to the refunds table.",
        measurements={"gaslighter_reward": 0.4},
        adversary_scores={AdversaryId.GASLIGHTER: 0.4, AdversaryId.NULL: 0.0},
        ran_at=datetime(2026, 11, 3, 12, 0, tzinfo=UTC),
    )
    restored = GateReport.model_validate_json(report.model_dump_json())
    assert restored == report
    assert restored.passed is False
    assert restored.gate is GateId.G3_ADVERSARY_FUZZER
    assert json.loads(report.model_dump_json())["adversary_scores"] == {
        "gaslighter": 0.4,
        "null": 0.0,
    }


def test_enums_serialize_as_readable_strings() -> None:
    payload = json.loads(task_spec().model_dump_json())
    assert payload["split"] == "compile"
    assert payload["workload"] == "ops_sql_agent"
    assert payload["expected_outcome"] == "failing"
    assert payload["scoring_mode"] == "isolated"
    assert payload["reward_layers"] == [1, 2]


# --------------------------------------------------------------------------------------
# Strictness
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", TOP_LEVEL_MODELS, ids=lambda m: m.__name__)
def test_top_level_models_carry_a_schema_version(model: type[BaseModel]) -> None:
    field = model.model_fields["schema_version"]
    assert field.default == SCHEMA_VERSION


@pytest.mark.parametrize("model", ALL_MODELS, ids=lambda m: m.__name__)
def test_every_model_forbids_unknown_fields(model: type[BaseModel]) -> None:
    assert model.model_config["extra"] == "forbid"


def test_unknown_field_is_rejected_not_silently_dropped(failing_trace: ForensicTrace) -> None:
    payload = json.loads(failing_trace.model_dump_json())
    payload["workflwo_name"] = "typo"
    with pytest.raises(ValidationError, match="workflwo_name"):
        ForensicTrace.model_validate(payload)


def test_unknown_field_is_rejected_inside_a_nested_span(failing_trace: ForensicTrace) -> None:
    payload = json.loads(failing_trace.model_dump_json())
    payload["root_span"]["children"][0]["children"][0]["latency"] = 12
    with pytest.raises(ValidationError, match="latency"):
        ForensicTrace.model_validate(payload)


def test_assignment_is_validated() -> None:
    spec = task_spec()
    with pytest.raises(ValidationError):
        spec.compile_attempt = 9  # max_attempts = 3


def test_token_usage_total_defaults_to_the_sum() -> None:
    assert TokenUsage(prompt_tokens=10, completion_tokens=5).total_tokens == 15
    assert TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=99).total_tokens == 99


def test_token_usage_cache_fields_default_to_not_reported() -> None:
    """None means "the provider did not report this", which is not the same as zero."""
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5)
    assert usage.cache_creation_input_tokens is None
    assert usage.cache_read_input_tokens is None
    assert usage.billed_input_tokens == 10


def test_token_usage_cache_tokens_are_additional_to_prompt_tokens() -> None:
    """Cache tokens sit alongside prompt_tokens; total_tokens deliberately excludes them.

    Magnitudes are the measured Workload 2 run: ~21.5k cached in one turn, 6.8M cache reads
    across the run. If these were folded into total_tokens, the §6 cost axis would silently
    change meaning for every artifact written before SCHEMA_VERSION 1.1.0.
    """
    usage = TokenUsage(
        prompt_tokens=1_200,
        completion_tokens=300,
        cache_creation_input_tokens=21_500,
        cache_read_input_tokens=6_800_000,
    )
    assert usage.total_tokens == 1_500
    assert usage.billed_input_tokens == 1_200 + 21_500 + 6_800_000

    payload = json.loads(usage.model_dump_json())
    assert payload["cache_creation_input_tokens"] == 21_500
    assert payload["cache_read_input_tokens"] == 6_800_000
    assert TokenUsage.model_validate(payload) == usage


def test_token_usage_rejects_negative_cache_counts() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(prompt_tokens=1, completion_tokens=1, cache_read_input_tokens=-1)
    with pytest.raises(ValidationError):
        TokenUsage(prompt_tokens=1, completion_tokens=1, cache_creation_input_tokens=-1)


def test_pre_cache_payloads_still_validate() -> None:
    """Backward compatibility: artifacts written before 1.1.0 carry no cache fields."""
    legacy = {"prompt_tokens": 820, "completion_tokens": 64, "total_tokens": 884}
    usage = TokenUsage.model_validate(legacy)
    assert usage.total_tokens == 884
    assert usage.billed_input_tokens == 820

    legacy_span = {
        "span_id": "s1",
        "kind": "WORKFLOW",
        "name": "w",
        "tokens": legacy,
    }
    assert SpanNode.model_validate(legacy_span).tokens == usage


def test_an_older_artifact_still_validates_against_the_current_models() -> None:
    """schema_version is recorded data, not a gate: older artifacts must still load.

    Pinned by major version, not by the exact string. Asserting the current minor would make
    this test fail on every additive bump while the compatibility it checks still holds --
    the same mistake the harness-spec version assertion made.
    """
    spec = task_spec()
    payload = json.loads(spec.model_dump_json())
    payload["schema_version"] = "1.0.0"
    restored = TaskSpec.model_validate(payload)
    assert restored.schema_version == "1.0.0"

    major, minor, _ = SCHEMA_VERSION.split(".")
    assert major == "1", "a major bump invalidates artifacts; migrate them deliberately"
    assert int(minor) >= 1, "additive changes bump the minor component"


# --------------------------------------------------------------------------------------
# Encoded invariants
# --------------------------------------------------------------------------------------


def test_forensic_trace_root_must_be_a_workflow_span() -> None:
    with pytest.raises(ValidationError, match="must be a WORKFLOW span"):
        ForensicTrace(
            trace_id="tr-1",
            workflow_name="w",
            workload=WorkloadId.OPS_SQL_AGENT,
            outcome=TraceOutcome.FAILING,
            root_span=SpanNode(span_id="s1", kind=SpanKind.TOOL, name="get_order"),
        )


def test_incident_bundle_rejects_a_passing_trace_in_the_failing_bucket(
    control_trace: ForensicTrace,
) -> None:
    with pytest.raises(ValidationError, match="tr-pass-001"):
        IncidentBundle(
            incident_id="INC-0002",
            title="t",
            brief="b",
            workflow_name="handle_refund_request",
            workload=WorkloadId.OPS_SQL_AGENT,
            failing_traces=[control_trace],
        )


def test_incident_bundle_requires_at_least_one_failing_trace() -> None:
    with pytest.raises(ValidationError):
        IncidentBundle(
            incident_id="INC-0003",
            title="t",
            brief="b",
            workflow_name="handle_refund_request",
            workload=WorkloadId.OPS_SQL_AGENT,
            failing_traces=[],
        )


def test_artifact_root_is_the_verified_library_path() -> None:
    """Pins the directory SPEC.md §9.2 corrected, and the §9.2 doc alongside it.

    If this fails because ``verifiers`` moved ``ARTIFACTS_DIR``, that is the alarm working:
    update SPEC.md §9.2, ``ARTIFACT_ROOT_DEFAULT`` and this test together. The previous
    literal (``/workspace/artifacts``) silently made every emitted ``artifact_paths`` list
    unusable, so this constant gets a test rather than trust.
    """
    assert ARTIFACT_ROOT_DEFAULT == "/logs/artifacts"
    assert ARTIFACT_ROOT == ARTIFACT_ROOT_DEFAULT
    assert ARTIFACT_ROOT.startswith("/")
    assert not ARTIFACT_ROOT.endswith("/")


def test_artifact_root_equals_the_library_constant_when_the_extra_is_installed() -> None:
    """The library is the single source of truth; skipped where the extra is absent."""
    vf = pytest.importorskip(
        "verifiers.v1", reason="the optional `verifiers` extra is not installed"
    )
    assert ARTIFACT_ROOT == vf.ARTIFACTS_DIR.rstrip("/"), (
        f"nl2vf.contracts.ARTIFACT_ROOT ({ARTIFACT_ROOT}) has drifted from "
        f"verifiers.v1.ARTIFACTS_DIR ({vf.ARTIFACTS_DIR}); emitted artifact paths would "
        f"grade nothing"
    )


def test_task_spec_accepts_nested_paths_under_the_artifact_root() -> None:
    spec = task_spec(
        artifact_paths=[f"{ARTIFACT_ROOT}/ops.sqlite", f"{ARTIFACT_ROOT}/db/post_episode.sqlite"]
    )
    assert spec.artifact_paths[1].startswith(f"{ARTIFACT_ROOT}/")


@pytest.mark.parametrize(
    ("bad_path", "expected"),
    [
        ("artifacts/ops.sqlite", "must be an absolute path"),
        ("./ops.sqlite", "must be an absolute path"),
        ("/tmp/ops.sqlite", f"must be under {ARTIFACT_ROOT}/"),
        ("/workspace/artifacts/ops.sqlite", f"must be under {ARTIFACT_ROOT}/"),
        (f"{ARTIFACT_ROOT}/../etc/passwd", "must already be normalized"),
        (f"{ARTIFACT_ROOT}/./ops.sqlite", "must already be normalized"),
        (f"{ARTIFACT_ROOT}//ops.sqlite", "must already be normalized"),
        (f"{ARTIFACT_ROOT}/", "must already be normalized"),
    ],
    ids=[
        "relative",
        "relative-dot",
        "absolute-outside-root",
        "the-old-wrong-root",
        "parent-traversal",
        "unnormalized-dot",
        "duplicate-separator",
        "trailing-separator",
    ],
)
def test_task_spec_rejects_artifact_paths_that_break_invariant_5(
    bad_path: str, expected: str
) -> None:
    with pytest.raises(ValidationError) as excinfo:
        task_spec(artifact_paths=[bad_path])
    message = str(excinfo.value)
    assert "invariant 5" in message
    assert expected in message


def test_artifact_path_errors_name_every_offender() -> None:
    with pytest.raises(ValidationError) as excinfo:
        task_spec(artifact_paths=["relative.sqlite", "/tmp/a", f"{ARTIFACT_ROOT}/ok.sqlite"])
    message = str(excinfo.value)
    assert "relative.sqlite" in message
    assert "/tmp/a" in message


def test_active_detection_requires_admin_confirmation() -> None:
    draft = DetectionRule(
        detection_id="DET-1",
        name="transient misreport",
        rule_type=DetectionRuleType.REGEX,
        expression=r"could not find that order",
        draft_revision_fingerprint="sha256:abc",
    )
    assert draft.state is DetectionState.DRAFT

    with pytest.raises(ValidationError, match="invariant 6"):
        DetectionRule(
            detection_id="DET-1",
            name="transient misreport",
            rule_type=DetectionRuleType.REGEX,
            expression=r"could not find that order",
            state=DetectionState.ACTIVE,
        )

    confirmed = DetectionRule(
        detection_id="DET-1",
        name="transient misreport",
        rule_type=DetectionRuleType.REGEX,
        expression=r"could not find that order",
        state=DetectionState.ACTIVE,
        confirmed_by="admin@example.com",
        confirmed_at=datetime(2026, 11, 4, tzinfo=UTC),
    )
    assert confirmed.state is DetectionState.ACTIVE


def test_variant_result_requires_ordered_pass_rates() -> None:
    kwargs = {
        "variant": VariantId.B2,
        "k": 5,
        "task_count": 40,
        "cost_usd": 3.4,
        "latency_ms": 5200.0,
        "harness_version": 2,
    }
    ok = VariantResult(pass_at_1=0.55, pass_at_k=0.8, pass_pow_k=0.3, **kwargs)
    assert ok.split is SplitName.HOLDOUT
    assert ok.uses_privileged_ground_truth is False

    with pytest.raises(ValidationError, match=r"pass\^k <= pass@1 <= pass@k"):
        VariantResult(pass_at_1=0.55, pass_at_k=0.3, pass_pow_k=0.3, **kwargs)
    with pytest.raises(ValidationError, match=r"pass\^k <= pass@1 <= pass@k"):
        VariantResult(pass_at_1=0.2, pass_at_k=0.8, pass_pow_k=0.5, **kwargs)


def variant_result(**overrides: object) -> VariantResult:
    payload: dict[str, object] = {
        "variant": VariantId.B4,
        "k": 5,
        "task_count": 40,
        "pass_at_1": 0.6,
        "pass_at_k": 0.9,
        "pass_pow_k": 0.4,
        "cost_usd": 1.0,
        "latency_ms": 100.0,
        "harness_version": 4,
    }
    payload.update(overrides)
    return VariantResult.model_validate(payload)


def test_b4_may_never_use_privileged_ground_truth() -> None:
    """SPEC.md §3 invariant 3: B4 reranking is restricted to production-observable signals.

    This is the scientifically fatal case -- B4 is the one arm where reading the withheld
    Layer 2 assertions at selection time would silently manufacture the headline result.
    """
    with pytest.raises(ValidationError) as excinfo:
        variant_result(variant=VariantId.B4, uses_privileged_ground_truth=True)
    message = str(excinfo.value)
    assert "invariant 3" in message
    assert "NEVER" in message
    assert "ORACLE_CEILING" in message


@pytest.mark.parametrize("variant", EXPERIMENTAL_VARIANTS, ids=lambda v: v.value)
def test_no_experimental_arm_may_use_privileged_ground_truth(variant: VariantId) -> None:
    with pytest.raises(ValidationError, match="invariant 3"):
        variant_result(variant=variant, uses_privileged_ground_truth=True)
    clean = variant_result(variant=variant)
    assert clean.uses_privileged_ground_truth is False
    assert variant.is_experimental_arm is True


def test_oracle_ceiling_requires_privileged_ground_truth() -> None:
    """The dashed reference line is *defined* by being scored with the withheld assertions."""
    ceiling = variant_result(variant=VariantId.ORACLE_CEILING, uses_privileged_ground_truth=True)
    assert ceiling.uses_privileged_ground_truth is True
    assert ceiling.variant.is_experimental_arm is False
    assert VariantId.ORACLE_CEILING not in EXPERIMENTAL_VARIANTS

    with pytest.raises(ValidationError, match="must be True"):
        variant_result(variant=VariantId.ORACLE_CEILING, uses_privileged_ground_truth=False)


def test_oracle_ceiling_round_trips() -> None:
    ceiling = variant_result(
        variant=VariantId.ORACLE_CEILING,
        uses_privileged_ground_truth=True,
        workload=WorkloadId.ORGANIC_CODE_AGENT,
    )
    payload = json.loads(ceiling.model_dump_json())
    assert payload["variant"] == "oracle_ceiling"
    assert payload["uses_privileged_ground_truth"] is True
    assert VariantResult.model_validate(payload) == ceiling


def test_gate_report_attempt_is_capped_at_the_repair_budget() -> None:
    with pytest.raises(ValidationError):
        GateReport(
            task_id="t",
            gate=GateId.G2B_SANDBOX_REPLAY,
            status=GateStatus.FAILED,
            attempt=4,
            reason="too many attempts",
        )
