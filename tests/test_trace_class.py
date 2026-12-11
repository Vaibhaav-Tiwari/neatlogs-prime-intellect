"""`TraceClass` and `ScenarioBaselineSummary` tests (SPEC.md §5 Subsystem E, §6).

Two properties matter here and they are both about *levels*:

1. The per-episode 2x2 cannot drift — four classes, exactly the four combinations of two
   booleans, each round-tripping back to the pair that produced it.
2. A saturation verdict cannot be reached from one episode. `TraceClass` is agent-relative,
   so "this scenario yields no optimization signal" is a claim about a named baseline over k
   seeds, and only the aggregate can make it.
"""

from __future__ import annotations

import itertools
import json

import pytest
from pydantic import ValidationError

from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    ForensicTrace,
    ScenarioBaselineSummary,
    SpanKind,
    SpanNode,
    TraceClass,
    TraceOutcome,
    WorkloadId,
    derive_scenario_id,
)

ALL_PAIRS = list(itertools.product([True, False], repeat=2))

_SID = derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name="stale_policy_refund")
"""The opaque key these fixtures join on; a readable name is rejected by the model."""


def trace(**overrides: object) -> ForensicTrace:
    payload: dict[str, object] = {
        "trace_id": "tr-1",
        "workflow_name": "handle_refund_request",
        "workload": WorkloadId.OPS_SQL_AGENT,
        "outcome": TraceOutcome.FAILING,
        "root_span": SpanNode(span_id="s1", kind=SpanKind.WORKFLOW, name="w"),
    }
    payload.update(overrides)
    return ForensicTrace.model_validate(payload)


def summary(classes: list[TraceClass], **overrides: object) -> ScenarioBaselineSummary:
    kwargs: dict[str, object] = {
        "scenario_id": _SID,
        "baseline_agent": "competent",
        "classes": classes,
    }
    kwargs.update(overrides)
    return ScenarioBaselineSummary.from_classes(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# The 2x2: exhaustive and mutually exclusive by construction
# --------------------------------------------------------------------------------------


def test_the_four_classes_are_exactly_the_four_boolean_combinations() -> None:
    produced = {TraceClass.classify(chaos=c, agent_passed=p) for c, p in ALL_PAIRS}
    assert produced == set(TraceClass)
    assert len(produced) == 4 == len(ALL_PAIRS), "exactly one class per combination"


@pytest.mark.parametrize(
    ("chaos", "agent_passed", "expected"),
    [
        (True, False, TraceClass.INCIDENT),
        (True, True, TraceClass.CHAOS_SURVIVED),
        (False, True, TraceClass.CONTROL_PASS),
        (False, False, TraceClass.CONTROL_REGRESSION),
    ],
)
def test_the_classification_table(chaos: bool, agent_passed: bool, expected: TraceClass) -> None:
    assert TraceClass.classify(chaos=chaos, agent_passed=agent_passed) is expected


@pytest.mark.parametrize("cls", list(TraceClass), ids=lambda c: c.value)
def test_every_class_round_trips_through_its_two_booleans(cls: TraceClass) -> None:
    assert TraceClass.classify(chaos=cls.chaos_injected, agent_passed=cls.agent_passed) is cls


def test_classify_is_keyword_only() -> None:
    """Positional args would let the two booleans be swapped silently."""
    with pytest.raises(TypeError):
        TraceClass.classify(True, False)  # type: ignore[misc]


@pytest.mark.parametrize("cls", list(TraceClass), ids=lambda c: c.value)
def test_outcome_is_derived_and_never_independent(cls: TraceClass) -> None:
    assert cls.outcome is (TraceOutcome.PASSING if cls.agent_passed else TraceOutcome.FAILING)


def test_control_regression_is_a_failing_control_not_an_incident() -> None:
    """The silent-regression signal §6's Control Retention metric is built on."""
    cls = TraceClass.CONTROL_REGRESSION
    assert (cls.chaos_injected, cls.agent_passed) == (False, False)
    assert cls.outcome is TraceOutcome.FAILING
    assert cls is not TraceClass.INCIDENT, "a failing control is not an injected incident"


def test_chaos_survived_is_a_passing_result_not_an_error_state() -> None:
    """Baseline A surviving an injected failure mode is a measurement about the baseline."""
    cls = TraceClass.CHAOS_SURVIVED
    assert (cls.chaos_injected, cls.agent_passed) == (True, True)
    assert cls.outcome is TraceOutcome.PASSING


# --------------------------------------------------------------------------------------
# The per-episode level cannot express a saturation verdict
# --------------------------------------------------------------------------------------


def test_the_per_episode_boolean_is_about_one_run_only() -> None:
    assert TraceClass.CHAOS_SURVIVED.passed_injected_chaos is True
    for cls in set(TraceClass) - {TraceClass.CHAOS_SURVIVED}:
        assert cls.passed_injected_chaos is False


def test_no_saturation_verdict_exists_at_the_episode_level() -> None:
    """Guards the rename: a per-episode `saturation_candidate` is the mislabelling trap.

    Keying Gate 6 off one episode would write a scenario into uncompilable_taxonomy.md on the
    strength of a single rollout by a single agent. The attribute must not reappear on the
    enum or on the trace record.
    """
    assert not hasattr(TraceClass.CHAOS_SURVIVED, "saturation_candidate")
    assert not hasattr(
        trace(outcome=TraceOutcome.PASSING, trace_class=TraceClass.CHAOS_SURVIVED, agent_id="x"),
        "saturation_candidate",
    )
    assert hasattr(ScenarioBaselineSummary, "saturation_candidate"), (
        "the verdict belongs on the aggregate"
    )


# --------------------------------------------------------------------------------------
# Carried on the trace record, with the identity it is relative to
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", list(TraceClass), ids=lambda c: c.value)
def test_a_trace_can_carry_each_class_and_round_trips(cls: TraceClass) -> None:
    original = trace(outcome=cls.outcome, trace_class=cls, agent_id="competent", seed=7)
    restored = ForensicTrace.model_validate_json(original.model_dump_json())
    assert restored == original
    assert restored.trace_class is cls
    payload = json.loads(original.model_dump_json())
    assert payload["trace_class"] == cls.value
    assert payload["agent_id"] == "competent"
    assert payload["seed"] == 7


def test_a_trace_class_without_its_agent_is_refused() -> None:
    """A class with no agent attached invites counting episodes from different agents as one."""
    with pytest.raises(ValidationError, match="requires agent_id"):
        trace(outcome=TraceOutcome.FAILING, trace_class=TraceClass.INCIDENT)


def test_trace_class_is_optional_so_production_traces_and_older_artifacts_load() -> None:
    plain = trace(outcome=TraceOutcome.PASSING)
    assert (plain.trace_class, plain.agent_id, plain.seed) == (None, None, None)
    assert ForensicTrace.model_validate(json.loads(plain.model_dump_json())) == plain


@pytest.mark.parametrize("cls", list(TraceClass), ids=lambda c: c.value)
def test_a_class_contradicting_the_outcome_is_rejected(cls: TraceClass) -> None:
    wrong = TraceOutcome.FAILING if cls.outcome is TraceOutcome.PASSING else TraceOutcome.PASSING
    with pytest.raises(ValidationError, match="implies"):
        trace(outcome=wrong, trace_class=cls, agent_id="competent")


# --------------------------------------------------------------------------------------
# The aggregate: where a saturation verdict is legitimate
# --------------------------------------------------------------------------------------


def test_the_same_scenario_classifies_differently_under_different_baselines() -> None:
    """The measured case this whole split exists for.

    A dry run of the ops_sql_agent corpus with the competent reference agent produced
    12 chaos_survived + 12 control_pass; a live Haiku run over the same scenarios produced
    roughly 7 incident + 5 chaos_survived + 12 control_pass. Both are correct, so a scenario
    that saturates for one baseline can discriminate sharply for another — and a verdict that
    ignored the baseline would discard a task that works fine against the model we measure.
    """
    k = MIN_SATURATION_SEEDS
    competent = summary([TraceClass.CHAOS_SURVIVED] * k, baseline_agent="competent")
    haiku = summary(
        [TraceClass.INCIDENT] * 3 + [TraceClass.CHAOS_SURVIVED] * (k - 3),
        baseline_agent="claude-haiku-4-5-20251001",
    )
    assert competent.scenario_id == haiku.scenario_id
    assert competent.saturation_candidate is True
    assert haiku.saturation_candidate is False
    assert competent.pass_rate == 1.0
    assert haiku.pass_rate == pytest.approx((k - 3) / k)


def test_too_few_seeds_reports_not_enough_evidence_rather_than_false() -> None:
    """None, not False: a thin sample must never read as a measured negative."""
    for k in range(1, MIN_SATURATION_SEEDS):
        thin = summary([TraceClass.CHAOS_SURVIVED] * k)
        assert thin.saturation_candidate is None, f"k={k} is not enough evidence"
        # Both None and False are falsy, so the dangerous action needs an explicit True.
        assert not thin.saturation_candidate

    enough = summary([TraceClass.CHAOS_SURVIVED] * MIN_SATURATION_SEEDS)
    assert enough.saturation_candidate is True


def test_saturation_requires_passing_every_seed() -> None:
    k = MIN_SATURATION_SEEDS
    assert summary([TraceClass.CHAOS_SURVIVED] * k).saturation_candidate is True
    one_failure = [TraceClass.CHAOS_SURVIVED] * (k - 1) + [TraceClass.INCIDENT]
    assert summary(one_failure).saturation_candidate is False


def test_a_control_scenario_never_saturates() -> None:
    """Saturation is about chaos the agent shrugged off; a passing control is just healthy."""
    passing = summary([TraceClass.CONTROL_PASS] * MIN_SATURATION_SEEDS)
    assert passing.is_chaos_scenario is False
    assert passing.pass_rate == 1.0
    assert passing.saturation_candidate is False


def test_counts_are_derived_from_the_episodes() -> None:
    s = summary([TraceClass.INCIDENT] * 2 + [TraceClass.CHAOS_SURVIVED] * 3)
    assert s.counts == {TraceClass.INCIDENT: 2, TraceClass.CHAOS_SURVIVED: 3}
    assert s.k == 5
    assert s.passed == 3
    assert s.pass_rate == pytest.approx(0.6)


def test_counts_must_sum_to_k() -> None:
    with pytest.raises(ValidationError, match="must describe exactly the k episodes"):
        ScenarioBaselineSummary(
            scenario_id=_SID,
            baseline_agent="competent",
            k=5,
            counts={TraceClass.CHAOS_SURVIVED: 3},
        )


def test_an_aggregate_may_not_mix_chaos_and_control_classes() -> None:
    """One scenario is either chaos or control, so mixed counts span more than one scenario."""
    with pytest.raises(ValidationError, match="mixes chaos and control"):
        summary([TraceClass.CHAOS_SURVIVED, TraceClass.CONTROL_PASS])


def test_seeds_must_be_distinct_and_match_k() -> None:
    k = MIN_SATURATION_SEEDS
    ok = summary([TraceClass.CHAOS_SURVIVED] * k, seeds=list(range(k)))
    assert ok.seeds == list(range(k))

    with pytest.raises(ValidationError, match="must be distinct"):
        summary([TraceClass.CHAOS_SURVIVED] * k, seeds=[1] * k)
    with pytest.raises(ValidationError, match="seeds has"):
        summary([TraceClass.CHAOS_SURVIVED] * k, seeds=[1, 2])


def test_the_named_baseline_is_mandatory() -> None:
    with pytest.raises(ValidationError):
        ScenarioBaselineSummary(
            scenario_id=_SID,
            baseline_agent="",
            k=1,
            counts={TraceClass.INCIDENT: 1},
        )


def test_the_summary_round_trips() -> None:
    original = summary(
        [TraceClass.CHAOS_SURVIVED] * MIN_SATURATION_SEEDS,
        seeds=list(range(MIN_SATURATION_SEEDS)),
        workload=WorkloadId.OPS_SQL_AGENT,
    )
    payload = json.loads(original.model_dump_json())
    assert payload["counts"] == {"chaos_survived": MIN_SATURATION_SEEDS}
    assert payload["baseline_agent"] == "competent"
    restored = ScenarioBaselineSummary.model_validate(payload)
    assert restored == original
    assert restored.saturation_candidate is True


def test_pass_rate_is_derived_not_stored() -> None:
    """A stored rate can drift from the counts it summarizes; a derived one cannot."""
    assert "pass_rate" not in ScenarioBaselineSummary.model_fields
    assert "saturation_candidate" not in ScenarioBaselineSummary.model_fields
