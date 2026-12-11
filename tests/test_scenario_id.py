"""Scenario-id derivation tests (SPEC.md §5 Subsystem E, Gate 6).

Three properties, and the third is the one that makes Gate 6 work at all:

1. The key is **stable** — the same scenario derives the same id in any process.
2. The key is **opaque** — it carries no semantics a solver could read, and every readable
   shortcut (a scenario name, `workflow_name`, an `episode_id_for()` string) is rejected
   loudly rather than quietly accepted.
3. There is **exactly one derivation**, used by the episode record and the aggregate alike.
   If each side derived its own, the join would silently yield nothing — the same hole
   relocated and made invisible, which is worse than an unformed aggregate because an
   unformed aggregate is visible.
"""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from nl2vf.contracts import (
    SCENARIO_ID_BODY_CHARS,
    SCENARIO_ID_CHECK_CHARS,
    SCENARIO_ID_CHECK_FORMAT,
    SCENARIO_ID_DIGEST_CHARS,
    SCENARIO_ID_FORMAT,
    SCENARIO_ID_PATTERN,
    ForensicTrace,
    ScenarioBaselineSummary,
    SpanKind,
    SpanNode,
    TraceClass,
    TraceOutcome,
    WorkloadId,
    derive_scenario_id,
    scenario_id_violation,
)

NAME = "refund_window_boundary_day_31"
SID = derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=NAME)


def trace(**overrides: object) -> ForensicTrace:
    payload: dict[str, object] = {
        "trace_id": "tr-1",
        "workflow_name": "nl2vf_ops_sql_agent",
        "workload": WorkloadId.OPS_SQL_AGENT,
        "outcome": TraceOutcome.FAILING,
        "root_span": SpanNode(span_id="s1", kind=SpanKind.WORKFLOW, name="w"),
    }
    payload.update(overrides)
    return ForensicTrace.model_validate(payload)


# --------------------------------------------------------------------------------------
# Stable
# --------------------------------------------------------------------------------------


def test_the_same_scenario_derives_the_same_id() -> None:
    assert derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=NAME) == SID


def test_the_digest_matches_the_documented_canonicalization() -> None:
    """Pinned independently, from the docstrings rather than the code path.

    Both halves: 12 hex of identity over the format-tagged payload, then 4 hex of checksum
    over that identity under a *separate* domain tag. The separate tag is what stops a naive
    `sha256(name)` reproducing the checksum by accident.
    """
    identity_payload = f"{SCENARIO_ID_FORMAT}\nops_sql_agent\n{NAME}\n"
    body = hashlib.sha256(identity_payload.encode("utf-8")).hexdigest()[:SCENARIO_ID_BODY_CHARS]
    check_payload = f"{SCENARIO_ID_CHECK_FORMAT}\n{body}\n"
    check = hashlib.sha256(check_payload.encode("utf-8")).hexdigest()[:SCENARIO_ID_CHECK_CHARS]
    assert SID == f"scn_{body}{check}"
    assert len(SID) == len("scn_") + SCENARIO_ID_DIGEST_CHARS


def test_the_workload_namespaces_the_key() -> None:
    """Two workloads reusing a scenario name must not collide."""
    other = derive_scenario_id(workload=WorkloadId.ORGANIC_CODE_AGENT, scenario_name=NAME)
    assert other != SID
    assert scenario_id_violation(other) is None


def test_distinct_scenarios_get_distinct_keys() -> None:
    names = ["a", "b", "stale_policy", "stale_policy_2", NAME]
    ids = {derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=n) for n in names}
    assert len(ids) == len(names)


def test_the_name_is_stripped_not_rejected() -> None:
    assert derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=f"  {NAME} ") == SID


def test_an_empty_name_is_refused() -> None:
    """An empty name would give every scenario in a workload the same id."""
    for blank in ("", "   ", "\n"):
        with pytest.raises(ValueError, match="must be non-empty"):
            derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=blank)


def test_derive_is_keyword_only() -> None:
    with pytest.raises(TypeError):
        derive_scenario_id(WorkloadId.OPS_SQL_AGENT, NAME)  # type: ignore[misc]


# --------------------------------------------------------------------------------------
# Opaque
# --------------------------------------------------------------------------------------


def test_the_key_leaks_no_fragment_of_the_scenario_name() -> None:
    """`refund_window_boundary_day_31` as a key would tell a solver the answer."""
    for fragment in ("refund", "window", "boundary", "day", "31"):
        assert fragment not in SID
    assert SCENARIO_ID_PATTERN.match(SID)


@pytest.mark.parametrize(
    "shortcut",
    [
        "refund_window_boundary_day_31",
        "stale_policy_refund",
        "nl2vf_ops_sql_agent",
        "ops_sql_agent:stale_policy_refund:seed7",
        "scn_refund_window_x",
        "scn_ABCDEF0123456789",
        "scn_0123456789abcde",
        "scn_0123456789abcdef0",
        "0123456789abcdef",
        "",
    ],
    ids=[
        "descriptive-name",
        "another-name",
        "workflow_name",
        "episode_id_for-format",
        "prefixed-but-readable",
        "uppercase-hex",
        "too-short",
        "too-long",
        "no-prefix",
        "empty",
    ],
)
def test_every_readable_shortcut_is_rejected(shortcut: str) -> None:
    """The obvious shortcuts must fail loudly, not be quietly accepted."""
    assert scenario_id_violation(shortcut) is not None
    with pytest.raises(ValidationError):
        trace(scenario_id=shortcut)


def test_a_trailing_newline_is_rejected() -> None:
    """Python's `$` would have accepted this; the pattern is anchored \\A..\\Z."""
    assert scenario_id_violation(SID + "\n") is not None


def test_the_rejection_message_names_the_remedy_and_the_hazard() -> None:
    problem = scenario_id_violation("nl2vf_ops_sql_agent")
    assert problem is not None
    assert "derive_scenario_id" in problem
    assert "workflow_name" in problem, "the message should name the specific wrong join key"
    assert "every task to one aggregate" in problem


def test_a_non_string_is_rejected() -> None:
    assert scenario_id_violation(7) is not None


# --------------------------------------------------------------------------------------
# One derivation, both sides
# --------------------------------------------------------------------------------------


def test_the_episode_and_the_aggregate_join_on_the_same_key() -> None:
    """The property Gate 6 depends on: one derivation, used by producer and consumer."""
    episode = trace(
        outcome=TraceOutcome.FAILING,
        trace_class=TraceClass.INCIDENT,
        agent_id="claude-haiku-4-5-20251001",
        seed=7,
        scenario_id=SID,
    )
    summary = ScenarioBaselineSummary.from_classes(
        scenario_id=derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=NAME),
        baseline_agent="claude-haiku-4-5-20251001",
        classes=[TraceClass.INCIDENT] * 5,
    )
    assert episode.scenario_id == summary.scenario_id, "the Gate 6 join"


def test_the_aggregate_also_refuses_a_readable_key() -> None:
    """One side readable and the other a digest would make the join yield nothing."""
    with pytest.raises(ValidationError, match="derive_scenario_id"):
        ScenarioBaselineSummary.from_classes(
            scenario_id="stale_policy_refund",
            baseline_agent="competent",
            classes=[TraceClass.INCIDENT],
        )


# --------------------------------------------------------------------------------------
# Aggregatability is inspectable, so "inert" is visible
# --------------------------------------------------------------------------------------


def test_a_fully_attributed_episode_is_aggregatable() -> None:
    episode = trace(
        outcome=TraceOutcome.FAILING,
        trace_class=TraceClass.INCIDENT,
        agent_id="competent",
        seed=7,
        scenario_id=SID,
    )
    assert episode.is_aggregatable is True


@pytest.mark.parametrize("missing", ["scenario_id", "seed", "trace_class"], ids=lambda m: f"no-{m}")
def test_any_missing_attribution_makes_an_episode_unaggregatable(missing: str) -> None:
    """Gate 6 can then report *why* it is inert instead of silently producing nothing."""
    fields: dict[str, object] = {
        "outcome": TraceOutcome.FAILING,
        "trace_class": TraceClass.INCIDENT,
        "agent_id": "competent",
        "seed": 7,
        "scenario_id": SID,
    }
    del fields[missing]
    assert trace(**fields).is_aggregatable is False


def test_a_missing_agent_id_is_unreachable_rather_than_merely_unaggregatable() -> None:
    """Stronger than the cases above: this combination cannot be constructed at all.

    A `trace_class` is agent-relative, so the record refuses to exist without the agent it
    is relative to. So the "classified but unattributed" episode is not an episode Gate 6
    has to skip — it is one that never gets written.
    """
    with pytest.raises(ValidationError, match="requires agent_id"):
        trace(
            outcome=TraceOutcome.FAILING,
            trace_class=TraceClass.INCIDENT,
            seed=7,
            scenario_id=SID,
        )

    # Without a class there is nothing to attribute, so no agent is required — and the
    # episode is still correctly unaggregatable.
    unclassified = trace(outcome=TraceOutcome.FAILING, seed=7, scenario_id=SID)
    assert unclassified.agent_id is None
    assert unclassified.is_aggregatable is False


def test_a_production_trace_carries_none_of_it_and_still_validates() -> None:
    """Backward compatibility: an extracted production trace has no scenario provenance."""
    plain = trace(outcome=TraceOutcome.PASSING)
    assert plain.scenario_id is None
    assert plain.is_aggregatable is False
    assert ForensicTrace.model_validate(json.loads(plain.model_dump_json())) == plain


def test_the_episode_round_trips_with_its_scenario_id() -> None:
    original = trace(
        outcome=TraceOutcome.FAILING,
        trace_class=TraceClass.INCIDENT,
        agent_id="competent",
        seed=7,
        scenario_id=SID,
    )
    restored = ForensicTrace.model_validate_json(original.model_dump_json())
    assert restored == original
    assert json.loads(original.model_dump_json())["scenario_id"] == SID
