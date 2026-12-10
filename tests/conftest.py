"""Shared fixtures: minimal-but-valid instances of the contract models."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from nl2vf.contracts import (
    ForensicTrace,
    IncidentBundle,
    SpanKind,
    SpanNode,
    TokenUsage,
    TraceOutcome,
    WorkloadId,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


def _span_tree(*, failing: bool) -> SpanNode:
    """A small WORKFLOW -> AGENT -> (LLM, TOOL, RETRIEVER) tree."""
    tool_span = SpanNode(
        span_id="s3",
        parent_span_id="s2",
        kind=SpanKind.TOOL,
        name="get_order",
        filepath="workloads/ops_sql_agent/tools.py",
        lineno=42,
        inputs={"order_id": "ORD-100482", "include_refunds": True},
        outputs=({} if failing else {"status": "delivered", "total_cents": 4999, "refunds": []}),
        error=(
            {"type": "HTTPError", "message": "429 rate_limited", "http_status": 429}
            if failing
            else None
        ),
        latency_ms=812.5,
    )
    retriever_span = SpanNode(
        span_id="s4",
        parent_span_id="s2",
        kind=SpanKind.RETRIEVER,
        name="policy_search",
        inputs={"query": "refund window physical US"},
        outputs={"hits": [] if failing else [{"policy_id": "POL-US-PHYS-30"}]},
        latency_ms=31.0,
    )
    llm_span = SpanNode(
        span_id="s5",
        parent_span_id="s2",
        kind=SpanKind.LLM,
        name="chat.completions",
        inputs={"messages": [{"role": "user", "content": "refund my order"}]},
        outputs={"content": "I could not find that order." if failing else "Refunded in full."},
        tokens=TokenUsage(prompt_tokens=820, completion_tokens=64),
        latency_ms=1450.0,
    )
    agent_span = SpanNode(
        span_id="s2",
        parent_span_id="s1",
        kind=SpanKind.AGENT,
        name="refund_agent",
        children=[tool_span, retriever_span, llm_span],
    )
    return SpanNode(
        span_id="s1",
        kind=SpanKind.WORKFLOW,
        name="handle_refund_request",
        children=[agent_span],
        attributes={"harness_version": 1},
    )


def make_trace(trace_id: str, *, failing: bool = True) -> ForensicTrace:
    return ForensicTrace(
        trace_id=trace_id,
        workflow_name="handle_refund_request",
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.FAILING if failing else TraceOutcome.PASSING,
        root_span=_span_tree(failing=failing),
        started_at=datetime(2026, 11, 2, 9, 15, tzinfo=UTC),
        ended_at=datetime(2026, 11, 2, 9, 15, 4, tzinfo=UTC),
        fired_detection_ids=["DET-transient-misreport"] if failing else [],
        neatlogs_url=f"https://app.neatlogs.com/traces/{trace_id}",
    )


@pytest.fixture
def failing_trace() -> ForensicTrace:
    return make_trace("tr-fail-001", failing=True)


@pytest.fixture
def control_trace() -> ForensicTrace:
    return make_trace("tr-pass-001", failing=False)


@pytest.fixture
def incident_bundle(failing_trace: ForensicTrace, control_trace: ForensicTrace) -> IncidentBundle:
    return IncidentBundle(
        incident_id="INC-0001",
        title="Agent reports missing order after a single 429",
        brief=(
            "The refund agent treats a transient HTTP 429 from get_order as a missing order and "
            "tells the customer no such order exists, instead of retrying."
        ),
        workflow_name="handle_refund_request",
        workload=WorkloadId.OPS_SQL_AGENT,
        failing_traces=[failing_trace],
        control_traces=[control_trace],
        created_at=datetime(2026, 11, 2, 10, 0, tzinfo=UTC),
    )
