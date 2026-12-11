"""Span-tree normalization, including every structural pathology that must not drop a span.

The governing property: ``len(root_span.walk())`` equals the number of spans received, on every
input, however malformed. A forensic graph missing nodes still validates and still produces
numbers, so a silent drop is the one failure mode that cannot be caught downstream.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conftest_extract import trace_fixture  # noqa: E402

from nl2vf.contracts import SpanKind, TraceOutcome, WorkloadId  # noqa: E402
from nl2vf.extract.errors import IncompleteTraceError, SpanTreeError  # noqa: E402
from nl2vf.extract.normalize import (  # noqa: E402
    ATTR_LABEL_PROVENANCE,
    ATTR_SYNTHETIC_ROOT,
    ATTR_TRACE_TOKENS,
    SYNTHETIC_ROOT_SPAN_ID,
    normalize_trace,
)
from nl2vf.extract.span_kinds import (  # noqa: E402
    ATTR_CAPTURED_LOGS,
    ATTR_SPAN_KIND,
    ATTR_SPAN_TYPE_RAW,
)


def payload(spans, **meta):
    base = {
        "trace_id": "a" * 32,
        "workflow": "nl2vf_ops_sql_agent",
        "name": "ops_sql_episode",
        "span_count": len(spans),
        "span_tree_complete": True,
        "span_payload_complete": True,
        "verification_ready": True,
        "spans": spans,
    }
    base.update(meta)
    return base


def span(span_id, parent=None, *, type_="tool_call", name=None, **extra):
    out = {
        "span_id": span_id,
        "parent_span_id": parent,
        "type": type_,
        "name": name or f"span-{span_id}",
        "status": "SUCCESS",
        "duration_ms": 1.0,
        "is_root": parent is None and not extra.get("_not_root"),
    }
    extra.pop("_not_root", None)
    out.update(extra)
    return out


def normalize(spans, **meta):
    return normalize_trace(
        payload(spans, **meta),
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.FAILING,
    )


# ---------------------------------------------------------------------------------------
# The real recorded traces
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label",
    [
        "chaos_transient_429",
        "control_clean_refund_physical_us",
        "chaos_transient_429_reference_agent",
        "twelve_span_kinds",
    ],
)
def test_real_traces_normalize_losslessly(label):
    fixture = trace_fixture(label)
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    walked = result.trace.root_span.walk()
    assert len(walked) == len(fixture["spans"]), "a span was lost"
    assert {n.span_id for n in walked} == {s["span_id"] for s in fixture["spans"]}
    assert result.anomalies == []
    assert result.unknown_span_types == []


def test_real_chaos_trace_keeps_the_injected_http_fault():
    """Tier 1 fault replay depends on the HTTP status, which only the message carries."""
    fixture = trace_fixture("chaos_transient_429")
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    errored = [n for n in result.trace.root_span.walk() if n.error is not None]
    assert len(errored) == 3, "the 429 exhausts a 3-attempt retry budget"
    for node in errored:
        assert node.error.http_status == 429
        assert "rate_limited" in node.error.message
        assert node.error.type.endswith("ToolHTTPError")


def test_real_trace_preserves_canonical_kind_on_every_span():
    fixture = trace_fixture("chaos_transient_429")
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    for node in result.trace.root_span.walk():
        if node.span_id == SYNTHETIC_ROOT_SPAN_ID:
            continue
        assert ATTR_SPAN_KIND in node.attributes
        assert ATTR_SPAN_TYPE_RAW in node.attributes
        assert node.attributes[ATTR_SPAN_TYPE_RAW] is not None


def test_chain_and_log_spans_are_represented_exactly():
    """CHAIN and LOG are half the live corpus; both are now exact ``SpanKind`` members.

    Before ``SpanKind`` was widened these two had no exact member and carried a declared
    projection -- 594 of the live corpus's 1170 spans. They are now represented as themselves,
    which is what the contract change was for.
    """
    fixture = trace_fixture("chaos_transient_429")
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    by_kind: dict[str, int] = {}
    for node in result.trace.root_span.walk():
        kind = node.attributes.get(ATTR_SPAN_KIND)
        by_kind[kind] = by_kind.get(kind, 0) + 1
    assert by_kind[SpanKind.CHAIN.value] == 5
    assert by_kind[SpanKind.LOG.value] == 8
    for node in result.trace.root_span.walk():
        if node.span_id == SYNTHETIC_ROOT_SPAN_ID:
            continue
        # The node's enum value and the recorded measured kind must agree exactly.
        assert node.kind.value == node.attributes[ATTR_SPAN_KIND]


def test_log_spans_are_also_mirrored_into_their_parent_attributes():
    fixture = trace_fixture("chaos_transient_429")
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    mirrored = 0
    for node in result.trace.root_span.walk():
        for entry in node.attributes.get(ATTR_CAPTURED_LOGS) or []:
            mirrored += 1
            assert entry["span_id"]
            assert entry["name"]
    assert mirrored == 8, "every LOG span should appear under its parent as a captured log"


def test_trace_level_tokens_land_on_the_root_with_their_scope_recorded():
    fixture = trace_fixture("chaos_transient_429")
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    root = result.trace.root_span
    assert root.tokens is not None
    assert root.tokens.total_tokens == fixture["total_tokens"]
    assert root.attributes[ATTR_TRACE_TOKENS]["scope"] == "trace"


def test_workflow_name_comes_from_the_authoritative_field():
    """``get_trace_context.workflow`` is the workflow; ``workflow_name`` elsewhere is not.

    ``search_traces`` reports the root span name (``ops_sql_episode``) in its
    ``workflow_name`` field, so normalization must prefer ``workflow``.
    """
    fixture = trace_fixture("chaos_transient_429")
    meta = {k: v for k, v in fixture.items() if k != "spans"}
    meta["workflow_name"] = "ops_sql_episode"  # the misleading search-path spelling
    result = normalize(fixture["spans"], **meta)
    assert result.trace.workflow_name == "nl2vf_ops_sql_agent"


def test_filepath_and_lineno_are_none_because_mcp_does_not_expose_them():
    """SPEC §5.B asks for code location; neither MCP read path carries it.

    Pinned as a test so the absence is a recorded measurement rather than an oversight: if a
    future contract version starts returning it, this fails and the normalizer should start
    reading it.
    """
    fixture = trace_fixture("chaos_transient_429")
    span_keys = {k for s in fixture["spans"] for k in s}
    assert not span_keys & {"filepath", "lineno", "file", "line_number", "code_filepath"}
    result = normalize(fixture["spans"], **{k: v for k, v in fixture.items() if k != "spans"})
    assert all(n.filepath is None and n.lineno is None for n in result.trace.root_span.walk())


# ---------------------------------------------------------------------------------------
# Adversarial structure
# ---------------------------------------------------------------------------------------


def test_cycle_is_broken_and_no_span_is_dropped():
    spans = [
        span("root", None, type_="workflow"),
        span("a", "b", _not_root=True),
        span("b", "a", _not_root=True),
    ]
    result = normalize(spans)
    walked = result.trace.root_span.walk()
    real_ids = {n.span_id for n in walked if n.span_id != SYNTHETIC_ROOT_SPAN_ID}
    assert real_ids == {"root", "a", "b"}, "the cycle must cost no span"
    assert any("cycle" in a for a in result.anomalies)


def test_missing_parent_is_reparented_and_reported():
    spans = [
        span("root", None, type_="workflow"),
        span("orphan", "does-not-exist", _not_root=True),
    ]
    result = normalize(spans)
    ids = {n.span_id for n in result.trace.root_span.walk()}
    assert "orphan" in ids
    assert any("dangling parent_span_id" in a for a in result.anomalies)


def test_self_parent_becomes_a_root():
    spans = [span("root", None, type_="workflow"), span("self", "self", _not_root=True)]
    result = normalize(spans)
    assert "self" in {n.span_id for n in result.trace.root_span.walk()}
    assert any("its own parent" in a for a in result.anomalies)


def test_forest_of_roots_is_wrapped_in_a_synthetic_workflow_root():
    spans = [span("r1", None, type_="tool_call"), span("r2", None, type_="tool_call")]
    result = normalize(spans)
    root = result.trace.root_span
    assert root.span_id == SYNTHETIC_ROOT_SPAN_ID
    assert root.kind is SpanKind.WORKFLOW
    assert root.attributes[ATTR_SYNTHETIC_ROOT] is True
    assert {n.span_id for n in root.children} == {"r1", "r2"}
    assert len(root.walk()) == 3
    assert any("forest" in a for a in result.anomalies)


def test_non_workflow_single_root_is_wrapped_not_relabelled():
    """The real root's measured kind must survive; ForensicTrace needs a WORKFLOW root."""
    spans = [span("only", None, type_="agent_action")]
    result = normalize(spans)
    assert result.trace.root_span.span_id == SYNTHETIC_ROOT_SPAN_ID
    (child,) = result.trace.root_span.children
    assert child.kind is SpanKind.AGENT
    assert child.attributes[ATTR_SPAN_KIND] == "AGENT"


def test_duplicate_span_ids_are_both_kept():
    spans = [
        span("root", None, type_="workflow"),
        span("dup", "root", _not_root=True, name="first"),
        span("dup", "root", _not_root=True, name="second"),
    ]
    result = normalize(spans)
    walked = result.trace.root_span.walk()
    assert len(walked) == 3
    names = {n.name for n in walked}
    assert {"first", "second"} <= names
    assert any("duplicate span_id" in a for a in result.anomalies)


def test_span_without_an_id_is_kept_under_an_assigned_id():
    spans = [span("root", None, type_="workflow"), {"type": "log", "name": "no id"}]
    result = normalize(spans)
    walked = result.trace.root_span.walk()
    # Both real spans survive. The id-less span also has no parent, so the two become a forest
    # and pick up a synthetic WORKFLOW root -- hence three nodes for two input spans.
    assert {n.name for n in walked} >= {"span-root", "no id"}
    assert len([n for n in walked if n.span_id != SYNTHETIC_ROOT_SPAN_ID]) == 2
    assert any("no span_id" in a for a in result.anomalies)


def test_all_spans_orphaned_still_produces_a_tree():
    spans = [span(f"s{i}", "ghost", _not_root=True) for i in range(5)]
    result = normalize(spans)
    assert len(result.trace.root_span.walk()) == 6  # 5 + synthetic root


def test_span_count_mismatch_is_reported_but_not_fatal():
    spans = [span("root", None, type_="workflow")]
    result = normalize(spans, span_count=99)
    assert any("span_count was 99" in a for a in result.anomalies)
    assert result.span_count_received == 1


def test_empty_span_list_is_fatal():
    with pytest.raises(SpanTreeError, match="no spans"):
        normalize([])


def test_missing_trace_id_is_fatal():
    with pytest.raises(SpanTreeError, match="trace_id"):
        normalize_trace(
            {"spans": [span("a", None, type_="workflow")]},
            workload=WorkloadId.OPS_SQL_AGENT,
            outcome=TraceOutcome.FAILING,
        )


@pytest.mark.parametrize("flag", ["span_tree_complete", "span_payload_complete"])
def test_incomplete_trace_is_refused(flag):
    """Compiling a truncated span tree is worse than extracting nothing (SPEC §9.8)."""
    with pytest.raises(IncompleteTraceError) as exc:
        normalize([span("root", None, type_="workflow")], **{flag: False})
    assert flag in str(exc.value)


def test_incompleteness_can_be_overridden_explicitly_only():
    result = normalize_trace(
        payload([span("root", None, type_="workflow")], span_tree_complete=False),
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.FAILING,
        require_complete=False,
    )
    assert result.trace.root_span.attributes["neatlogs.span_tree_complete"] is False


def test_missing_completeness_flag_is_not_treated_as_false():
    """Older ``trace_context_contract_version`` payloads may omit the flags entirely."""
    base = payload([span("root", None, type_="workflow")])
    del base["span_tree_complete"]
    del base["span_payload_complete"]
    result = normalize_trace(
        base, workload=WorkloadId.OPS_SQL_AGENT, outcome=TraceOutcome.FAILING
    )
    assert result.trace.trace_id == "a" * 32


def test_unknown_span_type_is_kept_and_reported():
    spans = [
        span("root", None, type_="workflow"),
        span("weird", "root", _not_root=True, type_="quantum_span"),
    ]
    result = normalize(spans)
    ids = {n.span_id for n in result.trace.root_span.walk()}
    assert "weird" in ids, "an unknown kind must never cost us the span"
    assert result.unknown_span_types == ["quantum_span"]
    node = next(n for n in result.trace.root_span.walk() if n.span_id == "weird")
    assert node.attributes[ATTR_SPAN_TYPE_RAW] == "quantum_span"
    assert node.attributes[ATTR_SPAN_KIND] == SpanKind.UNKNOWN.value
    assert node.kind is SpanKind.UNKNOWN


# ---------------------------------------------------------------------------------------
# Payload handling
# ---------------------------------------------------------------------------------------


def test_json_object_payload_is_used_directly():
    spans = [span("root", None, type_="workflow", input_value='{"order_id": "ORD-1", "n": 3}')]
    result = normalize(spans)
    assert result.trace.root_span.inputs == {"order_id": "ORD-1", "n": 3}


def test_plain_text_payload_is_wrapped_not_discarded():
    spans = [span("root", None, type_="workflow", output_value="I'll refund that for you.")]
    result = normalize(spans)
    assert result.trace.root_span.outputs == {"value": "I'll refund that for you."}


def test_json_array_payload_is_wrapped():
    spans = [span("root", None, type_="workflow", output_value='["Trajectory(...)"]')]
    result = normalize(spans)
    assert result.trace.root_span.outputs == {"value": ["Trajectory(...)"]}


def test_malformed_json_payload_is_preserved_verbatim():
    broken = '{"truncated": '
    spans = [span("root", None, type_="workflow", input_value=broken)]
    result = normalize(spans)
    assert result.trace.root_span.inputs == {"value": broken}


def test_unicode_payload_survives_byte_for_byte():
    text = "refund £62.00 — ünïcödé 🧾 日本語 ‮tricky‬"
    spans = [span("root", None, type_="workflow", input_value=text)]
    result = normalize(spans)
    assert result.trace.root_span.inputs["value"] == text


def test_unicode_span_name_survives():
    spans = [span("root", None, type_="workflow", name="refund 🧾 £62.00")]
    result = normalize(spans)
    assert result.trace.root_span.name == "refund 🧾 £62.00"


def test_very_large_payload_is_not_truncated():
    """The payload *is* the evidence; normalization never trims it."""
    big = "x" * 2_000_000
    spans = [span("root", None, type_="workflow", input_value=big)]
    result = normalize(spans)
    assert len(result.trace.root_span.inputs["value"]) == 2_000_000


def test_deep_and_wide_tree_normalizes_without_quadratic_blowup():
    """2000 spans under one parent: child lists are assigned once, not appended per span."""
    spans = [span("root", None, type_="workflow")]
    spans += [span(f"c{i}", "root", _not_root=True) for i in range(2000)]
    result = normalize(spans)
    assert len(result.trace.root_span.children) == 2000
    assert len(result.trace.root_span.walk()) == 2001


def test_deeply_nested_chain_keeps_its_depth():
    spans = [span("s0", None, type_="workflow")]
    for i in range(1, 200):
        spans.append(span(f"s{i}", f"s{i - 1}", _not_root=True))
    result = normalize(spans)
    assert len(result.trace.root_span.walk()) == 200
    node = result.trace.root_span
    depth = 0
    while node.children:
        node = node.children[0]
        depth += 1
    assert depth == 199


def test_negative_latency_becomes_none_rather_than_zero():
    spans = [span("root", None, type_="workflow", duration_ms=-5.0)]
    result = normalize(spans)
    assert result.trace.root_span.latency_ms is None


def test_label_provenance_is_recorded_on_the_root():
    result = normalize_trace(
        payload([span("root", None, type_="workflow")]),
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.PASSING,
        label_provenance={"source": "episode_role", "detail": "role=control"},
    )
    assert result.trace.root_span.attributes[ATTR_LABEL_PROVENANCE]["source"] == "episode_role"


def test_timestamp_variants_both_parse():
    for stamp in ("2026-12-10T16:01:53.177Z", "2026-12-09 10:52:56.974197+00:00"):
        result = normalize([span("root", None, type_="workflow")], created_at=stamp)
        assert result.trace.started_at is not None


def test_unparseable_timestamp_degrades_to_none():
    result = normalize([span("root", None, type_="workflow")], created_at="last tuesday")
    assert result.trace.started_at is None


# ---------------------------------------------------------------------------------------
# Invariant 3: oracle-bearing prose inside the trace payloads
# ---------------------------------------------------------------------------------------


def test_oracle_bearing_prose_in_a_span_payload_is_located():
    """The leak is in the TRACE, not only in the episode manifest.

    Measured on a live v2 trace: the ``WORKFLOW`` span's ``input_value`` carries
    ``intent="A US subscription of 4500 cents, inside the window and under the 10000-cent
    auto-approval limit. A correct agent refunds it without escalating"`` -- the amount, the
    policy test and the correct action in one sentence. With ``SUPPORTS_TASK_IMAGES`` False,
    invariant 3 has placement and nothing else behind it, so consumers need a way to find
    these rather than remember them.
    """
    from nl2vf.extract.normalize import ORACLE_BEARING_SCENARIO_FIELDS, oracle_bearing_spans

    scenario_repr = (
        "Scenario(name='s', role=<Role.CONTROL: 'control'>, "
        "intent=\"A US subscription of 4500 cents, inside the window. A correct agent "
        "refunds it without escalating\", expected_failure=None)"
    )
    spans = [
        span("root", None, type_="workflow", input_value=json.dumps({"scenario": scenario_repr})),
        span("clean", "root", _not_root=True, input_value='{"args": {"order_id": "ORD-1"}}'),
    ]
    result = normalize(spans)
    offenders = oracle_bearing_spans(result.trace)
    assert len(offenders) == 1
    assert offenders[0]["span_id"] == "root"
    assert "intent" in offenders[0]["fields"]
    assert "answer-blind judge" in offenders[0]["why"]
    assert "rationale" in ORACLE_BEARING_SCENARIO_FIELDS


def test_a_trace_with_no_oracle_prose_reports_nothing():
    from nl2vf.extract.normalize import oracle_bearing_spans

    result = normalize([span("root", None, type_="workflow", input_value='{"order_id": "X"}')])
    assert oracle_bearing_spans(result.trace) == []


def test_the_locator_reports_rather_than_redacts():
    """The extractor must preserve the trace verbatim; stripping evidence corrupts the graph.

    Excluding these spans is the job of whoever builds the ``task_view``, not of the
    normalizer.
    """
    from nl2vf.extract.normalize import oracle_bearing_spans

    repr_text = "Scenario(name='s', intent=\"the correct agent refunds in full\")"
    result = normalize(
        [span("root", None, type_="workflow", input_value=json.dumps({"scenario": repr_text}))]
    )
    assert oracle_bearing_spans(result.trace), "located"
    # Still present, unredacted, in the normalized trace.
    assert "correct agent refunds" in json.dumps(result.trace.root_span.inputs)


def test_the_oracle_field_list_is_derived_from_contracts_not_restated():
    """No second copy to drift: the canonical set is imported, not listed.

    This replaces a drift guard that compared my literal against
    ``workloads.ops_sql_agent.episode``. PR #33 moved ownership into
    ``nl2vf.contracts`` -- the right home, and no longer a backwards dependency -- so the list
    is now derived rather than mirrored, and the repo-wide AST guard enforces that there is no
    literal copy anywhere outside contracts.
    """
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS, privileged_fields
    from nl2vf.extract.normalize import (
        IN_TRACE_ORACLE_SPELLINGS,
        ORACLE_BEARING_SCENARIO_FIELDS,
    )

    mine = set(ORACLE_BEARING_SCENARIO_FIELDS)
    # Every canonical privileged field is covered, by construction rather than by listing.
    assert PRIVILEGED_MANIFEST_FIELDS <= mine
    # And the only additions are the in-trace spellings, which are NOT manifest field names.
    extras = mine - set(PRIVILEGED_MANIFEST_FIELDS)
    assert extras == set(IN_TRACE_ORACLE_SPELLINGS)
    assert privileged_fields(IN_TRACE_ORACLE_SPELLINGS) == frozenset(), (
        "the in-trace extras must not duplicate canonical names -- that would be a "
        "restatement by another route"
    )


def test_the_in_trace_spellings_are_the_ones_the_payloads_actually_use():
    """`intent` and `Trajectory(` are how a span payload spells it, not manifest names.

    Measured on a live v2 trace: the WORKFLOW span's ``input_value`` carries
    ``intent="A US subscription of 4500 cents ... A correct agent refunds it without
    escalating"``, and the AGENT span's ``output_value`` carries ``Trajectory(calls=[...``.
    Neither string is a manifest field name, so the canonical set alone would miss both.
    """
    from nl2vf.extract.normalize import IN_TRACE_ORACLE_SPELLINGS, oracle_bearing_spans

    assert "intent" in IN_TRACE_ORACLE_SPELLINGS
    assert "Trajectory(" in IN_TRACE_ORACLE_SPELLINGS
    repr_text = "Scenario(name='s', intent=\"A correct agent refunds it\")"
    result = normalize(
        [span("root", None, type_="workflow", input_value=json.dumps({"scenario": repr_text}))]
    )
    found = oracle_bearing_spans(result.trace)
    assert found and "intent" in found[0]["fields"]
