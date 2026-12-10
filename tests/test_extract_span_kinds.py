"""The span-kind table is the single highest-risk thing in Subsystem B.

A normalizer that mis-buckets ``tool_call`` against ``TOOL`` corrupts reward Layer 1 Detection
parity, and the symptom surfaces at Gate 2A as "our Detection rules disagree with production"
rather than as a normalizer bug. These tests pin the table against live-measured evidence and
pin the *property* that both MCP read paths agree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.contracts import SpanKind
from nl2vf.extract.span_kinds import (
    DECORATOR_ACCEPTED_KINDS,
    PROJECTION_RATIONALE,
    READ_PATH_SPELLING,
    SEARCH_PATH_SPELLING,
    SPAN_KIND_ROWS,
    UNKNOWN_FALLBACK_KIND,
    CanonicalSpanKind,
    contract_kind_for,
    resolve_span_kind,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mcp" / "span_kind_cross_path.json"

# Measured live on 2026-12-10 against https://ingest.neatlogs.com/mcp. The five renames are
# the whole reason this module exists; written out literally so a table edit that breaks one
# fails here rather than in a compiled taskset.
MEASURED_RENAMES = {
    CanonicalSpanKind.AGENT: "agent_action",
    CanonicalSpanKind.TOOL: "tool_call",
    CanonicalSpanKind.RERANKER: "re_ranker",
    CanonicalSpanKind.VECTOR_STORE: "vector",
    CanonicalSpanKind.MCP_TOOL: "mcp",
}

TWELVE_DECORATOR_KINDS = (
    "WORKFLOW",
    "AGENT",
    "CHAIN",
    "TOOL",
    "RETRIEVER",
    "RERANKER",
    "VECTOR_STORE",
    "EMBEDDING",
    "GUARDRAIL",
    "EVALUATOR",
    "MEMORY",
    "MCP_TOOL",
)


def test_decorator_accepted_set_is_exactly_the_measured_twelve():
    """``@neatlogs.span(kind=...)`` accepts 12 values; LLM, TASK and LOG are not among them."""
    assert tuple(k.value for k in DECORATOR_ACCEPTED_KINDS) == TWELVE_DECORATOR_KINDS
    for rejected in ("LLM", "TASK", "LOG"):
        kind = CanonicalSpanKind(rejected)
        assert kind not in DECORATOR_ACCEPTED_KINDS


def test_normalized_set_is_wider_than_the_authoring_set():
    """The normalizer must represent kinds the decorator rejects but the server emits.

    This is the authoring-vs-normalized distinction. ``LLM`` spans come from
    ``neatlogs.wrap`` auto-instrumentation and ``LOG`` spans from ``neatlogs.log()``; both
    arrive on real traces and neither can be authored with the decorator. A normalizer
    restricted to the authoring set would be unable to represent 622 of the live corpus's
    1170 spans.
    """
    normalized = {row.canonical for row in SPAN_KIND_ROWS}
    authoring = set(DECORATOR_ACCEPTED_KINDS)
    assert authoring < normalized
    assert normalized - authoring == {
        CanonicalSpanKind.LLM,
        CanonicalSpanKind.LOG,
        CanonicalSpanKind.TASK,
    }


def test_five_kinds_are_renamed_on_the_read_path():
    for kind, expected in MEASURED_RENAMES.items():
        assert READ_PATH_SPELLING[kind] == expected
        row = next(r for r in SPAN_KIND_ROWS if r.canonical is kind)
        assert row.renamed_on_read_path


def test_exactly_those_five_are_renamed():
    """Nothing else may be marked renamed, or a case fold would look adequate for the rest."""
    renamed = {r.canonical for r in SPAN_KIND_ROWS if r.renamed_on_read_path}
    assert renamed == set(MEASURED_RENAMES)


def test_search_path_spelling_is_the_canonical_uppercase_name():
    for row in SPAN_KIND_ROWS:
        assert row.search_path == row.canonical.value


@pytest.mark.parametrize("kind", list(CanonicalSpanKind))
def test_round_trip_both_read_paths_to_the_same_canonical_kind(kind: CanonicalSpanKind):
    """The property that actually matters: both MCP paths must agree.

    ``search_traces`` returns ``TOOL`` and ``get_trace_context`` returns ``tool_call`` for the
    *same span*. If these resolved differently, one trace fetched two ways would produce two
    different span trees.
    """
    read = resolve_span_kind(READ_PATH_SPELLING[kind])
    search = resolve_span_kind(SEARCH_PATH_SPELLING[kind])
    assert read.canonical is kind
    assert search.canonical is kind
    assert read.canonical is search.canonical
    assert read.contract_kind is search.contract_kind
    assert read.contract_kind_exact is search.contract_kind_exact
    # A renamed kind's read spelling exists in no other column, so it must resolve *through*
    # the read-path column. For the rest the spelling is shared with the canonical column
    # (``workflow`` vs ``WORKFLOW`` casefold identically), which is why the index is keyed
    # case-insensitively over real spellings rather than deriving names by transformation.
    if kind in MEASURED_RENAMES:
        assert read.source == "read_path"
    else:
        assert read.source in {"canonical", "read_path", "search_path"}


def test_case_folding_alone_would_mis_bucket():
    """Documents, as an executable fact, why the table cannot be replaced by a case fold.

    If this test ever starts failing it means the renames went away and the table could be
    simplified -- which is worth knowing deliberately rather than assuming.
    """
    for kind, read_spelling in MEASURED_RENAMES.items():
        assert read_spelling.upper() != kind.value
        assert kind.value.lower() != read_spelling


def test_cross_path_fixture_matches_the_table():
    """Replay the recorded live capture: one span id, both read paths, 12 kinds."""
    captured = json.loads(FIXTURE.read_text(encoding="utf-8"))
    spans = captured["spans"]
    assert len(spans) == 12, "the capture should carry one span per decorator-accepted kind"
    for span in spans:
        read = resolve_span_kind(span["read_type"])
        search = resolve_span_kind(span["search_type"])
        assert read.canonical is not None, f"unknown read spelling {span['read_type']!r}"
        assert read.canonical is search.canonical, (
            f"span {span['span_id']} ({span['name']}) resolves to {read.canonical} via "
            f"get_trace_context but {search.canonical} via search_traces"
        )
    # And every decorator-accepted kind really is covered by the capture.
    assert {resolve_span_kind(s["search_type"]).canonical for s in spans} == set(
        DECORATOR_ACCEPTED_KINDS
    )


def test_unknown_spelling_is_reported_not_guessed():
    """An unrecognized type must not be transformed into a plausible canonical kind."""
    resolution = resolve_span_kind("some_future_kind")
    assert resolution.canonical is None
    assert resolution.source == "unknown"
    assert resolution.raw == "some_future_kind"
    assert resolution.contract_kind is UNKNOWN_FALLBACK_KIND
    assert resolution.contract_kind_exact is False


def test_unknown_fallback_is_not_a_detection_targeted_bucket():
    """The fallback must not be TOOL or LLM, which real Detections target.

    This project's Detections target ``span_types: ["LLM"]`` and tool span types. Routing an
    unknown kind into either would let an unrecognized span silently change a Layer 1 label.
    """
    assert UNKNOWN_FALLBACK_KIND not in (SpanKind.TOOL, SpanKind.LLM, SpanKind.RETRIEVER)


def test_missing_type_is_distinguished_from_unknown_type():
    resolution = resolve_span_kind(None)
    assert resolution.source == "missing"
    assert resolution.raw is None


def test_whitespace_and_case_variants_resolve():
    for spelling in (" tool_call ", "TOOL_CALL", "Tool_Call", "tool", "TOOL"):
        assert resolve_span_kind(spelling).canonical in (
            CanonicalSpanKind.TOOL,
        ), spelling


def test_every_row_has_a_projection_rationale():
    """A projection without a stated reason is a guess somebody will later 'fix'."""
    for row in SPAN_KIND_ROWS:
        assert row.canonical in PROJECTION_RATIONALE
        assert PROJECTION_RATIONALE[row.canonical].strip()


def test_exact_projections_are_exactly_the_contract_members():
    """``contract_kind_exact`` must be true iff the canonical name *is* a ``SpanKind`` member."""
    for row in SPAN_KIND_ROWS:
        is_member = row.canonical.value in {k.value for k in SpanKind}
        assert row.contract_kind_exact is is_member, row.canonical
        if is_member:
            assert row.contract_kind.value == row.canonical.value


def test_contract_spankind_cannot_represent_nine_receivable_kinds():
    """**Reported contract gap** (SPEC.md §9.20, Agent 0 + Agent 2).

    ``contracts.SpanKind`` has six members. Nine of the fifteen kinds this extractor can
    receive from Neatlogs have no exact member, and two of them -- ``CHAIN`` and ``LOG`` --
    account for 594 of the 1170 spans in the live ``nl2vf_ops_sql_agent`` corpus (50.8%).
    ``SpanNode.kind`` therefore holds a declared projection for those spans, flagged per span
    with ``attributes['nl2vf.span_kind_exact'] = False``.

    This test is a forcing function, not an endorsement. When ``SpanKind`` gains the full
    normalized vocabulary it will fail, and whoever sees it fail should collapse the
    projection column rather than re-pin the number.
    """
    unrepresentable = {
        row.canonical for row in SPAN_KIND_ROWS if not row.contract_kind_exact
    }
    assert unrepresentable == {
        CanonicalSpanKind.CHAIN,
        CanonicalSpanKind.RERANKER,
        CanonicalSpanKind.VECTOR_STORE,
        CanonicalSpanKind.EMBEDDING,
        CanonicalSpanKind.EVALUATOR,
        CanonicalSpanKind.MEMORY,
        CanonicalSpanKind.MCP_TOOL,
        CanonicalSpanKind.LOG,
        CanonicalSpanKind.TASK,
    }, (
        "contracts.SpanKind's membership changed. If it gained these kinds, delete the "
        "projection column and make every row exact; do not simply update this set."
    )


def test_llm_must_stay_in_contract_spankind():
    """Guards against an auditor 'fixing' the LLM apparent-inconsistency into a bug.

    SPEC §9.7's "LLM is not a valid span kind" is a statement about the **authoring**
    decorator. ``SpanKind`` is the **normalized** enum, and ``llm`` spans are 241 of the 1170
    spans in the live corpus. Removing ``LLM`` from ``SpanKind`` would make the single most
    common non-log span kind unrepresentable.
    """
    assert "LLM" in {k.value for k in SpanKind}
    kind, exact = contract_kind_for(CanonicalSpanKind.LLM)
    assert kind is SpanKind.LLM
    assert exact is True


def test_table_has_no_ambiguous_spelling():
    """No spelling may map to two canonical kinds, in any column."""
    seen: dict[str, CanonicalSpanKind] = {}
    for row in SPAN_KIND_ROWS:
        for spelling in (row.canonical.value, row.read_path, row.search_path):
            key = spelling.casefold()
            if key in seen:
                assert seen[key] is row.canonical, f"{spelling!r} is ambiguous"
            seen[key] = row.canonical
