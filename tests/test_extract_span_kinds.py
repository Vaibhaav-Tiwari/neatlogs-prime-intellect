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

from nl2vf.extract.span_kinds import (
    DECORATOR_ACCEPTED_KINDS,
    READ_PATH_SPELLING,
    RECEIVABLE_KINDS,
    SEARCH_PATH_SPELLING,
    SPAN_KIND_ROWS,
    SpanKind,
    resolve_span_kind,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mcp" / "span_kind_cross_path.json"

# Measured live on 2026-12-10 against https://ingest.neatlogs.com/mcp. The five renames are
# the whole reason this module exists; written out literally so a table edit that breaks one
# fails here rather than in a compiled taskset.
MEASURED_RENAMES = {
    SpanKind.AGENT: "agent_action",
    SpanKind.TOOL: "tool_call",
    SpanKind.RERANKER: "re_ranker",
    SpanKind.VECTOR_STORE: "vector",
    SpanKind.MCP_TOOL: "mcp",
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
        kind = SpanKind(rejected)
        assert kind not in DECORATOR_ACCEPTED_KINDS


def test_normalized_set_is_wider_than_the_authoring_set():
    """The normalizer must represent kinds the decorator rejects but the server emits.

    This is the authoring-vs-normalized distinction. ``LLM`` spans come from
    ``neatlogs.wrap`` auto-instrumentation and ``LOG`` spans from ``neatlogs.log()``; both
    arrive on real traces and neither can be authored with the decorator. A normalizer
    restricted to the authoring set would be unable to represent 622 of the live corpus's
    1170 spans.
    """
    normalized = {row.kind for row in SPAN_KIND_ROWS}
    authoring = set(DECORATOR_ACCEPTED_KINDS)
    assert authoring < normalized
    assert normalized - authoring == {
        SpanKind.LLM,
        SpanKind.LOG,
        SpanKind.TASK,
    }


def test_five_kinds_are_renamed_on_the_read_path():
    for kind, expected in MEASURED_RENAMES.items():
        assert READ_PATH_SPELLING[kind] == expected
        row = next(r for r in SPAN_KIND_ROWS if r.kind is kind)
        assert row.renamed_on_read_path


def test_exactly_those_five_are_renamed():
    """Nothing else may be marked renamed, or a case fold would look adequate for the rest."""
    renamed = {r.kind for r in SPAN_KIND_ROWS if r.renamed_on_read_path}
    assert renamed == set(MEASURED_RENAMES)


def test_search_path_spelling_is_the_canonical_uppercase_name():
    for row in SPAN_KIND_ROWS:
        assert row.search_path == row.kind.value


@pytest.mark.parametrize("kind", list(RECEIVABLE_KINDS))
def test_round_trip_both_read_paths_to_the_same_kind(kind: SpanKind):
    """The property that actually matters: both MCP paths must agree.

    ``search_traces`` returns ``TOOL`` and ``get_trace_context`` returns ``tool_call`` for the
    *same span*. If these resolved differently, one trace fetched two ways would produce two
    different span trees.
    """
    read = resolve_span_kind(READ_PATH_SPELLING[kind])
    search = resolve_span_kind(SEARCH_PATH_SPELLING[kind])
    assert read.kind is kind
    assert search.kind is kind
    assert read.kind is search.kind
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
        assert read.is_known, f"unknown read spelling {span['read_type']!r}"
        assert read.kind is search.kind, (
            f"span {span['span_id']} ({span['name']}) resolves to {read.kind} via "
            f"get_trace_context but {search.kind} via search_traces"
        )
    # And every decorator-accepted kind really is covered by the capture.
    assert {resolve_span_kind(s["search_type"]).kind for s in spans} == set(
        DECORATOR_ACCEPTED_KINDS
    )


def test_unknown_spelling_is_reported_not_guessed():
    """An unrecognized type must not be transformed into a plausible canonical kind."""
    resolution = resolve_span_kind("some_future_kind")
    assert resolution.is_known is False
    assert resolution.source == "unknown"
    assert resolution.raw == "some_future_kind"
    assert resolution.kind is SpanKind.UNKNOWN


def test_unknown_is_not_a_detection_targeted_bucket():
    """An unrecognized kind must not land in a bucket real Detections target.

    This project's Detections target ``span_types: ["LLM"]`` and tool span types. Routing an
    unknown kind into either would let an unrecognized span silently change a Layer 1 label.
    ``SpanKind.UNKNOWN`` is its own member, so it cannot.
    """
    assert SpanKind.UNKNOWN not in (SpanKind.TOOL, SpanKind.LLM, SpanKind.RETRIEVER)
    assert SpanKind.UNKNOWN not in RECEIVABLE_KINDS


def test_missing_type_is_distinguished_from_unknown_type():
    resolution = resolve_span_kind(None)
    assert resolution.source == "missing"
    assert resolution.raw is None


def test_whitespace_and_case_variants_resolve():
    for spelling in (" tool_call ", "TOOL_CALL", "Tool_Call", "tool", "TOOL"):
        assert resolve_span_kind(spelling).kind is SpanKind.TOOL, spelling


def test_every_receivable_kind_is_now_an_exact_contract_member():
    """Replaces the three projection tests removed when ``SpanKind`` was widened.

    Those tests pinned a lossy projection: nine canonical kinds had no exact ``SpanKind``
    member, and ``CHAIN`` plus ``LOG`` alone were 594 of the live corpus's 1170 spans. PR #10
    widened the enum to the full receivable set, so the projection is gone. This test is the
    positive statement of that -- it would fail if the enum ever narrowed again, which is the
    property the removed tests were really protecting.
    """
    assert set(RECEIVABLE_KINDS) <= set(SpanKind), "every receivable kind must be a SpanKind"
    assert {row.kind for row in SPAN_KIND_ROWS} == set(RECEIVABLE_KINDS)
    # UNKNOWN is a SpanKind but deliberately NOT receivable: it is what an unrecognized
    # spelling resolves to, never something the server sends.
    assert SpanKind.UNKNOWN not in RECEIVABLE_KINDS


def test_unknown_is_reserved_for_unrecognized_spellings_only():
    assert resolve_span_kind("quantum_span").kind is SpanKind.UNKNOWN
    assert resolve_span_kind(None).kind is SpanKind.UNKNOWN
    for kind in RECEIVABLE_KINDS:
        assert resolve_span_kind(READ_PATH_SPELLING[kind]).kind is not SpanKind.UNKNOWN


def test_table_has_no_ambiguous_spelling():
    """No spelling may map to two kinds, in any column."""
    seen: dict[str, SpanKind] = {}
    for row in SPAN_KIND_ROWS:
        for spelling in (row.kind.value, row.read_path, row.search_path):
            key = spelling.casefold()
            if key in seen:
                assert seen[key] is row.kind, f"{spelling!r} is ambiguous"
            seen[key] = row.kind
