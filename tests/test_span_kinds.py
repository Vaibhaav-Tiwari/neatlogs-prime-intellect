"""Span-kind table tests (SPEC.md §9.21).

The table can only be *measured*, never derived, so the thing worth testing is that every
spelling Neatlogs can return reaches the right canonical kind, that both MCP read paths agree,
and that an unrecognized spelling is preserved rather than dropped or guessed. A dropped span
is a silently corrupted forensic graph; a guessed one can silently move a Layer 1 Detection
label, which Gate 2A would then report as a broken Detection rule rather than a broken
normalizer.
"""

from __future__ import annotations

import json

import pytest

from nl2vf.contracts import (
    ATTR_SPAN_KIND_SOURCE,
    ATTR_SPAN_TYPE_RAW,
    DECORATOR_ACCEPTED_KINDS,
    READ_PATH_SPELLING,
    RECEIVABLE_KINDS,
    SEARCH_PATH_SPELLING,
    SPAN_KIND_ROWS,
    SpanKind,
    SpanKindRow,
    SpanNode,
    resolve_span_kind,
)

# The five kinds the `get_trace_context` server-side rename touches, measured 2026-12-10.
RENAMED_ON_READ_PATH = {
    SpanKind.AGENT: "agent_action",
    SpanKind.TOOL: "tool_call",
    SpanKind.RERANKER: "re_ranker",
    SpanKind.VECTOR_STORE: "vector",
    SpanKind.MCP_TOOL: "mcp",
}

# Receivable but not authorable: the decorator rejects these, Neatlogs emits them anyway.
READ_ONLY_KINDS = {SpanKind.LLM, SpanKind.LOG, SpanKind.TASK}


# --------------------------------------------------------------------------------------
# The vocabulary: receivable is strictly larger than authorable
# --------------------------------------------------------------------------------------


def test_the_receivable_set_has_fifteen_kinds_plus_unknown() -> None:
    assert len(RECEIVABLE_KINDS) == 15
    assert set(RECEIVABLE_KINDS) == set(SpanKind) - {SpanKind.UNKNOWN}
    assert len(SpanKind) == 16


def test_the_authoring_set_is_the_twelve_the_decorator_accepts() -> None:
    """`@neatlogs.span(kind=...)` raises ValueError outside these (neatlogs 1.4.32)."""
    assert len(DECORATOR_ACCEPTED_KINDS) == 12
    assert set(DECORATOR_ACCEPTED_KINDS) == {
        SpanKind.WORKFLOW,
        SpanKind.AGENT,
        SpanKind.CHAIN,
        SpanKind.TOOL,
        SpanKind.RETRIEVER,
        SpanKind.RERANKER,
        SpanKind.VECTOR_STORE,
        SpanKind.EMBEDDING,
        SpanKind.GUARDRAIL,
        SpanKind.EVALUATOR,
        SpanKind.MEMORY,
        SpanKind.MCP_TOOL,
    }


def test_receivable_is_strictly_larger_than_authorable() -> None:
    """The point of the whole section: you receive more kinds than you can author.

    Narrowing this enum to the twelve authoring kinds would make LLM, LOG and TASK spans
    unrepresentable -- and `chain` plus `log` alone were 594 of 1170 spans in the measured
    live corpus.
    """
    assert set(DECORATOR_ACCEPTED_KINDS) < set(RECEIVABLE_KINDS)
    assert set(RECEIVABLE_KINDS) - set(DECORATOR_ACCEPTED_KINDS) == READ_ONLY_KINDS
    for kind in READ_ONLY_KINDS:
        row = next(r for r in SPAN_KIND_ROWS if r.kind is kind)
        assert row.decorator_accepted is False


def test_the_six_original_members_keep_their_names_and_values() -> None:
    """Backward compatibility: this enum is widened, never re-spelled."""
    for name, value in [
        ("WORKFLOW", "WORKFLOW"),
        ("AGENT", "AGENT"),
        ("LLM", "LLM"),
        ("TOOL", "TOOL"),
        ("RETRIEVER", "RETRIEVER"),
        ("GUARDRAIL", "GUARDRAIL"),
    ]:
        assert SpanKind[name].value == value


# --------------------------------------------------------------------------------------
# Every receivable spelling resolves, via either path
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("row", SPAN_KIND_ROWS, ids=lambda r: r.kind.value)
def test_every_spelling_of_every_kind_resolves(row: SpanKindRow) -> None:
    """All three spellings -- canonical, search path, read path -- reach the same kind."""
    for spelling, expected_source in (
        (row.kind.value, "canonical"),
        (row.search_path, "search_path"),
        (row.read_path, "read_path"),
    ):
        resolution = resolve_span_kind(spelling)
        assert resolution.kind is row.kind, f"{spelling!r} resolved to {resolution.kind}"
        assert resolution.is_known
        assert resolution.raw == spelling
        # `source` names the most specific column; a spelling shared by several columns
        # (GUARDRAIL's canonical and search spellings are identical) reports the first.
        assert resolution.source in {expected_source, "canonical", "search_path"}


@pytest.mark.parametrize("row", SPAN_KIND_ROWS, ids=lambda r: r.kind.value)
def test_the_same_span_normalizes_identically_through_both_read_paths(row: SpanKindRow) -> None:
    """The property Gate 2A depends on: the path you fetched a span by cannot change its kind.

    `get_trace_context` returns `spans[].type`; `search_traces` returns
    `matched_spans[].span_type`; both must land on the same canonical kind for the same span.
    """
    via_read = resolve_span_kind(row.read_path)
    via_search = resolve_span_kind(row.search_path)
    assert via_read.kind is via_search.kind is row.kind
    assert via_read.kind is not SpanKind.UNKNOWN


def test_resolution_is_case_insensitive_over_known_spellings() -> None:
    for spelling in ("tool_call", "TOOL_CALL", "Tool_Call", " tool_call "):
        assert resolve_span_kind(spelling).kind is SpanKind.TOOL


def test_the_five_server_side_renames_are_in_the_table() -> None:
    """These five cannot be derived -- they appear nowhere in the SDK as span-kind values."""
    for kind, read_spelling in RENAMED_ON_READ_PATH.items():
        assert READ_PATH_SPELLING[kind] == read_spelling
        assert SEARCH_PATH_SPELLING[kind] == kind.value
        row = next(r for r in SPAN_KIND_ROWS if r.kind is kind)
        assert row.renamed_on_read_path is True
        assert resolve_span_kind(read_spelling).kind is kind


def test_case_folding_would_mis_bucket_and_the_table_does_not() -> None:
    """Pins the bug this table exists to prevent, so nobody 'simplifies' it to a case fold."""
    assert "tool_call".upper() != SpanKind.TOOL.value
    assert "agent_action".upper() != SpanKind.AGENT.value
    assert "vector".upper() != SpanKind.VECTOR_STORE.value
    # The table gets them right anyway.
    assert resolve_span_kind("tool_call").kind is SpanKind.TOOL
    assert resolve_span_kind("agent_action").kind is SpanKind.AGENT
    assert resolve_span_kind("vector").kind is SpanKind.VECTOR_STORE


def test_kinds_not_renamed_on_the_read_path_are_simply_lowercased() -> None:
    for row in SPAN_KIND_ROWS:
        if row.kind not in RENAMED_ON_READ_PATH:
            assert row.read_path == row.kind.value.lower()
            assert row.renamed_on_read_path is False


def test_the_table_covers_every_receivable_kind_exactly_once() -> None:
    kinds = [row.kind for row in SPAN_KIND_ROWS]
    assert len(kinds) == len(set(kinds))
    assert set(kinds) == set(RECEIVABLE_KINDS)
    assert SpanKind.UNKNOWN not in kinds, "UNKNOWN is not a Neatlogs kind and needs no row"


def test_every_row_carries_its_provenance() -> None:
    for row in SPAN_KIND_ROWS:
        assert row.evidence in {"cross_path", "workload", "preflight", "unverified"}
    unverified = {r.kind for r in SPAN_KIND_ROWS if r.evidence == "unverified"}
    assert unverified == {SpanKind.TASK}, (
        "only TASK is unmeasured; if a row's spellings get measured, upgrade its evidence tag"
    )


# --------------------------------------------------------------------------------------
# An unknown spelling is PRESERVED, never dropped and never guessed
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "unknown",
    [
        "tool_invocation",
        "AGENT_STEP",
        "sub_agent",
        "retriever_v2",
        "",
        "   ",
        "🙂",
    ],
    ids=["future-rename", "future-upper", "new-kind", "versioned", "empty", "blank", "emoji"],
)
def test_an_unknown_spelling_resolves_to_unknown_with_the_raw_value_kept(unknown: str) -> None:
    """The server has already renamed kinds once without telling anyone; assume it will again."""
    resolution = resolve_span_kind(unknown)
    assert resolution.kind is SpanKind.UNKNOWN
    assert resolution.source == "unknown"
    assert resolution.is_known is False
    assert resolution.raw == unknown, "the raw spelling is the only record of what arrived"


def test_an_unknown_spelling_is_not_coerced_into_a_real_bucket() -> None:
    """Regression guard: an unrecognized kind must not land where a Detection might look.

    Guessing `sub_agent` into AGENT, or `tool_invocation` into TOOL, would silently move a
    Layer 1 Detection label -- a wrong answer that looks like a right one.
    """
    for unknown in ("sub_agent", "tool_invocation", "guardrail_v2", "llm_call"):
        assert resolve_span_kind(unknown).kind is SpanKind.UNKNOWN


def test_a_missing_span_type_is_distinguishable_from_an_unrecognized_one() -> None:
    missing = resolve_span_kind(None)
    assert missing.kind is SpanKind.UNKNOWN
    assert missing.source == "missing"
    assert missing.raw is None

    unrecognized = resolve_span_kind("nope")
    assert unrecognized.source == "unknown"
    assert unrecognized.raw == "nope"


def test_a_non_string_span_type_is_stringified_not_crashed() -> None:
    resolution = resolve_span_kind(42)
    assert resolution.kind is SpanKind.UNKNOWN
    assert resolution.raw == "42"


# --------------------------------------------------------------------------------------
# Using it on a real node
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("row", SPAN_KIND_ROWS, ids=lambda r: r.kind.value)
def test_every_receivable_kind_round_trips_on_a_span_node(row: SpanKindRow) -> None:
    """The gap being closed: nine of these could not previously be stored at all."""
    node = SpanNode(span_id="s1", kind=row.kind, name="n")
    restored = SpanNode.model_validate_json(node.model_dump_json())
    assert restored.kind is row.kind
    assert json.loads(node.model_dump_json())["kind"] == row.kind.value


def test_an_unknown_span_is_stored_with_its_raw_type_preserved() -> None:
    """How a consumer is expected to keep an unrecognized span: kept, flagged, auditable."""
    resolution = resolve_span_kind("some_future_kind")
    node = SpanNode(
        span_id="s1",
        kind=resolution.kind,
        name="n",
        attributes={
            ATTR_SPAN_TYPE_RAW: resolution.raw,
            ATTR_SPAN_KIND_SOURCE: resolution.source,
        },
    )
    restored = SpanNode.model_validate_json(node.model_dump_json())
    assert restored.kind is SpanKind.UNKNOWN
    assert restored.attributes[ATTR_SPAN_TYPE_RAW] == "some_future_kind"
    assert restored.attributes[ATTR_SPAN_KIND_SOURCE] == "unknown"
