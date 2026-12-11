"""The promoted span-kind table must keep matching what was measured against the SDK.

``nl2vf.contracts`` carries the machine-readable span-kind table (``SPAN_KIND_ROWS``,
``READ_PATH_SPELLING``, ``DECORATOR_ACCEPTED_KINDS``, ...). ``docs/PREFLIGHT.md`` §6.1
carries the measurement it came from, captured in
``docs/preflight_outputs/neatlogs_span_kinds.txt``.

Those are two copies of one fact, which is how a project acquires a wrong fact everyone
then cites — this project already did exactly that once, when §6.1 reported the
``@neatlogs.span`` docstring's seven kinds as the accepted set instead of the decorator's
twelve. So the measured values are restated here as literals and asserted against the
contracts, and the two cannot drift apart without CI failing.

The literals below are **measured**, not copied from the contracts:

* ``MEASURED_DECORATOR_ACCEPTED`` — by constructing a span of each candidate kind and
  recording which raised ``ValueError``.
* ``MEASURED_READ_PATH`` — by sending one span of each accepted kind to ingest and reading
  the trace back with MCP ``get_trace_context`` (nothing was dropped; five were renamed).
* ``MEASURED_SEARCH_PATH`` — the same spans via MCP ``search_traces``.

Measured 2026-12-10 against ``neatlogs`` 1.4.32.
"""

from __future__ import annotations

from pathlib import Path

from nl2vf.contracts import (
    DECORATOR_ACCEPTED_KINDS,
    READ_PATH_SPELLING,
    SEARCH_PATH_SPELLING,
    SpanKind,
)

# The decorator's validation set (neatlogs/decorators/orchestration.py:311-323).
MEASURED_DECORATOR_ACCEPTED = {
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
}

# Rejected by the decorator with `ValueError: Invalid span kind: ...`.
MEASURED_DECORATOR_REJECTED = {"LLM", "TASK", "LOG"}

# `get_trace_context` -> span `type`, for every kind actually sent and read back.
MEASURED_READ_PATH = {
    "WORKFLOW": "workflow",
    "AGENT": "agent_action",
    "CHAIN": "chain",
    "TOOL": "tool_call",
    "RETRIEVER": "retriever",
    "RERANKER": "re_ranker",
    "VECTOR_STORE": "vector",
    "EMBEDDING": "embedding",
    "GUARDRAIL": "guardrail",
    "EVALUATOR": "evaluator",
    "MEMORY": "memory",
    "MCP_TOOL": "mcp",
    # Emitted by `neatlogs.log()` inside an active span, not authorable as a `kind=`.
    "LOG": "log",
}

# `search_traces` -> `span_type`, same spans: the un-renamed, uppercase kind.
MEASURED_SEARCH_PATH = {
    "AGENT": "AGENT",
    "TOOL": "TOOL",
    "CHAIN": "CHAIN",
    "RETRIEVER": "RETRIEVER",
    "RERANKER": "RERANKER",
    "VECTOR_STORE": "VECTOR_STORE",
    "EMBEDDING": "EMBEDDING",
    "EVALUATOR": "EVALUATOR",
    "GUARDRAIL": "GUARDRAIL",
    "WORKFLOW": "WORKFLOW",
}

# Spellings in the contracts that no probe has confirmed: `LLM` and `TASK` cannot be
# authored through `@neatlogs.span`, so they only arrive via auto-instrumentation and
# were never observed in the kind round-trip. Documented as inferred, not verified.
UNMEASURED_READ_PATH_KINDS = {"LLM", "TASK"}


def test_decorator_accepted_set_matches_measurement() -> None:
    assert {str(k) for k in DECORATOR_ACCEPTED_KINDS} == MEASURED_DECORATOR_ACCEPTED


def test_guardrail_is_accepted_and_llm_is_not() -> None:
    """The specific correction: an earlier revision had both of these wrong."""
    assert SpanKind.GUARDRAIL in DECORATOR_ACCEPTED_KINDS
    assert str(SpanKind.LLM) not in {str(k) for k in DECORATOR_ACCEPTED_KINDS}


def test_rejected_kinds_are_not_claimed_as_authorable() -> None:
    accepted = {str(k) for k in DECORATOR_ACCEPTED_KINDS}
    assert accepted.isdisjoint(MEASURED_DECORATOR_REJECTED)


def test_read_path_spellings_match_measurement() -> None:
    """Including the five server-side renames, which are the whole point of the table."""
    contracts = {str(k): v for k, v in READ_PATH_SPELLING.items()}
    for kind, spelling in MEASURED_READ_PATH.items():
        assert contracts.get(kind) == spelling, (
            f"{kind}: contracts say {contracts.get(kind)!r}, measurement says {spelling!r}"
        )


def test_the_five_renames_are_present() -> None:
    """A normalizer that only case-folds would mis-bucket exactly these."""
    renamed = {
        kind: spelling for kind, spelling in MEASURED_READ_PATH.items() if spelling != kind.lower()
    }
    assert renamed == {
        "AGENT": "agent_action",
        "TOOL": "tool_call",
        "RERANKER": "re_ranker",
        "VECTOR_STORE": "vector",
        "MCP_TOOL": "mcp",
    }
    contracts = {str(k): v for k, v in READ_PATH_SPELLING.items()}
    for kind, spelling in renamed.items():
        assert contracts[kind] == spelling


def test_search_path_spellings_match_measurement() -> None:
    contracts = {str(k): v for k, v in SEARCH_PATH_SPELLING.items()}
    for kind, spelling in MEASURED_SEARCH_PATH.items():
        assert contracts.get(kind) == spelling, (
            f"{kind}: contracts say {contracts.get(kind)!r}, measurement says {spelling!r}"
        )


def test_read_and_search_paths_genuinely_disagree() -> None:
    """The fact the extractor must not miss: one span, two spellings."""
    read = {str(k): v for k, v in READ_PATH_SPELLING.items()}
    search = {str(k): v for k, v in SEARCH_PATH_SPELLING.items()}
    differing = {k for k in MEASURED_SEARCH_PATH if read[k] != search[k]}
    # Every kind differs by case; five differ by name as well.
    assert differing == set(MEASURED_SEARCH_PATH)


def test_unmeasured_spellings_are_declared_as_such() -> None:
    """Keep the measured/inferred boundary explicit rather than implied.

    If a future probe observes an `llm` or `task` span, move the kind into
    ``MEASURED_READ_PATH`` and drop it here.
    """
    assert UNMEASURED_READ_PATH_KINDS.isdisjoint(MEASURED_READ_PATH)
    # They are still in the contracts table -- that is fine, just not probe-confirmed.
    contracts = {str(k) for k in READ_PATH_SPELLING}
    assert UNMEASURED_READ_PATH_KINDS <= contracts


def test_the_captured_evidence_file_is_committed() -> None:
    """The measurement's provenance has to stay in the repo, not just in a commit message."""
    evidence = (
        Path(__file__).resolve().parents[1] / "docs/preflight_outputs/neatlogs_span_kinds.txt"
    )
    assert evidence.is_file()
    text = evidence.read_text(encoding="utf-8")
    assert "ACCEPTED_COUNT = 12" in text
    assert "GUARDRAIL" in text
    assert "1.4.32" in text
