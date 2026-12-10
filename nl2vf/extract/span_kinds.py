"""The single authoritative Neatlogs span-kind table (SPEC.md §5.B, §9.7, §9.8).

Why this is a table and **never** a case fold
---------------------------------------------

Neatlogs spells the same span kind three different ways depending on where you read it:

* the **SDK** side -- what ``@neatlogs.span(kind=...)`` accepts -- is ``UPPER_SNAKE``;
* the MCP **search path** (``search_traces`` -> ``matched_spans[].span_type``) returns that
  same ``UPPER_SNAKE`` name unchanged;
* the MCP **read path** (``get_trace_context`` -> ``spans[].type``) returns a *lowercase*
  name, and for five kinds the server **renames** it as well:

  ===============  ===============
  SDK / search     read path
  ===============  ===============
  ``AGENT``        ``agent_action``
  ``TOOL``         ``tool_call``
  ``RERANKER``     ``re_ranker``
  ``VECTOR_STORE`` ``vector``
  ``MCP_TOOL``     ``mcp``
  ===============  ===============

The rename is **server-side**: the strings ``agent_action``, ``tool_call``, ``re_ranker``,
``vector`` and ``mcp`` appear nowhere in the SDK as span-kind values, so the mapping can only
be measured, never derived. A normalizer that lowercases or uppercases therefore
*silently mis-buckets*: ``"tool_call".upper()`` is ``TOOL_CALL``, which is not ``TOOL``, and
``"agent_action".upper()`` is ``AGENT_ACTION``, which is not ``AGENT``.

That bucket is exactly what reward Layer 1 Detection parity and Gate 2A compare against
production labels. A case-folding normalizer would disagree with production at Gate 2A and
the failure would read as "our Detection rules are wrong" rather than "our normalizer is
wrong". Hence: **every spelling is an explicit row in** :data:`SPAN_KIND_ROWS`, lookup is by
exact (case-insensitive) index membership, and no canonical name is ever produced by
transforming an input string.

Evidence
--------

Every row's ``read_path``/``search_path`` spelling carries an ``evidence`` tag:

``cross_path``
    Measured by this project on 2026-12-10: trace ``1dadce094f8fd901829757aff3cdd5bb``
    (one span per decorator-accepted kind) read through **both** MCP paths, matching
    ``span_id`` to ``span_id``. The capture is committed at
    ``tests/fixtures/mcp/span_kind_cross_path.json`` and is replayed by the test suite.
``workload``
    Observed in the live ``nl2vf_ops_sql_agent`` corpus (55 traces, 1170 spans) on the read
    path; the search-path spelling for the same kind was seen in ``matched_spans``.
``preflight``
    From ``docs/PREFLIGHT.md`` §7.2, which captured ``LOG`` from ``search_traces`` and
    ``log`` from ``get_trace_context``.

The twelve kinds ``@neatlogs.span(kind=...)`` accepts are ``WORKFLOW``, ``AGENT``, ``CHAIN``,
``TOOL``, ``RETRIEVER``, ``RERANKER``, ``VECTOR_STORE``, ``EMBEDDING``, ``GUARDRAIL``,
``EVALUATOR``, ``MEMORY``, ``MCP_TOOL`` (``neatlogs`` 1.4.32,
``neatlogs/decorators/orchestration.py`` ``valid_kinds``). ``LLM``, ``TASK`` and ``LOG`` are
rejected by the decorator but **do** appear on traces: ``LLM`` from ``neatlogs.wrap``
auto-instrumentation and ``LOG`` from ``neatlogs.log()``. They are included here because this
module normalizes *what the server returns*, not what the decorator accepts.

SPEC.md §9.7's "exactly seven values, ``GUARDRAIL`` invalid" is superseded: it read the
decorator's docstring rather than its validation set.

Projecting onto ``contracts.SpanKind``
--------------------------------------

:class:`nl2vf.contracts.SpanKind` has six members (``WORKFLOW``, ``AGENT``, ``LLM``,
``TOOL``, ``RETRIEVER``, ``GUARDRAIL``) and this module may not change it. Nine canonical
kinds therefore have no exact contract member, and ``chain`` and ``log`` alone account for
594 of the 1170 spans in the live corpus -- so refusing to represent them would corrupt
better than half the forensic graph.

The resolution is that :data:`SPAN_KIND_ROWS` carries **both**: ``canonical`` (lossless, the
authoritative kind, recorded verbatim on every normalized span under
``attributes[ATTR_SPAN_KIND]``) and ``contract_kind`` (a declared, lossy projection used only
to populate the enum field). Where the projection is inexact the span records
``attributes[ATTR_SPAN_KIND_EXACT] = False``, and the extraction report counts it, so no
consumer can mistake a projection for a measurement. See :data:`PROJECTION_RATIONALE`.

This is a reported contract gap, not a design preference -- SPEC.md §9.20 already assigns
"decide whether ``SpanKind`` models span ``kind`` or the ``type`` values ``get_trace_context``
returns" to Agent 0 plus Agent 2. When ``SpanKind`` gains the full vocabulary, every
``contract_kind`` becomes exact and only this table changes.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from types import MappingProxyType

from nl2vf.contracts import SpanKind

__all__ = [
    "ATTR_CAPTURED_LOGS",
    "ATTR_SPAN_KIND",
    "ATTR_SPAN_KIND_EXACT",
    "ATTR_SPAN_KIND_SOURCE",
    "ATTR_SPAN_TYPE_RAW",
    "CanonicalSpanKind",
    "DECORATOR_ACCEPTED_KINDS",
    "PROJECTION_RATIONALE",
    "READ_PATH_SPELLING",
    "SEARCH_PATH_SPELLING",
    "SPAN_KIND_ROWS",
    "SpanKindResolution",
    "SpanKindRow",
    "contract_kind_for",
    "resolve_span_kind",
]


class CanonicalSpanKind(enum.StrEnum):
    """The canonical span-kind vocabulary, spelled the way the SDK and ``search_traces`` do.

    Members marked *read-only* below are not accepted by ``@neatlogs.span(kind=...)`` but are
    produced by Neatlogs itself and so must be normalizable.
    """

    WORKFLOW = "WORKFLOW"
    AGENT = "AGENT"
    CHAIN = "CHAIN"
    TOOL = "TOOL"
    RETRIEVER = "RETRIEVER"
    RERANKER = "RERANKER"
    VECTOR_STORE = "VECTOR_STORE"
    EMBEDDING = "EMBEDDING"
    GUARDRAIL = "GUARDRAIL"
    EVALUATOR = "EVALUATOR"
    MEMORY = "MEMORY"
    MCP_TOOL = "MCP_TOOL"
    # Read-only: rejected by the decorator, emitted by Neatlogs anyway.
    LLM = "LLM"
    LOG = "LOG"
    TASK = "TASK"


@dataclass(frozen=True, slots=True)
class SpanKindRow:
    """One row of the authoritative span-kind table."""

    canonical: CanonicalSpanKind
    read_path: str
    """``get_trace_context`` -> ``spans[].type`` spelling."""
    search_path: str
    """``search_traces`` -> ``matched_spans[].span_type`` spelling."""
    decorator_accepted: bool
    """Whether ``@neatlogs.span(kind=...)`` accepts :attr:`canonical` (neatlogs 1.4.32)."""
    contract_kind: SpanKind
    """Declared projection onto :class:`nl2vf.contracts.SpanKind`."""
    contract_kind_exact: bool
    """``True`` only when :attr:`contract_kind` *is* :attr:`canonical`, with no loss."""
    evidence: str
    """Provenance of this row's spellings: ``cross_path`` | ``workload`` | ``preflight``."""

    @property
    def renamed_on_read_path(self) -> bool:
        """``True`` when the read-path spelling is not just the lowercased canonical name."""
        return self.read_path != self.canonical.value.lower()


SPAN_KIND_ROWS: tuple[SpanKindRow, ...] = (
    SpanKindRow(
        CanonicalSpanKind.WORKFLOW, "workflow", "WORKFLOW", True, SpanKind.WORKFLOW, True,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.AGENT, "agent_action", "AGENT", True, SpanKind.AGENT, True,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.CHAIN, "chain", "CHAIN", True, SpanKind.AGENT, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.TOOL, "tool_call", "TOOL", True, SpanKind.TOOL, True,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.RETRIEVER, "retriever", "RETRIEVER", True, SpanKind.RETRIEVER, True,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.RERANKER, "re_ranker", "RERANKER", True, SpanKind.RETRIEVER, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.VECTOR_STORE, "vector", "VECTOR_STORE", True, SpanKind.RETRIEVER, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.EMBEDDING, "embedding", "EMBEDDING", True, SpanKind.RETRIEVER, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.GUARDRAIL, "guardrail", "GUARDRAIL", True, SpanKind.GUARDRAIL, True,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.EVALUATOR, "evaluator", "EVALUATOR", True, SpanKind.GUARDRAIL, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.MEMORY, "memory", "MEMORY", True, SpanKind.RETRIEVER, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.MCP_TOOL, "mcp", "MCP_TOOL", True, SpanKind.TOOL, False,
        "cross_path",
    ),
    SpanKindRow(
        CanonicalSpanKind.LLM, "llm", "LLM", False, SpanKind.LLM, True,
        "workload",
    ),
    SpanKindRow(
        CanonicalSpanKind.LOG, "log", "LOG", False, SpanKind.AGENT, False,
        "preflight",
    ),
    SpanKindRow(
        CanonicalSpanKind.TASK, "task", "TASK", False, SpanKind.AGENT, False,
        "unverified",
    ),
)
"""Every known spelling of every span kind Neatlogs can return. The only source of truth.

``TASK``'s spellings are tagged ``unverified``: the SDK's wider ``SEMANTIC_SPAN_KINDS`` set
names it, but no trace in this project has produced one, so its read-path spelling is the
lowercase default rather than a measurement. If a ``task`` span ever arrives it normalizes
correctly; if the server renames it, :func:`resolve_span_kind` reports it as unknown rather
than guessing, and this row gets corrected with the capture.
"""

PROJECTION_RATIONALE: MappingProxyType[CanonicalSpanKind, str] = MappingProxyType(
    {
        CanonicalSpanKind.WORKFLOW: "exact contract member",
        CanonicalSpanKind.AGENT: "exact contract member",
        CanonicalSpanKind.TOOL: "exact contract member",
        CanonicalSpanKind.RETRIEVER: "exact contract member",
        CanonicalSpanKind.GUARDRAIL: "exact contract member",
        CanonicalSpanKind.LLM: "exact contract member",
        CanonicalSpanKind.MCP_TOOL: (
            "a tool invocation that happens to travel over MCP; TOOL is the same structural "
            "position in the tree and the same Layer 1 bucket"
        ),
        CanonicalSpanKind.RERANKER: "retrieval-stack stage; groups with RETRIEVER",
        CanonicalSpanKind.VECTOR_STORE: "retrieval-stack stage; groups with RETRIEVER",
        CanonicalSpanKind.EMBEDDING: "retrieval-stack stage; groups with RETRIEVER",
        CanonicalSpanKind.MEMORY: "retrieval-stack stage; groups with RETRIEVER",
        CanonicalSpanKind.CHAIN: (
            "an internal orchestration step that contains other spans rather than calling out "
            "of the process; AGENT is the only contract member with that shape"
        ),
        CanonicalSpanKind.TASK: "internal orchestration step; groups with AGENT, as CHAIN does",
        CanonicalSpanKind.EVALUATOR: (
            "an inline evaluation gate on a call; GUARDRAIL is the nearest contract member, and "
            "no Detection in this project targets either, so the grouping cannot shift a label"
        ),
        CanonicalSpanKind.LOG: (
            "a `neatlogs.log()` annotation emitted inside an enclosing step, not a call of its "
            "own. Kept as a node so nothing is dropped, and ALSO mirrored verbatim into the "
            "parent span's attributes under the contract's documented home for captured logs "
            "so a consumer that models logs as annotations sees them there too"
        ),
    }
)
"""Why each canonical kind projects where it does. Read this before changing a projection."""

DECORATOR_ACCEPTED_KINDS: tuple[CanonicalSpanKind, ...] = tuple(
    row.canonical for row in SPAN_KIND_ROWS if row.decorator_accepted
)
"""The twelve kinds ``@neatlogs.span(kind=...)`` accepts, in table order."""

READ_PATH_SPELLING: MappingProxyType[CanonicalSpanKind, str] = MappingProxyType(
    {row.canonical: row.read_path for row in SPAN_KIND_ROWS}
)
SEARCH_PATH_SPELLING: MappingProxyType[CanonicalSpanKind, str] = MappingProxyType(
    {row.canonical: row.search_path for row in SPAN_KIND_ROWS}
)

ATTR_SPAN_KIND = "nl2vf.span_kind"
"""Span attribute holding the authoritative :class:`CanonicalSpanKind`, or ``None``."""
ATTR_SPAN_TYPE_RAW = "nl2vf.span_type_raw"
"""Span attribute holding the ``type``/``span_type`` string exactly as received."""
ATTR_SPAN_KIND_SOURCE = "nl2vf.span_kind_source"
"""Which table column matched: ``read_path`` | ``search_path`` | ``canonical`` | ``unknown``."""
ATTR_SPAN_KIND_EXACT = "nl2vf.span_kind_exact"
"""``False`` when ``SpanNode.kind`` is a projection rather than the measured kind."""
ATTR_CAPTURED_LOGS = "nl2vf.captured_logs"
"""Parent-span attribute mirroring child ``LOG`` spans verbatim (see ``PROJECTION_RATIONALE``)."""


def _build_index() -> dict[str, tuple[CanonicalSpanKind, str]]:
    """Index every known spelling, case-insensitively, to (canonical, which column matched).

    Case-insensitivity here is safe precisely *because* the index holds the real spellings:
    ``"tool_call"`` is a key that maps to ``TOOL``. It is never used to *derive* a canonical
    name from an unknown string, which is the mis-bucketing failure this module exists to
    prevent.
    """
    index: dict[str, tuple[CanonicalSpanKind, str]] = {}
    for row in SPAN_KIND_ROWS:
        for spelling, column in (
            (row.canonical.value, "canonical"),
            (row.search_path, "search_path"),
            (row.read_path, "read_path"),
        ):
            key = spelling.casefold()
            existing = index.get(key)
            if existing is not None and existing[0] is not row.canonical:
                raise AssertionError(  # pragma: no cover - guards a bad table edit
                    f"span-kind table is ambiguous: {spelling!r} maps to both "
                    f"{existing[0].value} and {row.canonical.value}"
                )
            # Keep the most specific column for a spelling shared by several columns
            # (e.g. GUARDRAIL's canonical and search spellings are identical).
            if existing is None:
                index[key] = (row.canonical, column)
    return index


_SPELLING_INDEX = MappingProxyType(_build_index())


@dataclass(frozen=True, slots=True)
class SpanKindResolution:
    """What :func:`resolve_span_kind` concluded about one raw span type string."""

    raw: str | None
    """The input, verbatim (``None`` when the span carried no type at all)."""
    canonical: CanonicalSpanKind | None
    """The measured kind, or ``None`` when the spelling is not in the table."""
    source: str
    """``read_path`` | ``search_path`` | ``canonical`` | ``unknown`` | ``missing``."""
    contract_kind: SpanKind
    """The :class:`nl2vf.contracts.SpanKind` to store on the node."""
    contract_kind_exact: bool
    """``False`` when :attr:`contract_kind` is a projection or a fallback."""

    @property
    def is_known(self) -> bool:
        return self.canonical is not None


UNKNOWN_FALLBACK_KIND = SpanKind.AGENT
"""Contract kind used for a span type this table does not know.

``AGENT`` and not, say, ``TOOL``: an unknown kind must not land in a bucket any Detection
targets, or an unrecognized span could silently change a Layer 1 label. No Detection in this
project targets ``AGENT``. The span is **kept**, its raw type is preserved verbatim, and the
extraction report lists it so the table can be corrected -- dropping it would silently
corrupt the forensic graph, which is the one outcome worse than an imprecise bucket.
"""

_ROW_BY_CANONICAL = MappingProxyType({row.canonical: row for row in SPAN_KIND_ROWS})


def contract_kind_for(kind: CanonicalSpanKind) -> tuple[SpanKind, bool]:
    """Return ``(contract_kind, exact)`` for a canonical kind."""
    row = _ROW_BY_CANONICAL[kind]
    return row.contract_kind, row.contract_kind_exact


def resolve_span_kind(raw: object) -> SpanKindResolution:
    """Resolve a raw Neatlogs span type string to a canonical kind, by table lookup only.

    Accepts the spelling from either MCP read path (and the canonical SDK spelling), so the
    same span resolves identically however it was fetched. Anything not in the table is
    reported as unknown rather than guessed at -- see :data:`UNKNOWN_FALLBACK_KIND`.

    Args:
        raw: the ``type`` (read path) or ``span_type`` (search path) value, or ``None``.
    """
    if raw is None:
        return SpanKindResolution(None, None, "missing", UNKNOWN_FALLBACK_KIND, False)
    text = raw if isinstance(raw, str) else str(raw)
    hit = _SPELLING_INDEX.get(text.strip().casefold())
    if hit is None:
        return SpanKindResolution(text, None, "unknown", UNKNOWN_FALLBACK_KIND, False)
    canonical, column = hit
    contract_kind, exact = contract_kind_for(canonical)
    return SpanKindResolution(text, canonical, column, contract_kind, exact)
