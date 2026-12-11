"""Span-kind normalization — now a thin re-export over :mod:`nl2vf.contracts`.

This module used to own the span-kind table. It was promoted into
:mod:`nl2vf.contracts` (PR #10) so that reward Layer 1's Detection parity and this extractor
share one definition rather than two that can drift. ``SpanKind`` now carries all **15
receivable kinds plus ``UNKNOWN``**, which means the lossy projection this module used to
maintain -- nine canonical kinds with no exact contract member, covering 594 of the live
corpus's 1170 spans -- **no longer exists.** Every receivable kind is now exact.

The module stays, rather than being deleted, for two reasons:

1. ``nl2vf.extract.span_kinds.resolve_span_kind`` is the import path documented to Agent 3 in
   ``nl2vf/extract/README.md`` and reported to the orchestrator. Keeping it as a re-export means
   that path never breaks, while the single definition lives in contracts.
2. The ``ATTR_*`` span-attribute names below are **Subsystem B's**, not contract vocabulary.
   They record on each normalized span how its kind was determined, which is extraction
   provenance rather than a shared schema.

Prefer importing from :mod:`nl2vf.contracts` in new code. Nothing here reimplements anything:
if you are tempted to add a second mapping, add it to the contract table instead -- a copy that
disagrees is a silent Detection-parity bug that surfaces at Gate 2A as "our Detection rules are
wrong" rather than "our normalizer is wrong".

Why the table cannot be a case fold (still true, still the reason it is a table)
--------------------------------------------------------------------------------

The MCP read path **renames five kinds** server-side: ``AGENT`` -> ``agent_action``, ``TOOL`` ->
``tool_call``, ``RERANKER`` -> ``re_ranker``, ``VECTOR_STORE`` -> ``vector``, ``MCP_TOOL`` ->
``mcp``, while ``search_traces`` returns the un-renamed uppercase name for the same span.
``"tool_call".upper()`` is ``TOOL_CALL``, not ``TOOL``. Measured on 2026-12-10 through both read
paths, span-id to span-id, on trace ``1dadce094f8fd901829757aff3cdd5bb``; the capture is
committed at ``tests/fixtures/mcp/span_kind_cross_path.json`` and replayed by
``tests/test_extract_span_kinds.py``.
"""

from __future__ import annotations

from nl2vf.contracts import (
    DECORATOR_ACCEPTED_KINDS,
    READ_PATH_SPELLING,
    RECEIVABLE_KINDS,
    SEARCH_PATH_SPELLING,
    SPAN_KIND_ROWS,
    SpanKind,
    SpanKindResolution,
    SpanKindRow,
    resolve_span_kind,
)

__all__ = [
    "ATTR_CAPTURED_LOGS",
    "ATTR_SPAN_KIND",
    "ATTR_SPAN_KIND_SOURCE",
    "ATTR_SPAN_TYPE_RAW",
    "DECORATOR_ACCEPTED_KINDS",
    "READ_PATH_SPELLING",
    "RECEIVABLE_KINDS",
    "SEARCH_PATH_SPELLING",
    "SPAN_KIND_ROWS",
    "SpanKind",
    "SpanKindResolution",
    "SpanKindRow",
    "resolve_span_kind",
]

ATTR_SPAN_KIND = "nl2vf.span_kind"
"""Span attribute holding the resolved :class:`~nl2vf.contracts.SpanKind`, as a string.

Redundant with ``SpanNode.kind`` now that the enum can express every receivable kind, and kept
deliberately: it is the *measured* kind, recorded next to the raw spelling it came from, so a
reader can audit the resolution without re-deriving it. ``UNKNOWN`` here means the table did
not recognize the raw spelling -- see :data:`ATTR_SPAN_TYPE_RAW` for what was actually received.
"""

ATTR_SPAN_TYPE_RAW = "nl2vf.span_type_raw"
"""Span attribute holding the ``type``/``span_type`` string exactly as received.

Always recorded, never normalized. This is what makes an unrecognized kind recoverable: the
span is kept with ``kind=UNKNOWN`` and its real spelling preserved here, so the contract table
can be corrected later from committed evidence rather than from a guess.
"""

ATTR_SPAN_KIND_SOURCE = "nl2vf.span_kind_source"
"""Which table column matched: ``read_path`` | ``search_path`` | ``canonical`` | ``unknown`` |
``missing``."""

ATTR_CAPTURED_LOGS = "nl2vf.captured_logs"
"""Parent-span attribute mirroring child ``LOG`` spans verbatim.

``SpanNode.attributes`` is documented as the home for "additional Neatlogs span attributes /
captured logs", and a ``neatlogs.log()`` call is an annotation on an enclosing step rather than
a call of its own. The log stays a node as well, so nothing is dropped and a consumer can use
whichever representation fits.
"""
