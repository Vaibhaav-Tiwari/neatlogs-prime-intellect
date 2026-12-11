"""Raw Neatlogs span payloads -> normalized span nodes, through the canonical table only.

Gate 2A compares a Layer 1 Detection signature against production labels. For that
comparison to mean anything, the *same span* has to resolve to the same kind however it was
fetched -- and it does not arrive the same way. The Neatlogs server spells five kinds
differently on the two read paths for one identical span:

=======================  ==========================  ======================
canonical / SDK          ``get_trace_context``       ``search_traces``
=======================  ==========================  ======================
``AGENT``                ``agent_action``            ``AGENT``
``TOOL``                 ``tool_call``               ``TOOL``
``RERANKER``             ``re_ranker``               ``RERANKER``
``VECTOR_STORE``         ``vector``                  ``VECTOR_STORE``
``MCP_TOOL``             ``mcp``                     ``MCP_TOOL``
=======================  ==========================  ======================

A rule that buckets by one spelling **silently never fires on the other**, Layer 1 then
disagrees with the production labels, and Gate 2A reports "the Detection rules are wrong"
when the fault is the mapping. That misattribution is the thing this module exists to make
impossible, and it is why :func:`cross_path_divergence` is part of Gate 2A rather than a
test somewhere.

Two rules, both load-bearing:

1. **The mapping is consumed, never re-implemented.** Every resolution goes through
   :func:`nl2vf.contracts.resolve_span_kind` and the ``SPAN_KIND_ROWS`` table behind it.
   One table, one owner (Agent 0); a second copy is a copy that disagrees eventually.
2. **Never case-fold to derive a kind.** ``"tool_call".upper()`` is ``"TOOL_CALL"``, which is
   not a kind, and ``"vector".upper()`` is ``"VECTOR"``, which is not ``VECTOR_STORE``.
   Case-folding *looks* like normalization and is how a rename becomes a silent hole. An
   unrecognized spelling resolves to :attr:`~nl2vf.contracts.SpanKind.UNKNOWN` with the raw
   string preserved, which makes the trace explicitly unscoreable for parity -- a third
   outcome, not a guess.

:func:`render_raw_spans` is the other direction: it renders an already-normalized
:class:`~nl2vf.contracts.ForensicTrace` back into the raw shape *each* MCP path returns, so
a gate can re-normalize both and prove they agree. Round-tripping a measured trace is
stronger than hand-writing one payload, because a hand-written payload can only contain the
spellings its author remembered.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import ValidationError

from nl2vf.contracts import (
    ATTR_SPAN_KIND_SOURCE,
    ATTR_SPAN_TYPE_RAW,
    READ_PATH_SPELLING,
    SEARCH_PATH_SPELLING,
    ForensicTrace,
    SpanKind,
    SpanNode,
    resolve_span_kind,
)

__all__ = [
    "MCP_PATHS",
    "McpPath",
    "NormalizedSpans",
    "RENAMED_ON_READ_PATH",
    "SpanMappingError",
    "cross_path_divergence",
    "normalize_raw_span",
    "render_raw_spans",
    "retype_trace",
]

McpPath = Literal["read_path", "search_path"]

MCP_PATHS: tuple[McpPath, McpPath] = ("read_path", "search_path")
"""The two MCP read paths a trace can arrive over. Both must resolve identically."""

_TYPE_KEY: Mapping[McpPath, str] = {"read_path": "type", "search_path": "span_type"}
"""Which JSON key each path carries the span type under.

``get_trace_context`` returns ``spans[].type``; ``search_traces`` returns
``matched_spans[].span_type``. Different key *and* different spelling, so a reader that got
the key right can still get the kind wrong.
"""

RENAMED_ON_READ_PATH: tuple[SpanKind, ...] = tuple(
    kind
    for kind, spelling in READ_PATH_SPELLING.items()
    if spelling != kind.value.lower()
)
"""The kinds whose read-path spelling is not merely the lowercased canonical name.

Derived from the canonical table, not listed by hand: if the server renames a sixth kind and
Agent 0 records it, this tuple grows without anyone editing this module. A hardcoded list of
five is a list that silently stops being complete.
"""


@dataclass(frozen=True)
class NormalizedSpans:
    """One trace's spans after normalization, with the evidence of how each resolved."""

    kinds: tuple[SpanKind, ...]
    raw: tuple[str | None, ...]
    sources: tuple[str, ...]
    """Which table column matched each span: ``read_path`` | ``search_path`` | ``canonical``
    | ``unknown`` | ``missing``."""

    @property
    def unknown_count(self) -> int:
        return sum(1 for kind in self.kinds if kind is SpanKind.UNKNOWN)

    @property
    def fully_resolved(self) -> bool:
        return self.unknown_count == 0


def normalize_raw_span(payload: Mapping[str, Any], *, path: McpPath) -> SpanNode:
    """Normalize one raw MCP span payload into a :class:`~nl2vf.contracts.SpanNode`.

    The raw type string is recorded verbatim on the node under
    :data:`~nl2vf.contracts.ATTR_SPAN_TYPE_RAW`, and which column matched under
    :data:`~nl2vf.contracts.ATTR_SPAN_KIND_SOURCE`. Always, not only on failure: for a known
    kind the attributes are redundant and harmless, and for an unknown one they are the only
    record of what actually arrived -- which is what lets the table be *corrected* instead of
    re-measured from scratch.
    """
    raw = payload.get(_TYPE_KEY[path], payload.get("type", payload.get("span_type")))
    resolution = resolve_span_kind(raw)
    attributes = dict(payload.get("attributes") or {})
    attributes[ATTR_SPAN_TYPE_RAW] = resolution.raw
    attributes[ATTR_SPAN_KIND_SOURCE] = resolution.source
    children = [
        normalize_raw_span(child, path=path) for child in (payload.get("children") or [])
    ]
    return SpanNode(
        span_id=str(payload["span_id"]),
        parent_span_id=payload.get("parent_span_id"),
        kind=resolution.kind,
        name=str(payload["name"]),
        inputs=dict(payload.get("inputs") or {}),
        outputs=dict(payload.get("outputs") or {}),
        error=payload.get("error"),
        latency_ms=payload.get("latency_ms"),
        started_at=payload.get("started_at"),
        attributes=attributes,
        children=children,
    )


def render_raw_spans(span: SpanNode, *, path: McpPath) -> dict[str, Any]:
    """Render a normalized span back into the raw shape ``path`` returns.

    The inverse of :func:`normalize_raw_span`, used to build the Gate 2A cross-path fixture
    from a *measured* trace rather than a hand-written payload.
    """
    spelling = (READ_PATH_SPELLING if path == "read_path" else SEARCH_PATH_SPELLING).get(
        span.kind
    )
    payload: dict[str, Any] = {
        "span_id": span.span_id,
        "parent_span_id": span.parent_span_id,
        "name": span.name,
        _TYPE_KEY[path]: spelling,
        "inputs": dict(span.inputs),
        "outputs": dict(span.outputs),
        "children": [render_raw_spans(child, path=path) for child in span.children],
    }
    if span.error is not None:
        payload["error"] = span.error.model_dump(mode="json")
    if span.latency_ms is not None:
        payload["latency_ms"] = span.latency_ms
    if span.started_at is not None:
        payload["started_at"] = span.started_at.isoformat()
    if span.attributes:
        payload["attributes"] = {
            key: value
            for key, value in span.attributes.items()
            if key not in (ATTR_SPAN_TYPE_RAW, ATTR_SPAN_KIND_SOURCE)
        }
    return payload


def _walk_raw(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    out: list[Mapping[str, Any]] = [payload]
    for child in payload.get("children") or []:
        out.extend(_walk_raw(child))
    return out


def normalize_raw_tree(
    payload: Mapping[str, Any],
    *,
    path: McpPath,
    resolver: Any = None,
) -> NormalizedSpans:
    """Resolve every span in a raw tree, reporting how each one resolved.

    Args:
        payload: the raw root span, as the named MCP path returns it.
        path: which path produced it.
        resolver: the kind resolver. Defaults to :func:`nl2vf.contracts.resolve_span_kind`.
            Injectable for exactly one reason: the Gate 2A adversarial fixture supplies a
            deliberately broken single-spelling resolver, and the gate must reject it. No
            production caller passes this.
    """
    resolve = resolver or resolve_span_kind
    spans = _walk_raw(payload)
    resolutions = [resolve(span.get(_TYPE_KEY[path], span.get("type", span.get("span_type"))))
                   for span in spans]
    return NormalizedSpans(
        kinds=tuple(item.kind for item in resolutions),
        raw=tuple(item.raw for item in resolutions),
        sources=tuple(item.source for item in resolutions),
    )


def cross_path_divergence(
    trace: ForensicTrace, *, resolver: Any = None
) -> list[dict[str, Any]]:
    """Spans that resolve differently depending on which MCP path they arrived over.

    Renders the trace into both raw shapes, re-normalizes each, and compares span by span.
    An empty list means the mapping is bidirectional for every kind this trace contains --
    the precondition Gate 2A's parity measurement rests on.

    Each entry names the span, both raw spellings and both resolved kinds, so a divergence
    report is actionable without re-running anything.
    """
    spans = trace.root_span.walk()
    rendered = {
        path: normalize_raw_tree(
            render_raw_spans(trace.root_span, path=path), path=path, resolver=resolver
        )
        for path in MCP_PATHS
    }
    read = rendered["read_path"]
    search = rendered["search_path"]
    out: list[dict[str, Any]] = []
    for index, span in enumerate(spans):
        read_kind = read.kinds[index]
        search_kind = search.kinds[index]
        if read_kind is search_kind and read_kind is span.kind:
            continue
        out.append(
            {
                "span_id": span.span_id,
                "name": span.name,
                "normalized_kind": span.kind.value,
                "read_path_raw": read.raw[index],
                "read_path_kind": read_kind.value,
                "read_path_source": read.sources[index],
                "search_path_raw": search.raw[index],
                "search_path_kind": search_kind.value,
                "search_path_source": search.sources[index],
            }
        )
    return out


class SpanMappingError(RuntimeError):
    """The span-kind mapping produced a tree that is not a usable trace.

    Raised rather than allowed to surface as a bare ``ValidationError``, because the two mean
    different things to a caller and only one of them is the caller's fault. A resolver that
    cannot even resolve the ``WORKFLOW`` root is a **mapping** defect, and Gate 2A has to
    report it as one -- a stack trace out of a pydantic validator would read as a broken
    gauntlet rather than as the finding it is.
    """


def retype_trace(trace: ForensicTrace, *, path: McpPath, resolver: Any = None) -> ForensicTrace:
    """A copy of ``trace`` round-tripped through ``path``'s raw spelling.

    What Gate 2A actually rescores: the same production trace as it would arrive over each
    MCP path. With the canonical resolver the two copies are span-for-span identical to the
    original; with a single-spelling resolver one of them loses its tool spans, which is the
    defect the gate must reject rather than attribute to the Detection rules.

    Raises:
        SpanMappingError: the round-tripped tree cannot form a valid
            :class:`~nl2vf.contracts.ForensicTrace` -- which, with a broken resolver, is the
            normal outcome rather than an exceptional one.
    """
    raw = render_raw_spans(trace.root_span, path=path)
    root = _normalize_with(raw, path=path, resolver=resolver)
    payload = trace.model_dump(mode="json")
    payload["root_span"] = root.model_dump(mode="json")
    try:
        return ForensicTrace.model_validate(payload)
    except ValidationError as exc:
        raise SpanMappingError(
            f"trace {trace.trace_id} does not survive a round trip through the {path} "
            f"spelling: {exc}. The resolver in use did not recognize at least one spelling "
            f"this path returns -- including, here, the root span's. That is a span-kind "
            f"MAPPING defect, not a Detection disagreement: fix the table in "
            f"nl2vf.contracts.SPAN_KIND_ROWS rather than the Detection rules."
        ) from exc


def _normalize_with(
    payload: Mapping[str, Any], *, path: McpPath, resolver: Any
) -> SpanNode:
    if resolver is None:
        return normalize_raw_span(payload, path=path)
    raw = payload.get(_TYPE_KEY[path], payload.get("type", payload.get("span_type")))
    resolution = resolver(raw)
    attributes = dict(payload.get("attributes") or {})
    attributes[ATTR_SPAN_TYPE_RAW] = resolution.raw
    attributes[ATTR_SPAN_KIND_SOURCE] = resolution.source
    return SpanNode(
        span_id=str(payload["span_id"]),
        parent_span_id=payload.get("parent_span_id"),
        kind=resolution.kind,
        name=str(payload["name"]),
        inputs=dict(payload.get("inputs") or {}),
        outputs=dict(payload.get("outputs") or {}),
        error=payload.get("error"),
        latency_ms=payload.get("latency_ms"),
        started_at=payload.get("started_at"),
        attributes=attributes,
        children=[
            _normalize_with(child, path=path, resolver=resolver)
            for child in (payload.get("children") or [])
        ],
    )


def spellings_exercised(traces: Sequence[ForensicTrace]) -> dict[str, list[str]]:
    """Every raw spelling these traces exercise, per MCP path.

    Reported in Gate 2A's measurements so a reader can see whether the renamed spellings were
    actually covered. A cross-path check over a trace containing only ``WORKFLOW`` and ``LLM``
    spans -- neither of which is renamed -- proves nothing about the rename hazard, and a
    gate that reported "cross-path identity: OK" from such a trace would be the
    green-test-encodes-the-bug shape all over again.
    """
    out: dict[str, set[str]] = {path: set() for path in MCP_PATHS}
    for trace in traces:
        for span in trace.root_span.walk():
            read = READ_PATH_SPELLING.get(span.kind)
            search = SEARCH_PATH_SPELLING.get(span.kind)
            if read:
                out["read_path"].add(read)
            if search:
                out["search_path"].add(search)
    return {path: sorted(values) for path, values in out.items()}
