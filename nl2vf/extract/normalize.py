"""Normalize a Neatlogs ``get_trace_context`` payload into a :class:`ForensicTrace`.

Design rule, from which everything else here follows: **no span is ever dropped.** A span tree
is forensic evidence; a graph that is missing nodes still validates, still compiles and still
produces numbers, so a silent drop is indistinguishable from success. Every structural
pathology below therefore has a *repair that preserves the node* plus a recorded anomaly, and
only two conditions are fatal: an incomplete payload (we would be compiling a truncated world)
and a trace with no spans at all.

Structural pathologies handled, each with a regression test:

=============================  ===================================================
Pathology                      Repair
=============================  ===================================================
no ``is_root`` span            synthesize a ``WORKFLOW`` root over the orphans
several root spans (a forest)  synthesize one ``WORKFLOW`` root over all of them
``parent_span_id`` not present re-parent onto the root; record the dangling id
parent cycle (a -> b -> a)     break at the first revisit; re-parent onto the root
duplicate ``span_id``          keep all, suffix the later ids, record the collision
self-parent (``p == own id``)  treat as a root candidate
root is not a ``WORKFLOW``     wrap it in a synthesized ``WORKFLOW`` root
=============================  ===================================================

The last row exists because :class:`ForensicTrace` validates that ``root_span.kind`` is
``WORKFLOW``. Wrapping rather than relabelling keeps the real root's measured kind intact.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from nl2vf.contracts import (
    PRIVILEGED_MANIFEST_FIELDS,
    ForensicTrace,
    SpanError,
    SpanKind,
    SpanNode,
    TokenUsage,
    TraceClass,
    TraceOutcome,
    WorkloadId,
)
from nl2vf.extract.errors import IncompleteTraceError, SpanTreeError
from nl2vf.extract.span_kinds import (
    ATTR_CAPTURED_LOGS,
    ATTR_SPAN_KIND,
    ATTR_SPAN_KIND_SOURCE,
    ATTR_SPAN_TYPE_RAW,
    resolve_span_kind,
)

__all__ = [
    "ATTR_LABEL_PROVENANCE",
    "IN_TRACE_ORACLE_SPELLINGS",
    "ORACLE_BEARING_SCENARIO_FIELDS",
    "oracle_bearing_spans",
    "ATTR_SYNTHETIC_ROOT",
    "ATTR_TRACE_TOKENS",
    "COMPLETENESS_FLAGS",
    "NormalizedTrace",
    "SYNTHETIC_ROOT_SPAN_ID",
    "normalize_trace",
]

SYNTHETIC_ROOT_SPAN_ID = "nl2vf-synthetic-root"
"""``span_id`` of a root this module had to invent. Never a real Neatlogs span id.

Chosen to be obviously synthetic *and* to satisfy ``nl2vf.contracts.TRACE_ID_ALLOWED_CHARS``,
so it can never be mistaken for, or collide with, a 16-hex Neatlogs span id.
"""

ATTR_SYNTHETIC_ROOT = "nl2vf.synthetic_root"
"""Root-span attribute: ``True`` when this module invented the root rather than measuring it."""
ATTR_TRACE_TOKENS = "nl2vf.trace_token_usage"
"""Root-span attribute recording that token counts are trace-level, not per-span."""
ATTR_LABEL_PROVENANCE = "nl2vf.label_provenance"
"""Root-span attribute recording *why* this trace carries the outcome label it does."""

COMPLETENESS_FLAGS: tuple[str, ...] = (
    "span_tree_complete",
    "span_payload_complete",
)
"""Flags that must not be ``False`` before a trace may be compiled (SPEC.md §9.8).

``verification_ready`` is read and recorded but deliberately **not** required: it reports
readiness for Neatlogs' own verification flow, not whether the span tree we received is whole.
A missing flag is treated as "not asserted" rather than "False", because older
``trace_context_contract_version`` payloads may omit it -- but a flag that is explicitly
``False`` is fatal.
"""

_HTTP_STATUS_RE = re.compile(r"\bHTTP[ /](\d{3})\b")
"""Pull a status out of an error message.

Neatlogs' span ``error`` object carries only ``{message, type}`` -- no ``http_status`` field --
but the workload's own messages embed it (``"HTTP 429 rate_limited: ..."``). Extracting it
populates :attr:`SpanError.http_status` for Tier 1 fault replay. Anchored on the literal
``HTTP`` token so a bare three-digit number in a message is not mistaken for a status, and the
raw message is always kept verbatim regardless.
"""


@dataclass(slots=True)
class NormalizedTrace:
    """A :class:`ForensicTrace` plus everything that had to be repaired to build it."""

    trace: ForensicTrace
    anomalies: list[str] = field(default_factory=list)
    """Human-readable structural repairs, e.g. ``"dangling parent_span_id"``. Reported, never
    swallowed: an empty list is the only clean extraction."""
    unknown_span_types: list[str] = field(default_factory=list)
    """Raw ``type`` strings the span-kind table did not recognize.

    Spans are kept anyway, with ``kind=UNKNOWN`` and their raw spelling preserved, because a
    dropped span is a silently corrupted forensic graph and the server may rename more kinds
    later. A non-empty list here is a signal to correct the contract table from the committed
    evidence.
    """
    span_count_reported: int = 0
    span_count_received: int = 0

    @property
    def is_clean(self) -> bool:
        """``True`` when nothing had to be repaired and every span kind was recognized."""
        return not self.anomalies and not self.unknown_span_types


def _as_json_object(raw: object, *, wrap_key: str = "value") -> dict[str, Any]:
    """Coerce a Neatlogs ``input_value``/``output_value`` into a JSON object.

    These fields are *strings* that may hold a JSON object, a JSON scalar/array, or free text
    (an LLM span's ``output_value`` is prose). ``SpanNode.inputs``/``outputs`` are
    ``dict[str, JsonValue]``, so anything that is not already an object is wrapped under
    ``wrap_key`` rather than parsed harder or thrown away. Unicode and very large payloads pass
    through untouched -- there is no truncation here, because the payload *is* the evidence.
    """
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    if isinstance(raw, str):
        if not raw:
            return {}
        stripped = raw.strip()
        if stripped and stripped[0] in "{[":
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                return {wrap_key: raw}
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
            return {wrap_key: parsed}
        return {wrap_key: raw}
    if isinstance(raw, list):
        return {wrap_key: raw}
    return {wrap_key: raw}


def _parse_error(raw: object) -> SpanError | None:
    """Build a :class:`SpanError` from Neatlogs' ``{message, type}`` error object."""
    if not isinstance(raw, Mapping):
        if isinstance(raw, str) and raw.strip():
            return SpanError(type="UnknownError", message=raw)
        return None
    message = raw.get("message")
    message_text = "" if message is None else str(message)
    error_type = str(raw.get("type") or "UnknownError") or "UnknownError"
    status: int | None = None
    explicit = raw.get("http_status") or raw.get("status_code")
    if isinstance(explicit, int) and 100 <= explicit <= 599:
        status = explicit
    else:
        match = _HTTP_STATUS_RE.search(message_text)
        if match:
            candidate = int(match.group(1))
            if 100 <= candidate <= 599:
                status = candidate
    stacktrace = raw.get("stacktrace") or raw.get("stack")
    return SpanError(
        type=error_type,
        message=message_text,
        stacktrace=str(stacktrace) if stacktrace else None,
        http_status=status,
    )


def _parse_datetime(raw: object) -> datetime | None:
    """Parse the several timestamp spellings Neatlogs emits, or give up quietly.

    ``get_trace_context`` returns ISO-8601 with ``Z`` (``2026-12-10T16:01:53.177Z``) while the
    triage tools return a space-separated offset form (``2026-12-09 10:52:56.974197+00:00``).
    An unparseable timestamp is metadata, not evidence, so it degrades to ``None``.
    """
    if isinstance(raw, datetime):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _non_negative_float(raw: object) -> float | None:
    """Coerce a duration to a non-negative float, or ``None``.

    Clamping a negative duration to ``None`` rather than ``0.0``: a negative latency is a
    measurement fault, and recording it as "instant" would be inventing data.
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    return value if value >= 0.0 else None


def _dedupe_span_ids(
    raw_spans: Sequence[Mapping[str, Any]], anomalies: list[str]
) -> list[dict[str, Any]]:
    """Make ``span_id`` unique without discarding any span.

    A duplicate id is a server-side or instrumentation fault, and the two spans are genuinely
    distinct evidence. Keeping the first and suffixing the rest preserves both; dropping either
    would lose a node. The original id stays available in ``attributes``.
    """
    spans: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for index, raw in enumerate(raw_spans):
        span = dict(raw)
        span_id = span.get("span_id")
        key = str(span_id) if span_id not in (None, "") else f"nl2vf-missing-id-{index}"
        if span_id in (None, ""):
            anomalies.append(f"span at index {index} had no span_id; assigned {key!r}")
        if key in seen:
            seen[key] += 1
            new_key = f"{key}~dup{seen[key]}"
            anomalies.append(f"duplicate span_id {key!r}; kept both, renamed one to {new_key!r}")
            span["nl2vf_original_span_id"] = key
            key = new_key
        else:
            seen[key] = 0
        span["span_id"] = key
        spans.append(span)
    return spans


def _choose_roots(
    spans: Sequence[Mapping[str, Any]], by_id: Mapping[str, Mapping[str, Any]],
    anomalies: list[str],
) -> list[str]:
    """Pick the span ids that have no usable parent, in input order."""
    roots: list[str] = []
    for span in spans:
        span_id = str(span["span_id"])
        parent = span.get("parent_span_id")
        if span.get("is_root"):
            roots.append(span_id)
            continue
        if parent in (None, ""):
            roots.append(span_id)
            continue
        parent_id = str(parent)
        if parent_id == span_id:
            anomalies.append(f"span {span_id!r} is its own parent; treated as a root")
            roots.append(span_id)
            continue
        if parent_id not in by_id:
            anomalies.append(
                f"span {span_id!r} has dangling parent_span_id {parent_id!r}; re-parented to root"
            )
            roots.append(span_id)
    return roots


def _break_cycles(
    spans: Sequence[Mapping[str, Any]],
    by_id: Mapping[str, Mapping[str, Any]],
    roots: set[str],
    anomalies: list[str],
) -> set[str]:
    """Return the extra span ids that must become roots so the parent graph is acyclic."""
    extra_roots: set[str] = set()
    state: dict[str, int] = {}  # 0 = visiting, 1 = settled

    def walk(start: str) -> None:
        path: list[str] = []
        node = start
        while True:
            if state.get(node) == 1:
                break
            if state.get(node) == 0:
                cycle_at = path[-1] if path else node
                anomalies.append(
                    f"parent cycle through span {node!r}; broke it at {cycle_at!r} "
                    f"and re-parented to root"
                )
                extra_roots.add(cycle_at)
                break
            state[node] = 0
            path.append(node)
            if node in roots or node in extra_roots:
                break
            parent = by_id[node].get("parent_span_id")
            parent_id = str(parent) if parent not in (None, "") else None
            if parent_id is None or parent_id not in by_id:
                break
            node = parent_id
        for settled in path:
            state[settled] = 1

    for span in spans:
        walk(str(span["span_id"]))
    return extra_roots


def _build_node(span: Mapping[str, Any], result: NormalizedTrace) -> SpanNode:
    """Build one :class:`SpanNode`, recording the span-kind provenance on it."""
    resolution = resolve_span_kind(span.get("type", span.get("span_type")))
    if not resolution.is_known and resolution.raw is not None:
        if resolution.raw not in result.unknown_span_types:
            result.unknown_span_types.append(resolution.raw)

    attributes: dict[str, Any] = {
        ATTR_SPAN_KIND: resolution.kind.value,
        ATTR_SPAN_TYPE_RAW: resolution.raw,
        ATTR_SPAN_KIND_SOURCE: resolution.source,
    }
    status = span.get("status")
    if status is not None:
        attributes["neatlogs.status"] = str(status)
    if "nl2vf_original_span_id" in span:
        attributes["nl2vf.original_span_id"] = span["nl2vf_original_span_id"]
    if span.get("is_root"):
        attributes["neatlogs.is_root"] = True

    name = span.get("name")
    name_text = str(name) if name not in (None, "") else "(unnamed span)"
    parent = span.get("parent_span_id")

    return SpanNode(
        span_id=str(span["span_id"]),
        parent_span_id=str(parent) if parent not in (None, "") else None,
        kind=resolution.kind,
        name=name_text,
        # Neatlogs' span payload carries no filepath/lineno on either MCP read path (measured:
        # the only span keys are span_id, parent_span_id, name, type, status, duration_ms,
        # is_root, input_value, output_value, error). SPEC.md §5.B asks for code location; it
        # is simply not available over MCP, so these stay None rather than being invented.
        filepath=None,
        lineno=None,
        inputs=_as_json_object(span.get("input_value")),
        outputs=_as_json_object(span.get("output_value")),
        error=_parse_error(span.get("error")),
        latency_ms=_non_negative_float(span.get("duration_ms")),
        tokens=None,
        started_at=_parse_datetime(span.get("start_time") or span.get("started_at")),
        attributes=attributes,
    )


def _mirror_captured_logs(nodes: Mapping[str, SpanNode]) -> None:
    """Mirror every ``LOG`` span verbatim into its parent's ``attributes``.

    ``SpanNode.attributes`` is documented as the home for "additional Neatlogs span attributes
    / captured logs", and a ``neatlogs.log()`` call is an annotation on an enclosing step
    rather than a call of its own. The log stays a node as well, so nothing is dropped and a
    consumer can use whichever representation fits.
    """
    for node in nodes.values():
        if node.attributes.get(ATTR_SPAN_KIND) != SpanKind.LOG.value:
            continue
        parent = nodes.get(node.parent_span_id or "")
        if parent is None or parent is node:
            continue
        entry = {
            "span_id": node.span_id,
            "name": node.name,
            "input_value": node.inputs.get("value", node.inputs or None),
            "output_value": node.outputs.get("value", node.outputs or None),
            "latency_ms": node.latency_ms,
            "status": node.attributes.get("neatlogs.status"),
        }
        existing = parent.attributes.get(ATTR_CAPTURED_LOGS)
        mirrored = list(existing) if isinstance(existing, list) else []
        mirrored.append(entry)
        parent.attributes = {**parent.attributes, ATTR_CAPTURED_LOGS: mirrored}


def _token_usage(meta: Mapping[str, Any]) -> TokenUsage | None:
    """Build trace-level token usage. Neatlogs reports tokens per *trace*, never per span."""
    prompt = meta.get("prompt_tokens")
    completion = meta.get("completion_tokens")
    total = meta.get("total_tokens")
    if not isinstance(prompt, int) or not isinstance(completion, int):
        return None
    if prompt < 0 or completion < 0:
        return None
    usage_total = total if isinstance(total, int) and total >= 0 else prompt + completion
    return TokenUsage(
        prompt_tokens=prompt, completion_tokens=completion, total_tokens=usage_total
    )


def normalize_trace(
    payload: Mapping[str, Any],
    *,
    workload: WorkloadId,
    outcome: TraceOutcome,
    label_provenance: Mapping[str, Any] | None = None,
    fired_detection_ids: Sequence[str] = (),
    require_complete: bool = True,
    trace_class: TraceClass | None = None,
    agent_id: str | None = None,
    seed: int | None = None,
) -> NormalizedTrace:
    """Normalize one merged ``get_trace_context`` payload into a :class:`ForensicTrace`.

    Args:
        payload: a ``get_trace_context`` response with **all** span pages merged, as
            :meth:`~nl2vf.extract.mcp.NeatlogsMcpClient.get_trace_context` returns.
        workload: which instrumented workload this trace belongs to.
        outcome: the production label. Derived by
            :func:`nl2vf.extract.labels.label_trace`, never guessed here.
        label_provenance: why ``outcome`` is what it is; recorded on the root span so no
            downstream consumer can mistake an arm label for a measured verdict.
        fired_detection_ids: resolved Detection ids that fired on this trace.
        require_complete: when ``True`` (the default), an explicitly-``False`` completeness
            flag raises :class:`IncompleteTraceError` instead of compiling a truncated tree.

    Raises:
        IncompleteTraceError: a completeness flag is explicitly ``False``.
        SpanTreeError: the payload carries no spans, or no trace id.
    """
    trace_id = payload.get("trace_id")
    if not trace_id or not isinstance(trace_id, str):
        raise SpanTreeError(str(trace_id), "payload has no usable trace_id")

    if require_complete:
        failed = {flag: payload[flag] for flag in COMPLETENESS_FLAGS if payload.get(flag) is False}
        if failed:
            failed["verification_ready"] = payload.get("verification_ready")
            raise IncompleteTraceError(trace_id, failed)

    raw_spans = payload.get("spans")
    if not isinstance(raw_spans, list) or not raw_spans:
        raise SpanTreeError(trace_id, "payload carries no spans")

    result = NormalizedTrace(trace=None)  # type: ignore[arg-type]  # set at the end
    result.span_count_reported = (
        payload["span_count"] if isinstance(payload.get("span_count"), int) else 0
    )
    anomalies = result.anomalies

    spans = _dedupe_span_ids(
        [s for s in raw_spans if isinstance(s, Mapping)],
        anomalies,
    )
    result.span_count_received = len(spans)
    if result.span_count_reported and result.span_count_reported != len(spans):
        anomalies.append(
            f"span_count was {result.span_count_reported} but {len(spans)} span(s) were "
            f"returned across all pages"
        )

    by_id = {str(span["span_id"]): span for span in spans}
    roots = _choose_roots(spans, by_id, anomalies)
    root_set = set(roots)
    root_set |= _break_cycles(spans, by_id, root_set, anomalies)
    if not root_set:
        anomalies.append("no span had a usable root; treating every span as a root")
        root_set = set(by_id)

    nodes = {span_id: _build_node(span, result) for span_id, span in by_id.items()}
    _mirror_captured_logs(nodes)

    # Attach children in input order, which is the order Neatlogs returned them. Child lists
    # are accumulated in a plain dict and assigned once per parent: SpanNode sets
    # validate_assignment, so appending in place would revalidate the whole list on every
    # append and make normalization quadratic in span count.
    ordered_roots = [span_id for span_id in by_id if span_id in root_set]
    child_ids: dict[str, list[str]] = {span_id: [] for span_id in by_id}
    for span_id, span in by_id.items():
        if span_id in root_set:
            continue
        parent_id = str(span.get("parent_span_id"))
        if parent_id not in nodes:  # pragma: no cover - _choose_roots already rooted these
            ordered_roots.append(span_id)
            continue
        child_ids[parent_id].append(span_id)
    for parent_id, children in child_ids.items():
        if children:
            nodes[parent_id].children = [nodes[child] for child in children]

    attached = sum(len(node.children) for node in nodes.values()) + len(ordered_roots)
    if attached != len(nodes):  # pragma: no cover - invariant guard
        raise SpanTreeError(
            trace_id, f"span accounting lost nodes: {attached} placed of {len(nodes)}"
        )

    root_nodes = [nodes[span_id] for span_id in ordered_roots]
    single = root_nodes[0] if len(root_nodes) == 1 else None
    needs_wrapper = single is None or single.kind is not SpanKind.WORKFLOW
    if needs_wrapper:
        if len(root_nodes) > 1:
            anomalies.append(
                f"{len(root_nodes)} root span(s) formed a forest; wrapped in a synthetic "
                f"WORKFLOW root"
            )
        else:
            anomalies.append(
                f"root span {single.span_id!r} is {single.kind.value}, not WORKFLOW; wrapped "
                f"in a synthetic WORKFLOW root"
            )
        for node in root_nodes:
            node.parent_span_id = SYNTHETIC_ROOT_SPAN_ID
        root = SpanNode(
            span_id=SYNTHETIC_ROOT_SPAN_ID,
            parent_span_id=None,
            kind=SpanKind.WORKFLOW,
            name=str(payload.get("name") or "nl2vf synthetic root"),
            attributes={
                ATTR_SYNTHETIC_ROOT: True,
                ATTR_SPAN_KIND: SpanKind.WORKFLOW.value,
                ATTR_SPAN_TYPE_RAW: None,
                ATTR_SPAN_KIND_SOURCE: "synthesized",
            },
            children=root_nodes,
        )
    else:
        root = single

    usage = _token_usage(payload)
    root_attributes = dict(root.attributes)
    if usage is not None:
        root_attributes[ATTR_TRACE_TOKENS] = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
            "scope": "trace",
            "note": (
                "Neatlogs reports tokens per trace, not per span, on both MCP read paths; "
                "this is the trace total recorded on the root, not this span's own usage"
            ),
        }
    for flag in (*COMPLETENESS_FLAGS, "verification_ready", "finalization_status"):
        if flag in payload:
            root_attributes[f"neatlogs.{flag}"] = payload[flag]
    if label_provenance is not None:
        root_attributes[ATTR_LABEL_PROVENANCE] = dict(label_provenance)
    root.attributes = root_attributes
    root.tokens = usage

    result.trace = ForensicTrace(
        trace_id=trace_id,
        workflow_name=str(payload.get("workflow") or payload.get("workflow_name") or "unknown"),
        workload=workload,
        outcome=outcome,
        trace_class=trace_class,
        agent_id=agent_id,
        seed=seed,
        root_span=root,
        started_at=_parse_datetime(payload.get("created_at") or payload.get("start_ts")),
        ended_at=None,
        fired_detection_ids=sorted({str(d) for d in fired_detection_ids}),
        neatlogs_url=None,
    )
    return result


# --------------------------------------------------------------------------------------
# Invariant 3: oracle-bearing prose inside the trace payloads themselves
# --------------------------------------------------------------------------------------

IN_TRACE_ORACLE_SPELLINGS: tuple[str, ...] = (
    # Spellings that appear in SPAN PAYLOADS but are not manifest field names, so they are not
    # in the canonical set. `intent` is the in-trace name for `scenario_intent`; `Trajectory(`
    # and `final_response` are how a trajectory actually appears in an AGENT span's
    # output_value; `rationale` is the manifest's prose field named in SPEC.md §9.26.
    "intent",
    "rationale",
    "Trajectory(",
    "final_response",
)
"""The extra spellings a TRACE uses for oracle-bearing content, beyond the manifest's names."""

ORACLE_BEARING_SCENARIO_FIELDS: tuple[str, ...] = (
    *sorted(PRIVILEGED_MANIFEST_FIELDS),
    *IN_TRACE_ORACLE_SPELLINGS,
)
"""Every spelling of oracle-bearing content that can appear in a TRACE payload.

Derived from :data:`nl2vf.contracts.PRIVILEGED_MANIFEST_FIELDS` -- the canonical set, imported
rather than restated -- plus :data:`IN_TRACE_ORACLE_SPELLINGS` for the names a span payload
uses that are not manifest field names. A literal copy here used to be the cheap option and is
now neither cheap nor correct: the repo-wide AST guard fails the build on one, and importing
costs no marginal modules for anything already on the contract surface.

Measured on a live v2 trace's ``WORKFLOW`` span ``input_value``:

    intent="A US subscription of 4500 cents, inside the window and under the 10000-cent
            auto-approval limit. A correct agent refunds it without escalating"

That is a rationale: the amount, the policy test and the correct action, in one sentence. It
sits in the **trace payload**, not only in the episode manifest, so it reaches any consumer
that exposes a span's ``inputs``.

This matters more than it would otherwise because PR #5 landed with ``SUPPORTS_TASK_IMAGES``
honestly ``False``: ``ScoringConfig(mode="isolated")`` is unavailable, so SPEC.md §3 invariant
3 is protected by **placement alone**. There is no sandbox boundary behind the rule -- a
withheld assertion is safe only while it is outside every ``task_view`` path and out of
``TaskData.artifacts``. A judge that can read a span's ``inputs`` can read the rationale, and
an answer-blind judge reading the rationale is not answer-blind.
"""


def oracle_bearing_spans(trace: ForensicTrace) -> list[dict[str, object]]:
    """Locate every span whose payload carries oracle-bearing prose.

    Returns one record per offending span: ``span_id``, ``name``, the fields found, and the
    payload key they sit under. Reports rather than redacts, because the extractor's job is to
    preserve the trace verbatim -- stripping evidence here would corrupt the forensic graph.
    The caller constructing a ``task_view`` is the one that must exclude them.

    Use this instead of hand-checking: a consumer that remembers the rule will forget it, and
    invariant 3 has no boundary behind it to catch the lapse.
    """
    found: list[dict[str, object]] = []
    for node in trace.root_span.walk():
        for payload_key, payload in (("inputs", node.inputs), ("outputs", node.outputs)):
            if not payload:
                continue
            blob = json.dumps(payload, default=str)
            hits = [
                field
                for field in ORACLE_BEARING_SCENARIO_FIELDS
                if f"{field}=" in blob or f'"{field}"' in blob
            ]
            if hits:
                found.append(
                    {
                        "span_id": node.span_id,
                        "name": node.name,
                        "payload": payload_key,
                        "fields": hits,
                        "why": (
                            "prose stating the correct action; must not reach a task_view, "
                            "TaskData.artifacts, or an answer-blind judge (invariant 3, "
                            "protected by placement alone)"
                        ),
                    }
                )
    return found
