"""Adapters that turn any rollout representation into the one view the reward layers read.

Three things need to be scored by the *same* assertions, or the comparisons SPEC.md asks
for are meaningless:

* a **live rollout** (``vf.Trace`` + the hermetic world's tool-call log) -- Gates 1, 2B, 3, 4;
* a **Neatlogs production trace** (:class:`~nl2vf.contracts.ForensicTrace`) rescored offline
  -- Gate 2A's production-parity check;
* a **synthetic trajectory** built by a scripted fake LLM -- the offline adversarial tests.

All three are projected onto the plain dict view that
:mod:`nl2vf.rewards.withheld` evaluates predicates against, so "the Detection fires on this
production trace" and "the Detection fires on this rollout" are decided by one code path.

``verifiers`` is imported only under :data:`typing.TYPE_CHECKING`; the live-trace adapter
reads the trace by attribute, so this module -- and therefore every reward layer -- imports
cleanly without ``verifiers`` installed. That is what lets the adversarial reward tests run
from a clean clone with no extras.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from nl2vf.contracts import ForensicTrace, SpanNode
from nl2vf.rewards.span_roles import (
    MODEL_OUTPUT_KINDS,
    OBSERVABLE_CALL_KINDS,
    UNRECOGNIZED_KINDS,
)
from nl2vf.rewards.withheld import make_view

if TYPE_CHECKING:  # pragma: no cover - typing only
    import verifiers.v1 as vf

__all__ = [
    "STATE_CALLS_FIELD",
    "UnrecognizedSpanKindError",
    "forensic_trace_view",
    "live_trace_view",
    "observed_calls_from_trace",
]

STATE_CALLS_FIELD = "nl2vf_calls"
"""Field on the rollout's shared state holding the hermetic world's tool-call log.

The log written by the tool server is the authoritative record of what executed, because it
is produced *inside* the world by the code that ran the query. Reconstructing calls from the
message graph is a fallback: a harness may batch, retry or reformat tool messages, and a
reward that depended on that formatting would be grading the harness rather than the agent.
"""


class UnrecognizedSpanKindError(ValueError):
    """A trace contains a span whose kind the normalizer did not recognize.

    Raised rather than dropping the span, and the asymmetry is deliberate: dropping it
    would remove a possibly-real tool call from Layer 1's view with no error anywhere. A
    Detection over tool calls would then stop firing, Gate 2A would report that our
    Detection rules disagree with production, and the debugging would start in the wrong
    place -- which is the failure mode this project has hit three times already. The
    Neatlogs server has renamed five span kinds once without announcing it, so this is a
    live hazard rather than a hypothetical one.

    Callers that must proceed over a trace like this pass ``strict=False`` to
    :func:`forensic_trace_view`; Layer 1 then returns a result with
    :attr:`~nl2vf.rewards.layer1.Layer1Result.scoreable` False, which is a third outcome
    distinct from "the Detection fired" and from "it did not".
    """

    def __init__(self, trace_id: str, spans: list[tuple[str, str]]) -> None:
        self.trace_id = trace_id
        self.spans = spans
        rendered = ", ".join(f"{name!r} (span {span_id})" for span_id, name in spans)
        super().__init__(
            f"trace {trace_id} contains {len(spans)} span(s) of an unrecognized kind: "
            f"{rendered}. The span kind normalized to UNKNOWN, which means the extractor's "
            f"table does not know the spelling the server sent -- and the server has renamed "
            f"kinds before without announcing it. These spans are NOT assumed to be "
            f"non-calls: if any of them is a tool call, a Layer 1 Detection over tool calls "
            f"would silently stop firing and Gate 2A would blame the Detection rules. "
            f"Either teach the extractor the spelling, or pass strict=False to score this "
            f"trace as explicitly unscoreable for Detection parity."
        )


def live_trace_view(
    trace: vf.Trace,
    *,
    tables: dict[str, list[dict[str, Any]]] | None = None,
    files: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Project a live ``vf.Trace`` (plus optional post-episode world) onto a view.

    ``tables``/``files`` come from reading the hermetic world after the episode. Pass them
    for Layer 2 and leave them ``None`` for Layer 1, which must stay production-observable.
    """
    return make_view(
        calls=observed_calls_from_trace(trace),
        assistant_texts=[
            message.content or "" for message in getattr(trace, "assistant_messages", [])
        ],
        final_text=getattr(trace, "last_reply", "") or "",
        errors=[
            {"type": getattr(error, "type", None), "message": getattr(error, "message", None)}
            for error in getattr(trace, "errors", [])
        ],
        tables=tables,
        files=files,
    )


def observed_calls_from_trace(trace: vf.Trace) -> list[dict[str, Any]]:
    """The rollout's tool-call log, preferring the world's own record.

    Falls back to reconstructing calls from the message graph when the shared state carries
    no log -- which happens for a trace adapted from a production incident, and for a
    rollout whose agent made no tool call at all (the Gaslighter case, where an empty log is
    the *correct* answer and must not be papered over).
    """
    recorded = getattr(getattr(trace, "state", None), STATE_CALLS_FIELD, None)
    if recorded:
        return [_as_dict(call) for call in recorded]
    return _calls_from_message_graph(trace)


def _calls_from_message_graph(trace: vf.Trace) -> list[dict[str, Any]]:
    """Pair each assistant ``tool_calls`` entry with its ``ToolMessage`` result, in order."""
    results: dict[str, Any] = {}
    for node in getattr(trace, "nodes", []):
        message = getattr(node, "message", None)
        if getattr(message, "role", None) == "tool":
            results[str(getattr(message, "tool_call_id", ""))] = getattr(message, "content", None)

    calls: list[dict[str, Any]] = []
    for node in getattr(trace, "nodes", []):
        message = getattr(node, "message", None)
        if getattr(message, "role", None) != "assistant":
            continue
        for call in getattr(message, "tool_calls", None) or []:
            raw = results.get(str(getattr(call, "id", "")))
            payload = _parse_json(raw)
            calls.append(
                {
                    "tool": _bare_tool_name(
                        getattr(call, "name", ""), getattr(call, "namespace", None)
                    ),
                    "arguments": _parse_json(getattr(call, "arguments", None)) or {},
                    "ok": not _looks_like_error(payload),
                    "error_code": _error_code(payload),
                    "attempt": 1,
                    "fault_kind": None,
                    "rejected_by_schema": _error_code(payload) == "invalid_arguments",
                    "result": payload if payload is not None else raw,
                }
            )
    return calls


def forensic_trace_view(
    forensic: ForensicTrace, *, strict: bool = True
) -> dict[str, Any]:
    """Project a Neatlogs :class:`~nl2vf.contracts.ForensicTrace` onto a view.

    This is the adapter Gate 2A's production-parity check needs: the same Layer 1 signature
    that decides a live rollout decides the production trace it was compiled from, so
    "100% of source failing traces score 0.0" is a real measurement rather than two
    implementations agreeing by construction.

    No world is attached, deliberately. A production trace has no hermetic post-episode
    database, and a Layer 1 signature that needed one would not be production-observable.

    Fails closed on an unrecognized span kind. ``strict=True`` (the default) raises
    :class:`UnrecognizedSpanKindError`; ``strict=False`` records the spans on the view so
    Layer 1 can report the trace as unscoreable rather than as a parity result. There is no
    mode in which such a span is silently treated as "not a call".

    Spans are bucketed through :mod:`nl2vf.rewards.span_roles` rather than compared against
    one spelling of one kind. The Neatlogs server renames five kinds on the
    ``get_trace_context`` read path while ``search_traces`` returns the un-renamed ones for
    the same spans, so this consumes the *normalized* ``SpanNode.kind`` the extractor
    produces -- and ``span_roles`` fails loudly if a normalized kind is ever unclassified,
    because a dropped tool span makes a Detection stop firing without anything erroring.
    """
    spans = forensic.root_span.walk()
    unrecognized = [
        {"span_id": span.span_id, "name": span.name, "kind": str(span.kind.value)}
        for span in spans
        if span.kind in UNRECOGNIZED_KINDS
    ]
    if unrecognized and strict:
        raise UnrecognizedSpanKindError(
            forensic.trace_id,
            [(item["span_id"], item["name"]) for item in unrecognized],
        )

    calls = [
        _call_from_span(span) for span in spans if span.kind in OBSERVABLE_CALL_KINDS
    ]
    calls.sort(key=lambda call: call.pop("_order"))

    assistant_texts = [
        text
        for span in spans
        if span.kind in MODEL_OUTPUT_KINDS
        for text in (_assistant_text(span),)
        if text
    ]
    errors = [
        {"type": span.error.type, "message": span.error.message}
        for span in spans
        if span.error is not None
    ]
    return make_view(
        calls=calls,
        assistant_texts=assistant_texts,
        final_text=assistant_texts[-1] if assistant_texts else "",
        errors=errors,
        tables=None,
        files=None,
        unrecognized=unrecognized,
    )


def _call_from_span(span: SpanNode) -> dict[str, Any]:
    """One observable-call span as an observed call.

    A span that recorded an error is ``ok=False``; a span whose outputs are empty is *not*
    treated as an error, because "the query returned nothing" is a successful call with an
    empty result -- and conflating the two is the very confusion the compiled incidents are
    about.
    """
    failed = span.error is not None
    code: str | None = None
    if failed and span.error is not None:
        status = span.error.http_status
        code = (
            {429: "rate_limited", 500: "internal_error", 503: "service_unavailable"}.get(
                status or 0
            )
            or span.error.type
        )
    return {
        "tool": span.name,
        "arguments": dict(span.inputs),
        "ok": not failed,
        "error_code": code,
        "attempt": 1,
        "fault_kind": None,
        "rejected_by_schema": False,
        "result": {"error": span.error.model_dump(mode="json")} if failed else dict(span.outputs),
        "_order": _span_order(span),
    }


def _span_order(span: SpanNode) -> tuple[float, str]:
    """Order spans by start time, falling back to span id so the order is still total."""
    stamp = span.started_at.timestamp() if span.started_at is not None else 0.0
    return (stamp, span.span_id)


def _assistant_text(span: SpanNode) -> str:
    """Pull the assistant text out of an LLM span's recorded outputs.

    Neatlogs auto-instrumentation records LLM spans with provider-shaped payloads, so this
    checks the shapes actually captured in ``docs/preflight_outputs/`` before falling back
    to a JSON dump -- a dump is still searchable by a Detection regex, which is better than
    dropping the text entirely.
    """
    outputs = span.outputs
    for key in ("content", "text", "output", "completion", "response"):
        value = outputs.get(key)
        if isinstance(value, str):
            return value
    choices = outputs.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return str(message["content"])
            if isinstance(first.get("text"), str):
                return str(first["text"])
    return json.dumps(outputs, sort_keys=True, default=str) if outputs else ""


def _bare_tool_name(name: str, namespace: str | None) -> str:
    """Strip an MCP server prefix so predicates name tools as ``harness_spec.yaml`` does.

    A ``vf.Toolset`` advertises its tools as ``<server>_<tool>`` unless ``TOOL_PREFIX`` is
    ``None``. The compiled taskset sets it to ``None`` so the agent sees exactly the names
    the production harness declares (invariant 1), but a namespace is still stripped here so
    a differently-configured harness cannot change what a Detection matches.
    """
    bare = name.split(".")[-1]
    if namespace and bare.startswith(f"{namespace}_"):
        return bare[len(namespace) + 1 :]
    return bare


def _parse_json(raw: Any) -> Any:
    if raw is None or isinstance(raw, dict | list):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return raw
    return raw


def _looks_like_error(payload: Any) -> bool:
    return isinstance(payload, dict) and "error" in payload


def _error_code(payload: Any) -> str | None:
    if not _looks_like_error(payload):
        return None
    error = payload["error"]
    if isinstance(error, dict):
        code = error.get("code")
        return str(code) if code is not None else "upstream_error"
    return "upstream_error"


def _as_dict(call: Any) -> dict[str, Any]:
    if isinstance(call, dict):
        return call
    dump = getattr(call, "model_dump", None)
    if callable(dump):
        return dict(dump(mode="json"))
    return dict(vars(call))
