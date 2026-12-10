"""Which normalized span kinds count as which kind of evidence -- totally, and fail-loud.

Reward Layer 1 has to decide the same thing about a Neatlogs production trace that it decides
about a live rollout: *which spans are tool calls?* Getting that wrong is uniquely nasty,
because it does not look like a bug. A Detection rule written over tool calls that is fed a
span bucketed under a kind this module does not recognize simply never fires; Layer 1 then
disagrees with the production labels, and Gate 2A reports "our Detection rules are wrong"
when the real fault is span-kind bucketing.

Two separate problems, and this module only owns the second:

1. **Spelling.** The Neatlogs server renames five kinds on the ``get_trace_context`` read
   path (``AGENT``/``agent_action``, ``TOOL``/``tool_call``, ``RERANKER``/``re_ranker``,
   ``VECTOR_STORE``/``vector``, ``MCP_TOOL``/``mcp``) while ``search_traces`` returns the
   un-renamed uppercase kind for the *same* spans. Canonicalizing that is the extractor's
   job (Agent 2), and this subsystem deliberately does not duplicate the table: it consumes
   the already-normalized :class:`nl2vf.contracts.SpanKind` on
   :class:`~nl2vf.contracts.SpanNode` and never parses a raw MCP payload. One table, one
   owner.
2. **Role.** Given a normalized kind, is it a tool call, a retrieval, model output, or
   structure? That is a scoring question, so it lives here.

:func:`assert_roles_are_total` is what keeps (2) honest. It raises if ``SpanKind`` has a
member this module has not classified, so when Agent 0 and Agent 2 reconcile the enum -- it
currently has six members and the decorator accepts twelve kinds -- a newly-added
``MCP_TOOL`` or ``CHAIN`` cannot quietly drop out of the tool bucket. It fails at import
time, loudly, and someone decides where it belongs.

Members are looked up **by name**, so this module works against the enum as it is today and
against a wider one tomorrow without being edited in lockstep.
"""

from __future__ import annotations

from nl2vf.contracts import SpanKind

__all__ = [
    "MODEL_OUTPUT_KINDS",
    "OBSERVABLE_CALL_KINDS",
    "RETRIEVAL_KINDS",
    "STRUCTURAL_KINDS",
    "TOOL_CALL_KINDS",
    "assert_roles_are_total",
    "is_observable_call",
]


def _kinds(*names: str) -> frozenset[SpanKind]:
    """Resolve enum members by name, skipping any this contract version does not define."""
    return frozenset(
        member for member in (getattr(SpanKind, name, None) for name in names) if member is not None
    )


TOOL_CALL_KINDS: frozenset[SpanKind] = _kinds("TOOL", "MCP_TOOL")
"""Kinds that are a tool invocation.

``MCP_TOOL`` is here even though the current contract enum does not define it: an MCP tool
call *is* a tool call, and the day the enum gains the member it must already be in this
bucket rather than waiting to be noticed. (The server spells it ``mcp`` on the
``get_trace_context`` read path and ``MCP_TOOL`` on ``search_traces``; normalizing that is
Agent 2's table, not this one.)
"""

RETRIEVAL_KINDS: frozenset[SpanKind] = _kinds(
    "RETRIEVER", "VECTOR_STORE", "RERANKER", "EMBEDDING"
)
"""Kinds that fetch or rank context.

Treated as observable calls because the incidents this compiler targets include "an empty
retrieval read as a confirmed negative" -- a retrieval that returned nothing is evidence
about what the agent did, exactly as a tool error is.
"""

MODEL_OUTPUT_KINDS: frozenset[SpanKind] = _kinds("LLM", "EVALUATOR")
"""Kinds carrying generated text that a Detection regex may match.

``LLM`` is not a kind the Neatlogs decorator accepts -- it is rejected -- but LLM spans do
arrive from auto-instrumentation, and the normalized contract enum models them. Looked up by
name, so if the reconciled enum drops ``LLM`` this set shrinks instead of raising
``AttributeError`` at import.
"""

STRUCTURAL_KINDS: frozenset[SpanKind] = _kinds(
    "WORKFLOW", "AGENT", "CHAIN", "GUARDRAIL", "MEMORY"
)
"""Kinds that carry structure or policy rather than an observable call or a reply.

``GUARDRAIL`` is a real kind -- SPEC.md §9.7's claim that it does not exist was retracted by
its author. It is structural here rather than a tool call: a guardrail decision is something
the *harness* did, not something the agent invoked, and bucketing it as a tool call would
make ``tool_call_count_at_most`` assertions count framework activity as agent effort.
"""

OBSERVABLE_CALL_KINDS: frozenset[SpanKind] = TOOL_CALL_KINDS | RETRIEVAL_KINDS
"""Every kind that becomes an entry in a trace view's ``calls`` list."""


def assert_roles_are_total() -> None:
    """Raise if any :class:`SpanKind` member is unclassified.

    Called at import. Fails closed on purpose: an unclassified kind would be silently
    dropped from the ``calls`` list, a Detection over tool calls would stop firing on traces
    containing it, and Gate 2A would attribute the resulting disagreement to the Detection
    translation rather than to this bucketing.
    """
    classified = (
        TOOL_CALL_KINDS | RETRIEVAL_KINDS | MODEL_OUTPUT_KINDS | STRUCTURAL_KINDS
    )
    unclassified = sorted(member.value for member in SpanKind if member not in classified)
    if unclassified:
        raise RuntimeError(
            f"nl2vf.contracts.SpanKind has member(s) {unclassified} that "
            f"nl2vf.rewards.span_roles does not classify. This raises rather than ignoring "
            f"them: an unclassified kind drops out of a trace view's `calls` list, so a "
            f"Layer 1 Detection over tool calls silently stops firing on any trace "
            f"containing one -- and Gate 2A then reports the disagreement as 'the Detection "
            f"rules are wrong' when the real fault is span-kind bucketing. Add each member "
            f"to TOOL_CALL_KINDS, RETRIEVAL_KINDS, MODEL_OUTPUT_KINDS or STRUCTURAL_KINDS."
        )


def is_observable_call(kind: SpanKind) -> bool:
    """Whether a span of this kind becomes an observed call in a trace view."""
    return kind in OBSERVABLE_CALL_KINDS


assert_roles_are_total()
