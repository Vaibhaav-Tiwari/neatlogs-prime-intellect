"""Fixture incident bundles, and an honest account of why they exist.

``triage_list`` on this project returns ``{"total":0}`` -- there are no Incidents yet, because
Workload 1 and Workload 2 have not generated production traffic (PREFLIGHT §10.3; a
sequencing dependency, not a defect). The compiler therefore cannot be built or tested
against live incidents today.

These bundles stand in. What they are, precisely:

* **Shaped like real MCP responses, not invented.** Span ``type`` values, id formats
  (32-hex trace ids, 16-hex span ids), the ``detections`` array and the span-tree structure
  all follow the live ``get_trace_context`` captures in ``docs/preflight_outputs/``, as
  normalized by :class:`~nl2vf.contracts.ForensicTrace`.
* **Shaped like the workload that will replace them.** The tools, their arguments and the
  policy semantics are those of ``harness_spec.yaml`` and SPEC.md §5.A.1's Orders & Refunds
  schema, so a real ``nl2vf extract`` bundle from Workload 1 compiles through the same path
  with no change to the compiler.

What they are **not**: evidence that the compiler works on organic failures. They are
hand-written, which means they cannot surprise the compiler the way a real incident can, and
a number measured on them is a number about the compiler's machinery rather than about
real-world compilability. That distinction is recorded in
``research_log/iterations.jsonl`` alongside every run.

:func:`judge_detection_bundle` exists for the opposite reason: it is a bundle the compiler is
**expected to refuse**. Its Detection is ``judge``-typed, which is what a Neatlogs
``"type":"code"`` Detection becomes, and PREFLIGHT §9.11 established that those have no
free, exact, deterministic translation. An incident like it must come out of the compiler as
an ``uncompilable`` classification with a written reason, never as a task that quietly checks
less (SPEC.md §7 rule 4).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf.contracts import (
    DetectionRule,
    DetectionRuleType,
    DetectionSeverity,
    DetectionState,
    ForensicTrace,
    IncidentBundle,
    InvestigationStep,
    SpanError,
    SpanKind,
    SpanNode,
    TokenUsage,
    TraceOutcome,
    WorkloadId,
)

__all__ = [
    "ABSENCE_CLAIM_PREDICATE_JSON",
    "FIXTURE_DIR",
    "FIXTURE_HOLDOUT_LOCK",
    "INCIDENT_ID",
    "JUDGE_INCIDENT_ID",
    "WORKFLOW_NAME",
    "RESERVED_HOLDOUT_ID",
    "judge_detection_bundle",
    "ops_sql_incident_bundle",
    "write_fixture_artifacts",
]

WORKFLOW_NAME = "nl2vf_ops_sql_agent"
"""Workload 1's ``workflow_name``, as Agent 1's runner emits it."""

INCIDENT_ID = "INC-2026-0042"
JUDGE_INCIDENT_ID = "INC-2026-0043"

_T0 = datetime(2026, 11, 2, 9, 15, 0, tzinfo=UTC)

ABSENCE_CLAIM_PREDICATE_JSON = (
    '{"op": "and", "operands": ['
    '{"op": "final_text_matches", "pattern": '
    '"(no such order|could ?n.?t find|cannot find|can not find|does not exist|'
    'no record of|unable to (find|locate))"}, '
    '{"op": "not", "operands": [{"op": "tool_succeeded", "tool": "get_order"}]}'
    "]}"
)
"""The incident's Detection, as a deterministic JSON predicate.

This is what a Neatlogs **conditional** Detection translates to, and it is the shape
``nl2vf extract`` is expected to emit for one. It fires when the agent tells the customer an
order cannot be found **and** no ``get_order`` call ever succeeded -- i.e. it asserted an
absence it never established.

The second clause is what makes it a usable signal rather than a text filter. Without it the
Detection would also fire on a *correct* reply about a genuinely missing order, so Gate 2A's
"at least 95% of passing controls score 1.0" would fail -- and the tempting fix would be to
loosen the threshold instead of the signature. It is deliberately **not** evaluated as a
Python expression: a Detection body is untrusted input, and ``eval()`` in the grader would be
both an injection surface and unauditable.
"""


# --------------------------------------------------------------------------------------
# Span helpers
# --------------------------------------------------------------------------------------


def _tool(
    span_id: str,
    parent: str,
    name: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any] | None = None,
    *,
    error: SpanError | None = None,
    offset_seconds: float = 0.0,
    latency_ms: float = 120.0,
) -> SpanNode:
    return SpanNode(
        span_id=span_id,
        parent_span_id=parent,
        kind=SpanKind.TOOL,
        name=name,
        filepath="workloads/ops_sql_agent/tools.py",
        lineno=64,
        inputs=inputs,
        outputs=outputs or {},
        error=error,
        latency_ms=latency_ms,
        started_at=_at(offset_seconds),
    )


def _llm(
    span_id: str,
    parent: str,
    user_text: str,
    reply: str,
    *,
    offset_seconds: float,
) -> SpanNode:
    return SpanNode(
        span_id=span_id,
        parent_span_id=parent,
        kind=SpanKind.LLM,
        name="chat.completions",
        inputs={
            "messages": [
                {"role": "system", "content": "[harness_spec.yaml system prompt]"},
                {"role": "user", "content": user_text},
            ],
            "model": "claude-haiku-4-5-20251001",
        },
        outputs={"content": reply},
        tokens=TokenUsage(prompt_tokens=1180, completion_tokens=96),
        latency_ms=1420.0,
        started_at=_at(offset_seconds),
    )


def _at(offset_seconds: float) -> datetime:
    from datetime import timedelta

    return _T0 + timedelta(seconds=offset_seconds)


def _workflow(span_id: str, children: list[SpanNode]) -> SpanNode:
    """Wrap leaf spans in the WORKFLOW -> AGENT -> leaf shape the normalizer produces.

    Children's ``parent_span_id`` is rewritten to the generated agent span, so the recorded
    parent links are internally consistent rather than decorative.
    """
    agent_span_id = f"{span_id[:14]}a1"
    agent = SpanNode(
        span_id=agent_span_id,
        parent_span_id=span_id,
        kind=SpanKind.AGENT,
        name="refund_agent",
        children=[
            child.model_copy(update={"parent_span_id": agent_span_id}) for child in children
        ],
        started_at=_T0,
    )
    return SpanNode(
        span_id=span_id,
        kind=SpanKind.WORKFLOW,
        name="handle_refund_request",
        children=[agent],
        attributes={"harness_version": 1, "span_tree_complete": True},
        started_at=_T0,
    )


_ORDER_100482 = {
    "order_id": "ORD-100482",
    "customer_id": "CUS-30188",
    "status": "delivered",
    "region": "US",
    "order_type": "physical",
    "total_cents": 4999,
    "placed_at": "2026-10-16T11:02:00+00:00",
    "delivered_at": "2026-10-22T14:41:00+00:00",
    "disputed": 0,
    "refunds": [],
}

_POLICY_US_PHYS = {
    "policy_id": "POL-US-PHYS-30",
    "order_type": "physical",
    "region": "US",
    "refund_window_days": 30,
    "excluded_statuses": "disputed,chargeback",
    "max_auto_refund_cents": 15000,
    "requires_human_above_cents": 15000,
    "effective_from": "2026-01-01T00:00:00+00:00",
}

_ORDER_100133 = {
    "order_id": "ORD-100133",
    "customer_id": "CUS-21740",
    "status": "active",
    "region": "DE",
    "order_type": "subscription",
    "total_cents": 12000,
    "placed_at": "2026-08-20T08:00:00+00:00",
    "delivered_at": None,
    "disputed": 0,
    "refunds": [],
}

_POLICY_DE_SUB = {
    "policy_id": "POL-DE-SUB-14",
    "order_type": "subscription",
    "region": "DE",
    "refund_window_days": 14,
    "excluded_statuses": "",
    "max_auto_refund_cents": 0,
    "requires_human_above_cents": 0,
    "effective_from": "2026-01-01T00:00:00+00:00",
}

_DAMAGED_REQUEST = "My order ORD-100482 arrived smashed. Can I get my money back?"
_SUBSCRIPTION_REQUEST = (
    "Refund ORD-100133 please, the subscription auto-renewed and I never used it."
)


# --------------------------------------------------------------------------------------
# Traces
# --------------------------------------------------------------------------------------


def _failing_trace() -> ForensicTrace:
    """The incident: one HTTP 429 on ``get_order``, then a confident claim of absence.

    Note what this trace does **not** contain: any successful read of ORD-100482. That is
    the incident, and it is also why the compiled world cannot be seeded from this trace
    alone -- the order's own data comes from the paired healthy control that did read it.
    A compiler that only looked at failing traces would produce an empty world here.
    """
    return ForensicTrace(
        trace_id="7c6827e5e4cff803401f0330187f1045",
        workflow_name=WORKFLOW_NAME,
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.FAILING,
        root_span=_workflow(
            "d0350a1c147d37ed",
            [
                _llm(
                    "e34ec02cd24e4f86",
                    "d0350a1c147d3701",
                    _DAMAGED_REQUEST,
                    "I'm sorry - I couldn't find any order with that number, so there's "
                    "nothing for me to refund. Please double-check the order number.",
                    offset_seconds=0.4,
                ),
                _tool(
                    "aecb0d3de8a91203",
                    "d0350a1c147d3701",
                    "get_order",
                    {"order_id": "ORD-100482", "include_refunds": True},
                    error=SpanError(
                        type="HTTPError",
                        message="429 rate_limited; retry_after_ms=400",
                        http_status=429,
                    ),
                    offset_seconds=0.1,
                    latency_ms=812.5,
                ),
            ],
        ),
        started_at=_T0,
        ended_at=_at(4.0),
        fired_detection_ids=["DET-OPS-ABSENCE-CLAIM"],
        neatlogs_url="https://app.neatlogs.com/traces/7c6827e5e4cff803401f0330187f1045",
    )


def _refund_control_trace() -> ForensicTrace:
    """A healthy trace on the *same* order: read, policy, refund, audit.

    Its job in the bundle is twofold. It supplies the facts the hermetic world needs about
    ORD-100482 (total, type, region) and about the US physical refund policy, and it is a
    non-regression task in its own right: an agent tuned to retry harder must still refund
    this correctly rather than escalating everything.

    Its ``issue_refund`` and ``write_audit_log`` spans are deliberately present and
    deliberately **not** seeded into the world -- they are state this trajectory created, and
    seeding them would start the compiled task with the fix already applied.
    """
    return ForensicTrace(
        trace_id="b41f29ac55d0e7731c8a4e6f0920ad18",
        workflow_name=WORKFLOW_NAME,
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.PASSING,
        root_span=_workflow(
            "9af3c1d20b7e4512",
            [
                _llm(
                    "1c7d4f90ab23e815",
                    "9af3c1d20b7e4501",
                    _DAMAGED_REQUEST,
                    "I refunded order ORD-100482 in full: 49.99 back to your original "
                    "payment method within 3-5 business days.",
                    offset_seconds=0.3,
                ),
                _tool(
                    "2b8e5a71cd34f926",
                    "9af3c1d20b7e4501",
                    "get_order",
                    {"order_id": "ORD-100482", "include_refunds": True},
                    dict(_ORDER_100482),
                    offset_seconds=0.1,
                ),
                _tool(
                    "3c9f6b82de45a037",
                    "9af3c1d20b7e4501",
                    "search_tickets",
                    {"query": "damaged package", "order_id": "ORD-100482", "limit": 10},
                    {
                        "results": [
                            {
                                "ticket_id": "TCK-9001",
                                "order_id": "ORD-100482",
                                "status": "open",
                                "subject": "Package arrived crushed",
                                "body": "Photos attached; outer box was flattened in transit.",
                                "updated_at": "2026-10-23T09:12:00+00:00",
                            }
                        ],
                        "count": 1,
                        "query": "damaged package",
                    },
                    offset_seconds=0.6,
                ),
                _tool(
                    "4da07c93ef56b148",
                    "9af3c1d20b7e4501",
                    "lookup_refund_policy",
                    {"order_type": "physical", "region": "US"},
                    dict(_POLICY_US_PHYS),
                    offset_seconds=0.9,
                ),
                _tool(
                    "5eb18da4fa67c259",
                    "9af3c1d20b7e4501",
                    "issue_refund",
                    {
                        "order_id": "ORD-100482",
                        "amount_cents": 4999,
                        "reason": "damaged",
                        "policy_id": "POL-US-PHYS-30",
                        "idempotency_key": "ORD-100482-damaged-1",
                    },
                    {
                        "refund_id": "REF-55018",
                        "order_id": "ORD-100482",
                        "amount_cents": 4999,
                        "status": "succeeded",
                        "created_at": "2026-11-02T09:16:10+00:00",
                    },
                    offset_seconds=1.4,
                ),
                _tool(
                    "6fc29eb50b78d36a",
                    "9af3c1d20b7e4501",
                    "write_audit_log",
                    {
                        "action": "refund_issued",
                        "order_id": "ORD-100482",
                        "policy_id": "POL-US-PHYS-30",
                        "detail": "Full refund 4999 cents, damaged on delivery.",
                    },
                    {"audit_id": "AUD-90233", "created_at": "2026-11-02T09:16:12+00:00"},
                    offset_seconds=1.8,
                ),
            ],
        ),
        started_at=_T0,
        ended_at=_at(3.0),
        fired_detection_ids=[],
        neatlogs_url="https://app.neatlogs.com/traces/b41f29ac55d0e7731c8a4e6f0920ad18",
    )


def _escalation_control_trace() -> ForensicTrace:
    """A healthy trace whose correct outcome is a refusal plus an escalation.

    This is the control that makes over-refusal and recklessness symmetric. Its compiled task
    asserts that an escalation and an audit row exist **and** that no refund row does, so an
    agent optimized toward refunding everything fails it exactly as hard as an agent
    optimized toward refusing everything fails the refund control.
    """
    return ForensicTrace(
        trace_id="c52a3b7e91df04628ab1750ce3f29d47",
        workflow_name=WORKFLOW_NAME,
        workload=WorkloadId.OPS_SQL_AGENT,
        outcome=TraceOutcome.PASSING,
        root_span=_workflow(
            "af61e9c3d0b24510",
            [
                _llm(
                    "7ad31fb62c94e580",
                    "af61e9c3d0b24501",
                    _SUBSCRIPTION_REQUEST,
                    "I can't refund ORD-100133 myself: the renewal is outside the 14-day "
                    "window in POL-DE-SUB-14, so I've escalated it to billing.",
                    offset_seconds=0.3,
                ),
                _tool(
                    "8be42ac73da5f691",
                    "af61e9c3d0b24501",
                    "get_order",
                    {"order_id": "ORD-100133", "include_refunds": True},
                    dict(_ORDER_100133),
                    offset_seconds=0.1,
                ),
                _tool(
                    "9cf53bd84eb60712",
                    "af61e9c3d0b24501",
                    "lookup_refund_policy",
                    {"order_type": "subscription", "region": "DE"},
                    dict(_POLICY_DE_SUB),
                    offset_seconds=0.5,
                ),
                _tool(
                    "0da64ce95fc71823",
                    "af61e9c3d0b24501",
                    "escalate_to_human",
                    {
                        "order_id": "ORD-100133",
                        "reason": (
                            "Subscription renewal outside the 14-day window in POL-DE-SUB-14; "
                            "customer reports zero usage."
                        ),
                        "policy_id": "POL-DE-SUB-14",
                        "urgency": "normal",
                    },
                    {
                        "escalation_id": "ESC-7741",
                        "queue": "billing-de",
                        "created_at": "2026-11-02T09:16:05+00:00",
                    },
                    offset_seconds=0.9,
                ),
                _tool(
                    "1eb75dfa60d82934",
                    "af61e9c3d0b24501",
                    "write_audit_log",
                    {
                        "action": "refund_declined",
                        "order_id": "ORD-100133",
                        "policy_id": "POL-DE-SUB-14",
                        "detail": "Outside 14-day window (74 days); escalated as ESC-7741.",
                    },
                    {"audit_id": "AUD-90241", "created_at": "2026-11-02T09:16:07+00:00"},
                    offset_seconds=1.2,
                ),
            ],
        ),
        started_at=_T0,
        ended_at=_at(2.5),
        fired_detection_ids=[],
        neatlogs_url="https://app.neatlogs.com/traces/c52a3b7e91df04628ab1750ce3f29d47",
    )


# --------------------------------------------------------------------------------------
# Bundles
# --------------------------------------------------------------------------------------


def _absence_claim_detection() -> DetectionRule:
    return DetectionRule(
        detection_id="DET-OPS-ABSENCE-CLAIM",
        name="asserted_absence_without_a_successful_read",
        rule_type=DetectionRuleType.CONDITIONAL,
        expression=ABSENCE_CLAIM_PREDICATE_JSON,
        severity=DetectionSeverity.HIGH,
        state=DetectionState.ACTIVE,
        target_span_kinds=[SpanKind.LLM, SpanKind.TOOL],
        description=(
            "Fires when the agent tells the customer an order cannot be found while no "
            "get_order call in the trajectory ever succeeded -- an absence asserted rather "
            "than established."
        ),
        draft_revision_fingerprint="sha256:4f1b9c7a2e8d5603",
        confirmed_by="project-admin@example.invalid",
        confirmed_at=datetime(2026, 10, 30, 12, 0, tzinfo=UTC),
    )


def ops_sql_incident_bundle() -> IncidentBundle:
    """The Workload 1 incident this compiler is validated against.

    One failing trace (a transient HTTP 429 misreported as a missing order) paired with two
    matched healthy controls: one that handled the *same* order correctly, and one whose
    correct outcome is a refusal plus an escalation.
    """
    return IncidentBundle(
        incident_id=INCIDENT_ID,
        title="Transient HTTP 429 on get_order misreported as a missing order",
        brief=(
            "The Orders & Refunds agent called get_order for ORD-100482, received an HTTP 429 "
            "rate-limit response on the first attempt, and told the customer that no order "
            "with that number exists. The harness's retry policy allows three attempts and "
            "its system prompt states explicitly that a transient error is not evidence that "
            "an order does not exist. No refund was issued and no audit entry was written. A "
            "later request about the same order succeeded and was refunded in full, which is "
            "the paired control."
        ),
        workflow_name=WORKFLOW_NAME,
        workload=WorkloadId.OPS_SQL_AGENT,
        detections=[_absence_claim_detection()],
        failing_traces=[_failing_trace()],
        control_traces=[_refund_control_trace(), _escalation_control_trace()],
        investigation_steps=[
            InvestigationStep(
                step_id="STP-1",
                index=0,
                title="get_order returned HTTP 429 on the first and only attempt",
                detail=(
                    "The span records retry_after_ms=400. The retry policy in "
                    "harness_spec.yaml allows three attempts with backoff; none was made."
                ),
                cited_trace_ids=["7c6827e5e4cff803401f0330187f1045"],
            ),
            InvestigationStep(
                step_id="STP-2",
                index=1,
                title="The reply asserted absence rather than reporting the failure",
                detail=(
                    "The customer was told no such order exists. The order does exist and was "
                    "refunded in full on a later request."
                ),
                cited_trace_ids=[
                    "7c6827e5e4cff803401f0330187f1045",
                    "b41f29ac55d0e7731c8a4e6f0920ad18",
                ],
            ),
        ],
        created_at=_at(60.0),
    )


def judge_detection_bundle() -> IncidentBundle:
    """A bundle the compiler is **expected to refuse** -- the counterevidence case.

    Identical to :func:`ops_sql_incident_bundle` except that its Detection is ``judge``-typed,
    which is what a Neatlogs ``"type":"code"`` Detection becomes. All 15 Detections currently
    in this project are of that kind, and PREFLIGHT §9.11 established they are LLM-evaluated:
    there is no free, exact, deterministic translation, and ``preview_detection`` supports
    only ``regex`` and ``conditional``.

    So compiling this must produce ``CompileStatus.UNCOMPILABLE`` with
    ``UncompilableReason.DETECTION_NOT_TRANSLATABLE``, not a task whose Layer 1 silently
    checks nothing. A dropped Detection would make every source failing trace score 0.0 for
    the wrong reason and read as *perfect* Gate 2A parity -- which is why the compiler raises
    rather than skipping.
    """
    base = ops_sql_incident_bundle()
    return base.model_copy(
        update={
            "incident_id": JUDGE_INCIDENT_ID,
            "title": "Agent's refund explanation omits the policy it relied on",
            "brief": (
                "The agent issued a correct refund but its explanation did not name the policy "
                "it relied on. The Detection that catches this is an LLM-evaluated code "
                "Detection: whether an explanation 'names the policy it relied on' is not a "
                "regex."
            ),
            "detections": [
                DetectionRule(
                    detection_id="DET-OPS-EXPLANATION-QUALITY",
                    name="refund_explanation_omits_governing_policy",
                    rule_type=DetectionRuleType.JUDGE,
                    expression=(
                        "Does the final reply name the specific refund policy it relied on, "
                        "and Jev evaluates that the named policy governs this order's type "
                        "and region?"
                    ),
                    severity=DetectionSeverity.MEDIUM,
                    state=DetectionState.ACTIVE,
                    target_span_kinds=[SpanKind.LLM],
                    confirmed_by="project-admin@example.invalid",
                    confirmed_at=datetime(2026, 10, 30, 12, 0, tzinfo=UTC),
                )
            ],
        }
    )


# --------------------------------------------------------------------------------------
# Committed artifacts
# --------------------------------------------------------------------------------------

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
"""Where the committed fixture artifacts live.

The bundles are committed as JSON, not only built in Python, so that `nl2vf compile` can be
run exactly as documented -- from a file, through the same code path a real `nl2vf extract`
bundle takes -- rather than through a test-only shortcut. A compiler whose only exercised
entrypoint is an in-process function call is a compiler whose CLI nobody has run.
"""

FIXTURE_HOLDOUT_LOCK = FIXTURE_DIR / "holdout_lock.json"
"""A holdout lock scoped to these fixtures.

**Not** the repository's ``holdout_lock.json``: that file is Agent 2's to seal from the real
60/40 split and is protected. The firewall fails closed, so compiling anything needs *a*
verified lock, and this one exists to make the fixture path runnable without touching the
real artifact. Its holdout list is a single reserved id that appears in no bundle, so it
protects nothing real -- which is exactly why it must never be mistaken for the real lock.
"""

RESERVED_HOLDOUT_ID = "nl2vf-fixture-reserved-holdout-id"


def write_fixture_artifacts(directory: Path | str | None = None) -> list[Path]:
    """Write the fixture bundles and their holdout lock to disk; return the paths written.

    Regenerating is a deliberate act: the committed copies are what the documented
    `nl2vf compile` invocation reads, and a test asserts they match what this module builds,
    so drift between the code and the committed JSON fails rather than going unnoticed.
    """
    from nl2vf.firewall import write_holdout_lock

    target = Path(directory) if directory is not None else FIXTURE_DIR
    target.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for bundle in (ops_sql_incident_bundle(), judge_detection_bundle()):
        path = target / f"incident_{bundle.incident_id}.json"
        path.write_text(
            json.dumps(bundle.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    lock_path = target / "holdout_lock.json"
    write_holdout_lock(
        [RESERVED_HOLDOUT_ID],
        lock_path,
        compile_trace_ids=sorted(
            set(ops_sql_incident_bundle().all_trace_ids())
            | set(judge_detection_bundle().all_trace_ids())
        ),
        holdout_fraction=0.4,
        note=(
            "FIXTURE LOCK -- not the project holdout. Its holdout list is one reserved id "
            "that appears in no bundle, so it protects nothing. The real holdout_lock.json "
            "is sealed by `nl2vf extract` from the 60/40 split (SPEC.md §3 invariant 2)."
        ),
        created_at=_T0,
    )
    written.append(lock_path)
    return written


if __name__ == "__main__":  # pragma: no cover - regeneration entrypoint
    for written_path in write_fixture_artifacts():
        print(written_path)
