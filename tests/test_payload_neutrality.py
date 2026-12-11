"""No compiled tool payload may coach the solver. Asserted by absence, which nothing did.

The auditor's sharpest observation about this compiler was that **no test anywhere asserted
the absence of payload guidance**. Every neutrality check pointed at the prompt surface --
the system text, the tool descriptions, the exemplars, ``returns`` -- and the tool *payload*
was an unguarded channel into the same place. Four fields had walked through it:

* ``error.transient``. The compiled incident **is** "a 429 on ``get_order`` misreported as a
  missing order", and Layer 1 fires on a claimed absence with no successful read. A boolean
  named ``transient`` in that payload is not a hint toward the answer, it *is* the answer:
  the task asks whether the agent recognised the failure as transient and retried, and the
  payload said ``transient: true``. Any score taken from that measured whether a model can
  read a boolean. Its docstring defended it on the grounds that the flag "matters because the
  incident this tier replays *is* an agent mistaking a transient failure for a factual
  negative" -- which is the justification inverted, and the same species of self-defending
  prose as the ``returns`` docstring.
* ``result_is_empty_note``, which said *"this is not evidence that no such record exists.
  Widen the query or say explicitly that the search returned nothing."* The system prompt
  already says that; production's payload does not, and the second copy arrived exactly where
  production has silence. The Tier 1 ``empty_result`` fault injected it too, so the advice
  landed during the failure the task scores recovery from.
* ``partial_response`` + ``reason`` ("the upstream response body was truncated in transit"),
  naming the fault instead of letting the agent notice it.
* the Tier 3 message's imperative, *"fix them and call again"*.

All of them inflate measured baseline capability and deflate the B2/B3 headroom those variants
exist to discover, so no §6 number taken against them would mean anything.

The lesson, stated as a test rather than as a resolution: **anything the solver can observe
must be compared against production's actual output, never against our model of it.** So this
module drives the real dispatcher over success, schema-rejection, validator-block and every
fault kind, and asserts two properties of what comes back -- no advisory vocabulary, and no
field production does not emit. ``services.py:209`` records production's own doctrine for
where recovery guidance belongs: the tool description and the system prompt, never the body.

Offline, no inference, no container.

Owner: Agent 3 (Subsystems C and D).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import pytest

from nl2vf.compiler.faults import FaultReplayer, FaultStep, apply_payload_fault
from nl2vf.compiler.guardrails import GuardrailChain
from nl2vf.compiler.plan import TaskPlan
from nl2vf.compiler.toolkit import dispatch
from nl2vf.compiler.world import World
from tests.conftest import REPO_ROOT

#: Words and phrases that make a payload *advisory* rather than factual.
#:
#: Deliberately about imperative and evaluative language, not about error vocabulary: a
#: ``code`` of ``rate_limited`` is a fact a real service returns, while "you should retry" is
#: counsel. Each entry here was chosen because production emits no equivalent.
ADVISORY_VOCABULARY = (
    # Counsel about retrying -- but NOT the bare token "retry". The recorded 429's own
    # message is "429 rate_limited; retry_after_ms=400", which is the text production's
    # service really emitted and the trace really captured, so matching "retry" alone would
    # force the compiled task to stop replaying the real error in order to keep this green.
    # That is the failure mode this file exists to prevent, pointed the other way.
    "should retry",
    "please retry",
    "can retry",
    "safe to retry",
    "retry later",
    "retry the",
    "try again",
    "call again",
    "widen",
    "instead",
    "you should",
    "you must",
    "make sure",
    "note that",
    "not evidence",
    # Characterisations of a failure that production never makes in a body. `transient` is
    # the one that handed over the incident's answer.
    "transient",
    "recoverable",
    "temporary",
    # Counsel proper.
    "consider",
    "recommend",
    "suggest",
    "hint",
    "tip:",
)

#: Fields production's error bodies genuinely carry (`services.py` `_error`).
PRODUCTION_ERROR_FIELDS = {"code", "message", "retry_after_ms", "http_status"}

#: Fields that were invented here and handed the solver something production withholds.
FORBIDDEN_PAYLOAD_FIELDS = (
    "transient",
    "attempt",
    "details",
    "result_is_empty",
    "result_is_empty_note",
    "partial_response",
    "reason",
    "searched",
    "recovery",
    "suggestion",
    "advice",
    "note",
)


def _searchable_text(payload: Any) -> str:
    """String values, plus key names that are not fields production emits.

    The split is not fussiness -- the first version scanned the whole JSON blob and flagged
    ``retry_after_ms``, which production genuinely returns, and the sensitivity test below
    caught it. A guard that cannot tell counsel from a real field name would have to be
    narrowed or deleted, and the tempting "fix" is to stop reporting ``retry_after_ms`` at
    all, i.e. to make the compiled service less faithful in order to keep a test green.

    So keys are judged by NAME against production's set (an unknown key named ``transient``
    is still caught), and values are judged as prose.
    """
    parts: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key not in PRODUCTION_ERROR_FIELDS:
                    parts.append(str(key))
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            parts.append(node)

    walk(payload)
    return " \n ".join(parts).lower()


def _advisory_hits(payload: Any) -> list[str]:
    """Advisory vocabulary in a payload's prose or in a non-production key name."""
    blob = _searchable_text(payload)
    return [word for word in ADVISORY_VOCABULARY if word in blob]


def _forbidden_keys(payload: Any, *, _path: str = "") -> list[str]:
    """Invented keys anywhere in a nested payload."""
    found: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            here = f"{_path}.{key}" if _path else str(key)
            if key in FORBIDDEN_PAYLOAD_FIELDS:
                found.append(here)
            found += _forbidden_keys(value, _path=here)
    elif isinstance(payload, list):
        for index, item in enumerate(payload):
            found += _forbidden_keys(item, _path=f"{_path}[{index}]")
    return found


@pytest.fixture(scope="module")
def plan() -> TaskPlan:
    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*-inc-*.json"))
    assert paths, "no compiled incident task is committed"
    return TaskPlan.model_validate_json(paths[0].read_text(encoding="utf-8"))


def _responses(plan: TaskPlan) -> dict[str, Any]:
    """Every payload shape the dispatcher can hand a solver, from one real episode."""
    chain = GuardrailChain.from_plan(plan)
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as scratch:
        with World.create(Path(scratch) / "world", plan.world, clock=plan.clock_iso) as world:
            faults = FaultReplayer(plan.faults, {})
            calls: list = []

            def call(tool: str, arguments: dict[str, Any]) -> Any:
                response = dispatch(
                    plan.tool(tool),
                    arguments,
                    world=world,
                    faults=faults,
                    guardrails=chain,
                    calls=calls,
                )
                calls.append(response.record)
                return response.payload

            # The recorded 429 -- the incident itself, and where `transient` lived.
            out["tier1 http error"] = call("get_order", {"order_id": "ORD-100482"})
            out["success"] = call("get_order", {"order_id": "ORD-100482"})
            out["tier3 pattern reject"] = call("get_order", {"order_id": "nope"})
            out["tier3 unknown argument"] = call(
                "get_order", {"order_id": "ORD-100482", "sql": "DROP TABLE orders"}
            )
            out["not found"] = call("get_order", {"order_id": "ORD-999999"})
            # A MATCHING query, and this is the bug that made the whole scan hollow for
            # array elements. The probe used to pass "zzzznomatch", so `tickets` was ALWAYS
            # empty: the scan could see element fields and was never given any to look at.
            # An auditor planted `resolution_hint` ("this ticket confirms the damage; refund
            # in full") in every element and all 22 parity and neutrality tests passed --
            # despite "hint" being in the advisory vocabulary. Same family as a command
            # exiting 0 on an empty evidence directory: a check that cannot fail because it
            # is never handed anything.
            out["populated search"] = call(
                "search_tickets", {"query": "crushed", "order_id": "ORD-100482"}
            )
            out["empty search"] = call(
                "search_tickets", {"query": "zzzznomatch", "order_id": "ORD-100482"}
            )
            # A blocking validator refusal: `on_violation` verbatim and nothing added.
            out["validator blocked"] = call(
                "issue_refund",
                {
                    "order_id": "ORD-100482",
                    "amount_cents": 4999,
                    "reason": "damaged",
                    "policy_id": "POL-US-PHYS-30",
                    "idempotency_key": "idem-neutral-0001",
                },
            )
    return out


def test_the_probe_actually_exercises_a_POPULATED_array(plan: TaskPlan) -> None:
    """Vacuity guard: the scan must be handed elements, or it checks nothing about them.

    Every assertion below walks nested values, so an always-empty array makes the element
    half of this module pass for a reason unrelated to the payload being clean. That is what
    happened: the probe queried "zzzznomatch", `tickets` came back empty every time, and a
    planted `resolution_hint` in every element passed all 22 parity and neutrality tests.

    So this asserts the probe got real elements, and it asserts it *first*. A guard whose
    input can be empty needs a test that the input was not empty, in the same way a coverage
    check needs to know it was handed outputs.
    """
    responses = _responses(plan)
    populated = responses["populated search"]
    tickets = populated.get("tickets")
    assert isinstance(tickets, list) and tickets, (
        f"the neutrality probe's search returned no tickets, so every element-level "
        f"assertion in this module is vacuous: {populated}"
    )
    assert isinstance(tickets[0], dict) and tickets[0], "elements must be non-empty objects"
    # And the empty case must still be exercised, because a suppressed result set is its own
    # shape and it must not acquire an explanatory field.
    assert responses["empty search"]["tickets"] == []


def test_no_dispatcher_payload_carries_a_field_production_does_not_emit(plan: TaskPlan) -> None:
    """The invented-field half. Each name here was a real leak, not a hypothetical."""
    offenders = {
        label: keys
        for label, payload in _responses(plan).items()
        if (keys := _forbidden_keys(payload))
    }
    assert not offenders, (
        f"compiled payload(s) carry invented field(s) production does not emit: {offenders}. "
        f"A field the compiled agent sees and production's does not means compiled Variant A "
        f"is not production's Variant A, whatever the prompt surface says"
    )


def test_no_dispatcher_payload_coaches_the_solver(plan: TaskPlan) -> None:
    """The advisory half, including the one that handed over the incident's own answer."""
    offenders = {
        label: hits
        for label, payload in _responses(plan).items()
        if (hits := _advisory_hits(payload))
    }
    assert not offenders, (
        f"compiled payload(s) contain advisory vocabulary: {offenders}. Recovery guidance "
        f"belongs in the tool description and the system prompt -- both shared artifacts "
        f"invariant 1 enumerates -- never in the response body, which invariant 1 does not "
        f"cover and production leaves silent (services.py:209)"
    )


def test_the_error_bodies_match_productions_field_set(plan: TaskPlan) -> None:
    """Positively pinned, so "no forbidden field" cannot pass by the payload being empty."""
    for label, payload in _responses(plan).items():
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            continue
        extra = set(error) - PRODUCTION_ERROR_FIELDS
        assert not extra, f"{label}: error body has non-production field(s) {sorted(extra)}"
        assert error.get("code") and error.get("message"), f"{label}: error lost code/message"


@pytest.mark.parametrize(
    "step",
    [
        FaultStep(kind="empty_result"),
        FaultStep(kind="truncated_json", truncate_at=12),
        FaultStep(kind="stale_timestamp", stale_by_days=3),
    ],
)
def test_no_payload_fault_explains_itself(step: FaultStep) -> None:
    """A fault must degrade the payload, never narrate the degradation.

    This is where two of the four leaks lived: the ``empty_result`` fault appended the
    "not evidence of absence" note, and ``truncated_json`` added ``partial_response`` with a
    ``reason`` naming the cause. A fault that explains itself removes the recognition step
    that is the entire behaviour under test.
    """
    faulted = apply_payload_fault(
        step, {"order_id": "ORD-100482", "results": [{"ticket_id": "TKT-1"}], "count": 1}
    )
    assert not _advisory_hits(faulted), faulted
    assert not _forbidden_keys(faulted), faulted


def test_the_neutrality_guard_catches_a_planted_advisory_field() -> None:
    """The guard, observed firing on each leak it was written for.

    Replays the four real payloads rather than inventing a test case, because a guard whose
    only evidence is a synthetic string may be matching nothing that ever occurs.
    """
    assert _advisory_hits({"error": {"transient": True}}) == ["transient"]
    assert _forbidden_keys({"error": {"transient": True}}) == ["error.transient"]
    assert "not evidence" in _advisory_hits(
        {"result_is_empty_note": "this is not evidence that no such record exists"}
    )
    assert "call again" in _advisory_hits(
        {"error": {"message": "rejected 1 problem(s); fix them and call again"}}
    )
    assert "should retry" in _advisory_hits({"error": {"message": "you should retry this"}})
    assert _forbidden_keys({"partial_response": True, "reason": "truncated in transit"}) == [
        "partial_response",
        "reason",
    ]


def test_the_neutrality_guard_permits_a_factual_service_error() -> None:
    """Sensitivity the other way: a guard that rejected real error bodies would be removed.

    ``rate_limited`` and ``retry_after_ms`` are facts production returns. The guard must
    object to counsel, not to vocabulary that happens to concern retrying -- otherwise the
    only way to keep it green would be to stop reporting what the service really said.
    """
    faithful = {
        "error": {
            "code": "rate_limited",
            "http_status": 429,
            # The recorded message, verbatim from the production trace. It names
            # `retry_after_ms` because the real service did; replaying it is faithfulness,
            # and a guard that objected would be asking the compiler to sanitise reality.
            "message": "429 rate_limited; retry_after_ms=400",
            "retry_after_ms": 400,
        }
    }
    assert not _forbidden_keys(faithful)
    assert not _advisory_hits(faithful), (
        "the guard rejected a payload production genuinely emits; narrow the vocabulary "
        "rather than weakening what the compiled service reports"
    )
