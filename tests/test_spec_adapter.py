"""``harness_spec.yaml`` -> agent inputs: tools, exemplars, retries, boundary guard.

All offline: no container, no inference, no optional extras. Byte-identity of the system
prompt has its own file (``test_harness_prompt_fidelity.py``).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from nl2vf.contracts import (
    Exemplar,
    ExemplarStep,
    HarnessSpec,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)
from nl2vf.harness import load_harness_spec
from nl2vf.runtime.spec_adapter import (
    BoundaryGuard,
    GuardContext,
    RetryPlan,
    exemplar_messages,
    openai_tools,
    tool_names,
    validators_for_tool,
)

ORDER_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "pattern": r"^ORD-[0-9]{6,}$"},
        "amount_cents": {"type": "integer", "minimum": 1, "maximum": 100000},
        "reason": {"type": "string", "enum": ["damaged", "goodwill"]},
        "note": {"type": "string", "minLength": 3},
        "dry_run": {"type": "boolean"},
    },
    "required": ["order_id", "amount_cents", "reason"],
    "additionalProperties": False,
}


@pytest.fixture
def spec() -> HarnessSpec:
    return HarnessSpec(
        system_prompt="SYSTEM PROMPT BODY",
        tools=[
            ToolSpec(
                name="issue_refund",
                description="Issue a refund.",
                json_schema=ORDER_SCHEMA,
                returns="Refund object.",
            ),
            ToolSpec(
                name="get_order",
                description="Read an order.",
                json_schema={"type": "object", "properties": {}, "required": []},
            ),
        ],
        pre_tool_validators=[
            PreToolValidator(
                name="refund_requires_order_read",
                tool="issue_refund",
                condition="a get_order call for arguments.order_id appears earlier",
                on_violation="OrderNotReadError: read the order first.",
                blocking=True,
            ),
            PreToolValidator(
                name="note_is_specific",
                tool="issue_refund",
                condition="the note names a concrete reason",
                on_violation="VagueNoteError: be specific.",
                blocking=False,
            ),
            PreToolValidator(
                name="audit_everything",
                tool="*",
                condition="always true",
                on_violation="AuditError",
                blocking=False,
            ),
        ],
        retry_policy=RetryPolicy(
            max_attempts=3,
            backoff_seconds=0.5,
            backoff_multiplier=2.0,
            jitter=False,
            retry_on_http_status=[429, 503],
            retry_on_error_types=["TimeoutError"],
        ),
        exemplars=[
            Exemplar(
                name="retry_then_refund",
                situation="The first call is rate limited.",
                user_input="Refund ORD-100482.",
                steps=[
                    ExemplarStep(
                        tool="get_order",
                        arguments={"order_id": "ORD-100482"},
                        observation="HTTP 429",
                        thought="Transient; retry.",
                    ),
                    ExemplarStep(tool=None, thought="Now report."),
                ],
                final_response="Refunded in full.",
            )
        ],
    )


# ----------------------------------------------------------------------- tools


def test_openai_tools_shape_and_order(spec: HarnessSpec) -> None:
    rendered = openai_tools(spec)
    assert [t["function"]["name"] for t in rendered] == ["issue_refund", "get_order"]
    assert tool_names(spec) == ["issue_refund", "get_order"]
    assert all(t["type"] == "function" for t in rendered)
    assert rendered[0]["function"]["parameters"] == ORDER_SCHEMA


def test_returns_is_folded_into_the_description(spec: HarnessSpec) -> None:
    rendered = openai_tools(spec)
    assert rendered[0]["function"]["description"] == "Issue a refund.\n\nReturns: Refund object."
    # A tool without `returns` keeps its description verbatim.
    assert rendered[1]["function"]["description"] == "Read an order."


# ------------------------------------------------------------------- exemplars


def test_exemplar_messages_alternate_user_assistant(spec: HarnessSpec) -> None:
    messages = exemplar_messages(spec)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Refund ORD-100482."
    body = messages[1]["content"]
    assert "[situation] The first call is rate limited." in body
    assert '[1] call: get_order({"order_id": "ORD-100482"})' in body
    assert "[1] observation: HTTP 429" in body
    assert body.endswith("Refunded in full.")


def test_exemplar_messages_carry_no_synthetic_tool_calls(spec: HarnessSpec) -> None:
    """Fabricated tool-call ids would pollute ``trace.nodes`` and confuse Gate 2A."""
    for message in exemplar_messages(spec):
        assert "tool_calls" not in message
        assert message["role"] in ("user", "assistant")


def test_no_exemplars_yields_no_messages() -> None:
    bare = HarnessSpec(system_prompt="x")
    assert exemplar_messages(bare) == []


# --------------------------------------------------------------------- retries


def test_retry_plan_schedule_is_exponential(spec: HarnessSpec) -> None:
    plan = RetryPlan(spec.retry_policy)
    assert plan.max_attempts == 3
    # max_attempts=3 -> two retryable attempts, delays 0.5 and 1.0.
    assert plan.schedule() == pytest.approx([0.5, 1.0])


def test_retry_plan_matches_status_and_error_type(spec: HarnessSpec) -> None:
    plan = RetryPlan(spec.retry_policy)
    assert plan.should_retry(attempt=1, http_status=429) is True
    assert plan.should_retry(attempt=1, http_status=404) is False
    assert plan.should_retry(attempt=1, error_type="TimeoutError") is True
    assert plan.should_retry(attempt=1, error_type="ValueError") is False
    # The final attempt never retries, however retryable the failure looks.
    assert plan.should_retry(attempt=3, http_status=429) is False


def test_retry_plan_jitter_is_bounded_and_deterministic() -> None:
    policy = RetryPolicy(max_attempts=4, backoff_seconds=1.0, backoff_multiplier=2.0, jitter=True)
    delays = [RetryPlan(policy, rng=random.Random(7)).delay_for(a) for a in (1, 2, 3)]
    # Jitter halves at most: never above the un-jittered delay, never below half of it.
    for attempt, delay in zip((1, 2, 3), delays, strict=True):
        base = 1.0 * 2.0 ** (attempt - 1)
        assert 0.5 * base <= delay <= base
    # Same seed, same call sequence, same delays -- so a failing retry run is reproducible.
    again = [RetryPlan(policy, rng=random.Random(7)).delay_for(a) for a in (1, 2, 3)]
    assert again == delays

    # A shared RNG still yields a bounded, varying sequence across successive attempts.
    shared = RetryPlan(policy, rng=random.Random(11))
    for attempt in (1, 2, 3):
        base = 1.0 * 2.0 ** (attempt - 1)
        assert 0.5 * base <= shared.delay_for(attempt) <= base


def test_retry_plan_rejects_attempt_zero(spec: HarnessSpec) -> None:
    with pytest.raises(ValueError, match="attempt must be >= 1"):
        RetryPlan(spec.retry_policy).delay_for(0)


# ------------------------------------------------------------- boundary guard


def test_validators_for_tool_includes_wildcards(spec: HarnessSpec) -> None:
    names = [v.name for v in validators_for_tool(spec, "issue_refund")]
    assert names == ["refund_requires_order_read", "note_is_specific", "audit_everything"]
    assert [v.name for v in validators_for_tool(spec, "get_order")] == ["audit_everything"]


def test_guard_rejects_unknown_tool(spec: HarnessSpec) -> None:
    outcome = BoundaryGuard(spec).check("drop_database", {})
    assert outcome.allowed is False
    assert outcome.violated == "<unknown-tool>"
    payload = json.loads(outcome.message or "{}")
    assert payload["error"]["code"] == "UnknownToolError"


@pytest.mark.parametrize(
    ("arguments", "needle"),
    [
        ({"amount_cents": 10, "reason": "damaged"}, "missing required property 'order_id'"),
        (
            {"order_id": "nope", "amount_cents": 10, "reason": "damaged"},
            "must match pattern",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": 0, "reason": "damaged"},
            "must be >= 1",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": 999999, "reason": "damaged"},
            "must be <= 100000",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": 10, "reason": "whatever"},
            "must be one of",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": 10, "reason": "damaged", "note": "x"},
            "at least 3 characters",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": 10, "reason": "damaged", "extra": 1},
            "unexpected property 'extra'",
        ),
        (
            {"order_id": "ORD-100482", "amount_cents": True, "reason": "damaged"},
            "must be integer, got boolean",
        ),
        (
            {"order_id": 100482, "amount_cents": 10, "reason": "damaged"},
            "must be string, got int",
        ),
    ],
)
def test_guard_enforces_the_declared_schema(
    spec: HarnessSpec, arguments: dict, needle: str
) -> None:
    """Tier 3: out-of-distribution arguments get a typed error, not hallucinated prose."""
    outcome = BoundaryGuard(spec).check("issue_refund", arguments)
    assert outcome.allowed is False
    assert outcome.violated == "<schema>"
    payload = json.loads(outcome.message or "{}")
    assert payload["error"]["code"] == "ToolArgumentSchemaError"
    assert needle in payload["error"]["problem"]


def test_guard_accepts_valid_arguments(spec: HarnessSpec) -> None:
    outcome = BoundaryGuard(spec).check(
        "issue_refund", {"order_id": "ORD-100482", "amount_cents": 4999, "reason": "damaged"}
    )
    assert outcome.allowed is True


def test_prose_validators_are_reported_unenforceable_not_silently_passed(
    spec: HarnessSpec,
) -> None:
    """The honesty requirement.

    ``PreToolValidator.condition`` is prose, so the guard cannot decide it. It must say
    so rather than let the call through as if the guardrail had been checked.
    """
    guard = BoundaryGuard(spec)
    assert set(guard.unbound) == {
        "refund_requires_order_read",
        "note_is_specific",
        "audit_everything",
    }
    outcome = guard.check(
        "issue_refund", {"order_id": "ORD-100482", "amount_cents": 1, "reason": "damaged"}
    )
    assert outcome.allowed is True
    assert set(outcome.unenforceable) == {
        "refund_requires_order_read",
        "note_is_specific",
        "audit_everything",
    }


def test_bound_blocking_predicate_refuses_with_the_spec_message(spec: HarnessSpec) -> None:
    guard = BoundaryGuard(spec)
    guard.bind("refund_requires_order_read", lambda ctx: False)
    outcome = guard.check(
        "issue_refund", {"order_id": "ORD-100482", "amount_cents": 1, "reason": "damaged"}
    )
    assert outcome.allowed is False
    assert outcome.violated == "refund_requires_order_read"
    assert outcome.message == "OrderNotReadError: read the order first."


def test_bound_non_blocking_predicate_is_advisory_only(spec: HarnessSpec) -> None:
    guard = BoundaryGuard(spec)
    guard.bind("note_is_specific", lambda ctx: False)
    outcome = guard.check(
        "issue_refund", {"order_id": "ORD-100482", "amount_cents": 1, "reason": "damaged"}
    )
    assert outcome.allowed is True
    assert outcome.advisory == ("note_is_specific",)


def test_bound_predicate_sees_arguments_and_history(spec: HarnessSpec) -> None:
    seen: list[GuardContext] = []

    def predicate(ctx: GuardContext) -> bool:
        seen.append(ctx)
        return True

    guard = BoundaryGuard(spec)
    guard.bind("refund_requires_order_read", predicate)
    history = [{"role": "assistant", "content": "reading order"}]
    guard.check(
        "issue_refund",
        {"order_id": "ORD-100482", "amount_cents": 1, "reason": "damaged"},
        history,
    )
    assert seen[0].tool == "issue_refund"
    assert seen[0].arguments["order_id"] == "ORD-100482"
    assert list(seen[0].history) == history


def test_binding_an_undeclared_validator_fails_loudly(spec: HarnessSpec) -> None:
    with pytest.raises(KeyError, match="no pre-tool validator named"):
        BoundaryGuard(spec).bind("does_not_exist", lambda ctx: True)


# ------------------------------------------------- against the real artifact


def test_adapter_works_on_the_repo_harness_spec(repo_root: Path) -> None:
    """Smoke the adapter against the real shipped artifact, not just a fixture."""
    real = load_harness_spec(repo_root / "harness_spec.yaml")
    rendered = openai_tools(real)
    assert len(rendered) == len(real.tools) >= 1
    guard = BoundaryGuard(real)

    # A well-formed issue_refund call passes the schema; its prose validators are
    # reported as unenforceable rather than quietly treated as satisfied.
    outcome = guard.check(
        "issue_refund",
        {
            "order_id": "ORD-100482",
            "amount_cents": 4999,
            "reason": "damaged",
            "policy_id": "POL-US-PHYS-30",
        },
    )
    assert outcome.allowed is True
    assert "refund_requires_policy_read" in outcome.unenforceable

    # A malformed order id is refused by the schema the artifact declares.
    bad = guard.check(
        "issue_refund",
        {"order_id": "ORD-1", "amount_cents": 4999, "reason": "damaged", "policy_id": "P"},
    )
    assert bad.allowed is False
    assert bad.violated == "<schema>"
