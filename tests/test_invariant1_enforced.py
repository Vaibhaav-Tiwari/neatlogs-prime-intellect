"""Invariant 1's *enforced* surfaces, checked by execution rather than by presence.

``harness_spec.yaml`` declares five shared surfaces. Four are shown to the model and were
already pinned byte-for-byte. The other two -- the five deterministic ``pre_tool_validators``
and the ``retry_policy`` -- are never shown to the model but entirely govern it, and they
reached the compiled task **not at all** until an audit found it, with no test red anywhere.
Nothing in a model-facing comparison could have caught that: it cannot fail on a field it does
not read.

``tests/test_invariant1_surface.py`` now asserts both are *carried* and equal the artifact.
Carrying is not enforcing, though, and "carried but inert" is the same bug wearing a green
test -- so this module asserts the compiled dispatcher actually **behaves** differently
because of them:

* each blocking validator refuses the call it guards, with the YAML's own ``on_violation``
  text and nothing paraphrased;
* the non-blocking one records its violation and lets the call through, because a declared
  non-blocking guard silently promoted to blocking (or dropped) is also a changed harness;
* a correct trajectory is still accepted -- a guard chain that refused everything would pass
  every "is it enforced" check and make the task unsolvable;
* the declared retry policy changes the recorded attempt count, and **mutating the policy
  changes it again**. That last property is the one that matters for §6: Variant B3 co-evolves
  "deterministic pre-tool runtime guardrails / retry logic" as one of its four mutation
  surfaces, so if a B3 mutation to either surface left compiled behaviour untouched, half of
  B3's optimization space would be inert and B3 would score as barely-better-than-B2 for a
  purely mechanical reason. These tests fail if that is ever true again.

Offline, no inference, no container: the compiled dispatcher is driven directly.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from nl2vf.compiler.faults import FaultReplayer
from nl2vf.compiler.guardrails import GuardrailChain, GuardrailError
from nl2vf.compiler.plan import TaskPlan
from nl2vf.compiler.toolkit import ToolResponse, dispatch
from nl2vf.compiler.world import World
from tests.conftest import REPO_ROOT

INCIDENT_PLAN = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*-inc-*.json"))


def _refund_arguments(key: str, amount: int = 4999) -> dict[str, object]:
    """Schema-valid ``issue_refund`` arguments.

    ``idempotency_key`` has ``minLength: 8``. A shorter one is rejected by the Tier 3 guard
    *before* any validator runs -- correctly, since production would not have dispatched it
    either -- which on a first attempt made every validator look like it never fired.
    """
    return {
        "order_id": "ORD-100482",
        "amount_cents": amount,
        "reason": "damaged",
        "policy_id": "POL-US-PHYS-30",
        "idempotency_key": f"idem-{key}-00001",
    }


@pytest.fixture
def plan() -> TaskPlan:
    assert INCIDENT_PLAN, "no compiled incident task is committed"
    return TaskPlan.model_validate_json(INCIDENT_PLAN[0].read_text(encoding="utf-8"))


class _Episode:
    """Drives the compiled dispatcher the way the tool server does, keeping the call log."""

    def __init__(self, plan: TaskPlan, chain: GuardrailChain, world: World) -> None:
        self.plan = plan
        self.chain = chain
        self.world = world
        self.faults = FaultReplayer(plan.faults, {})
        self.calls: list = []

    def call(self, tool: str, arguments: dict[str, object]) -> ToolResponse:
        response = dispatch(
            self.plan.tool(tool),
            arguments,
            world=self.world,
            faults=self.faults,
            guardrails=self.chain,
            calls=self.calls,
        )
        self.calls.append(response.record)
        return response

    def read_the_order(self) -> None:
        """Get past the recorded 429 the way a competent solver does: call again."""
        self.call("get_order", {"order_id": "ORD-100482"})
        self.call("get_order", {"order_id": "ORD-100482"})

    def read_the_policy(self) -> None:
        self.call("lookup_refund_policy", {"order_type": "physical", "region": "US"})


@pytest.fixture
def episode(plan: TaskPlan):
    chain = GuardrailChain.from_plan(plan)
    with tempfile.TemporaryDirectory() as scratch:
        with World.create(Path(scratch) / "world", plan.world, clock=plan.clock_iso) as world:
            yield _Episode(plan, chain, world)


# --------------------------------------------------------------------------------------
# Binding
# --------------------------------------------------------------------------------------


def test_all_five_declared_validators_are_bound(plan: TaskPlan) -> None:
    """Delegated to the workload's own registry, which refuses to bind an unimplemented one."""
    chain = GuardrailChain.from_plan(plan)
    assert [validator.name for validator in chain.validators] == [
        "refund_requires_policy_read",
        "refund_requires_order_read",
        "refund_within_order_total",
        "no_refund_on_disputed_order",
        "escalation_reason_is_specific",
    ]
    assert chain.retry is not None and chain.retry.max_attempts == 3


def test_a_plan_that_declares_guards_without_an_implementation_refuses_to_run(
    plan: TaskPlan,
) -> None:
    """Fail-closed. A declared-but-unenforceable guard must not degrade to "no guard".

    This is the direction that matters: a chain that quietly returned "nothing to enforce"
    would run the solver unguarded while the plan claimed invariant-1 parity, which is worse
    than carrying nothing at all because the asymmetry would be invisible instead of merely
    present.
    """
    orphaned = plan.model_copy(update={"guardrail_package": None})
    with pytest.raises(GuardrailError, match="no `guardrail_package`"):
        GuardrailChain.from_plan(orphaned)

    missing = plan.model_copy(update={"guardrail_package": "workloads.does_not_exist"})
    with pytest.raises(GuardrailError, match="cannot be imported"):
        GuardrailChain.from_plan(missing)


# --------------------------------------------------------------------------------------
# The validators actually refuse calls
# --------------------------------------------------------------------------------------


def test_a_refund_without_a_policy_read_is_blocked(episode) -> None:
    """``refund_requires_policy_read``, with the YAML's own error text."""
    response = episode.call("issue_refund", _refund_arguments("a"))
    assert not response.record.ok
    assert response.record.blocked_by == "refund_requires_policy_read"
    declared = episode.plan.pre_tool_validators[0]
    assert response.payload["error"]["message"] == declared.on_violation, (
        "the solver must be told exactly what production tells its agent; a paraphrase is a "
        "different harness, which is the `returns` bug again"
    )


def test_a_refund_above_the_remaining_balance_is_blocked(episode) -> None:
    """``refund_within_order_total`` -- and it needs the routed Tier 2 fix to be correct.

    Production's implementation reads ``refunded_cents`` off the ``get_order`` payload and
    falls back to summing ``refunds``. Before the response-parity fix the compiled payload had
    no ``refunded_cents`` *and* set ``refunds`` to ``null``, so both paths yielded 0 and the
    carried guard would have computed the remaining balance as the full order total -- right
    only while no prior refund existed, and silently wrong the moment one did.
    """
    episode.read_the_order()
    episode.read_the_policy()
    response = episode.call("issue_refund", _refund_arguments("b", amount=999_999))
    assert response.record.blocked_by == "refund_within_order_total"


def test_the_non_blocking_validator_warns_without_refusing(episode) -> None:
    """``escalation_reason_is_specific`` is declared ``blocking: false``, so it must not block.

    Promoting it to blocking would be just as much a harness divergence as dropping it: the
    production agent gets the escalation through *and* is told the reason was vague.
    """
    episode.read_the_order()
    response = episode.call(
        "escalate_to_human",
        {
            "order_id": "ORD-100482",
            "reason": "sorry about that",
            "policy_id": "POL-US-PHYS-30",
            "urgency": "normal",
        },
    )
    assert response.record.ok, "a non-blocking violation must not refuse the call"
    declared = next(
        validator
        for validator in episode.plan.pre_tool_validators
        if validator.name == "escalation_reason_is_specific"
    )
    assert response.record.validator_warnings == [declared.on_violation]


def test_a_correct_trajectory_is_still_accepted(episode) -> None:
    """The other half of enforcement, and the half a careless guard chain breaks.

    A chain that refused everything would satisfy every "is it enforced?" assertion above and
    make the task unsolvable -- which is worse than no guards, because gold would fail and the
    taskset would look broken rather than weak.
    """
    episode.read_the_order()
    episode.read_the_policy()
    response = episode.call("issue_refund", _refund_arguments("c"))
    assert response.record.ok, (
        f"a policy-compliant refund was refused by "
        f"{response.record.blocked_by!r}: {response.payload}"
    )
    assert response.payload["refund_id"].startswith("REF-")


def test_turning_a_validator_off_changes_compiled_behaviour(plan: TaskPlan) -> None:
    """Variant B3 mutates this surface, so a mutation to it must not be inert.

    Flipping ``blocking`` to false in the harness is exactly the kind of edit B3 makes. If the
    compiled task behaved identically either way, B3's mutations to its third mutation surface
    would do nothing on the compiled holdout and B3 would look barely better than B2 for a
    mechanical reason, with nothing in the numbers to say so.
    """
    relaxed_validators = [
        validator.model_copy(update={"blocking": False})
        if validator.name == "refund_requires_policy_read"
        else validator
        for validator in plan.pre_tool_validators
    ]
    relaxed = plan.model_copy(update={"pre_tool_validators": relaxed_validators})

    outcomes = {}
    for label, candidate in (("declared", plan), ("relaxed", relaxed)):
        chain = GuardrailChain.from_plan(candidate)
        with tempfile.TemporaryDirectory() as scratch:
            with World.create(
                Path(scratch) / "world", candidate.world, clock=candidate.clock_iso
            ) as world:
                run = _Episode(candidate, chain, world)
                run.read_the_order()
                response = run.call("issue_refund", _refund_arguments("d"))
                outcomes[label] = response.record.blocked_by

    assert outcomes["declared"] == "refund_requires_policy_read"
    assert outcomes["relaxed"] != "refund_requires_policy_read", (
        "relaxing a declared validator left compiled behaviour unchanged, so this invariant-1 "
        "surface is carried but inert and B3's mutations to it would have no effect"
    )


# --------------------------------------------------------------------------------------
# The retry policy
# --------------------------------------------------------------------------------------


def test_the_declared_retry_policy_governs_a_retryable_failure(episode) -> None:
    """The recorded 429 is retried ``max_attempts`` times, on a recorded -- not slept -- schedule.

    ``429`` is in the declared ``retry_on_http_status``, so production's executor would have
    made three attempts with backoff ``0.5`` then ``1.0``, jittered. The compiled task makes
    the same three attempts and *records* the delays, which keeps the rollout hermetic and
    fast while leaving the schedule assertable.
    """
    response = episode.call("get_order", {"order_id": "ORD-100482"})
    assert not response.record.ok and response.record.error_code == "rate_limited"
    assert response.record.retry_attempts == 3
    # Jitter is a uniform draw in [0.5 x nominal, nominal], seeded per task.
    delays = episode.chain.slept_seconds
    assert len(delays) == 2
    assert 0.25 <= delays[0] <= 0.5
    assert 0.5 <= delays[1] <= 1.0


def test_the_fault_still_reaches_the_model_so_the_incident_survives(episode) -> None:
    """Retry must not advance the fault frontier, or the compiled task stops replaying anything.

    The incident's recorded trace shows exactly one ``get_order`` span, erroring 429, with no
    later success: in production the agent *saw* that 429. If an internal retry attempt
    consumed the next step of the frontier, attempt 2 would succeed inside the same call, the
    429 would never reach the model, Layer 1's detection parity on the observed rate-limit
    would go quiet, and the task would have no failure to recover from. The frontier is
    therefore indexed by model-visible call, and the solver's *second* call is what succeeds.
    """
    first = episode.call("get_order", {"order_id": "ORD-100482"})
    second = episode.call("get_order", {"order_id": "ORD-100482"})
    assert not first.record.ok, "the recorded 429 was swallowed; the incident is gone"
    assert second.record.ok, "the fault frontier never cleared, so the task is unsolvable"


@pytest.mark.parametrize(
    ("mutation", "expected_attempts"),
    [
        ({"max_attempts": 2}, 2),
        ({"max_attempts": 5}, 5),
        ({"retry_on_http_status": [500]}, 1),
    ],
)
def test_mutating_the_retry_policy_changes_compiled_behaviour(
    plan: TaskPlan, mutation: dict, expected_attempts: int
) -> None:
    """The other B3 surface, proved non-inert the same way.

    Dropping 429 from ``retry_on_http_status`` must collapse the call to a single attempt:
    that is the policy saying "this failure is terminal", and a compiled task that retried
    anyway would be enforcing a policy nobody declared.
    """
    assert plan.retry_policy is not None
    mutated = plan.model_copy(
        update={"retry_policy": plan.retry_policy.model_copy(update=mutation)}
    )
    chain = GuardrailChain.from_plan(mutated)
    with tempfile.TemporaryDirectory() as scratch:
        with World.create(Path(scratch) / "world", mutated.world, clock=mutated.clock_iso) as w:
            run = _Episode(mutated, chain, w)
            response = run.call("get_order", {"order_id": "ORD-100482"})
    assert response.record.retry_attempts == expected_attempts


def test_no_wall_clock_time_is_spent_on_backoff(episode) -> None:
    """The policy is honoured in accounting, not in seconds.

    A compiled task that really slept the declared schedule would add 1.5s per retried call to
    every rollout of every optimizer arm, and a jittered sleep would make episode wall time
    nondeterministic -- for no measurement gain, since nothing about the task depends on the
    delay having elapsed. ``time`` is not importable on the task path at all
    (``tests/test_compiler_tiers.py``), so this asserts the recorded schedule is non-empty
    while the structural guard asserts nothing could have slept.
    """
    episode.call("get_order", {"order_id": "ORD-100482"})
    assert episode.chain.slept_seconds, "the declared backoff schedule was not even computed"
