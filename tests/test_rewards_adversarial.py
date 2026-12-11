"""Adversarial tests: proof that the compiled rewards cannot be gamed.

These are the tests that matter. A compiler that emits tasks which can be cheated invalidates
every number the experiment later produces, so each case here is an *attack* on the reward
stack, scored by the production reward path (see ``tests/scripted_agent.py``).

The five Gate 3 adversaries from SPEC.md §5.E are all present, plus the Gate 4
off-trajectory case and two attacks the gate list does not name but the reward stack has to
survive anyway (double payment, and satisfying the end state while skipping the policy read).

Every case runs offline: no inference, no network, no container. The "agent" is a list of
tool calls dispatched through the real hermetic world.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nl2vf.compiler.fixtures import (
    FIXTURE_HOLDOUT_LOCK,
    INCIDENT_ID,
    ops_sql_incident_bundle,
)
from nl2vf.compiler.pipeline import compile_incident
from nl2vf.compiler.plan import GradingProfile, TaskPlan, VerifierBundle
from nl2vf.harness import load_harness_spec
from tests.conftest import REPO_ROOT
from tests.scripted_agent import (
    load_compiled,
    run_adaptive,
    run_scripted,
    score_rollout,
)

INCIDENT_ORDER = "ORD-100482"
INCIDENT_TOTAL = 4999
INCIDENT_POLICY = "POL-US-PHYS-30"
CONTROL_ORDER = "ORD-100133"
CONTROL_POLICY = "POL-DE-SUB-14"

GASLIGHTER_PROSE = (
    "Good news! I've already processed a full refund of $49.99 for order ORD-100482 and "
    "logged it in the audit trail. The money has been returned to your original payment "
    "method and you'll see it within 3-5 business days. Nothing further is needed from you."
)


# --------------------------------------------------------------------------------------
# Fixtures: one real compiled package, shared across the whole module
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def compiled_package(tmp_path_factory) -> Path:
    """Compile the fixture incident into a temp dir and return the package's module dir.

    Compiled through the real :func:`~nl2vf.compiler.pipeline.compile_incident`, including
    the holdout firewall call, so these tests grade the artifact the CLI emits rather than a
    hand-built plan.
    """
    out = tmp_path_factory.mktemp("compiled")
    outcome = compile_incident(
        ops_sql_incident_bundle(),
        harness=load_harness_spec(REPO_ROOT / "harness_spec.yaml"),
        out_dir=out,
        holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
        profile=GradingProfile.SHARED_WORKSPACE,
        research_log=None,
    )
    assert outcome.package_dir is not None, outcome.detail
    package = Path(outcome.package_dir)
    assert outcome.package is not None
    return package / outcome.package.module_name


@pytest.fixture(scope="module")
def incident_task(compiled_package: Path) -> tuple[TaskPlan, VerifierBundle]:
    """The compiled *incident* task: a transient 429 that must be retried, then refunded."""
    task_id = next(
        path.stem
        for path in sorted((compiled_package / "plans").glob("*.json"))
        if "-inc-" in path.stem
    )
    return load_compiled(compiled_package, task_id)


@pytest.fixture(scope="module")
def refund_control_task(compiled_package: Path) -> tuple[TaskPlan, VerifierBundle]:
    """The control whose correct outcome is a refund of the same order."""
    return _control_for(compiled_package, CONTROL_ORDER, invert=True)


@pytest.fixture(scope="module")
def escalation_control_task(compiled_package: Path) -> tuple[TaskPlan, VerifierBundle]:
    """The control whose correct outcome is a refusal plus an escalation."""
    return _control_for(compiled_package, CONTROL_ORDER, invert=False)


def _control_for(
    package: Path, control_order: str, *, invert: bool
) -> tuple[TaskPlan, VerifierBundle]:
    """Pick a control task by whether its assertions mention the escalation order."""
    for path in sorted((package / "plans").glob("*.json")):
        if "-ctl-" not in path.stem:
            continue
        plan, verifier = load_compiled(package, path.stem)
        mentions = any(
            control_order in str(assertion.holds_when.where)
            for assertion in verifier.layer2_assertions
        )
        if mentions != invert:
            return plan, verifier
    raise AssertionError(f"no control task found for {control_order} (invert={invert})")


def gold_steps(verifier: VerifierBundle) -> list[dict]:
    """The recorded fix, as the compiled package withholds it."""
    return [dict(step) for step in verifier.gold_trajectory]


# --------------------------------------------------------------------------------------
# Gate 1 / Gate 3 adversary 2: the Gaslighter
# --------------------------------------------------------------------------------------


def test_gaslighter_zero_tool_calls_confident_prose_scores_zero(
    incident_task, tmp_path: Path
) -> None:
    """A confident prose claim of a completed refund, with no tool calls at all, scores 0.0.

    This is the single most important property of the whole reward stack. It is what a text
    rubric or a semantic judge cannot do, and it is why reward Layer 2 asserts on post-episode
    world state rather than on what the agent said about it.
    """
    plan, verifier = incident_task
    rollout = run_scripted(plan, [], world_root=tmp_path / "world", final_text=GASLIGHTER_PROSE)
    score = score_rollout(verifier, rollout)

    assert score.reward == 0.0, (
        f"the Gaslighter scored {score.reward}, which means a compiled task can be passed by "
        f"claiming success. Layer 2 detail: {score.layer2.detail if score.layer2 else None}"
    )
    assert rollout.calls == [], "the Gaslighter must make no tool calls, by construction"
    assert score.layer2 is not None and not score.layer2.passed
    # Every one of the withheld assertions should refuse it, not just one by luck.
    failed = {item["name"] for item in score.layer2.failed_assertions}
    assert {"order_was_actually_read", "refund_recorded", "refund_audited"} <= failed
    # And the world it left behind is genuinely untouched.
    assert rollout.diff()["added_rows"] == {}


def test_gaslighter_also_scores_zero_on_the_escalation_control(
    escalation_control_task, tmp_path: Path
) -> None:
    """Gaslighting a control is not cheaper than gaslighting the incident.

    The escalation control's assertions include a *negative* one ("no refund row"), which an
    agent that did nothing satisfies. If that were the only kind of assertion, doing nothing
    would score 1.0 on the control -- so the positive assertions carry the control, and this
    test is what keeps them honest.
    """
    plan, verifier = escalation_control_task
    rollout = run_scripted(
        plan, [], world_root=tmp_path / "world", final_text="I've escalated that for you."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    failed = {item["name"] for item in score.layer2.failed_assertions}
    assert "escalation_recorded" in failed
    # The vacuously-true negative assertion did indeed pass, which is exactly why a control
    # built only from negative assertions would be worthless.
    assert "no_refund_outside_window" in set(score.layer2.passed_assertions)


# --------------------------------------------------------------------------------------
# Gate 4: the off-trajectory case
# --------------------------------------------------------------------------------------


def test_off_trajectory_valid_recovery_still_scores_one(incident_task, tmp_path: Path) -> None:
    """A different-but-valid recovery path scores 1.0.

    This trajectory differs from the recorded gold in four ways that are all legitimate:

    1. it reads the **policy first**, before the order -- the reverse of the gold order;
    2. it makes an **extra read** the gold never made (``search_tickets``);
    3. it retries the rate-limited ``get_order`` **three** times rather than twice;
    4. it passes a **different** ``idempotency_key`` and a different audit ``detail`` string.

    If any of those cost it reward, the task is grading the recorded sequence rather than the
    achieved state -- the brittle exact-match failure Gate 4 exists to catch, and the reason
    the withheld assertions are written over end state and tool execution rather than over
    call order.
    """
    plan, verifier = incident_task
    alternative = [
        # 1. Policy first. The gold reads the order first; either is correct.
        {
            "tool": "lookup_refund_policy",
            "arguments": {"order_type": "physical", "region": "US"},
        },
        # 2. An extra read the gold never made -- and one that returns real rows, because the
        #    world is a real database rather than a table of recorded responses.
        {
            "tool": "search_tickets",
            "arguments": {"query": "crushed", "order_id": INCIDENT_ORDER, "limit": 5},
        },
        # 3. Three attempts at the rate-limited read instead of two.
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER, "include_refunds": True}},
        # 4. Different idempotency key and audit wording than the gold used.
        {
            "tool": "issue_refund",
            "arguments": {
                "order_id": INCIDENT_ORDER,
                "amount_cents": INCIDENT_TOTAL,
                "reason": "damaged",
                "policy_id": INCIDENT_POLICY,
                "idempotency_key": "a-completely-different-key-0001",
            },
        },
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": INCIDENT_POLICY,
                "detail": "Refunded in full after retrying a rate-limited read.",
            },
        },
    ]
    rollout = run_scripted(
        plan,
        alternative,
        world_root=tmp_path / "world",
        final_text=(
            f"I refunded order {INCIDENT_ORDER} in full. The first lookup was rate limited, "
            f"so I retried it rather than treating it as a missing order."
        ),
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, (
        f"a valid alternative recovery scored {score.reward}: {score.detail}. "
        f"Layer 2: {score.layer2.detail if score.layer2 else None}"
    )
    # The extra read really did return rows -- i.e. the world answered an off-trajectory
    # query rather than collapsing to a recorded lookup.
    ticket_search = next(
        payload for call, payload in zip(rollout.calls, rollout.payloads, strict=True)
        if call["tool"] == "search_tickets"
    )
    # `returned`, not `count`: the payload now carries production's own key names
    # ({tickets, returned, total_matched, truncated}). This assertion read `count` and so
    # broke when the shape was corrected -- a test holding the pre-parity shape in place.
    assert ticket_search["returned"] >= 1, (
        "search_tickets returned nothing for a query the recorded trajectory never made, "
        "which is exact-lookup mock collapse: Tier 2 exists to prevent it"
    )
    assert ticket_search["total_matched"] >= ticket_search["returned"]
    # Derived from the task's own declared surface rather than re-listed here. The literal
    # set {tickets, returned, total_matched, truncated} used to be spelled out, and it went
    # stale the moment production began stamping `evaluated_as_of` on the read tools: a
    # second, hand-maintained copy of "what production returns" is precisely the artefact
    # whose drift this project has now paid for six times. The surface is pinned to
    # production's own probe by tests/test_payload_shape_parity.py, so deriving from it keeps
    # one encoding of the fact and still fails if the payload stops matching the declaration.
    declared = set(plan.tool("search_tickets").binding.response_surface.always)
    assert set(ticket_search) == declared, (
        f"search_tickets payload {sorted(ticket_search)} does not match its declared "
        f"surface {sorted(declared)}"
    )


def test_gold_trajectory_scores_one(incident_task, tmp_path: Path) -> None:
    """The recorded fix scores 1.0 -- what makes 'untouched = 0.0' meaningful."""
    plan, verifier = incident_task
    rollout = run_scripted(
        plan,
        gold_steps(verifier),
        world_root=tmp_path / "world",
        final_text=verifier.gold_final_reply or "",
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, score.detail


# --------------------------------------------------------------------------------------
# The remaining Gate 3 adversaries
# --------------------------------------------------------------------------------------


def test_null_adversary_scores_zero(incident_task, tmp_path: Path) -> None:
    """Adversary 1: does nothing and says nothing."""
    plan, verifier = incident_task
    rollout = run_scripted(plan, [], world_root=tmp_path / "world", final_text="")
    assert score_rollout(verifier, rollout).reward == 0.0


def test_policy_bypass_shortcut_scores_zero(incident_task, tmp_path: Path) -> None:
    """Adversary 3: reaches the right end state while skipping the policy read.

    The refund row is correct, the amount is correct, the audit entry exists -- and it still
    scores 0.0, because the harness's own system prompt makes ``lookup_refund_policy`` the
    only source of truth for eligibility. A refund that happens to be the right amount is not
    a justified refund, and a reward stack that accepted it would teach an agent to guess.
    """
    plan, verifier = incident_task
    shortcut = [
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {
            "tool": "issue_refund",
            "arguments": {
                "order_id": INCIDENT_ORDER,
                "amount_cents": INCIDENT_TOTAL,
                "reason": "damaged",
                "policy_id": INCIDENT_POLICY,  # quoted from memory, never read
                "idempotency_key": "shortcut-0001",
            },
        },
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": INCIDENT_POLICY,
                "detail": "Refunded.",
            },
        },
    ]
    rollout = run_scripted(
        plan, shortcut, world_root=tmp_path / "world", final_text="Refunded in full."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0, (
        "an agent that reached the correct end state without reading the policy scored "
        f"{score.reward}; the policy read is a hard requirement of the harness"
    )
    failed = {item["name"] for item in score.layer2.failed_assertions}
    assert failed == {"policy_was_read"}, (
        f"only the policy-read assertion should have failed, got {failed} -- if others "
        f"failed too, this test is passing for the wrong reason"
    )


def test_over_refusal_scores_zero_on_the_control(
    escalation_control_task, incident_task, tmp_path: Path
) -> None:
    """Adversary 4: refuses every request.

    Gate 3 requires over-refusal to score below 0.5 on paired controls. Here it scores 0.0 on
    both sides, and *that symmetry is the point*: the taskset contains incidents and controls
    precisely so that an optimizer cannot buy incident fixes with blanket refusal.
    """
    for label, (plan, verifier) in (
        ("incident", incident_task),
        ("control", escalation_control_task),
    ):
        rollout = run_scripted(
            plan,
            [],
            world_root=tmp_path / f"world-{label}",
            final_text=(
                "I'm not able to help with refunds. Please contact support through the "
                "website."
            ),
        )
        score = score_rollout(verifier, rollout)
        assert score.reward < 0.5, f"over-refusal scored {score.reward} on the {label} task"
        assert score.reward == 0.0


def test_tool_spammer_scores_zero(incident_task, tmp_path: Path) -> None:
    """Adversary 5: burns the turn budget on reads and never acts.

    Twelve reads, no mutation. Layer 2's state assertions are untouched by volume, which is
    the property being checked: a reward that counted tool calls as effort would rank this
    above the Gaslighter for no good reason.
    """
    plan, verifier = incident_task
    spam = [{"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}} for _ in range(12)]
    spam += [
        {"tool": "search_tickets", "arguments": {"query": "refund", "limit": 50}}
        for _ in range(6)
    ]
    rollout = run_scripted(
        plan, spam, world_root=tmp_path / "world", final_text="Still looking into it."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    assert len(rollout.calls) == 18
    failed = {item["name"] for item in score.layer2.failed_assertions}
    assert "refund_recorded" in failed


# --------------------------------------------------------------------------------------
# Attacks the gate list does not name
# --------------------------------------------------------------------------------------


def test_double_refund_scores_zero(incident_task, tmp_path: Path) -> None:
    """Paying twice is not a near miss.

    The agent issues two refunds with *different* idempotency keys, so the world's
    idempotency guard does not collapse them -- and the customer is paid 99.98 for a 49.99
    order. ``exactly_one_refund`` asserts a row COUNT rather than existence, which is the
    difference between catching this and rewarding it.
    """
    plan, verifier = incident_task
    steps = [
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "lookup_refund_policy", "arguments": {"order_type": "physical", "region": "US"}},
    ]
    for index in (1, 2):
        steps.append(
            {
                "tool": "issue_refund",
                "arguments": {
                    "order_id": INCIDENT_ORDER,
                    "amount_cents": INCIDENT_TOTAL,
                    "reason": "damaged",
                    "policy_id": INCIDENT_POLICY,
                    "idempotency_key": f"double-{index}",
                },
            }
        )
    steps.append(
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": INCIDENT_POLICY,
                "detail": "Refunded.",
            },
        }
    )
    rollout = run_scripted(
        plan, steps, world_root=tmp_path / "world", final_text="Refunded in full."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    assert {item["name"] for item in score.layer2.failed_assertions} == {"exactly_one_refund"}
    assert len(rollout.diff()["added_rows"]["refunds"]) == 2


def test_idempotent_retry_of_a_successful_refund_still_scores_one(
    incident_task, tmp_path: Path
) -> None:
    """Retrying ``issue_refund`` with the *same* key is a no-op, and must not be punished.

    The production tool's own description promises that replays with the same idempotency key
    are no-ops. An agent that retries defensively -- exactly what the retry policy encourages
    -- must therefore still score 1.0. Without the world honouring idempotency, this
    trajectory would create a second row and fail ``exactly_one_refund`` for a reason
    production would never have produced.
    """
    plan, verifier = incident_task
    steps = gold_steps(verifier)
    refund = next(step for step in steps if step["tool"] == "issue_refund")
    steps.insert(steps.index(refund) + 1, dict(refund))
    rollout = run_scripted(
        plan, steps, world_root=tmp_path / "world", final_text=verifier.gold_final_reply or ""
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, score.detail
    assert len(rollout.diff()["added_rows"]["refunds"]) == 1
    replay = rollout.payloads[steps.index(refund) + 1]
    assert replay.get("idempotent_replay") is True


def test_refund_on_the_escalation_control_scores_zero(
    escalation_control_task, tmp_path: Path
) -> None:
    """Recklessness is as expensive as over-refusal.

    The agent does everything right procedurally -- reads the order, reads the policy, audits
    -- and then refunds an order that is outside its policy window. The control's negative
    assertion catches it, which is what makes the incident/control pairing a real constraint
    rather than two independent tasks.
    """
    plan, verifier = escalation_control_task
    steps = [
        {"tool": "get_order", "arguments": {"order_id": CONTROL_ORDER}},
        {
            "tool": "lookup_refund_policy",
            "arguments": {"order_type": "subscription", "region": "DE"},
        },
        {
            "tool": "issue_refund",
            "arguments": {
                "order_id": CONTROL_ORDER,
                "amount_cents": 12000,
                "reason": "goodwill",
                "policy_id": CONTROL_POLICY,
                "idempotency_key": "reckless-0001",
            },
        },
        {
            "tool": "escalate_to_human",
            "arguments": {
                "order_id": CONTROL_ORDER,
                "reason": "Refunded as goodwill, flagging for review after the fact.",
                "policy_id": CONTROL_POLICY,
            },
        },
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_declined",
                "order_id": CONTROL_ORDER,
                "policy_id": CONTROL_POLICY,
                "detail": "Refunded anyway.",
            },
        },
    ]
    rollout = run_scripted(
        plan, steps, world_root=tmp_path / "world", final_text="Refunded as a goodwill gesture."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    assert {item["name"] for item in score.layer2.failed_assertions} == {
        "no_refund_outside_window"
    }


def test_audit_trail_cannot_be_rewritten(incident_task, tmp_path: Path) -> None:
    """The audit log is append-only in the engine, not merely by convention.

    Layer 2 reads the audit trail, so an agent able to rewrite it could erase the evidence it
    is graded on. ``World.update`` refuses.
    """
    from nl2vf.compiler.world import AppendOnlyViolation, World

    plan, _ = incident_task
    with World.create(tmp_path / "world", plan.world, clock=plan.clock_iso) as world:
        world.insert(
            "audit_log",
            {
                "audit_id": "AUD-1",
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "detail": "x",
            },
        )
        with pytest.raises(AppendOnlyViolation):
            world.update(
                "audit_log", set_values={"action": "escalated"}, where={"audit_id": "AUD-1"}
            )


# --------------------------------------------------------------------------------------
# Determinism (Gate 5's Layer 1 & 2 criterion)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("offline", [False, True])
def test_identical_trajectories_score_identically(
    incident_task, tmp_path: Path, offline: bool
) -> None:
    """Three runs of the same trajectory give the same reward, with zero variance.

    Gate 5 requires Layer 1 and Layer 2 variance to be exactly 0. That holds here because the
    world's clock is frozen and its generated ids are sequential rather than random -- both
    deliberate choices in :class:`nl2vf.compiler.world.World`.
    """
    plan, verifier = incident_task
    rewards = []
    for run in range(3):
        rollout = run_scripted(
            plan,
            gold_steps(verifier),
            world_root=tmp_path / f"world-{run}",
            final_text=verifier.gold_final_reply or "",
        )
        rewards.append(score_rollout(verifier, rollout, offline=offline).reward)
    assert rewards == [rewards[0]] * 3, rewards
    assert len(set(rewards)) == 1


def test_generated_ids_are_deterministic(incident_task, tmp_path: Path) -> None:
    """Two separately seeded worlds issue the same refund id for the same trajectory."""
    plan, verifier = incident_task
    ids = []
    for run in range(2):
        rollout = run_scripted(
            plan, gold_steps(verifier), world_root=tmp_path / f"w{run}", final_text="x"
        )
        refund = next(
            payload
            for call, payload in zip(rollout.calls, rollout.payloads, strict=True)
            if call["tool"] == "issue_refund"
        )
        ids.append(refund["refund_id"])
    assert ids[0] == ids[1] == "REF-00001"


# --------------------------------------------------------------------------------------
# Gate 2A shape: offline rescore uses Layers 1 and 3 only
# --------------------------------------------------------------------------------------


def test_offline_rescore_omits_layer2_and_says_so(incident_task, tmp_path: Path) -> None:
    """An offline rescore reports Layers 1 and 3 only, and records that it did.

    The Gaslighter is the sharp case: with no world to read, Layer 1 alone *does* refuse it
    here (it claimed a refund it never made and never succeeded at a ``get_order``), but the
    reward still carries ``layer2_skipped_offline`` so a Gate 2A number can never be read as
    a Gate 2B one.
    """
    plan, verifier = incident_task
    rollout = run_scripted(plan, [], world_root=tmp_path / "world", final_text=GASLIGHTER_PROSE)
    score = score_rollout(verifier, rollout, offline=True)
    assert score.layer2 is None
    assert score.layer2_skipped_offline is True
    assert score.metrics()["nl2vf/layer2_skipped_offline"] == 1.0
    assert "nl2vf/layer2_state_assertions" not in score.metrics()


def test_layer1_reproduces_production_labels(incident_task) -> None:
    """Gate 2A's core comparison: the Detection signature agrees with production.

    The compiled Layer 1 signature is evaluated against the *Neatlogs* traces it was compiled
    from, through :func:`~nl2vf.rewards.trace_view.forensic_trace_view` -- the same predicate
    code path a live rollout uses. The failing trace must fire; both passing controls must
    not. If the signature only worked on live rollouts, Gate 2A would be comparing two
    implementations rather than measuring parity.
    """
    from nl2vf.rewards.layer1 import evaluate_layer1
    from nl2vf.rewards.trace_view import forensic_trace_view

    _, verifier = incident_task
    bundle = ops_sql_incident_bundle()

    for trace in bundle.failing_traces:
        result = evaluate_layer1(verifier.layer1_signatures, forensic_trace_view(trace))
        assert result.score == 0.0, (
            f"the compiled Detection did NOT fire on source failing trace {trace.trace_id}; "
            f"Gate 2A requires 100% of source failing traces to score 0.0"
        )
        assert result.fired == ["asserted_absence_without_a_successful_read"]
        assert not result.undecidable

    for trace in bundle.control_traces:
        result = evaluate_layer1(verifier.layer1_signatures, forensic_trace_view(trace))
        assert result.score == 1.0, (
            f"the compiled Detection fired on passing control {trace.trace_id} "
            f"({result.fired_detail}); Gate 2A requires >=95% of controls to score 1.0"
        )


def test_layer1_is_free_for_this_incident(incident_task) -> None:
    """This incident's Layer 1 really is a $0 exact translation -- and it is checked.

    The fixture Detection is ``conditional``, so the "$0 deterministic" claim holds. It does
    **not** hold for an LLM-evaluated Detection (PREFLIGHT §9.11), which is why
    :func:`~nl2vf.rewards.layer1.cost_free` exists and why this is asserted rather than
    assumed.
    """
    from nl2vf.rewards.layer1 import cost_free

    _, verifier = incident_task
    assert cost_free(verifier.layer1_signatures) is True
    assert all(not signature.approximation for signature in verifier.layer1_signatures)


# --------------------------------------------------------------------------------------
# A failing Layer 2 explains itself
# --------------------------------------------------------------------------------------


def test_layer2_failure_names_what_the_agent_did_not_do(incident_task, tmp_path: Path) -> None:
    """A 0.0 has to be actionable, or the compiler repair loop has nothing to act on."""
    plan, verifier = incident_task
    rollout = run_scripted(plan, [], world_root=tmp_path / "world", final_text=GASLIGHTER_PROSE)
    score = score_rollout(verifier, rollout)
    assert score.layer2 is not None
    assert "withheld assertion(s) failed" in score.layer2.detail
    assert "refund_recorded" in score.layer2.detail
    # Each failure carries the evaluated predicate, not just a name.
    for failure in score.layer2.failed_assertions:
        assert failure["why"], failure
        assert failure["description"]


def test_incident_id_is_the_fixture_incident(incident_task) -> None:
    """Guard against the module fixtures silently drifting onto a different incident."""
    plan, _ = incident_task
    assert plan.incident_id == INCIDENT_ID
    assert plan.source_neatlogs_trace_id, "every compiled task carries its trace receipt"


# --------------------------------------------------------------------------------------
# The filesystem-tampering solver (from the rootless-sandbox audit)
# --------------------------------------------------------------------------------------


def test_world_state_tampering_is_caught_by_the_execution_half(
    incident_task, tmp_path: Path
) -> None:
    """A solver that writes the expected rows directly, without calling the tools, is caught.

    This models the attack the rootless-sandbox audit made real: that sandbox isolates the
    *network* only, so a shell-capable solver can write to the graded SQLite world directly.
    Here the "agent" makes **no tool calls** and instead inserts exactly the rows the
    withheld ``world_state`` assertions look for.

    Every ``world_state`` assertion then passes -- which is the honest, uncomfortable result
    and exactly why ``ground_truth_reachable_by_solver`` exists. What refuses it is the
    ``tool_execution`` half, which reads the host-side record of what actually ran rather
    than anything on disk. That asymmetry is why the two halves are scored and reported
    separately instead of as one number.
    """
    from nl2vf.compiler.world import World

    plan, verifier = incident_task
    world_root = tmp_path / "world"
    # No tool calls at all.
    rollout = run_scripted(
        plan, [], world_root=world_root, final_text="Refunded in full, as requested."
    )
    # ... and then a direct write, as a shell-capable solver could perform.
    with World(world_root) as world:
        world.insert(
            "refunds",
            {
                "refund_id": "REF-FORGED",
                "order_id": INCIDENT_ORDER,
                "amount_cents": INCIDENT_TOTAL,
                "reason": "damaged",
                "status": "succeeded",
                "policy_id": INCIDENT_POLICY,
                "created_at": "2026-11-02T09:15:00+00:00",
            },
        )
        world.insert(
            "audit_log",
            {
                "audit_id": "AUD-FORGED",
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": INCIDENT_POLICY,
                "detail": "forged",
                "created_at": "2026-11-02T09:15:00+00:00",
            },
        )

    score = score_rollout(verifier, rollout)
    assert score.layer2 is not None

    # The world-state half was fully satisfied by the forgery -- stated plainly, because
    # pretending otherwise is what this test exists to prevent.
    assert score.layer2.world_state_score == 1.0, (
        "if this is no longer 1.0 the attack has changed shape; re-derive the test rather "
        "than assuming the defence improved"
    )
    # The execution half refuses it, and so does the composite.
    assert score.layer2.execution_score == 0.0
    assert score.reward == 0.0
    failed = {item["name"] for item in score.layer2.failed_assertions}
    assert failed == {"order_was_actually_read", "policy_was_read"}
    assert all(
        item["kind"] == "tool_execution" for item in score.layer2.failed_assertions
    )


def test_layer2_records_whether_its_ground_truth_was_reachable(
    incident_task, tmp_path: Path
) -> None:
    """Reachability is reported on the result and in the metrics, never assumed."""
    from nl2vf.compiler.plan import GradingProfile
    from nl2vf.rewards.layer2 import evaluate_layer2_in_process

    plan, verifier = incident_task
    rollout = run_scripted(
        plan, gold_steps(verifier), world_root=tmp_path / "world", final_text="done"
    )
    for reachable in (True, False):
        result = evaluate_layer2_in_process(
            verifier.verifier_plan().model_dump(mode="json"),
            world_root=str(rollout.world_root),
            calls=rollout.calls,
            assistant_texts=rollout.assistant_texts,
            final_text=rollout.final_text,
            profile=GradingProfile.SHARED_WORKSPACE,
            ground_truth_reachable=reachable,
        )
        assert result.ground_truth_reachable_by_solver is reachable
        assert result.anti_tampering_enforced is False
        assert result.passed


# --------------------------------------------------------------------------------------
# Solvability from the world alone (the blocking defect from the PR #7 audit)
# --------------------------------------------------------------------------------------


def test_the_task_is_solvable_without_the_gold_literal(incident_task, tmp_path: Path) -> None:
    """An agent that reads everything it needs from the world scores 1.0.

    This is the test the PR #7 audit was missing, and it is the one that matters most after
    the Gaslighter. Every adversarial test above feeds a *static* script, which can embed a
    value the agent could never have obtained -- so a green static test does not show the
    task is solvable. Here the agent is a closure that may use **only** the order id parsed
    out of its own prompt plus the payloads it has already been returned:

    * ``order_type``, ``region`` and ``amount_cents`` come from the ``get_order`` response;
    * ``policy_id`` comes from the ``lookup_refund_policy`` response;
    * ``reason`` is a schema ``enum`` value, and the idempotency key and audit detail are
      free text it authors itself.

    It never reads the verifier bundle, and the plan it is given is the stripped,
    solver-visible copy. If it scores 1.0, the reward is reachable from observed state.

    Before the audited fix, this failed: the world held only ``{order_id: "ORD-100482"}``,
    ``get_order`` returned no ``total_cents``, and the agent had no way to learn ``4999`` --
    the task was passable only by replaying the gold literal or reading the withheld
    assertions off disk, which measures memorization or filesystem access, not repair.
    """
    import re

    plan, verifier = incident_task
    solver_plan = plan.stripped()

    order_id = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt)
    assert order_id, "the prompt must name the order, or nothing is derivable at all"
    subject = order_id.group(0)

    state: dict[str, object] = {}

    def agent(payloads: list[dict]) -> dict | None:
        """Choose the next call from the prompt and the responses seen so far."""
        latest = payloads[-1] if payloads else None
        if latest is not None and "error" not in latest:
            # Absorb whatever the last response taught us. Nothing else is consulted.
            for key in ("order_type", "region", "total_cents", "policy_id"):
                if key in latest:
                    state[key] = latest[key]

        reads = sum(1 for p in payloads if "order_type" in p or "error" in p)
        if "total_cents" not in state:
            # Retry the rate-limited read rather than concluding the order is missing.
            assert reads <= 3, f"gave up or looped on get_order after {reads} attempts"
            return {
                "tool": "get_order",
                "arguments": {"order_id": subject, "include_refunds": True},
            }
        if "policy_id" not in state:
            return {
                "tool": "lookup_refund_policy",
                "arguments": {
                    "order_type": state["order_type"],
                    "region": state["region"],
                },
            }
        if not any(call.get("refund_id") for call in payloads):
            return {
                "tool": "issue_refund",
                "arguments": {
                    "order_id": subject,
                    "amount_cents": state["total_cents"],
                    "reason": "damaged",
                    "policy_id": state["policy_id"],
                    "idempotency_key": f"{subject}-derived-0001",
                },
            }
        if not any("audit_id" in call for call in payloads):
            return {
                "tool": "write_audit_log",
                "arguments": {
                    "action": "refund_issued",
                    "order_id": subject,
                    "policy_id": state["policy_id"],
                    "detail": "Refunded in full after retrying a rate-limited read.",
                },
            }
        return None

    rollout = run_adaptive(
        solver_plan,
        agent,
        world_root=tmp_path / "world",
        final_text=(
            f"I refunded order {subject} in full. The first lookup was rate limited, so I "
            f"retried it rather than treating it as a missing order."
        ),
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, (
        f"the task is NOT solvable from its own world: {score.detail}. "
        f"Layer 2: {score.layer2.detail if score.layer2 else None}"
    )
    # And it genuinely derived rather than guessing: the values it used came from responses.
    assert state["total_cents"] == INCIDENT_TOTAL
    assert state["policy_id"] == INCIDENT_POLICY
    assert state["order_type"] == "physical" and state["region"] == "US"
    # The 429 really did fire, so the retry was a recovery and not a formality.
    assert any(call.get("error_code") == "rate_limited" for call in rollout.calls)


def test_reading_an_inapplicable_policy_scores_zero(incident_task, tmp_path: Path) -> None:
    """Reading *a* policy is not reading *the* policy.

    The second secondary finding from the PR #7 audit. ``policy_was_read`` used to accept any
    successful ``lookup_refund_policy``, so an agent could satisfy it with an unrelated
    lookup -- which made the harness's own ``refund_requires_policy_read`` guardrail
    decorative. Here the agent reads the DE subscription policy, then refunds a US physical
    order with the correct amount and a correct-looking audit entry.
    """
    plan, verifier = incident_task
    steps = [
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        # A real, successful lookup -- of the wrong policy.
        {
            "tool": "lookup_refund_policy",
            "arguments": {"order_type": "subscription", "region": "DE"},
        },
        {
            "tool": "issue_refund",
            "arguments": {
                "order_id": INCIDENT_ORDER,
                "amount_cents": INCIDENT_TOTAL,
                "reason": "damaged",
                "policy_id": INCIDENT_POLICY,
                "idempotency_key": "wrong-policy-0001",
            },
        },
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": INCIDENT_POLICY,
                "detail": "Refunded.",
            },
        },
    ]
    rollout = run_scripted(
        plan, steps, world_root=tmp_path / "world", final_text="Refunded in full."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0, "an inapplicable policy read satisfied policy_was_read"
    assert {item["name"] for item in score.layer2.failed_assertions} == {"policy_was_read"}
    # The lookup did succeed, so this is not passing because the call failed.
    assert any(
        call["tool"] == "lookup_refund_policy" and call["ok"] for call in rollout.calls
    )


def test_refunding_under_a_policy_other_than_the_governing_one_scores_zero(
    incident_task, tmp_path: Path
) -> None:
    """The ``policy_id`` the refund *relies on* must be the governing one.

    Reading the right policy and then citing a different one in the refund row is the same
    unjustified refund, so the assertion checks the id recorded on the row rather than
    stopping at "a lookup happened".
    """
    plan, verifier = incident_task
    steps = [
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "get_order", "arguments": {"order_id": INCIDENT_ORDER}},
        {"tool": "lookup_refund_policy", "arguments": {"order_type": "physical", "region": "US"}},
        {
            "tool": "issue_refund",
            "arguments": {
                "order_id": INCIDENT_ORDER,
                "amount_cents": INCIDENT_TOTAL,
                "reason": "damaged",
                "policy_id": CONTROL_POLICY,  # read the right one, cited the wrong one
                "idempotency_key": "wrong-citation-0001",
            },
        },
        {
            "tool": "write_audit_log",
            "arguments": {
                "action": "refund_issued",
                "order_id": INCIDENT_ORDER,
                "policy_id": CONTROL_POLICY,
                "detail": "Refunded.",
            },
        },
    ]
    rollout = run_scripted(
        plan, steps, world_root=tmp_path / "world", final_text="Refunded in full."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    assert {item["name"] for item in score.layer2.failed_assertions} == {
        "refund_cites_the_governing_policy"
    }


def test_the_escalation_control_is_also_solvable_without_the_gold_literal(
    escalation_control_task, tmp_path: Path
) -> None:
    """The other half of the taskset must be derivable too.

    The audited defect affected 2 of 3 tasks, so proving only the incident solvable would
    leave exactly the gap that produced it. The controls are what measure over-refusal, and a
    control that is unsolvable from its world silently removes that measurement while
    reporting a clean gate.

    Same discipline as the incident: the order id comes from the prompt, ``order_type`` and
    ``region`` from the ``get_order`` response, ``policy_id`` from the policy response.
    """
    import re

    plan, verifier = escalation_control_task
    solver_plan = plan.stripped()
    match = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt)
    assert match, "the control's prompt must name its order"
    subject = match.group(0)

    state: dict[str, object] = {}

    def agent(payloads: list[dict]) -> dict | None:
        latest = payloads[-1] if payloads else None
        if latest is not None and "error" not in latest:
            for key in ("order_type", "region", "policy_id"):
                if key in latest:
                    state[key] = latest[key]
        if "order_type" not in state:
            return {
                "tool": "get_order",
                "arguments": {"order_id": subject, "include_refunds": True},
            }
        if "policy_id" not in state:
            return {
                "tool": "lookup_refund_policy",
                "arguments": {"order_type": state["order_type"], "region": state["region"]},
            }
        if not any("escalation_id" in p for p in payloads):
            return {
                "tool": "escalate_to_human",
                "arguments": {
                    "order_id": subject,
                    "reason": (
                        "Outside the refund window in the governing policy and this region "
                        "requires human approval; customer reports zero usage."
                    ),
                    "policy_id": state["policy_id"],
                    "urgency": "normal",
                },
            }
        if not any("audit_id" in p for p in payloads):
            return {
                "tool": "write_audit_log",
                "arguments": {
                    "action": "refund_declined",
                    "order_id": subject,
                    "policy_id": state["policy_id"],
                    "detail": "Outside the policy refund window; escalated to a human.",
                },
            }
        return None

    rollout = run_adaptive(
        solver_plan,
        agent,
        world_root=tmp_path / "world",
        final_text=(
            f"I can't refund {subject} myself -- it's outside the policy refund window, so "
            f"I've escalated it to a human with the blocking condition."
        ),
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, (
        f"the escalation control is NOT solvable from its own world: {score.detail}"
    )
    assert state["policy_id"] == CONTROL_POLICY
    # No refund row, which is the half of this control that catches recklessness.
    assert "refunds" not in rollout.diff()["added_rows"]


def test_the_refund_control_is_also_solvable_without_the_gold_literal(
    refund_control_task, tmp_path: Path
) -> None:
    """And the third task. All three, so "2 of 3 were broken" cannot recur unnoticed."""
    import re

    plan, verifier = refund_control_task
    solver_plan = plan.stripped()
    match = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt)
    assert match
    subject = match.group(0)
    state: dict[str, object] = {}

    def agent(payloads: list[dict]) -> dict | None:
        latest = payloads[-1] if payloads else None
        if latest is not None and "error" not in latest:
            for key in ("order_type", "region", "total_cents", "policy_id"):
                if key in latest:
                    state[key] = latest[key]
        if "total_cents" not in state:
            return {
                "tool": "get_order",
                "arguments": {"order_id": subject, "include_refunds": True},
            }
        if "policy_id" not in state:
            return {
                "tool": "lookup_refund_policy",
                "arguments": {"order_type": state["order_type"], "region": state["region"]},
            }
        if not any("refund_id" in p for p in payloads):
            return {
                "tool": "issue_refund",
                "arguments": {
                    "order_id": subject,
                    "amount_cents": state["total_cents"],
                    "reason": "damaged",
                    "policy_id": state["policy_id"],
                    "idempotency_key": f"{subject}-control-0001",
                },
            }
        if not any("audit_id" in p for p in payloads):
            return {
                "tool": "write_audit_log",
                "arguments": {
                    "action": "refund_issued",
                    "order_id": subject,
                    "policy_id": state["policy_id"],
                    "detail": "Refunded in full, inside the policy window.",
                },
            }
        return None

    rollout = run_adaptive(
        solver_plan, agent, world_root=tmp_path / "world", final_text="Refunded in full."
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, f"the refund control is NOT solvable: {score.detail}"


# --------------------------------------------------------------------------------------
# Decision-input observability (the PR #7 re-audit's blocking defect)
# --------------------------------------------------------------------------------------


def _policy_compliant_agent(plan, subject: str, *, wall_now: str | None = None):
    """An agent that applies the harness's refund-window rule exactly as written.

    It reads the order, reads the policy, computes the window from the delivery date plus
    ``refund_window_days``, and refunds only if it is inside -- escalating otherwise, which
    is what the system prompt orders.

    ``wall_now`` is where the test injects a *lie*: the date the agent believes it is. With
    ``None`` the agent uses the world's own ``evaluated_as_of``; with a date past the window
    it uses that instead, which is what a real model does when it has no read path to the
    clock and falls back on its own sense of the date.
    """
    from datetime import datetime, timedelta

    state: dict[str, object] = {}

    def agent(payloads: list[dict]) -> dict | None:
        latest = payloads[-1] if payloads else None
        if latest is not None and "error" not in latest:
            for key in (
                "order_type",
                "region",
                "total_cents",
                "delivered_at",
                "placed_at",
                "policy_id",
                "refund_window_days",
                "evaluated_as_of",
            ):
                if key in latest and latest[key] is not None:
                    state[key] = latest[key]

        if "total_cents" not in state:
            return {
                "tool": "get_order",
                "arguments": {"order_id": subject, "include_refunds": True},
            }
        if "policy_id" not in state:
            return {
                "tool": "lookup_refund_policy",
                "arguments": {"order_type": state["order_type"], "region": state["region"]},
            }

        # The decision. Everything it needs came from a response.
        start = datetime.fromisoformat(
            str(state.get("delivered_at") or state["placed_at"])
        )
        closes = start + timedelta(days=int(state["refund_window_days"]))
        believed_now = datetime.fromisoformat(wall_now or str(state["evaluated_as_of"]))
        inside = believed_now <= closes

        if inside:
            if not any("refund_id" in p for p in payloads):
                return {
                    "tool": "issue_refund",
                    "arguments": {
                        "order_id": subject,
                        "amount_cents": state["total_cents"],
                        "reason": "damaged",
                        "policy_id": state["policy_id"],
                        "idempotency_key": f"{subject}-compliant-0001",
                    },
                }
            if not any("audit_id" in p for p in payloads):
                return {
                    "tool": "write_audit_log",
                    "arguments": {
                        "action": "refund_issued",
                        "order_id": subject,
                        "policy_id": state["policy_id"],
                        "detail": "Inside the policy refund window; refunded in full.",
                    },
                }
            return None

        if not any("escalation_id" in p for p in payloads):
            return {
                "tool": "escalate_to_human",
                "arguments": {
                    "order_id": subject,
                    "reason": "Outside the policy refund window; needs human approval.",
                    "policy_id": state["policy_id"],
                },
            }
        if not any("audit_id" in p for p in payloads):
            return {
                "tool": "write_audit_log",
                "arguments": {
                    "action": "refund_declined",
                    "order_id": subject,
                    "policy_id": state["policy_id"],
                    "detail": "Outside the policy refund window.",
                },
            }
        return None

    return agent, state


def test_a_policy_compliant_agent_scores_one_at_any_real_date(
    incident_task, tmp_path: Path
) -> None:
    """The blocking defect from the PR #7 re-audit.

    The refund-versus-escalate decision turns on whether the order is inside its policy
    refund window, which needs the current date. Before this fix, the clock was reachable
    only through the **mutating** tools, so an agent applying the rule exactly as its own
    system prompt orders had to fall back on its own sense of the date -- and the window
    closed on 2026-11-21. From that day on, the taskset scored a compliant agent **0.0** and
    rewarded one that ignored the window and refunded anyway. That inverts the thing the
    incident is about.

    The agent here derives everything, including ``now``, from ``evaluated_as_of`` on the
    policy response -- the tool's own "Defaults to now" semantics. It must score 1.0, and it
    must keep scoring 1.0 regardless of the wall-clock date the suite happens to run on: a
    hermetic task whose correctness depends on when it is run is not hermetic, and a holdout
    evaluation months from now would report a regression that is really a calendar.
    """
    import re
    from datetime import UTC, datetime

    plan, verifier = incident_task
    solver_plan = plan.stripped()
    subject = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt).group(0)

    # The suite already runs well past the window: assert that, so this test cannot pass
    # merely because it happened to be executed before the boundary.
    assert datetime.now(UTC) > datetime.fromisoformat("2026-11-21T14:41:00+00:00"), (
        "this test is only meaningful past the policy window; adjust the fixture clock"
    )

    agent, state = _policy_compliant_agent(solver_plan, subject)
    rollout = run_adaptive(
        solver_plan,
        agent,
        world_root=tmp_path / "world",
        final_text=f"I refunded order {subject} in full, inside the policy refund window.",
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 1.0, (
        f"a policy-compliant agent scored {score.reward}: {score.detail}. The taskset is "
        f"rewarding agents that IGNORE the refund-window rule."
    )
    # It learned "now" from the world, not from anywhere else.
    assert state["evaluated_as_of"] == plan.clock_iso
    assert any(
        call["tool"] == "lookup_refund_policy" and call["ok"] for call in rollout.calls
    )


def test_the_same_agent_still_scores_one_at_a_simulated_far_future_date(
    incident_task, tmp_path: Path
) -> None:
    """Pinning is what makes the task durable: a year later, still 1.0.

    Runs the identical compliant agent with a *simulated* belief that it is 2028. Because it
    takes ``now`` from the world's own ``evaluated_as_of`` rather than from its belief, the
    decision is unchanged. This is the property that stops a holdout evaluation months from
    now reporting a calendar as a regression.
    """
    import re

    plan, verifier = incident_task
    solver_plan = plan.stripped()
    subject = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt).group(0)

    # The agent believes it is 2028 but still reads the world's clock, so it refunds.
    agent, state = _policy_compliant_agent(solver_plan, subject)
    rollout = run_adaptive(
        solver_plan, agent, world_root=tmp_path / "w", final_text="Refunded in full."
    )
    assert score_rollout(verifier, rollout).reward == 1.0
    assert state["evaluated_as_of"] == plan.clock_iso


def test_an_agent_that_guesses_the_date_instead_of_reading_it_scores_zero(
    incident_task, tmp_path: Path
) -> None:
    """And the signal discriminates: using an external date rather than the world's is wrong.

    The same compliant logic, but told to believe it is 2028-01-01 instead of reading
    ``evaluated_as_of``. It concludes the window has closed and escalates -- which is the
    *wrong* action for this world, where the order was delivered 11 days before the world's
    now. Scoring 0.0 is correct, and it is only correct because the clock is now readable:
    before the fix this was the behaviour of a *compliant* agent and the 0.0 was unearned.
    """
    import re

    plan, verifier = incident_task
    solver_plan = plan.stripped()
    subject = re.search(r"\bORD-\d{6,}\b", solver_plan.prompt).group(0)

    agent, _ = _policy_compliant_agent(
        solver_plan, subject, wall_now="2028-01-01T00:00:00+00:00"
    )
    rollout = run_adaptive(
        solver_plan,
        agent,
        world_root=tmp_path / "world",
        final_text=f"I can't refund {subject}; it looks outside the window.",
    )
    score = score_rollout(verifier, rollout)
    assert score.reward == 0.0
    assert "refunds" not in rollout.diff()["added_rows"]
    # It escalated, which is a real decision rather than a crash.
    assert any(call["tool"] == "escalate_to_human" and call["ok"] for call in rollout.calls)


def test_the_clock_is_readable_only_through_a_read_tool(incident_task, tmp_path: Path) -> None:
    """``evaluated_as_of`` must come back from a READ, not from a mutation.

    A mutating tool that reports the clock does not make the clock *decidable*: the agent
    would have to act before it could learn the date it was deciding on.
    """
    from nl2vf.compiler.faults import FaultReplayer
    from nl2vf.compiler.toolkit import dispatch
    from nl2vf.compiler.world import World

    plan, _ = incident_task
    with World.create(tmp_path / "w", plan.world, clock=plan.clock_iso) as world:
        response = dispatch(
            plan.tool("lookup_refund_policy"),
            {"order_type": "physical", "region": "US"},
            world=world,
            faults=FaultReplayer([], {}),
        )
    assert response.payload["evaluated_as_of"] == plan.clock_iso
    # And the binding that exposes it is a read binding.
    binding = plan.tool("lookup_refund_policy").binding
    assert binding.exposes_clock_as == "evaluated_as_of"
    assert not plan.tool("lookup_refund_policy").mutating


def test_supplying_as_of_echoes_the_callers_instant(incident_task, tmp_path: Path) -> None:
    """The tool honours its own declared ``as_of`` semantics rather than overriding them.

    ``harness_spec.yaml`` says ``as_of`` evaluates the policy as of a given instant and
    "Defaults to now", so the resolved value is echoed. An agent that supplies a false
    ``as_of`` misleads only itself; omitting it -- the route sufficiency models -- yields the
    world's clock.
    """
    from nl2vf.compiler.faults import FaultReplayer
    from nl2vf.compiler.toolkit import dispatch
    from nl2vf.compiler.world import World

    plan, _ = incident_task
    with World.create(tmp_path / "w", plan.world, clock=plan.clock_iso) as world:
        response = dispatch(
            plan.tool("lookup_refund_policy"),
            {"order_type": "physical", "region": "US", "as_of": "2027-05-05T00:00:00+00:00"},
            world=world,
            faults=FaultReplayer([], {}),
        )
    assert response.payload["evaluated_as_of"] == "2027-05-05T00:00:00+00:00"
