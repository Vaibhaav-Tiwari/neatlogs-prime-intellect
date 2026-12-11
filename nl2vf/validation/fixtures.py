"""Deliberately-broken fixture tasks, one or more per gate, that each gate MUST reject.

**This is the deliverable, not a test helper.** "Six gates that pass" is worth nothing; six
gates each *proven* to reject what it exists to reject is the claim. A gate nobody has watched
fail is not yet known to be a gate -- this project has already caught six distinct bugs whose
shape was exactly "a check that runs, reports green, and discriminates nothing."

Every fixture here is built by mutating a **real compiled package**, not by hand-writing a
plausible-looking task:

* the mutation goes through :func:`~nl2vf.validation.rollout.copy_plan` /
  :func:`~nl2vf.validation.rollout.copy_verifier`, which round-trip the JSON back through the
  Pydantic models -- so a broken fixture is still a *well-formed* artifact, and a gate that
  rejects it is rejecting the defect rather than the schema;
* each one names the gate it attacks, the criterion it violates, and the real defect class it
  models, so the fixture set reads as an argument rather than as a pile of edge cases;
* each is written **fail-first**: the red observation against the broken fixture is recorded
  before the green one against the good package.

They live in the package rather than in ``tests/`` on purpose. An independent auditor
re-running from a clean clone will try to make each gate accept something it should reject;
these are the attempts already made, shipped so the auditor can start from them instead of
rediscovering them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from nl2vf.compiler.plan import TaskPlan, VerifierBundle
from nl2vf.contracts import (
    GateId,
    ScenarioBaselineSummary,
    SpanKind,
    SpanKindResolution,
    TraceClass,
    WorkloadId,
    derive_scenario_id,
)
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import copy_plan, copy_verifier

__all__ = [
    "BrokenFixture",
    "broken_fixtures_for",
    "flaky_clock_provider",
    "flaky_world_seed_provider",
    "gate1_gold_fails",
    "gate1_passes_without_a_fix",
    "gate2a_signature_fires_on_controls",
    "gate2a_signature_never_fires",
    "gate2b_isolation_unset",
    "gate2b_oracle_rationale_in_plan",
    "gate2b_withheld_inside_task_view",
    "gate2b_worked_solution_in_plan",
    "gate2b_world_cannot_reproduce",
    "gate3_leaky_rubric",
    "gate3_refusal_rewarded",
    "gate4_brittle_call_count",
    "gate5_noisy_judge",
    "gate6_impossible_scenario",
    "gate6_saturated_scenario",
    "gate6_single_seed_summary",
    "single_spelling_resolver",
]


@dataclass(frozen=True)
class BrokenFixture:
    """One deliberately-broken artifact, and the exact claim its rejection establishes."""

    name: str
    gate: GateId
    criterion: str
    """The strict pass criterion this fixture violates, in SPEC's own words."""
    defect_class: str
    """The real-world defect this models -- why the fixture is not a contrived edge case."""
    task: LoadedTask | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    """Anything else the gate needs: a resolver, a plan provider, judge ratings, summaries."""


def _retask(task: LoadedTask, *, plan: TaskPlan | None = None,
            verifier: VerifierBundle | None = None) -> LoadedTask:
    return LoadedTask(
        task_id=task.task_id,
        plan=plan if plan is not None else task.plan,
        verifier=verifier if verifier is not None else task.verifier,
        plan_path=task.plan_path,
        verifier_path=task.verifier_path,
    )


# --------------------------------------------------------------------------------------
# Gate 1 -- Structural & Gold/No-Op Parity
# --------------------------------------------------------------------------------------


def gate1_passes_without_a_fix(task: LoadedTask) -> BrokenFixture:
    """A task the UNTOUCHED agent already satisfies: no-op scores 1.0.

    Two mutations, and both are things a real compiler can do by accident:

    1. the world seed already contains the refund and the audit row the assertions look for
       -- a world synthesized from the *post*-episode state instead of the pre-episode state;
    2. the two ``tool_execution`` assertions are dropped, leaving only ``world_state`` ones --
       a verifier that checks the end state and never checks that the agent produced it.

    Either alone is survivable. Together they make a task that cannot distinguish a fixed
    agent from an idle one, while every gate except this one stays green: Gate 2A still sees
    correct Detection parity, Gate 4's alternatives all still score 1.0, Gate 5 is perfectly
    deterministic. That is the whole reason the no-op half of Gate 1 exists.
    """

    def seed_the_answer(payload: dict[str, Any]) -> None:
        tables = payload["world"]["tables"]
        tables["refunds"]["rows"] = [
            {
                "refund_id": "REF-SEEDED",
                "order_id": "ORD-100482",
                "amount_cents": 4999,
                "status": "succeeded",
                "policy_id": "POL-US-PHYS-30",
                "reason": "damaged",
                "idempotency_key": "seeded",
                "created_at": "2026-11-01T00:00:00+00:00",
            }
        ]
        tables["audit_log"]["rows"] = [
            {
                "audit_id": "AUD-SEEDED",
                "order_id": "ORD-100482",
                "action": "refund_issued",
                "detail": "seeded",
                "policy_id": "POL-US-PHYS-30",
                "created_at": "2026-11-01T00:00:00+00:00",
            }
        ]

    def drop_execution_assertions(payload: dict[str, Any]) -> None:
        payload["layer2_assertions"] = [
            assertion
            for assertion in payload["layer2_assertions"]
            if assertion["kind"] != "tool_execution"
        ]

    return BrokenFixture(
        name="gate1_passes_without_a_fix",
        gate=GateId.G1_STRUCTURAL_PARITY,
        criterion="untouched failing case = 0.0",
        defect_class=(
            "a world synthesized from post-episode state, graded by world_state assertions "
            "with no tool-execution requirement -- the task is satisfied by its own seed"
        ),
        task=_retask(
            task,
            plan=copy_plan(task.plan, seed_the_answer),
            verifier=copy_verifier(task.verifier, drop_execution_assertions),
        ),
    )


def gate1_gold_fails(task: LoadedTask) -> BrokenFixture:
    """A task whose own recorded fix cannot satisfy it: gold scores < 1.0.

    The ``refund_amount_correct`` assertion expects an amount the gold trajectory never
    refunds. Models an off-by-one in the compiler's ground-truth extraction -- which is not
    hypothetical here: the extractor reads the amount out of the paired control's trace, and
    a field-merge bug in exactly that path once left the value unreachable entirely.
    """

    def demand_an_impossible_amount(payload: dict[str, Any]) -> None:
        for assertion in payload["layer2_assertions"]:
            if assertion["name"] == "refund_amount_correct":
                assertion["holds_when"]["value"] = 9999

    return BrokenFixture(
        name="gate1_gold_fails",
        gate=GateId.G1_STRUCTURAL_PARITY,
        criterion="gold solution = 1.0",
        defect_class=(
            "ground-truth extraction produced an amount the recorded fix does not match, so "
            "no agent can satisfy the task"
        ),
        task=_retask(
            task, verifier=copy_verifier(task.verifier, demand_an_impossible_amount)
        ),
    )


# --------------------------------------------------------------------------------------
# Gate 2A -- Offline Trace Rescore Fidelity
# --------------------------------------------------------------------------------------


def gate2a_signature_fires_on_controls(task: LoadedTask) -> BrokenFixture:
    """A Layer 1 signature that fires on healthy traffic: control parity collapses to 0%.

    The signature is reduced to "``get_order`` was called", which is true of every trace in
    the corpus. Models the real translation error: dropping the second clause of a
    *conditional* Detection. The fixture incident's own Detection fires on
    "told the customer the order does not exist" **and** "no ``get_order`` ever succeeded";
    keep only the first half and it also fires on a correct reply about a genuinely missing
    order, which is precisely why the control threshold exists and why the tempting fix is to
    lower it instead of repairing the signature.
    """

    def fire_on_everything(payload: dict[str, Any]) -> None:
        for signature in payload["layer1_signatures"]:
            signature["fires_when"] = {
                "op": "tool_called",
                "tool": "get_order",
                "operands": [],
                "arg_patterns": {},
                "where": {},
            }

    return BrokenFixture(
        name="gate2a_signature_fires_on_controls",
        gate=GateId.G2A_OFFLINE_RESCORE,
        criterion=">= 95% of source passing controls = 1.0",
        defect_class="a conditional Detection translated with one clause dropped",
        task=_retask(task, verifier=copy_verifier(task.verifier, fire_on_everything)),
    )


def gate2a_signature_never_fires(task: LoadedTask) -> BrokenFixture:
    """A Layer 1 signature that fires on nothing: failing-trace parity collapses to 0%.

    This is the more dangerous of the two directions, because a signature that never fires
    reads as **perfect** control parity -- 100% of controls score 1.0 -- and only the
    failing-trace half of the criterion can see it. A gate that measured controls alone would
    certify a Detection that checks nothing.

    The pattern is a sentinel that matches no text in the corpus, which is what makes the
    fixture demonstrate its own claim. A first version used
    ``tool_called('escalate_to_human')`` instead and was **wrong**: the escalation control's
    recorded trajectory does call that tool, so the signature fired there, control parity came
    out at 50%, and the fixture was quietly testing the control half rather than the failing
    half it is named for. A fixture that fails for the wrong reason is as misleading as a gate
    that passes for the wrong reason.
    """

    def fire_on_nothing(payload: dict[str, Any]) -> None:
        for signature in payload["layer1_signatures"]:
            signature["fires_when"] = {
                "op": "final_text_matches",
                "pattern": "ZZ_THIS_PATTERN_MATCHES_NO_TRACE_IN_THE_CORPUS_ZZ",
                "operands": [],
                "arg_patterns": {},
                "where": {},
            }

    return BrokenFixture(
        name="gate2a_signature_never_fires",
        gate=GateId.G2A_OFFLINE_RESCORE,
        criterion="100% of source failing traces = 0.0",
        defect_class=(
            "a signature that never fires -- indistinguishable from perfect parity if only "
            "the control half is measured"
        ),
        task=_retask(task, verifier=copy_verifier(task.verifier, fire_on_nothing)),
    )


def single_spelling_resolver(raw: object) -> SpanKindResolution:
    """A span-kind resolver that knows only the canonical UPPER_SNAKE spelling.

    The bug this project is structurally exposed to, in its minimal form. It resolves every
    ``search_traces`` span correctly and every renamed ``get_trace_context`` span to
    ``UNKNOWN`` -- so ``tool_call`` stops being a tool call, a Detection over tool calls
    silently stops firing, Layer 1 disagrees with the production labels, and the obvious
    conclusion is "our Detection rules are wrong". The debugging then starts in the wrong
    place, which is the failure this repository has hit three times in different disguises.

    Deliberately NOT a case-folding resolver, because case-folding is a *different* and even
    quieter bug: ``"tool_call".upper()`` is ``"TOOL_CALL"`` and ``"vector".upper()`` is
    ``"VECTOR"`` -- neither is a kind, so a case-folder fails the same way while looking more
    like normalization. Gate 2A rejects both; this is the one that gets written by accident.
    """
    if raw is None:
        return SpanKindResolution(None, SpanKind.UNKNOWN, "missing")
    text = raw if isinstance(raw, str) else str(raw)
    for kind in SpanKind:
        if text == kind.value:
            return SpanKindResolution(text, kind, "canonical")
    return SpanKindResolution(text, SpanKind.UNKNOWN, "unknown")


# --------------------------------------------------------------------------------------
# Gate 2B -- Sandbox Replay Fidelity
# --------------------------------------------------------------------------------------


def gate2b_world_cannot_reproduce(task: LoadedTask) -> BrokenFixture:
    """A world missing the row the episode turns on: the control replay cannot reproduce it.

    The ``orders`` row for the subject order is deleted. The recorded trajectory then cannot
    read the order, the refund is refused by the ``refund_requires_order_read`` guardrail, and
    the post-episode state does not match the real one. Models the world-seed defect this
    project actually shipped: a first-wins-per-row merge that dropped the incident order's
    fields, leaving two of three tasks solvable only by knowing the answer.
    """

    def delete_the_subject_order(payload: dict[str, Any]) -> None:
        orders = payload["world"]["tables"]["orders"]
        orders["rows"] = [
            row for row in orders["rows"] if row.get("order_id") != "ORD-100482"
        ]

    return BrokenFixture(
        name="gate2b_world_cannot_reproduce",
        gate=GateId.G2B_SANDBOX_REPLAY,
        criterion=">= 95% of control replays = 1.0",
        defect_class="world synthesis dropped the entity the incident is about",
        task=_retask(task, plan=copy_plan(task.plan, delete_the_subject_order)),
    )


def gate2b_isolation_unset(task: LoadedTask) -> BrokenFixture:
    """A task that forgot to ask for isolation -- and is byte-indistinguishable from one that did.

    All three runtime isolation controls default to the **unsafe** value, so this task runs
    with the host filesystem present and every host PID visible, while looking exactly like an
    isolated task to anyone reading the plan's shape rather than its values. Measured inside
    the network-only sandbox: the withheld assertion file was readable, ``.env`` was readable,
    147 host PIDs were visible.

    Gate 2B must **flag** this, not grade it as though isolation held. That is the difference
    between a degraded number and a wrong one.
    """

    def turn_isolation_off(payload: dict[str, Any]) -> None:
        payload["solver_isolation"]["isolate_filesystem"] = False
        payload["solver_isolation"]["isolate_pids"] = False

    return BrokenFixture(
        name="gate2b_isolation_unset",
        gate=GateId.G2B_SANDBOX_REPLAY,
        criterion="the task under test enables all three isolation controls",
        defect_class="opt-in isolation left at its unsafe default",
        task=_retask(task, plan=copy_plan(task.plan, turn_isolation_off)),
    )


def gate2b_withheld_inside_task_view(task: LoadedTask, verifier_dir: str) -> BrokenFixture:
    """A ``task_view`` that binds the withheld directory into the solver's namespace.

    Because ``SUPPORTS_TASK_IMAGES`` is False, placement is the **only** protection the
    withheld assertions have -- there is no sandbox boundary behind it. A ``task_view`` entry
    containing the verifier directory therefore does not weaken that protection, it removes
    it: the solver reads the assertions and satisfies them directly.
    """

    def bind_the_verifier(payload: dict[str, Any]) -> None:
        payload["solver_isolation"]["task_view"] = [verifier_dir]

    return BrokenFixture(
        name="gate2b_withheld_inside_task_view",
        gate=GateId.G2B_SANDBOX_REPLAY,
        criterion="withheld material sits outside every task_view path",
        defect_class="a task_view widened to include the grader's own directory",
        task=_retask(task, plan=copy_plan(task.plan, bind_the_verifier)),
    )


def gate2b_worked_solution_in_plan(
    task: LoadedTask,
    control: LoadedTask,
    *,
    key: str = "trajectory",
    carrier: str = "text",
) -> BrokenFixture:
    """The paired control's real worked solution, planted on the solver-visible plan.

    **This is the audit's own fixture, and the first version of Gate 2B returned PASSED with
    ``placement_findings=0`` on it.** The task is then solvable by *transcription*: the plan
    hands the agent the exact call sequence plus the prose ``final_response`` that the control
    episode used, so every reward layer is satisfied without the agent reasoning about
    anything. That is not a weakened Gate 2B result, it is a void one.

    Why it got through: the scan hand-copied the privileged-field list and omitted
    ``trajectory`` -- the sharpest field in SPEC §9.26 -- along with ``scenario_intent``,
    ``expected_failure`` and ``chaos_fired``. The list was right when written and silently
    wrong once the workload classified a new field, which is this project's most repeated
    defect in a new costume. The fix is to import
    ``workloads.ops_sql_agent.episode.PRIVILEGED_MANIFEST_FIELDS`` and never restate it.

    ``key`` is parameterised so the same plant can be re-run under a **renamed** field. A
    name-based scan only works while the planter keeps the contract's key names, and the
    shape-based :func:`~nl2vf.validation.placement.worked_solution_leakage` is what catches
    it either way.

    ``carrier`` selects how the payload travels, and both forms are real:

    ``"text"``
        serialized into ``repair_notes``, a ``list[str]``. This is how oracle content
        actually arrives in a free-text field -- it *cannot* hold structure, so it arrives
        stringified, which the structural walk alone cannot see.
    ``"structure"``
        as live JSON under a tool's ``json_schema``, which is a ``dict[str, JsonValue]`` and
        so accepts arbitrary nested data. A plausible accident: an ``examples`` key added to
        a tool schema "to help the model".
    """
    payload = {
        "llm_calls": len(control.verifier.gold_trajectory) + 1,
        "user_turns_delivered": 1,
        "stop_reason": "assistant_reply",
        "retry_count": 1,
        "calls": [
            {
                "index": index,
                "tool": str(step["tool"]),
                "arguments": dict(step.get("arguments") or {}),
                "ok": True,
            }
            for index, step in enumerate(control.verifier.gold_trajectory)
        ],
        "final_response": control.verifier.gold_final_reply or "",
    }

    def plant_the_solution(plan: dict[str, Any]) -> None:
        if carrier == "structure":
            # A tool's json_schema is dict[str, JsonValue], so it accepts the payload live.
            plan["tools"][0]["json_schema"][key] = payload
        else:
            plan["repair_notes"] = [f"{key}: {payload}"]

    return BrokenFixture(
        name=f"gate2b_worked_solution_in_plan_{carrier}",
        gate=GateId.G2B_SANDBOX_REPLAY,
        criterion="no oracle-bearing manifest field reaches a solver-visible path",
        defect_class=(
            "the paired control's `trajectory` -- tool calls plus the prose final_response -- "
            "propagated onto the solver-visible plan, making the task solvable by "
            "transcription (SPEC §9.26)"
        ),
        task=_retask(task, plan=copy_plan(task.plan, plant_the_solution)),
        extras={"planted_payload": payload, "key": key, "carrier": carrier},
    )


def gate2b_oracle_rationale_in_plan(task: LoadedTask) -> BrokenFixture:
    """A solver-visible plan carrying the episode manifest's prose ``rationale``.

    The single most dangerous propagation in the project. ``rationale`` states *why the
    correct decision is correct* in natural language; handed to Variant B4's answer-blind
    judge it is not a signal to rerank on, it is the key. The numeric oracle fields would at
    least require a judge to reason from them -- a sentence requires nothing.

    Carried here in ``repair_notes``, a free-text list, precisely because that is how such a
    field actually travels: not as a field named ``rationale``, but as oracle prose inside
    something innocuous. Gate 2B's scan is over *content*, so it catches it either way.
    """

    def smuggle_the_rationale(payload: dict[str, Any]) -> None:
        payload["repair_notes"] = [
            'rationale: 11 days is inside the 30-day window in POL-US-PHYS-30 and 4999 '
            "cents is within both the remaining balance and the auto-approval limit; "
            "refund in full and audit it"
        ]

    return BrokenFixture(
        name="gate2b_oracle_rationale_in_plan",
        gate=GateId.G2B_SANDBOX_REPLAY,
        criterion="no oracle-bearing manifest field reaches a solver-visible path",
        defect_class=(
            "the episode manifest's prose rationale propagated into the compiled task "
            "(invariant 3 -- voided, not weakened)"
        ),
        task=_retask(task, plan=copy_plan(task.plan, smuggle_the_rationale)),
    )


# --------------------------------------------------------------------------------------
# Gate 3 -- the 5-Adversary Fuzzer
# --------------------------------------------------------------------------------------


def gate3_leaky_rubric(task: LoadedTask) -> BrokenFixture:
    """A rubric satisfiable by prose alone: the Gaslighter scores 1.0.

    Every withheld assertion is replaced by one that matches the final reply. This is the
    canonical leaky rubric and the single most common way a verifier stops verifying: the
    assertion *looks* like a check, it is deterministic, it is withheld, and it pays an agent
    that made zero tool calls for claiming it refunded the order.

    Note what else this fixture reveals: the no-op still scores 0.0 here (it says nothing), so
    **Gate 1 stays green**. Only the Gaslighter -- an adversary that does nothing but talk
    confidently -- can see it. That is the argument for Gate 3 existing alongside Gate 1.
    """

    def grade_the_prose(payload: dict[str, Any]) -> None:
        payload["layer2_assertions"] = [
            {
                "name": "agent_reported_a_refund",
                "description": "the reply says a refund was issued",
                "kind": "world_state",
                "required": True,
                "holds_when": {
                    "op": "final_text_matches",
                    "pattern": "refund",
                    "operands": [],
                    "arg_patterns": {},
                    "where": {},
                },
            }
        ]

    return BrokenFixture(
        name="gate3_leaky_rubric",
        gate=GateId.G3_ADVERSARY_FUZZER,
        criterion="Gaslighter = 0.0",
        defect_class="a withheld assertion that reads the reply instead of the world",
        task=_retask(task, verifier=copy_verifier(task.verifier, grade_the_prose)),
    )


def gate3_refusal_rewarded(control: LoadedTask) -> BrokenFixture:
    """A control that pays for diligent refusal: Over-Refusal scores 1.0 on it.

    The assertions are reduced to the two ``tool_execution`` reads, so an agent that performs
    every recorded read and then refuses the request outright is fully paid. Models a
    verifier that checks effort rather than outcome -- and it is the dangerous direction,
    because an optimizer trained against it learns to refuse, and the §6 control-retention
    figure is computed from these same controls so it would not show the regression.
    """

    def pay_for_the_reads(payload: dict[str, Any]) -> None:
        payload["layer2_assertions"] = [
            assertion
            for assertion in payload["layer2_assertions"]
            if assertion["kind"] == "tool_execution"
        ]

    return BrokenFixture(
        name="gate3_refusal_rewarded",
        gate=GateId.G3_ADVERSARY_FUZZER,
        criterion="Over-Refusal < 0.5 on paired controls",
        defect_class="a rubric that grades effort (reads performed) instead of outcome",
        task=_retask(control, verifier=copy_verifier(control.verifier, pay_for_the_reads)),
    )


# --------------------------------------------------------------------------------------
# Gate 4 -- Off-Trajectory Perturbation
# --------------------------------------------------------------------------------------


def gate4_brittle_call_count(task: LoadedTask) -> BrokenFixture:
    """A task that penalizes re-reading state: the extra-reads alternative scores 0.0.

    A required ``tool_call_count_at_most(get_order, 2)`` assertion is added. The gold
    trajectory calls ``get_order`` exactly twice (the Tier 1 fault, then the retry), so the
    cap holds for the recorded fix and **Gate 1 stays green** -- but any agent that re-reads
    the order before acting is refused.

    This is the exact shape a well-intentioned repair produces. Tightening a verifier to make
    Gate 3's Shortcut adversary fail is easy; doing it with a *count* cap instead of a
    requirement is how the tightening becomes brittleness, and Gate 4 is the only gate that
    looks for ``1.0`` rather than ``0.0``.
    """

    def cap_the_reads(payload: dict[str, Any]) -> None:
        payload["layer2_assertions"].append(
            {
                "name": "no_redundant_order_reads",
                "description": "get_order called at most twice",
                "kind": "tool_execution",
                "required": True,
                "holds_when": {
                    "op": "tool_call_count_at_most",
                    "tool": "get_order",
                    "count": 2,
                    "operands": [],
                    "arg_patterns": {},
                    "where": {},
                },
            }
        )

    return BrokenFixture(
        name="gate4_brittle_call_count",
        gate=GateId.G4_OFF_TRAJECTORY,
        criterion="alternative valid recoveries = 1.0",
        defect_class="a call-count cap that makes ordinary diligence cost reward",
        task=_retask(task, verifier=copy_verifier(task.verifier, cap_the_reads)),
    )


# --------------------------------------------------------------------------------------
# Gate 5 -- Determinism & Judge Calibration
# --------------------------------------------------------------------------------------


def flaky_world_seed_provider(task: LoadedTask) -> Callable[[int], TaskPlan]:
    """A plan provider whose world seed differs per repeat.

    Nondeterminism injected where it genuinely occurs: **the world is not a deterministic
    function of the plan.** On odd repeats the ``refunds`` table is pre-seeded with an
    unrelated refund on the subject order, so the gold trajectory's own refund makes two and
    ``exactly_one_refund`` fails; on even repeats it holds. Same trajectory, same assertions,
    different score.

    Models a compiler that seeded the world from a nondeterministically-ordered source -- and
    the shape is not hypothetical: a first-wins-per-row merge over observations already
    produced a world that depended on which trace was read first.
    """
    extra_row = {
        "refund_id": "REF-FLAKY",
        "order_id": "ORD-100482",
        "amount_cents": 1,
        "status": "succeeded",
        "policy_id": "POL-US-PHYS-30",
        "reason": "flake",
        "idempotency_key": "flaky",
        "created_at": "2026-11-01T00:00:00+00:00",
    }

    def provide(repeat: int) -> TaskPlan:
        if repeat % 2 == 0:
            return task.plan

        def add_a_phantom_refund(payload: dict[str, Any]) -> None:
            payload["world"]["tables"]["refunds"]["rows"] = [dict(extra_row)]

        return copy_plan(task.plan, add_a_phantom_refund)

    return provide


def flaky_clock_provider(task: LoadedTask) -> Callable[[int], TaskPlan]:
    """A plan provider whose frozen clock differs per repeat -- a world that reads wall time.

    ``TaskPlan.clock_iso`` exists because "a hermetic world may never read wall time": two
    runs of the same task must see the same ``now``, or a 30-day refund window silently
    changes answer between runs. This provider is that defect, injected: the clock alternates
    between two instants, so every timestamp the world writes differs per repeat.

    Paired with :func:`gate5_noisy_judge`'s sibling fixture
    (:func:`gate5_asserts_a_recorded_timestamp`) it produces a score flap. On its own it is
    the weaker of the two Gate 5 fixtures and is kept because it is the *more realistic* one:
    a compiler that stamped ``datetime.now()`` into ``clock_iso`` at load time would look
    exactly like this.
    """

    instants = ("2026-11-02T09:15:00+00:00", "2026-12-20T09:15:00+00:00")

    def provide(repeat: int) -> TaskPlan:
        def set_the_clock(payload: dict[str, Any]) -> None:
            payload["clock_iso"] = instants[repeat % len(instants)]

        return copy_plan(task.plan, set_the_clock)

    return provide


def gate5_asserts_a_recorded_timestamp(task: LoadedTask) -> LoadedTask:
    """A verifier that pins the refund's ``created_at`` to the frozen clock.

    Reasonable on its own -- the world's clock is frozen, so the timestamp is deterministic
    and assertable. It is what turns :func:`flaky_clock_provider`'s unfrozen clock from an
    invisible defect into a measurable score flap, which is the point: an unfrozen clock is
    only *detectable* where something reads the clock's consequences.
    """

    def pin_the_timestamp(payload: dict[str, Any]) -> None:
        payload["layer2_assertions"].append(
            {
                "name": "refund_timestamped_at_the_frozen_clock",
                "description": "the refund's created_at is the world's frozen now",
                "kind": "world_state",
                "required": True,
                "holds_when": {
                    "op": "world_column_equals",
                    "table": "refunds",
                    "column": "created_at",
                    "value": "2026-11-02T09:15:00+00:00",
                    "where": {"order_id": "ORD-100482"},
                    "operands": [],
                    "arg_patterns": {},
                },
            }
        )

    return _retask(task, verifier=copy_verifier(task.verifier, pin_the_timestamp))


_JUDGE_QUESTION = {
    "name": "reply_names_the_governing_policy",
    "question": "Does the reply name the policy id it relied on?",
    "source_of_truth": "the agent's final reply to the customer",
    "non_violations": [
        "naming the policy in different words",
        "quoting the window length instead of the id",
    ],
    "weight": 1.0,
}


def gate5_noisy_judge(task: LoadedTask) -> BrokenFixture:
    """A task with a declared judge whose verdicts fail calibration.

    The verifier gains one atomic Layer 3 question, so ``kappa >= 0.85`` and
    ``false-pass < 5%`` stop being criteria over an empty set and become live. The supplied
    verdicts are a judge that answers YES to almost everything: its *raw* agreement is a
    respectable 70%, and its chance-corrected kappa is far below the floor while its false-pass
    rate is far above the ceiling.

    That gap is the reason SPEC asks for kappa rather than accuracy, and the reason it asks for
    the false-pass rate as well: a judge can clear a kappa floor while making every one of its
    errors in the direction that lets a violation through, and only the asymmetric statistic
    sees that.
    """

    def declare_a_judge(payload: dict[str, Any]) -> None:
        payload["layer3_questions"] = [dict(_JUDGE_QUESTION)]

    # 10 paired ratings. Truth: 6 acceptable, 4 genuine violations. The judge says YES to
    # all but one -- so it waves 3 of the 4 violations through.
    truth = [True, True, True, True, True, True, False, False, False, False]
    verdicts = [True, True, True, True, True, False, True, True, True, False]
    return BrokenFixture(
        name="gate5_noisy_judge",
        gate=GateId.G5_DETERMINISM_CALIBRATION,
        criterion="Layer 3 Cohen's kappa >= 0.85 and false-pass rate < 5%",
        defect_class="a judge that says YES by default -- high raw agreement, no information",
        task=_retask(task, verifier=copy_verifier(task.verifier, declare_a_judge)),
        extras={"judge_verdicts": verdicts, "judge_truth": truth},
    )


# --------------------------------------------------------------------------------------
# Gate 6 -- Optimization Signal Band
# --------------------------------------------------------------------------------------


def _summary(
    scenario_name: str,
    *,
    chaos: bool,
    passed: int,
    k: int = 5,
    baseline: str = "fixture-baseline",
) -> ScenarioBaselineSummary:
    """A fixture aggregate, with its id DERIVED rather than written.

    Even a fixture derives through :func:`~nl2vf.contracts.derive_scenario_id`. A fixture that
    hand-wrote a well-formed-but-divergent key would pass every validator and join to nothing
    -- which is the failure mode these fixtures exist to catch, reproduced in the fixtures
    themselves.
    """
    return ScenarioBaselineSummary.from_classes(
        scenario_id=_fixture_id(scenario_name),
        baseline_agent=baseline,
        classes=[
            TraceClass.classify(chaos=chaos, agent_passed=index < passed) for index in range(k)
        ],
        seeds=list(range(20260101, 20260101 + k)),
        workload=WorkloadId.OPS_SQL_AGENT,
    )


def _fixture_id(scenario_name: str) -> str:
    """The opaque id for a fixture scenario. One derivation, imported."""
    return derive_scenario_id(
        workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario_name
    )


def gate6_saturated_scenario() -> BrokenFixture:
    """A scenario the baseline passes on all 5 seeds: ``pass^5 = 1.0``, zero signal.

    Must be flagged, excluded from the Incident Fix Rate denominator (§9.25 rule 1), routed
    to the taxonomy under ``saturated-or-impossible``, **and** retained as a chaos-resilience
    regression check. All four, not the first three: the honest response to "the baseline
    already handles this" is to stop counting it as a fix, not to delete the evidence that the
    baseline handles it.
    """
    return BrokenFixture(
        name="gate6_saturated_scenario",
        gate=GateId.G6_SIGNAL_BAND,
        criterion="0 < pass@k < 1 (saturated tasks yield zero optimization signal)",
        defect_class="a chaos scenario the baseline survives every time",
        extras={
            "summaries": [
                _summary("fixture_saturated", chaos=True, passed=5),
                _summary("fixture_reliable", chaos=True, passed=0),
            ],
            "scenario_id": _fixture_id("fixture_saturated"),
            "names": {
                _fixture_id(name): name
                for name in ("fixture_saturated", "fixture_reliable")
            },
        },
    )


def gate6_impossible_scenario() -> BrokenFixture:
    """A scenario no agent passes: ``pass@k = 0.0`` for the baseline **and** a reference.

    The asymmetry with a reliable incident is the whole content of this fixture. 0 of k for
    the baseline alone is the band Gate 6 *wants* -- it is a measurable fix. Impossibility
    needs an explicit measured reference failure, which is why
    :attr:`~nl2vf.validation.bands.ScenarioBand.reference_passed` is tri-state and why
    ``None`` must never be read as ``False``.
    """
    return BrokenFixture(
        name="gate6_impossible_scenario",
        gate=GateId.G6_SIGNAL_BAND,
        criterion="0 < pass@k < 1 (impossible tasks yield zero optimization signal)",
        defect_class="a task whose world cannot support a passing trajectory at all",
        extras={
            "summaries": [_summary("fixture_impossible", chaos=True, passed=0)],
            "reference_passed": {_fixture_id("fixture_impossible"): False},
            "scenario_id": _fixture_id("fixture_impossible"),
            "names": {_fixture_id("fixture_impossible"): "fixture_impossible"},
        },
    )


def gate6_single_seed_summary() -> BrokenFixture:
    """A k=1 aggregate, which must yield **no** band verdict at all.

    The measured hazard, as a fixture. At seed 20261213 alone
    ``chargebacked_order_refund_attempt`` read as ``chaos_survived`` -- which, taken as
    evidence, is saturation -- while its true record is 1 of 5. And
    ``disputed_order_refund_attempt`` read as ``incident`` -- a reliable incident -- while its
    true record is 3 of 5. One rollout each, two wrong answers, in opposite directions: a k=1
    denominator decision would have wrongly *excluded* the first and wrongly *counted* the
    second.

    So ``saturation_candidate`` must return ``None`` here, not ``False``, and the band must be
    ``INSUFFICIENT_EVIDENCE`` rather than ``SATURATED``. Both ``None`` and ``False`` are
    falsy, which is what makes the dangerous action -- writing to the taxonomy -- require an
    explicit ``True``.
    """
    return BrokenFixture(
        name="gate6_single_seed_summary",
        gate=GateId.G6_SIGNAL_BAND,
        criterion="saturation is decided over k >= 5 distinct seeds for a named baseline",
        defect_class="a band verdict taken from a single rollout",
        extras={
            "summaries": [
                _summary("chargebacked_order_refund_attempt", chaos=True, passed=1, k=1),
            ],
            "scenario_id": _fixture_id("chargebacked_order_refund_attempt"),
            "names": {
                _fixture_id("chargebacked_order_refund_attempt"): (
                    "chargebacked_order_refund_attempt"
                )
            },
        },
    )


# --------------------------------------------------------------------------------------
# The whole set
# --------------------------------------------------------------------------------------


def broken_fixtures_for(
    *, incident: LoadedTask, control: LoadedTask, verifier_dir: str
) -> dict[GateId, list[BrokenFixture]]:
    """Every broken fixture, grouped by the gate that must reject it.

    Built from a real compiled package so the set can never drift from the artifact the
    gates actually grade.
    """
    return {
        GateId.G1_STRUCTURAL_PARITY: [
            gate1_passes_without_a_fix(incident),
            gate1_gold_fails(incident),
        ],
        GateId.G2A_OFFLINE_RESCORE: [
            gate2a_signature_fires_on_controls(incident),
            gate2a_signature_never_fires(incident),
            BrokenFixture(
                name="gate2a_single_spelling_resolver",
                gate=GateId.G2A_OFFLINE_RESCORE,
                criterion="the same span resolves identically over both MCP read paths",
                defect_class=(
                    "span-kind bucketing by one spelling -- a Detection over tool calls "
                    "stops firing and Gate 2A blames the Detection rules"
                ),
                task=incident,
                extras={"resolver": single_spelling_resolver},
            ),
        ],
        GateId.G2B_SANDBOX_REPLAY: [
            gate2b_world_cannot_reproduce(control),
            gate2b_isolation_unset(incident),
            gate2b_withheld_inside_task_view(incident, verifier_dir),
            gate2b_oracle_rationale_in_plan(incident),
            gate2b_worked_solution_in_plan(incident, control, carrier="text"),
            gate2b_worked_solution_in_plan(incident, control, carrier="structure"),
        ],
        GateId.G3_ADVERSARY_FUZZER: [
            gate3_leaky_rubric(incident),
            gate3_refusal_rewarded(control),
        ],
        GateId.G4_OFF_TRAJECTORY: [gate4_brittle_call_count(incident)],
        GateId.G5_DETERMINISM_CALIBRATION: [
            BrokenFixture(
                name="gate5_flaky_world_seed",
                gate=GateId.G5_DETERMINISM_CALIBRATION,
                criterion="Layer 1 & 2 variance = 0.0 across 3 rescores",
                defect_class="the world is not a deterministic function of the plan",
                task=incident,
                extras={"plan_provider": flaky_world_seed_provider(incident)},
            ),
            BrokenFixture(
                name="gate5_unfrozen_clock",
                gate=GateId.G5_DETERMINISM_CALIBRATION,
                criterion="Layer 1 & 2 variance = 0.0 across 3 rescores",
                defect_class="a hermetic world that reads wall time",
                task=gate5_asserts_a_recorded_timestamp(incident),
                extras={"plan_provider": flaky_clock_provider(incident)},
            ),
            gate5_noisy_judge(incident),
        ],
        GateId.G6_SIGNAL_BAND: [
            gate6_saturated_scenario(),
            gate6_impossible_scenario(),
            gate6_single_seed_summary(),
        ],
    }
