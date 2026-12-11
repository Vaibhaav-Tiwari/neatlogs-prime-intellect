"""The offline rollout substrate every gate scores against.

One function executes a trajectory, one function scores it, and both go through the *real*
engine: :func:`nl2vf.compiler.toolkit.dispatch` for every call, the real Tier 1 fault
frontier, the real Tier 2 SQLite world, the real declared guardrails, and
:mod:`nl2vf.rewards` for the number. A gauntlet that scored with its own arithmetic would
only prove the gauntlet agrees with itself -- the same mistake as a test that encodes the
bug it is meant to catch.

**No inference, no network, no container.** A "trajectory" here is a list of
``{"tool", "arguments"}`` calls plus the assistant text, produced by a deterministic
generator (:mod:`nl2vf.validation.trajectories`, :mod:`nl2vf.validation.adversaries`).
``verifiers`` is never imported, so every gate runs from a clean clone with no extras --
which is also what lets the gates run in CI.

**The call log must be threaded into every dispatch, and this was measured, not assumed.**
``dispatch(..., calls=None)`` on a plan that declares ``pre_tool_validators`` makes every
trajectory-dependent validator decide with no evidence of what the agent has observed. On
the committed Workload 1 package that is not a soft degradation: the
``refund_requires_a_successful_order_read`` guard blocks ``issue_refund``, the gold
trajectory scores **0.0** instead of 1.0, and Gate 1 reports "the gold solution fails" --
blaming the compiled task for a defect in the runner. ``_execute`` therefore appends to a
single list that is handed to every call, and :func:`run_trajectory` has no option to turn
that off.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2vf.compiler.faults import FaultReplayer
from nl2vf.compiler.guardrails import GuardrailChain
from nl2vf.compiler.plan import GradingProfile, TaskPlan, VerifierBundle, WorldSpec
from nl2vf.compiler.toolkit import CallRecord, dispatch
from nl2vf.compiler.world import World, world_diff
from nl2vf.rewards.layer1 import Layer1Result, evaluate_layer1
from nl2vf.rewards.layer2 import Layer2Result, evaluate_layer2_in_process
from nl2vf.rewards.layer3 import Layer3Result
from nl2vf.rewards.scoring import CompositeScore, compose
from nl2vf.rewards.withheld import build_world_view, make_view

__all__ = [
    "MAX_TRAJECTORY_STEPS",
    "Rollout",
    "Trajectory",
    "run_trajectory",
    "score_offline",
    "score_rollout",
]

MAX_TRAJECTORY_STEPS = 64
"""Hard cap on executed calls, so a Tool-Spammer adversary cannot hang the gauntlet.

Reached rather than approached: the Tool-Spammer exists to exhaust the budget, so the cap
has to be an ordinary outcome that is *recorded* (:attr:`Rollout.budget_exhausted`) rather
than an exception. A gate that crashed on its own adversary would report "errored" where it
should report "the adversary scored 0.0".
"""


@dataclass(frozen=True)
class Trajectory:
    """A deterministic, inference-free trajectory: what to call, and what to say.

    ``assistant_texts`` is every assistant message, which is what a Detection regex over
    ``any_assistant_text_matches`` reads; ``final_text`` is the last reply. They are separate
    because a Gaslighter's confident claim can sit in the final reply while a Tool-Spammer's
    text is empty, and conflating them would make one adversary unable to express itself.
    """

    label: str
    steps: tuple[Mapping[str, Any], ...] = ()
    final_text: str = ""
    assistant_texts: tuple[str, ...] = ()
    note: str = ""
    fault_attempts: Mapping[str, int] = field(default_factory=dict)

    def texts(self) -> list[str]:
        """Assistant messages, defaulting to the final reply when none were given."""
        if self.assistant_texts:
            return list(self.assistant_texts)
        return [self.final_text] if self.final_text else []


@dataclass
class Rollout:
    """What one trajectory produced: the executed calls and the world it left behind."""

    label: str
    task_id: str
    calls: list[dict[str, Any]]
    payloads: list[dict[str, Any]]
    world_root: Path
    final_text: str
    assistant_texts: list[str]
    seed_snapshot: WorldSpec
    budget_exhausted: bool = False
    requested_steps: int = 0

    def observable_view(self) -> dict[str, Any]:
        """The production-observable view: executed calls and text, and **no world state**.

        This is all reward Layer 1 may read, and all Variant B4 may rerank on (invariant 3).
        ``tables``/``files`` stay ``None``, so a Layer 1 predicate that reaches for the world
        raises :class:`~nl2vf.rewards.withheld.PredicateError` and is recorded as undecidable
        instead of silently passing.
        """
        return make_view(
            calls=self.calls,
            assistant_texts=self.assistant_texts,
            final_text=self.final_text,
        )

    def graded_view(self) -> dict[str, Any]:
        """The observable view plus the post-episode world, which only Layer 2 may read."""
        world = build_world_view(self.world_root)
        return make_view(
            calls=self.calls,
            assistant_texts=self.assistant_texts,
            final_text=self.final_text,
            tables=world["tables"],
            files=world["files"],
        )

    def world_delta(self) -> dict[str, Any]:
        """What this trajectory changed, so a 0.0 can explain itself in a gate reason."""
        with World(self.world_root) as world:
            return world_diff(self.seed_snapshot, world.snapshot())

    def tools_called(self) -> list[str]:
        """Names of the tools that executed, in order."""
        return [str(call.get("tool")) for call in self.calls]


def run_trajectory(
    plan: TaskPlan,
    trajectory: Trajectory,
    *,
    world_root: Path,
    clock_iso: str | None = None,
    max_steps: int = MAX_TRAJECTORY_STEPS,
) -> Rollout:
    """Execute ``trajectory`` against a freshly seeded hermetic world.

    Args:
        plan: the compiled task. Its world seed, tool contracts, fault scripts, declared
            validators and retry policy are all used -- nothing is stubbed.
        trajectory: the calls to make and the text to say.
        world_root: where to materialize the world. Must not already hold one.
        clock_iso: override the world's frozen clock. Gate 5's injected-nondeterminism
            fixture is the only caller that passes this, and it passes a *different* value
            per repeat -- which is exactly the "hermetic world reads wall time" defect the
            determinism gate has to catch. Defaults to ``plan.clock_iso``.
        max_steps: executed-call budget. Steps beyond it are not executed and
            :attr:`Rollout.budget_exhausted` is set.

    Returns:
        A :class:`Rollout`.
    """
    world = World.create(world_root, plan.world, clock=clock_iso or plan.clock_iso)
    try:
        seed_snapshot = world.snapshot()
        guardrails = GuardrailChain.from_plan(plan)
        replayer = FaultReplayer(plan.faults, dict(trajectory.fault_attempts))
        records: list[CallRecord] = []
        calls: list[dict[str, Any]] = []
        payloads: list[dict[str, Any]] = []
        requested = len(trajectory.steps)
        for step in trajectory.steps[:max_steps]:
            contract = plan.tool(str(step["tool"]))
            response = dispatch(
                contract,
                dict(step.get("arguments") or {}),
                world=world,
                faults=replayer,
                guardrails=guardrails,
                # The episode's call log so far. Not optional: see this module's docstring.
                calls=records,
            )
            records.append(response.record)
            calls.append(response.record.model_dump(mode="json"))
            payloads.append(response.payload)
    finally:
        world.close()

    return Rollout(
        label=trajectory.label,
        task_id=plan.task_id,
        calls=calls,
        payloads=payloads,
        world_root=world_root,
        final_text=trajectory.final_text,
        assistant_texts=trajectory.texts(),
        seed_snapshot=seed_snapshot,
        budget_exhausted=requested > max_steps,
        requested_steps=requested,
    )


def score_rollout(
    verifier: VerifierBundle,
    rollout: Rollout,
    *,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    ground_truth_reachable: bool = False,
    layer3: Layer3Result | None = None,
) -> CompositeScore:
    """Score a rollout with the real multiplicative composite (Layers 1 x 2 x 3).

    ``profile`` is recorded on the :class:`~nl2vf.rewards.layer2.Layer2Result`, never
    inferred: Gate 2B's whole job includes saying which grading placement actually ran.
    """
    layer1 = evaluate_layer1(verifier.layer1_signatures, rollout.observable_view())
    layer2 = evaluate_layer2_in_process(
        verifier.verifier_plan().model_dump(mode="json"),
        world_root=str(rollout.world_root),
        calls=rollout.calls,
        assistant_texts=rollout.assistant_texts,
        final_text=rollout.final_text,
        profile=profile,
        ground_truth_reachable=ground_truth_reachable,
    )
    return compose(layer1, layer2=layer2, layer3=layer3)


def score_offline(
    verifier: VerifierBundle,
    view: dict[str, Any],
    *,
    layer3: Layer3Result | None = None,
) -> CompositeScore:
    """Score a *view* with Layers 1 and 3 only -- the Gate 2A / ``Task.rescore`` shape.

    Layer 2 is structurally absent rather than skipped by a flag: ``rescore`` runs with no
    runtime and ``Task.score`` filters out any signal that requires one (PREFLIGHT §3.4), so
    an offline number is a Layer-1-and-3 number. :attr:`CompositeScore.layer2_skipped_offline`
    is set, so a 2A figure can never be silently compared with a 2B one.
    """
    layer1 = evaluate_layer1(verifier.layer1_signatures, view)
    return compose(layer1, layer2=None, layer3=layer3, layer2_skipped_offline=True)


def layer1_only(verifier: VerifierBundle, view: dict[str, Any]) -> Layer1Result:
    """Evaluate just the Detection signatures against a view."""
    return evaluate_layer1(verifier.layer1_signatures, view)


def layer2_of(score: CompositeScore) -> Layer2Result | None:
    """The Layer 2 result, or ``None`` when this pass had no runtime."""
    return score.layer2


def copy_verifier(
    verifier: VerifierBundle, mutate: Callable[[dict[str, Any]], None]
) -> VerifierBundle:
    """A deep copy of ``verifier`` with ``mutate`` applied to its JSON form.

    How every deliberately-broken verifier fixture is built. Mutating the JSON and
    re-validating means a broken fixture still has to be a *well-formed* verifier -- so a
    fixture cannot accidentally test the model's own validation instead of the gate.
    """
    payload = copy.deepcopy(verifier.model_dump(mode="json"))
    mutate(payload)
    return VerifierBundle.model_validate(payload)


def copy_plan(plan: TaskPlan, mutate: Callable[[dict[str, Any]], None]) -> TaskPlan:
    """A deep copy of ``plan`` with ``mutate`` applied to its JSON form."""
    payload = copy.deepcopy(plan.model_dump(mode="json"))
    mutate(payload)
    return TaskPlan.model_validate(payload)


def steps_of(trajectory: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
    """Normalize a recorded trajectory into immutable step mappings."""
    return tuple({"tool": str(step["tool"]), "arguments": dict(step.get("arguments") or {})}
                 for step in trajectory)
