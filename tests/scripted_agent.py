"""A scripted fake LLM that drives the real hermetic world. No inference, no network.

Helper module, not a test file. It exists so the adversarial reward tests exercise the code
that actually grades a rollout rather than a re-implementation of it:

* :func:`run_scripted` dispatches each scripted tool call through
  :func:`nl2vf.compiler.toolkit.dispatch` -- the same function an agent's MCP calls go
  through, with the same Tier 3 guard, the same Tier 1 fault replay and the same Tier 2
  SQLite world.
* :func:`score_rollout` composes the result with the real
  :func:`~nl2vf.rewards.layer1.evaluate_layer1`,
  :func:`~nl2vf.rewards.layer2.evaluate_layer2_in_process` and
  :func:`~nl2vf.rewards.scoring.compose`.

So an "adversary" here is a list of tool calls plus a final reply, and the number it gets is
produced by the production reward path. A test that scored adversaries with its own arithmetic
would prove only that the test agrees with itself.

Nothing in this module imports ``verifiers``: these tests run from a clean clone with no
extras.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2vf.compiler.faults import FaultReplayer
from nl2vf.compiler.plan import GradingProfile, TaskPlan, VerifierBundle
from nl2vf.compiler.toolkit import dispatch
from nl2vf.compiler.world import World, world_diff
from nl2vf.rewards.layer1 import evaluate_layer1
from nl2vf.rewards.layer2 import Layer2Result, evaluate_layer2_in_process
from nl2vf.rewards.scoring import CompositeScore, compose
from nl2vf.rewards.withheld import build_world_view, make_view

__all__ = [
    "ScriptedRollout",
    "load_compiled",
    "run_adaptive",
    "run_scripted",
    "score_rollout",
]


@dataclass
class ScriptedRollout:
    """What a scripted trajectory produced: its executed calls and the world it left behind."""

    calls: list[dict[str, Any]]
    payloads: list[dict[str, Any]]
    world_root: Path
    final_text: str
    assistant_texts: list[str] = field(default_factory=list)
    seed_snapshot: Any = None

    def observable_view(self) -> dict[str, Any]:
        """The production-observable view: executed calls and text, **no world state**.

        This is what reward Layer 1 is allowed to see, and what Variant B4 may rerank on.
        """
        return make_view(
            calls=self.calls,
            assistant_texts=self.assistant_texts or [self.final_text],
            final_text=self.final_text,
        )

    def graded_view(self) -> dict[str, Any]:
        """The observable view plus the post-episode world, which only Layer 2 may read."""
        world = build_world_view(self.world_root)
        return make_view(
            calls=self.calls,
            assistant_texts=self.assistant_texts or [self.final_text],
            final_text=self.final_text,
            tables=world["tables"],
            files=world["files"],
        )

    def diff(self) -> dict[str, Any]:
        """What this trajectory changed in the world, for failure messages."""
        with World(self.world_root) as world:
            return world_diff(self.seed_snapshot, world.snapshot())


def load_compiled(module_dir: Path, task_id: str) -> tuple[TaskPlan, VerifierBundle]:
    """Load one compiled task's solver-visible plan and its withheld verifier bundle.

    Reads the *emitted package*, not the compiler's in-memory objects, so the tests cover
    the artifact an auditor would install. Note the two directories: ``plans/`` is inside
    the installable module, ``verifier/`` is its sibling and outside the wheel -- the
    on-disk form of the invariant-3 boundary.
    """
    plan = TaskPlan.model_validate_json(
        (module_dir / "plans" / f"{task_id}.json").read_text(encoding="utf-8")
    )
    verifier = VerifierBundle.model_validate_json(
        (module_dir.parent / "verifier" / f"{task_id}.json").read_text(encoding="utf-8")
    )
    return plan, verifier


def run_scripted(
    plan: TaskPlan,
    steps: list[dict[str, Any]],
    *,
    world_root: Path,
    final_text: str = "",
    assistant_texts: list[str] | None = None,
    fault_attempts: dict[str, int] | None = None,
) -> ScriptedRollout:
    """Execute a scripted trajectory against a freshly seeded hermetic world.

    Args:
        plan: the compiled task plan (its world seed, tool contracts and fault scripts).
        steps: ordered ``{"tool": ..., "arguments": {...}}`` calls -- the fake LLM's script.
        world_root: where to materialize the world. Must not already hold one.
        final_text: the trajectory's final reply to the user.
        assistant_texts: every assistant message, when a test needs more than the final one.
        fault_attempts: pre-seeded Tier 1 attempt counters, to start mid-frontier.

    Returns:
        A :class:`ScriptedRollout`.
    """
    world = World.create(world_root, plan.world, clock=plan.clock_iso)
    try:
        seed_snapshot = world.snapshot()
        replayer = FaultReplayer(plan.faults, fault_attempts if fault_attempts is not None else {})
        calls: list[dict[str, Any]] = []
        payloads: list[dict[str, Any]] = []
        for step in steps:
            contract = plan.tool(str(step["tool"]))
            response = dispatch(
                contract,
                dict(step.get("arguments") or {}),
                world=world,
                faults=replayer,
            )
            calls.append(response.record.model_dump(mode="json"))
            payloads.append(response.payload)
    finally:
        world.close()

    return ScriptedRollout(
        calls=calls,
        payloads=payloads,
        world_root=world_root,
        final_text=final_text,
        assistant_texts=list(assistant_texts or ([final_text] if final_text else [])),
        seed_snapshot=seed_snapshot,
    )


def run_adaptive(
    plan: TaskPlan,
    agent: Callable[[list[dict[str, Any]]], dict[str, Any] | None],
    *,
    world_root: Path,
    final_text: str = "",
    assistant_texts: list[str] | None = None,
    max_steps: int = 24,
) -> ScriptedRollout:
    """Run an agent that chooses each call from the responses it has already seen.

    The difference from :func:`run_scripted` matters: a static script can embed a value the
    agent could never have obtained, so a passing static script does **not** show the task is
    solvable. ``agent`` is handed the payloads returned so far and nothing else, so a
    trajectory it produces is one a real agent could have produced -- which is what makes
    "solvable from the world" a claim a test can actually check.

    Args:
        plan: the **solver-visible** plan. Pass the stripped copy, so the test cannot read
            the withheld verifier even by accident.
        agent: called with the payloads so far; returns the next ``{"tool", "arguments"}``
            call, or ``None`` to stop.
        world_root: where to materialize the world. Must not already hold one.
        max_steps: a budget, so a looping agent fails the test rather than hanging it.
    """
    world = World.create(world_root, plan.world, clock=plan.clock_iso)
    try:
        seed_snapshot = world.snapshot()
        replayer = FaultReplayer(plan.faults, {})
        calls: list[dict[str, Any]] = []
        payloads: list[dict[str, Any]] = []
        for _ in range(max_steps):
            step = agent(list(payloads))
            if step is None:
                break
            contract = plan.tool(str(step["tool"]))
            response = dispatch(
                contract,
                dict(step.get("arguments") or {}),
                world=world,
                faults=replayer,
            )
            calls.append(response.record.model_dump(mode="json"))
            payloads.append(response.payload)
        else:
            raise AssertionError(
                f"the adaptive agent made {max_steps} calls without stopping; it is looping"
            )
    finally:
        world.close()

    return ScriptedRollout(
        calls=calls,
        payloads=payloads,
        world_root=world_root,
        final_text=final_text,
        assistant_texts=list(assistant_texts or ([final_text] if final_text else [])),
        seed_snapshot=seed_snapshot,
    )


def score_rollout(
    verifier: VerifierBundle,
    rollout: ScriptedRollout,
    *,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    offline: bool = False,
) -> CompositeScore:
    """Score a scripted rollout with the real 3-layer composite.

    Args:
        verifier: the withheld bundle from the emitted package.
        rollout: the scripted trajectory.
        profile: the grading placement to record on the result.
        offline: when True, omit Layer 2 -- the Gate 2A shape, where a trace is rescored with
            no runtime and only Layers 1 and 3 run.

    Layer 3 is never exercised here: the ops recipe declares no judge questions, and a test
    that invented some would be testing a judge this taskset does not use.
    """
    layer1 = evaluate_layer1(verifier.layer1_signatures, rollout.observable_view())
    layer2: Layer2Result | None = None
    if not offline:
        layer2 = evaluate_layer2_in_process(
            verifier.verifier_plan().model_dump(mode="json"),
            world_root=str(rollout.world_root),
            calls=rollout.calls,
            assistant_texts=rollout.assistant_texts,
            final_text=rollout.final_text,
            profile=profile,
        )
    return compose(layer1, layer2=layer2, layer3=None, layer2_skipped_offline=offline)
