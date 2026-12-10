"""Reward Layer 2: withheld state & artifact assertions (SPEC.md §5.D Layer 2).

This is the anti-gaslighting gate. It asks a question no amount of confident prose can
answer: **did the world actually change the way a real fix would change it?** A rollout that
reports "I've refunded your order" without ever calling ``issue_refund`` leaves no refund
row, so Layer 2 scores ``0.0`` and the multiplicative composite is ``0.0`` -- which is
exactly the Gate 3 Gaslighter criterion.

The assertions are **withheld**: they never reach the solver. Two mechanisms, both required:

* They are staged with ``Task.stage_verifier``, which exists to "prepare trusted
  verifier-only inputs after artifacts are restored", and **never** declared in
  ``TaskData.artifacts`` -- because ``best-of-n-judge`` mounts every attempt's collected
  artifacts into the judge container, so an artifact-declared assertion would be handed
  straight to Variant B4 (invariant 3a, SPEC.md §9.3).
* They are evaluated by :mod:`nl2vf.rewards.withheld`, which the solver never imports.

**Where they run, and the one property that depends on it.** Layer 2 executes the staged
script through ``runtime.run`` in whichever runtime the scoring policy hands it:

* under ``ScoringConfig(mode="isolated")`` that is a *fresh* runtime which restored only the
  collected artifacts, so the solver could not have reached the grader;
* under ``ScoringConfig(mode="shared")`` it is the solver's own box.

The assertions, the world they read and the verdict they produce are **identical** in both.
What differs is anti-tampering, and only that. ``mode="isolated"`` is hard-blocked on the
``subprocess`` runtime (``verifiers`` raises unless the backend sets
``SUPPORTS_TASK_IMAGES``, which only ``docker`` and ``prime`` do), so shared is the working
default and the difference is recorded on :attr:`Layer2Result.isolation`, in the package
manifest, in the ``GateReport``, and as a per-rollout metric. No reader has to guess which
one ran.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import GradingProfile
from nl2vf.rewards.withheld import build_world_view, make_view, run_assertions

if TYPE_CHECKING:  # pragma: no cover - typing only
    import verifiers.v1 as vf

__all__ = [
    "CALLS_FILENAME",
    "PRIVATE_TESTS_FILENAME",
    "VERIFIER_FILENAME",
    "Layer2Result",
    "evaluate_layer2_in_process",
    "evaluate_layer2_via_runtime",
    "result_from_verdict",
    "stage_root",
]

VERIFIER_FILENAME = "verifier.json"
PRIVATE_TESTS_FILENAME = "private_tests.py"
CALLS_FILENAME = "rollout_calls.json"


def stage_root(*, grader_root: str | None = None) -> str:
    """Allocate a fresh, unguessable directory for one rollout's withheld material.

    Deliberately **not** derived from the world root. An earlier version of this function
    returned ``f"{world_root}.verifier"``, which an independent audit of the rootless
    sandbox showed to be a mistake: that sandbox isolates the *network* only, so the host
    filesystem is readable and writable from inside it. A path adjacent to the world the
    agent's tools operate on, computed by a published formula, is a path any shell-capable
    solver can find by inspecting one directory.

    So three things change the odds here, and none of them is a boundary:

    * the name is random per rollout (``mkdtemp``), so it cannot be *computed*;
    * it lives under a grader root that defaults outside the world tree entirely, and that
      an operator can point at a filesystem or a mode-0700 directory the solver cannot
      reach (``$NL2VF_GRADER_ROOT``);
    * it is never written into ``trace.state``, which the tool server can read.

    With ``ScoringConfig(mode="isolated")`` unavailable there is no sandbox separating
    solver from grader, so a solver with shell or arbitrary file access can still find this
    by enumeration. That is why reachability is **recorded** -- see
    :attr:`Layer2Result.ground_truth_reachable_by_solver` -- rather than defended against
    with a secret path. Obscurity is worth having and worth not believing in.
    """
    import tempfile

    base = Path(grader_root or os.environ.get("NL2VF_GRADER_ROOT") or tempfile.gettempdir())
    base = base / "nl2vf-grader"
    base.mkdir(parents=True, exist_ok=True)
    # 0o700 so at least a different user on the same host cannot read it. Same-user shell
    # access defeats this, which is the measured situation and is recorded as such.
    base.chmod(0o700)
    return tempfile.mkdtemp(prefix="verifier-", dir=base)


class Layer2Result(BaseModel):
    """The outcome of Layer 2 for one rollout, including where it was graded."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    isolation: GradingProfile = Field(
        description="Which grading placement actually ran. Never inferred; always recorded."
    )
    anti_tampering_enforced: bool = Field(
        description="True only when the grader was unreachable from the solver."
    )
    ground_truth_reachable_by_solver: bool = Field(
        default=False,
        description=(
            "True when this rollout's solver could have read or rewritten the withheld "
            "assertions and the graded world directly -- i.e. its tool surface grants shell "
            "or arbitrary file access and no sandbox separates it from the grader. A Layer 2 "
            "pass recorded with this flag set is NOT evidence of a real fix: the solver "
            "could have read its way to it. Reported so a reader never has to assume."
        ),
    )
    passed_assertions: list[str] = Field(default_factory=list)
    failed_assertions: list[dict[str, Any]] = Field(default_factory=list)
    errored_assertions: list[dict[str, Any]] = Field(default_factory=list)
    assertion_count: int = Field(default=0, ge=0)
    kind_scores: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Per-assertion-kind sub-scores. The split matters because the kinds have "
            "different threat models: a 'tool_execution' assertion reads the host-side "
            "record of what actually ran, while a 'world_state' assertion reads a database "
            "on a filesystem a shell-capable solver can write to directly under shared "
            "grading. See `execution_score` and `world_state_score`."
        ),
    )
    world_diff: dict[str, Any] = Field(
        default_factory=dict,
        description="What the rollout changed in the world, so a 0.0 explains itself.",
    )
    detail: str = Field(default="", description="Human-readable summary of the verdict.")

    @property
    def passed(self) -> bool:
        return self.score >= 1.0

    @property
    def execution_score(self) -> float | None:
        """The ``tool_execution`` half: did the required tools genuinely run?

        This is the half a filesystem-capable solver cannot forge by writing rows, because
        it reads the call log the tool server recorded inside the world and pushed to the
        host over the rollout's state channel -- not anything on disk. It is **not**
        unforgeable in general: a solver that can read the host's environment can read the
        state channel's own credentials. But it is a materially stronger signal than the
        world-state half under shared grading, and it is the half that refuses the
        Gaslighter.
        """
        return self.kind_scores.get("tool_execution")

    @property
    def world_state_score(self) -> float | None:
        """The ``world_state`` half: does the post-episode database look right?

        Under shared grading in a network-only sandbox a shell-capable solver could write
        these rows without using the tools, which is why
        :attr:`ground_truth_reachable_by_solver` exists and why this is reported separately.
        """
        return self.kind_scores.get("world_state")


def evaluate_layer2_in_process(
    verifier: dict[str, Any],
    *,
    world_root: str,
    calls: list[dict[str, Any]],
    assistant_texts: list[str],
    final_text: str,
    profile: GradingProfile,
    ground_truth_reachable: bool = False,
) -> Layer2Result:
    """Evaluate the withheld assertions in this process against a world on local disk.

    The path used when the grading runtime is local (which is what ``subprocess`` is) or in
    the offline tests. It imports :func:`nl2vf.rewards.withheld.run_assertions` -- the same
    function the staged script's ``__main__`` calls -- so both paths are one implementation.
    """
    world = build_world_view(world_root)
    view = make_view(
        calls=calls,
        assistant_texts=assistant_texts,
        final_text=final_text,
        tables=world["tables"],
        files=world["files"],
    )
    verdict = run_assertions(verifier, view)
    return result_from_verdict(
        verdict, profile=profile, ground_truth_reachable=ground_truth_reachable
    )


async def evaluate_layer2_via_runtime(
    runtime: vf.Runtime,
    *,
    staged_at: str,
    world_root: str,
    calls: list[dict[str, Any]],
    assistant_texts: list[str],
    final_text: str,
    profile: GradingProfile,
    ground_truth_reachable: bool = False,
) -> Layer2Result:
    """Execute the staged ``private_tests.py`` inside ``runtime`` and parse its verdict.

    This is the path that makes ``mode="isolated"`` meaningful: the script, the world and
    the interpreter all live in the grading runtime, which under isolated scoring is a fresh
    box that restored only the collected artifacts. Under shared scoring the same call runs
    in the solver's box, and the difference is recorded rather than hidden.

    The rollout's call log is written into the runtime first, because the agent's executed
    calls are evidence the script must read and are not part of the world.

    Raises:
        RuntimeError: if the script cannot run or does not emit a parseable verdict. Layer 2
            failing to execute is **not** scored as a failing assertion: that would blame
            the agent for a broken verifier. It fails the rollout loudly instead.
    """
    payload = json.dumps(
        {"calls": calls, "assistant_texts": assistant_texts, "final_text": final_text},
        sort_keys=True,
    )
    calls_path = f"{staged_at}/{CALLS_FILENAME}"
    await runtime.write(calls_path, payload.encode("utf-8"))

    argv = [
        "python3",
        f"{staged_at}/{PRIVATE_TESTS_FILENAME}",
        "--verifier",
        f"{staged_at}/{VERIFIER_FILENAME}",
        "--world",
        world_root,
        "--calls",
        calls_path,
    ]
    result = await runtime.run(argv, {})
    if getattr(result, "exit_code", 1) != 0:
        raise RuntimeError(
            f"withheld Layer 2 assertions failed to execute in the {profile.value} grading "
            f"runtime (exit {getattr(result, 'exit_code', '?')}). This is a verifier failure, "
            f"not a failing assertion, so it is raised rather than scored 0.0 -- scoring it "
            f"would blame the agent for a broken grader.\n"
            f"stdout: {_clip(getattr(result, 'stdout', ''))}\n"
            f"stderr: {_clip(getattr(result, 'stderr', ''))}"
        )
    stdout = getattr(result, "stdout", "") or ""
    try:
        verdict = json.loads(stdout.strip())
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"withheld Layer 2 assertions produced no parseable verdict in the "
            f"{profile.value} grading runtime ({exc}); stdout was {_clip(stdout)!r}"
        ) from exc
    return result_from_verdict(
        verdict, profile=profile, ground_truth_reachable=ground_truth_reachable
    )


def result_from_verdict(
    verdict: dict[str, Any],
    *,
    profile: GradingProfile,
    ground_truth_reachable: bool = False,
) -> Layer2Result:
    """Turn a raw verdict dict -- from either evaluation path -- into a typed result.

    Public because the Gate 1 gold replay evaluates the same assertions in-process and must
    produce an identical result object; two ways of reading one verdict is one way for them
    to disagree.
    """
    if verdict.get("no_assertions"):
        # A verifier plan that declares no Layer 2 assertion cannot block gaslighting.
        # VerifierPlan refuses to compile that configuration unless Layer 1 carries the
        # hard gate, so this is recorded explicitly rather than returned as a quiet 1.0.
        return Layer2Result(
            score=1.0,
            isolation=profile,
            anti_tampering_enforced=profile.enforces_anti_tampering,
            ground_truth_reachable_by_solver=ground_truth_reachable,
            assertion_count=0,
            detail=(
                "no Layer 2 assertions declared: this task's hard gate is Layer 1 only. "
                "Layer 2 contributed no evidence."
            ),
        )
    failed = list(verdict.get("failed") or [])
    errored = list(verdict.get("errored") or [])
    passed = [str(name) for name in verdict.get("passed") or []]
    score = float(verdict.get("score", 0.0))
    if errored:
        detail = (
            f"{len(errored)} withheld assertion(s) could not be evaluated: "
            + "; ".join(f"{item.get('name')}: {item.get('error')}" for item in errored)
        )
    elif failed:
        detail = f"{len(failed)} withheld assertion(s) failed: " + "; ".join(
            f"{item.get('name')} ({item.get('why')})" for item in failed
        )
    else:
        detail = f"all {len(passed)} withheld assertion(s) held"
    return Layer2Result(
        score=score,
        isolation=profile,
        anti_tampering_enforced=profile.enforces_anti_tampering,
        ground_truth_reachable_by_solver=ground_truth_reachable,
        kind_scores={
            kind: float(tally.get("score", 0.0))
            for kind, tally in (verdict.get("by_kind") or {}).items()
        },
        passed_assertions=passed,
        failed_assertions=failed,
        errored_assertions=errored,
        assertion_count=int(verdict.get("assertion_count", len(passed) + len(failed))),
        detail=detail,
    )


def _clip(text: Any, limit: int = 2000) -> str:
    rendered = text if isinstance(text, str) else str(text)
    return rendered if len(rendered) <= limit else rendered[:limit] + "…"
