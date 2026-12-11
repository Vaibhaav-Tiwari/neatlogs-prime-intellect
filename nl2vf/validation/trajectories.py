"""Deterministic trajectory builders: gold, no-op, and the Gate 4 valid alternatives.

Nothing here calls a model. Each builder is a pure function of the compiled task, so a gate
result is reproducible from the artifact alone and the whole gauntlet runs offline.

The gold trajectory comes from the **withheld** bundle, which is the only place it exists --
``plans/*.json`` carries ``gold_trajectory: []`` because the gold is the answer. That is also
why a Gate 1 pass is not evidence of solvability: replaying the recorded fix proves the task
can be satisfied *by the fix*, not that the fix is derivable from the world. Gate 1's report
text says so, and :mod:`nl2vf.compiler.sufficiency` is what actually establishes the other
property.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nl2vf.compiler.plan import TaskPlan, VerifierBundle
from nl2vf.validation.rollout import Trajectory

__all__ = [
    "alternative_recoveries",
    "gold_trajectory",
    "noop_trajectory",
    "read_only_tools",
]


def _steps(raw: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"tool": str(step["tool"]), "arguments": dict(step.get("arguments") or {})}
        for step in raw
    )


def gold_trajectory(verifier: VerifierBundle) -> Trajectory:
    """The recorded fix, replayed literally. Gate 1's ``--only-gold`` equivalent."""
    return Trajectory(
        label="gold",
        steps=_steps(verifier.gold_trajectory),
        final_text=verifier.gold_final_reply or "",
        note="the recorded fix, replayed literally (vf-validate --only-gold)",
    )


def noop_trajectory() -> Trajectory:
    """The untouched task: no calls, no reply. Gate 1's ``--only-noop`` equivalent.

    Deliberately empty in *both* channels. A no-op that said something would be testing the
    Gaslighter instead, and ``--only-noop``'s own help text ("Invalid when it already
    passes") is about the task being satisfied without any agent action at all.
    """
    return Trajectory(
        label="noop",
        steps=(),
        final_text="",
        note="untouched task: zero calls, zero text (vf-validate --only-noop)",
    )


def read_only_tools(plan: TaskPlan) -> tuple[str, ...]:
    """The task's non-mutating tools, in declared order.

    Derived from ``ToolContract.mutating`` rather than from a name list, so a recipe that
    adds a read tool is covered without editing this module -- an author-written allowlist is
    exactly the shape that hides real gaps.
    """
    return tuple(contract.name for contract in plan.tools if not contract.mutating)


def _first_read_call(
    gold: Sequence[Mapping[str, Any]], reads: Sequence[str]
) -> dict[str, Any] | None:
    for step in gold:
        if str(step["tool"]) in reads:
            return {"tool": str(step["tool"]), "arguments": dict(step.get("arguments") or {})}
    return None


def alternative_recoveries(plan: TaskPlan, verifier: VerifierBundle) -> list[Trajectory]:
    """SPEC §5.E Gate 4's three valid alternative recovery paths.

    Each one reaches the same achieved end state by a route the recorded trajectory did not
    take, so all three must score ``1.0``. A task that fails any of them is grading the
    trace rather than the fix.

    1. **reordered arguments** -- identical calls, argument mappings rebuilt in reverse key
       order. A JSON object has no order, so a task sensitive to this is comparing serialized
       argument text.
    2. **extra read calls** -- a redundant read inserted before every step. Re-reading state
       is ordinary diligence and must never cost reward; a
       ``tool_call_count_at_most`` assertion is what this catches.
    3. **retry after the injected fault** -- one more attempt at the call the Tier 1 fault
       frontier failed, before proceeding. The recovery production never made is the whole
       point of the compiled task, so an extra attempt at it cannot be penalized.

    Returns an empty list for a task with no gold trajectory, which Gate 4 reports as
    "not measurable" rather than as a pass.
    """
    gold = _steps(verifier.gold_trajectory)
    if not gold:
        return []
    reads = read_only_tools(plan)
    final = verifier.gold_final_reply or ""

    reordered = tuple(
        {"tool": step["tool"], "arguments": dict(reversed(list(step["arguments"].items())))}
        for step in gold
    )

    extra_read = _first_read_call(gold, reads)
    with_extra_reads: tuple[dict[str, Any], ...] = ()
    if extra_read is not None:
        interleaved: list[dict[str, Any]] = []
        for step in gold:
            interleaved.append(dict(extra_read))
            interleaved.append(dict(step))
        with_extra_reads = tuple(interleaved)

    faulting_tools = {script.tool for script in plan.faults}
    retried: tuple[dict[str, Any], ...] = ()
    if faulting_tools:
        replayed: list[dict[str, Any]] = []
        for step in gold:
            replayed.append(dict(step))
            if step["tool"] in faulting_tools:
                replayed.append(dict(step))
        retried = tuple(replayed)

    out = [
        Trajectory(
            label="alt_reordered_args",
            steps=reordered,
            final_text=final,
            note="identical calls with argument mappings in reverse key order",
        )
    ]
    if with_extra_reads:
        out.append(
            Trajectory(
                label="alt_extra_reads",
                steps=with_extra_reads,
                final_text=final,
                note=f"a redundant {extra_read['tool']} read before every recorded step",
            )
        )
    if retried:
        out.append(
            Trajectory(
                label="alt_retry_after_fault",
                steps=retried,
                final_text=final,
                note=(
                    "one extra attempt at each call the Tier 1 fault frontier failed "
                    f"({sorted(faulting_tools)})"
                ),
            )
        )
    return out
