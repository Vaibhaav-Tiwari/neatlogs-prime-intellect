"""Variant B4's production-observable selector, and the two traps around it.

Variant B4 reranks candidate trajectories at test time on the **unseen holdout**. Invariant 3
(SPEC.md §3.3) permits it exactly two inputs -- runtime Detection/schema checks (reward
Layer 1) and an answer-blind judge reading candidate trajectories against policy rules --
and forbids it from ever touching Layer 2's withheld assertions. Oracle ``pass@N`` over the
same candidates is reported separately as a dashed reference ceiling.

Agent 5 owns the optimizer. This module exists because two of the ways to violate invariant 3
are *silent*, produce entirely plausible numbers, and both live in the reward surface this
subsystem emits. Getting them wrong does not throw; it publishes a wrong result.

**Trap 1 -- the default weights zero Layer 1.** ``ScoreConfig`` defaults to
``task_weight=0.0, judge_weight=1.0`` (``BestOfNJudgeEnvConfig``, ``AgenticJudgeEnvConfig``).
A B4 configuration that does not set ``task_weight`` explicitly makes the judge's rank score
the *entire* reward and the task's own Layer 1 signals contribute nothing. That is not a
tuning oversight, it is a silent invariant-3 violation of the opposite kind: the arm named
"Layer 1 + answer-blind judge" is actually "judge only". :func:`observable_score_config`
refuses to build a config without an explicit ``task_weight``.

**Trap 2 -- ``best`` is the oracle, not the selector.** ``best-of-n``'s own ``best`` metric
is the argmax of the **full** reward, Layer 2 included. That quantity is the oracle reference
ceiling and must never be used to select B4's winner. Nothing in
:mod:`nl2vf.rewards.scoring` publishes a metric named ``best``, and
:data:`ORACLE_ONLY_METRICS` names the ones that are oracle-only so a selector can assert it
is not reading them.
"""

from __future__ import annotations

from typing import Any

from nl2vf.compiler.plan import TaskPlan

__all__ = [
    "B4_PERMITTED_METRICS",
    "ORACLE_ONLY_METRICS",
    "assert_selector_is_observable",
    "observable_score_config",
    "observable_signal_names",
]

B4_PERMITTED_METRICS: frozenset[str] = frozenset(
    {
        "nl2vf/layer1_detection_parity",
        "nl2vf/layer1_detections_fired",
        "nl2vf/layer1_approximation_used",
        "nl2vf/layer1_undecidable",
        "nl2vf/schema_rejections",
        "nl2vf/tool_calls",
    }
)
"""Every metric Variant B4's selector may read at test time.

All of them are computable from what production observes: whether the incident's Detection
signature fired again, and whether the agent's tool arguments passed the Tier 3 boundary
guard. Nothing here reads the graded world.
"""

ORACLE_ONLY_METRICS: frozenset[str] = frozenset(
    {
        "best",
        "reward",
        "nl2vf/layer2_state_assertions",
        "nl2vf/layer2_assertion_count",
        "nl2vf/layer2_failed_count",
        "nl2vf/layer3_semantic_judge",
    }
)
"""Quantities that are privileged ground truth, or are derived from it.

``best`` is listed first and deliberately: ``best-of-n``'s ``best`` metric is the argmax of
the *full* reward, so it already contains Layer 2's verdict. Using it to pick B4's winner
would be oracle selection wearing the name of a built-in metric -- the whole holdout
comparison would then be invalid, and nothing would error. Report it as
``VariantId.ORACLE_CEILING``, the analysis-only dashed line, and never as an arm.
"""


def observable_signal_names(plan: TaskPlan) -> list[str]:
    """The names of this task's production-observable signals, for a B4 selector.

    Returns the metric names B4 may read, intersected with what this task actually
    publishes, so a selector configured from this list cannot name a signal the task does
    not emit (which would silently rank every candidate equally).
    """
    published = {"nl2vf/layer1_detection_parity", "nl2vf/schema_rejections", "nl2vf/tool_calls"}
    if plan.verifier.layer1_signatures:
        published |= {
            "nl2vf/layer1_detections_fired",
            "nl2vf/layer1_approximation_used",
            "nl2vf/layer1_undecidable",
        }
    return sorted(published & B4_PERMITTED_METRICS)


def assert_selector_is_observable(signal_names: list[str]) -> None:
    """Raise if a proposed B4 selector reads anything privileged.

    Call this from the B4 driver before any rollout. It is cheap, it is total, and it turns
    the most consequential silent failure in the experiment into an exception.

    Raises:
        ValueError: if any name is oracle-only or is not on the permitted list.
    """
    oracle = sorted(set(signal_names) & ORACLE_ONLY_METRICS)
    if oracle:
        raise ValueError(
            f"Variant B4's selector may not read {oracle}: these are privileged ground truth "
            f"or derived from it (SPEC.md §3 invariant 3). In particular 'best' is "
            f"best-of-n's argmax of the FULL reward, which includes reward Layer 2's withheld "
            f"assertions -- that is the oracle reference ceiling (VariantId.ORACLE_CEILING), "
            f"reported as a dashed analysis-only line, never as an experimental arm. "
            f"Permitted signals: {sorted(B4_PERMITTED_METRICS)}."
        )
    unknown = sorted(set(signal_names) - B4_PERMITTED_METRICS)
    if unknown:
        raise ValueError(
            f"Variant B4's selector names signal(s) {unknown} that are not on the "
            f"production-observable allowlist {sorted(B4_PERMITTED_METRICS)}. The allowlist "
            f"is positive on purpose: a new reward or metric must be reviewed for leakage "
            f"before B4 may rank on it, rather than becoming available by default."
        )


def observable_score_config(*, task_weight: float, judge_weight: float) -> dict[str, Any]:
    """Build a ``ScoreConfig`` payload for B4, refusing the defaults that zero Layer 1.

    ``ScoreConfig`` defaults to ``task_weight=0.0, judge_weight=1.0``, which makes the
    answer-blind judge the entire reward and drops Layer 1 (SPEC.md §9.3 clause 3b). Both
    weights are required arguments here so that configuration cannot happen by omission.

    Returns a plain dict so this module stays importable without ``verifiers``; pass it to
    ``BestOfNJudgeEnvConfig(score=...)``.

    Raises:
        ValueError: if ``task_weight`` is zero -- a B4 arm that ignores Layer 1 is not the
            arm SPEC.md §6 describes, and nothing downstream would notice.
    """
    if task_weight <= 0.0:
        raise ValueError(
            "Variant B4 with task_weight=0.0 is not 'Layer 1 plus an answer-blind judge': "
            "it is judge-only, because ScoreConfig's task_weight scales the task's own "
            "rewards to nothing. This is the silent invariant-3 violation SPEC.md §9.3 "
            "clause 3b exists to prevent, and it produces entirely plausible numbers. Set a "
            "positive task_weight."
        )
    if judge_weight < 0.0:
        raise ValueError(f"judge_weight must not be negative, got {judge_weight}")
    return {"task_weight": float(task_weight), "judge_weight": float(judge_weight)}
