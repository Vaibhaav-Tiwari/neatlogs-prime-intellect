"""Composition of the three reward layers into one number (SPEC.md §5 Subsystem D).

The composite is **multiplicative**:

    reward = layer1 x layer2 x layer3

and that is the single most important design decision in the reward stack. An additive
composite with weights summing to 1 cannot express a hard gate: if Layer 2 contributes
``0.4`` of the total, a rollout that never touched the world still scores ``0.6``, and the
Gate 3 criteria ("Gaslighter = 0.0", "Shortcut = 0.0") become unreachable no matter how the
weights are tuned. Multiplication makes every hard gate actually hard -- and makes it
impossible to buy back a failed gate with any amount of good behaviour elsewhere.

**The offline/live split, and why ``runtime`` is optional here.** PREFLIGHT §3.4 found that
``Task.score`` filters out any reward whose signature declares a *required* ``runtime``
parameter, which is how ``Task.rescore`` runs "strictly on Layer 1 & Layer 3" for Gate 2A.
SPEC.md §9.20 therefore tells Agent 3 to declare Layer 2 rewards with a required
``runtime``. :func:`compose` instead takes ``layer2`` as an already-computed optional
result, and the emitted task declares **one** composite reward with
``runtime: vf.Runtime | None = None``. The reason is a correctness bug in the structural
form, and it is worth stating because it is a deliberate, narrow deviation:

* Two rewards -- one requiring ``runtime`` (Layers 1x2x3) and one not (Layers 1x3) -- would
  both run during live scoring and the trace's reward would be their **sum**, since
  ``trace.reward`` is ``sum(score * weight)``. Gold would score 2.0.
* Suppressing the offline one during live scoring needs a flag saying "this pass is live".
  Any flag stored on the trace (set in ``finalize``, say) is wrong for the case Gate 2A
  actually exercises: ``rescore`` does not clear ``trace.state``, so rescoring a *real
  rollout's* trace would see the live flag, suppress the offline reward, and have the live
  reward filtered for want of a runtime -- scoring every rescored rollout 0.0, silently.

``runtime is None`` is the only signal that is exactly "this scoring pass has no runtime",
which is precisely the question being asked. The structural guarantee §9.20 wanted is kept
where it belongs: Layer 2's *evidence* is exposed as a ``@vf.metric`` with a required
``runtime``, so it is structurally absent from an offline rescore, and :func:`compose`
records ``layer2_skipped_offline`` so a 2A number is never mistaken for a 2B one.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import GradingProfile
from nl2vf.rewards.layer1 import Layer1Result
from nl2vf.rewards.layer2 import Layer2Result
from nl2vf.rewards.layer3 import Layer3Result

__all__ = ["CompositeScore", "compose"]


class CompositeScore(BaseModel):
    """The composite reward plus every layer's own verdict and the metrics to record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reward: float = Field(ge=0.0, le=1.0)
    layer1: Layer1Result
    layer2: Layer2Result | None = Field(
        default=None, description="None when this scoring pass had no runtime (offline rescore)."
    )
    layer3: Layer3Result | None = None
    layer2_skipped_offline: bool = Field(
        default=False,
        description=(
            "True when Layer 2 did not run because there was no runtime. A reward computed "
            "with this flag set is a Gate 2A number and must never be compared with a "
            "Gate 2B one."
        ),
    )
    detail: str = Field(default="")

    @property
    def passed(self) -> bool:
        return self.reward >= 1.0

    def metrics(self) -> dict[str, float]:
        """Per-rollout metrics that make every layer and every degradation visible.

        Deliberately no metric named ``best``, and nothing here is an argmax of the full
        reward. ``best-of-n``'s own ``best`` metric *is* the full reward's argmax, which is
        the **oracle reference ceiling** and never Variant B4's selector -- see
        :mod:`nl2vf.rewards.b4`. Publishing a similarly-named metric from the task itself
        would be an invisible invariant-3 violation waiting to happen.
        """
        metrics: dict[str, float] = {
            "nl2vf/layer1_detection_parity": self.layer1.score,
            "nl2vf/layer1_detections_fired": float(len(self.layer1.fired)),
            "nl2vf/layer1_approximation_used": float(self.layer1.approximation_used),
            "nl2vf/layer1_undecidable": float(len(self.layer1.undecidable)),
            # Loud degradation over silent pass: a non-zero here means the trace contained
            # a span kind the normalizer did not recognize, so this Layer 1 score is NOT a
            # Detection-parity result and must be excluded from a parity rate, not folded
            # into either bucket.
            "nl2vf/layer1_scoreable": float(self.layer1.scoreable),
            "nl2vf/degraded/layer1_unrecognized_span_kinds": float(
                len(self.layer1.unrecognized_span_kinds)
            ),
            "nl2vf/layer2_skipped_offline": float(self.layer2_skipped_offline),
        }
        if self.layer2 is not None:
            metrics["nl2vf/layer2_state_assertions"] = self.layer2.score
            metrics["nl2vf/layer2_assertion_count"] = float(self.layer2.assertion_count)
            metrics["nl2vf/layer2_failed_count"] = float(len(self.layer2.failed_assertions))
            metrics["nl2vf/layer2_anti_tampering_enforced"] = float(
                self.layer2.anti_tampering_enforced
            )
            metrics["nl2vf/degraded/layer2_anti_tampering"] = float(
                not self.layer2.anti_tampering_enforced
            )
            # Reported separately on purpose: the execution half reads the host-side record
            # of what ran, the world-state half reads a filesystem a shell-capable solver
            # may be able to write. Conflating them would hide which one a number rests on.
            if self.layer2.execution_score is not None:
                metrics["nl2vf/layer2_execution"] = self.layer2.execution_score
            if self.layer2.world_state_score is not None:
                metrics["nl2vf/layer2_world_state"] = self.layer2.world_state_score
            metrics["nl2vf/degraded/layer2_ground_truth_reachable"] = float(
                self.layer2.ground_truth_reachable_by_solver
            )
        if self.layer3 is not None:
            metrics["nl2vf/layer3_semantic_judge"] = self.layer3.score
            metrics["nl2vf/layer3_participated"] = float(self.layer3.participated)
        return metrics


def compose(
    layer1: Layer1Result,
    *,
    layer2: Layer2Result | None,
    layer3: Layer3Result | None,
    layer2_skipped_offline: bool = False,
) -> CompositeScore:
    """Multiply the layers into one reward in ``[0, 1]``.

    Args:
        layer1: always required. Layer 1 is the only layer that runs in every mode.
        layer2: the withheld-assertion verdict, or ``None`` when this pass had no runtime.
        layer3: the judge factor, or ``None`` when the task declares no questions.
        layer2_skipped_offline: whether ``layer2 is None`` because there was no runtime (an
            offline rescore) rather than because the task declares no assertions. Recorded
            so a Gate 2A reward is never read as a Gate 2B one.

    Returns:
        A :class:`CompositeScore` whose ``reward`` is the product of the layers present.

    Note the asymmetry, which is intentional: a **missing** Layer 2 (offline) contributes a
    factor of 1.0, because an offline rescore is honestly reporting "Layers 1 and 3 only" and
    :attr:`CompositeScore.layer2_skipped_offline` says so. A **failing** Layer 2 contributes
    0.0. The two cases must never collapse into each other, which is why they are different
    fields rather than one nullable score.
    """
    factors = [layer1.score]
    if layer2 is not None:
        factors.append(layer2.score)
    if layer3 is not None:
        factors.append(layer3.score)

    reward = 1.0
    for factor in factors:
        reward *= factor

    details: list[str] = []
    if not layer1.scoreable:
        details.append(
            f"Layer 1 NOT SCOREABLE: the trace contains {len(layer1.unrecognized_span_kinds)} "
            f"span(s) of an unrecognized kind "
            f"({[item.get('name') for item in layer1.unrecognized_span_kinds]}), so its call "
            f"list may be incomplete. This reward is not a Detection-parity result; exclude "
            f"it from a parity rate rather than counting it as a failure."
        )
    if not layer1.passed:
        if layer1.undecidable:
            details.append(
                f"Layer 1 undecidable: {layer1.undecidable}. A Detection signature that "
                f"cannot be evaluated is scored as a failure, never as parity."
            )
        if layer1.fired:
            details.append(f"Layer 1: incident signature(s) fired again: {layer1.fired}")
    if layer2 is None:
        details.append(
            "Layer 2 not run: this scoring pass had no runtime (offline rescore). "
            "This reward covers Layers 1 and 3 only."
            if layer2_skipped_offline
            else "Layer 2 not run: the task declares no withheld assertions."
        )
    elif not layer2.passed:
        details.append(f"Layer 2 ({layer2.isolation.value}): {layer2.detail}")
    if layer3 is not None and not layer3.passed:
        details.append(f"Layer 3: {layer3.detail}")
    if not details:
        placement = f" graded {layer2.isolation.value}" if layer2 is not None else ""
        details.append(f"all declared layers passed{placement}")

    return CompositeScore(
        reward=max(0.0, min(1.0, reward)),
        layer1=layer1,
        layer2=layer2,
        layer3=layer3,
        layer2_skipped_offline=layer2_skipped_offline,
        detail=" | ".join(details),
    )


def offline_profile_note(profile: GradingProfile) -> str:
    """One line describing what a reward computed under ``profile`` does and does not prove."""
    if profile.enforces_anti_tampering:
        return (
            "graded in a fresh runtime that restored only collected artifacts: both "
            "anti-gaslighting and anti-tampering hold"
        )
    return (
        "graded in the solver's own runtime: anti-gaslighting holds (the withheld assertions "
        "read the real post-episode world), anti-tampering does NOT (the grader was reachable "
        "from the solver). ScoringConfig(mode='isolated') requires an image-capable backend; "
        "the subprocess runtime is not one."
    )
