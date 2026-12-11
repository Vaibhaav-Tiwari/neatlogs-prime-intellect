"""Reward Layer 1: deterministic Neatlogs Detection parity (SPEC.md §5.D Layer 1).

Layer 1 is the hard gate that answers one question: **did the original incident signature
fire again?** If it did, the reward is ``0.0`` regardless of anything else the rollout
achieved -- a "fix" that reproduces the production failure is not a fix.

It is also the *only* layer Variant B4 may rerank on at test time, because it is the only
layer computable from production-observable signals (invariant 3). That constraint is
enforced structurally rather than by convention: Layer 1 predicates may not use the world
operators in :data:`nl2vf.rewards.withheld.WORLD_OPERATORS`, and the compiler rejects a
signature that tries (see :class:`nl2vf.compiler.plan.Layer1Signature`).

**The "$0 deterministic" claim is qualified, and the qualification is load-bearing.**
SPEC.md §5.D describes Layer 1 as translating "regex/conditional Detection rules" at "$0
cost". PREFLIGHT §9.11 measured that all 15 Detections in this project are
``"type":"code"`` and LLM-evaluated, and that ``preview_detection`` supports only ``regex``
and ``conditional``. So:

* ``regex`` / ``conditional`` / ``schema`` Detections translate **exactly**: deterministic,
  free, and parity with production follows from the translation being faithful.
* a ``judge``-typed Detection (what a Neatlogs ``code`` Detection becomes) has **no free
  exact translation**. A hand-written deterministic approximation is allowed, is marked as
  one, and :attr:`Layer1Result.approximation_used` surfaces it on every rollout so Gate 2A
  measures its agreement with production instead of assuming it.

:func:`cost_free` reports whether a given signature set is genuinely free. Nothing in this
module ever claims it is when it is not.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import Layer1Signature
from nl2vf.rewards.withheld import PredicateError, evaluate, explain

__all__ = ["Layer1Result", "cost_free", "evaluate_layer1"]


class Layer1Result(BaseModel):
    """The outcome of Layer 1 for one rollout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float = Field(ge=0.0, le=1.0, description="1.0 if no signature fired, else 0.0.")
    fired: list[str] = Field(
        default_factory=list, description="Names of the Detections that fired."
    )
    fired_detail: dict[str, str] = Field(
        default_factory=dict, description="Per-fired-Detection explanation of why."
    )
    evaluated: list[str] = Field(default_factory=list, description="Every signature checked.")
    approximation_used: bool = Field(
        default=False,
        description="True if any evaluated signature was an approximation of an "
        "LLM-evaluated Detection (PREFLIGHT §9.11), so its parity is measured, not assumed.",
    )
    undecidable: dict[str, str] = Field(
        default_factory=dict,
        description="Signatures that could not be evaluated, and why. Any entry forces 0.0.",
    )
    unrecognized_span_kinds: list[dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Spans whose kind the normalizer did not recognize. Non-empty means this "
            "trace's call list may be INCOMPLETE, so `scoreable` is False and the score is "
            "not a Detection-parity result."
        ),
    )

    @property
    def scoreable(self) -> bool:
        """Whether this score is a Detection-parity result at all.

        False when the trace contained a span of an unrecognized kind, because the call list
        Layer 1 evaluated may then be missing real tool calls. This is a **third outcome**,
        deliberately distinct from "the Detection fired" and from "it did not": forcing 0.0
        and calling it a parity failure would, on a *passing control*, read as the Detection
        rules disagreeing with production and send the debugging to the wrong place -- the
        exact failure this project has hit three times. A caller computing Gate 2A parity
        must exclude unscoreable traces and report the count, not fold them into either
        bucket.
        """
        return not self.unrecognized_span_kinds

    @property
    def passed(self) -> bool:
        return self.score >= 1.0


def evaluate_layer1(
    signatures: list[Layer1Signature],
    view: dict[str, Any],
) -> Layer1Result:
    """Evaluate every Detection signature against a rollout view.

    Args:
        signatures: the compiled Detection translations.
        view: a production-observable view (``tables``/``files`` must be ``None``; a
            Layer 1 predicate that reads the world raises :class:`PredicateError`, which is
            recorded as undecidable rather than silently passing).

    Returns:
        A :class:`Layer1Result`. ``score`` is ``1.0`` only when every signature evaluated
        cleanly, none fired, and the view carried no span of an unrecognized kind. Check
        :attr:`Layer1Result.scoreable` before treating the score as a parity result.

    An **empty** signature list scores ``1.0``: there is no incident signature to reproduce.
    That is only safe because :class:`~nl2vf.compiler.plan.VerifierPlan` refuses to compile
    a task with neither a Layer 1 signature nor a Layer 2 assertion -- so an empty Layer 1
    always means Layer 2 is carrying the hard gate, never that nothing is checked.
    """
    fired: list[str] = []
    fired_detail: dict[str, str] = {}
    undecidable: dict[str, str] = {}
    unrecognized = [dict(item) for item in view.get("unrecognized") or []]

    for signature in signatures:
        try:
            did_fire = evaluate(signature.fires_when.model_dump(mode="json"), view)
        except PredicateError as exc:
            # A signature we cannot decide is not a passing signature. Treating it as
            # "did not fire" would read as perfect Detection parity while checking nothing.
            undecidable[signature.detection_name] = str(exc)
            continue
        if did_fire:
            fired.append(signature.detection_name)
            fired_detail[signature.detection_name] = explain(
                signature.fires_when.model_dump(mode="json"), view
            )

    # An unrecognized span kind means the call list may be incomplete, so the score is not
    # a parity result -- `scoreable` says so, and 0.0 is the conservative value for a number
    # that must not be read as "the Detection did not fire".
    score = 0.0 if (fired or undecidable or unrecognized) else 1.0
    return Layer1Result(
        score=score,
        fired=fired,
        fired_detail=fired_detail,
        evaluated=[signature.detection_name for signature in signatures],
        approximation_used=any(signature.approximation for signature in signatures),
        undecidable=undecidable,
        unrecognized_span_kinds=unrecognized,
    )


def cost_free(signatures: list[Layer1Signature]) -> bool:
    """Whether this signature set is a genuinely $0, deterministic, exact translation.

    ``False`` as soon as one signature is an approximation of an LLM-evaluated Detection.
    Callers that want to report Layer 1 as free must check this rather than assume it
    (PREFLIGHT §9.11).
    """
    return all(signature.is_cost_free_parity for signature in signatures)
