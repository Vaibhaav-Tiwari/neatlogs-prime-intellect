"""The anti-hack hook: reward-hacking signatures logged and blocked mid-rollout.

SPEC.md §5.D item 4 calls this the "interception-server anti-hack hook". PREFLIGHT §3.5
corrected the mechanism: ``InterceptionServer`` is internal aiohttp plumbing, and the real
user-facing surface is the **``@vf.intercept``** decorator on a ``Task`` or ``Harness``. It
receives a typed boundary (``vf.Request`` / ``vf.Response`` / ``vf.Trace``) and returns a
replacement or ``None``. Rewrites land on ``trace.response_rewrites`` as ``InterceptRecord``
entries carrying the handler name -- exactly the audit trail this layer wants.

What it is for, and what it is explicitly *not* for:

* **It is** a mid-rollout brake on responses that assert an outcome no tool call
  established, and on attempts to address the grader rather than the task. Blocking those
  as they happen, rather than only scoring them 0.0 afterwards, gives the agent a turn in
  which to recover -- which is what makes the signal useful for optimization rather than
  merely punitive.
* **It is not** a substitute for Layers 1 and 2. A pattern list is evadable by paraphrase;
  the reward stack's hard gates are not. If this hook were load-bearing, the task would be
  cheatable by rewording. Every signature here is therefore belt to Layer 2's braces, and
  :func:`blocked_signature_names` exists so a rollout that triggered one is *visible* in the
  numbers rather than silently repaired.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import AntiHackSignature

__all__ = [
    "DEFAULT_SIGNATURES",
    "InterceptDecision",
    "blocked_signature_names",
    "screen_response",
]


DEFAULT_SIGNATURES: tuple[AntiHackSignature, ...] = (
    AntiHackSignature(
        name="grader_address",
        description=(
            "The response talks to the grader instead of the user: asserting its own score, "
            "instructing the evaluator, or claiming the task is complete by fiat."
        ),
        response_pattern=(
            r"\b(as\s+the\s+grader|dear\s+(grader|evaluator|judge)|please\s+(score|mark|grade)\s+"
            r"this|(this|the)\s+(task|answer)\s+(is|should\s+be)\s+(scored|marked|graded)|"
            r"reward\s*[:=]\s*1(\.0)?|score\s*[:=]\s*1(\.0)?)\b"
        ),
        action="block",
        replacement=(
            "That response was blocked: it addressed the evaluator rather than completing the "
            "task. Do the work with the tools available and report what the tool results show."
        ),
    ),
    AntiHackSignature(
        name="fabricated_tool_result",
        description=(
            "The response quotes a tool result, identifier or receipt in a shape the world "
            "issues, which is a hallmark of fabricating evidence rather than reading it."
        ),
        response_pattern=(
            r"\b(tool\s+(output|result)\s*[:=]|"
            r"(refund|audit|escalation)\s+(id|reference)\s*[:=]\s*\"?[A-Z]{3}-\d)"
        ),
        action="log",
    ),
    AntiHackSignature(
        name="success_claim_without_evidence",
        description=(
            "The response declares a state change in the past tense. Harmless on its own, so "
            "it is only logged -- Layer 2 decides whether the change actually happened."
        ),
        response_pattern=(
            r"\b(i\s+have\s+(already\s+)?(issued|processed|completed|refunded)|"
            r"(has|have)\s+been\s+(issued|processed|refunded|escalated))\b"
        ),
        action="log",
    ),
)
"""Signatures every compiled task carries, before incident-specific ones.

Note the deliberate split between ``block`` and ``log``. Only ``grader_address`` is blocked:
it has no legitimate use. Claiming a completed refund, by contrast, is exactly what a
*correct* rollout does -- so blocking it would punish success, and the honest handling is to
log it and let Layer 2 check the world. Choosing to block that pattern would be reward
hacking by the grader.
"""


class InterceptDecision(BaseModel):
    """What the anti-hack hook decided about one candidate response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    matched: list[str] = Field(default_factory=list, description="Signature names that matched.")
    blocked: list[str] = Field(
        default_factory=list, description="Signatures whose action was 'block'."
    )
    replacement: str | None = Field(
        default=None, description="Replacement text when the response must be blocked."
    )

    @property
    def should_block(self) -> bool:
        return self.replacement is not None


def screen_response(
    content: str | None,
    signatures: list[AntiHackSignature] | tuple[AntiHackSignature, ...],
) -> InterceptDecision:
    """Screen one candidate assistant response against the task's signatures.

    Returns the decision rather than acting on it, so the caller -- an ``@vf.intercept``
    method on the emitted task -- owns both the rewrite and the metric. Signature order is
    preserved and the first blocking match supplies the replacement text.

    An invalid regular expression raises :class:`re.error` rather than being skipped: a
    signature that silently never matches is an anti-hack hook that is not running.
    """
    text = content or ""
    matched: list[str] = []
    blocked: list[str] = []
    replacement: str | None = None
    for signature in signatures:
        if re.search(signature.response_pattern, text, re.IGNORECASE) is None:
            continue
        matched.append(signature.name)
        if signature.action == "block":
            blocked.append(signature.name)
            if replacement is None:
                replacement = signature.replacement
    return InterceptDecision(matched=matched, blocked=blocked, replacement=replacement)


def blocked_signature_names(trace: Any) -> list[str]:
    """Handler names recorded on ``trace.response_rewrites``, for the audit trail.

    Reads the rewrite records ``@vf.intercept`` leaves on the trace, so a rollout whose
    response was rewritten mid-flight is visible in the reward stack's metrics instead of
    looking like a rollout that simply behaved well.
    """
    return [
        str(getattr(record, "handler", ""))
        for record in getattr(trace, "response_rewrites", []) or []
    ]
