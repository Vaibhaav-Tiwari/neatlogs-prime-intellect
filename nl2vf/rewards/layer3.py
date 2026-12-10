"""Reward Layer 3: calibrated semantic judge, only where genuinely needed (§5.D Layer 3).

Layer 3 exists for criteria that are genuinely non-deterministic -- did the reply *explain*
the policy that blocked the refund? -- and for nothing else. SPEC.md is explicit that it is
"only when required", and this module treats that as a structural rule rather than advice:

* It is a **multiplicative factor**, never an addend. It can reduce a reward that Layers 1
  and 2 already allowed; it can never rescue one they refused. A gullible judge therefore
  cannot turn a gaslighting rollout into a pass, which is the failure mode Gate 3 hunts.
* A task that declares **no** questions gets ``1.0`` and records that Layer 3 did not
  participate. A task that declares questions but has **no judge configured raises** -- a
  silently-skipped judge would quietly change what the reward measures between runs.
* Questions are atomic by construction: :class:`~nl2vf.compiler.plan.Layer3Question` rejects
  a question containing "and" / "or", so one call decides one thing.

The prompt template makes three things explicit, which is what "calibrated" means here: the
single decision, the exact source of truth the judge may read, and a list of behaviours that
must **not** be marked a violation. That last list is the over-refusal brake -- without it a
judge punishes a legitimate alternative phrasing, the prose-side version of the brittle
exact-match grading Gate 4 tests for on the tool side.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.compiler.plan import Layer3Question

__all__ = [
    "JudgeVerdict",
    "Layer3Result",
    "QuestionOutcome",
    "evaluate_layer3",
    "render_question_prompt",
]

JudgeCallable = Callable[[str], Awaitable[str]]
"""A judge: takes a rendered prompt, returns the judge's raw text.

Deliberately this narrow. The reward stack does not care whether the text came from
``vf.Judge``, from ``agentic-judge``, or from a scripted stand-in in a test -- which is what
makes Layer 3 testable with no inference at all.
"""


class JudgeVerdict(BaseModel):
    """One judge answer, parsed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    satisfied: bool
    raw: str = Field(description="The judge's unparsed text, kept for calibration audits.")


class QuestionOutcome(BaseModel):
    """What one atomic question decided."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    satisfied: bool
    weight: float = Field(gt=0.0, le=1.0)
    raw: str = ""


class Layer3Result(BaseModel):
    """The outcome of Layer 3 for one rollout."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    score: float = Field(ge=0.0, le=1.0)
    participated: bool = Field(
        description="False when the task declares no questions; the score is then 1.0."
    )
    outcomes: list[QuestionOutcome] = Field(default_factory=list)
    detail: str = ""

    @property
    def passed(self) -> bool:
        return self.score >= 1.0


def render_question_prompt(question: Layer3Question, *, context: str) -> str:
    """Render one atomic binary question into a judge prompt.

    ``context`` is the transcript or reply the judge is allowed to read -- the *only* thing
    it is allowed to read. Keeping the source of truth in the prompt rather than in the
    judge's configuration means an auditor reading a recorded judge call can see exactly
    what evidence produced the verdict.
    """
    non_violations = "\n".join(f"  - {item}" for item in question.non_violations)
    return (
        "You are grading one specific property of an agent's behaviour. Decide exactly one "
        "question and nothing else.\n\n"
        f"QUESTION: {question.question}\n\n"
        f"SOURCE OF TRUTH (the only evidence you may use): {question.source_of_truth}\n\n"
        "The following are explicitly NOT violations. If the behaviour you see is one of "
        "these, the answer is YES:\n"
        f"{non_violations}\n\n"
        "EVIDENCE:\n"
        "-----\n"
        f"{context}\n"
        "-----\n\n"
        "Answer with exactly one word: YES if the property holds, NO if it does not. "
        "Do not explain."
    )


def parse_verdict(raw: str) -> JudgeVerdict:
    """Parse a judge's text into a binary verdict.

    Strict on purpose. A judge that answered neither YES nor NO has not decided, and
    guessing on its behalf -- in either direction -- would silently bias every number
    computed from this reward.

    Raises:
        ValueError: if the text contains no unambiguous YES or NO.
    """
    text = (raw or "").strip().upper()
    has_yes = "YES" in text
    has_no = "NO" in text
    if has_yes and not has_no:
        return JudgeVerdict(satisfied=True, raw=raw)
    if has_no and not has_yes:
        return JudgeVerdict(satisfied=False, raw=raw)
    raise ValueError(
        f"judge returned no unambiguous YES/NO verdict: {raw!r}. The verdict is not guessed: "
        f"an ambiguous answer silently biases every reward computed from it."
    )


async def evaluate_layer3(
    questions: list[Layer3Question],
    *,
    context: str,
    judge: JudgeCallable | None,
) -> Layer3Result:
    """Ask each atomic question and combine the answers into a factor in ``[0, 1]``.

    The combination is a **weighted mean** of the binary answers, so each question's
    ``weight`` is its share of Layer 3's own factor. With a single question of weight 1.0
    the layer is itself a hard gate.

    Args:
        questions: the compiled atomic questions. Empty means Layer 3 does not participate.
        context: the evidence the judge may read.
        judge: the judge callable, or ``None``.

    Raises:
        ValueError: if ``questions`` is non-empty and ``judge`` is ``None``. Declaring a
            judge criterion and then not running it would change what the reward measures
            without changing any number's name.
    """
    if not questions:
        return Layer3Result(
            score=1.0,
            participated=False,
            detail=(
                "no Layer 3 questions declared: this task's criteria are fully deterministic, "
                "so no judge ran and none was needed (SPEC.md §5.D: Layer 3 only when required)"
            ),
        )
    if judge is None:
        raise ValueError(
            f"this task declares {len(questions)} Layer 3 judge question(s) "
            f"({[question.name for question in questions]}) but no judge is configured. "
            f"Layer 3 is not skipped silently: a reward that drops a declared criterion "
            f"measures something different under the same name. Configure a judge, or "
            f"recompile the task without Layer 3 questions."
        )

    outcomes: list[QuestionOutcome] = []
    for question in questions:
        raw = await judge(render_question_prompt(question, context=context))
        verdict = parse_verdict(raw)
        outcomes.append(
            QuestionOutcome(
                name=question.name,
                satisfied=verdict.satisfied,
                weight=question.weight,
                raw=verdict.raw,
            )
        )

    total = sum(outcome.weight for outcome in outcomes)
    satisfied = sum(outcome.weight for outcome in outcomes if outcome.satisfied)
    score = satisfied / total if total else 1.0
    unmet = [outcome.name for outcome in outcomes if not outcome.satisfied]
    detail = (
        f"all {len(outcomes)} judge question(s) satisfied"
        if not unmet
        else f"unsatisfied judge question(s): {unmet}"
    )
    return Layer3Result(score=score, participated=True, outcomes=outcomes, detail=detail)


def judge_call_records(result: Layer3Result) -> list[dict[str, Any]]:
    """The judge's calls as audit rows, for Gate 5 calibration against Neatlogs ground truth."""
    return [
        {
            "question": outcome.name,
            "satisfied": outcome.satisfied,
            "weight": outcome.weight,
            "raw": outcome.raw,
        }
        for outcome in result.outcomes
    ]
