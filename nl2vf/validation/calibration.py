"""Cohen's kappa and the false-pass rate -- Gate 5's judge-calibration half (SPEC.md §5.E).

Two numbers, and they are not interchangeable.

**Cohen's kappa** measures agreement *corrected for chance*. Raw agreement is useless on a
skewed set: a judge that answers YES to everything agrees 95% of the time with ground truth
that is 95% YES, and has learned nothing. Kappa on that judge is ``0.0``. SPEC's floor is
``>= 0.85``, which is a real constraint only because it is chance-corrected.

**The false-pass rate** is the asymmetric half, and it is the one that matters for anti-cheat.
A judge that calls a genuine violation acceptable has let a cheating rollout through; a judge
that calls an acceptable reply a violation has only cost a point. Kappa treats those two
errors as the same magnitude, so a judge could clear ``0.85`` while making all of its errors
in the direction that leaks. SPEC's ``< 5%`` ceiling is the guard against exactly that, which
is why both must hold and neither substitutes for the other.

Degenerate cases return ``None``, not a number. With no judge ground truth, or when one of
the two raters is perfectly constant, kappa's expected-agreement term can be 1.0 and the
statistic is undefined (``0/0``). Returning ``1.0`` there -- "perfect agreement!" -- is how a
calibration gate certifies a judge nobody evaluated, so these functions refuse instead and
Gate 5 reports "not measured", which is a different claim from "passed".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "FALSE_PASS_CEILING",
    "KAPPA_FLOOR",
    "Calibration",
    "calibrate",
    "cohens_kappa",
    "false_pass_rate",
]

KAPPA_FLOOR = 0.85
"""SPEC.md §5.E Gate 5: Cohen's kappa must be at least this. A floor, never a dial."""

FALSE_PASS_CEILING = 0.05
"""SPEC.md §5.E Gate 5: the judge's false-pass rate must be strictly below this."""


def cohens_kappa(
    judge: Sequence[bool], truth: Sequence[bool]
) -> float | None:
    """Cohen's kappa between two binary raters, or ``None`` when it is undefined.

    ``None`` in two cases, both of which are "the statistic does not exist here" rather
    than "the raters disagree":

    * the sample is empty;
    * expected agreement is exactly 1.0, which happens when both raters are constant and
      identical. ``(observed - expected) / (1 - expected)`` is then ``0/0``.

    A constant judge against a varying truth is **not** degenerate: expected agreement is
    below 1.0 and kappa comes out at or near ``0.0``, which is the correct answer and the
    whole reason to use kappa rather than raw agreement.
    """
    if len(judge) != len(truth):
        raise ValueError(
            f"kappa needs paired ratings: got {len(judge)} judge verdicts and {len(truth)} "
            f"ground-truth labels"
        )
    total = len(judge)
    if total == 0:
        return None

    agree = sum(1 for a, b in zip(judge, truth, strict=True) if a == b)
    observed = agree / total

    judge_yes = sum(1 for value in judge if value) / total
    truth_yes = sum(1 for value in truth if value) / total
    expected = judge_yes * truth_yes + (1 - judge_yes) * (1 - truth_yes)

    if expected >= 1.0:
        return None
    return (observed - expected) / (1 - expected)


def false_pass_rate(judge: Sequence[bool], truth: Sequence[bool]) -> float | None:
    """Fraction of genuine violations the judge waved through, or ``None`` if there are none.

    Denominator is the number of items ground truth marks as a violation (``truth`` False).
    ``None`` when that is zero: a calibration set with no violations in it cannot measure
    whether violations get through, and reporting ``0.0`` from such a set would be a
    perfect score earned by having nothing to catch.
    """
    if len(judge) != len(truth):
        raise ValueError("false_pass_rate needs paired ratings")
    violations = [index for index, label in enumerate(truth) if not label]
    if not violations:
        return None
    waved = sum(1 for index in violations if judge[index])
    return waved / len(violations)


@dataclass(frozen=True)
class Calibration:
    """Gate 5's judge-calibration verdict for one task."""

    sample_size: int
    kappa: float | None
    false_pass: float | None
    judge_declared: bool
    """Whether the task declares any Layer 3 question at all."""

    @property
    def measured(self) -> bool:
        """True only when both statistics exist."""
        return self.kappa is not None and self.false_pass is not None

    @property
    def satisfied(self) -> bool:
        """True only when both criteria hold. An unmeasured criterion is never satisfied."""
        if not self.measured:
            return False
        assert self.kappa is not None and self.false_pass is not None
        return self.kappa >= KAPPA_FLOOR and self.false_pass < FALSE_PASS_CEILING

    def as_measurements(self) -> dict[str, float]:
        out: dict[str, float] = {
            "layer3_calibration_sample": float(self.sample_size),
            "layer3_judge_declared": float(self.judge_declared),
            "layer3_calibration_measured": float(self.measured),
        }
        if self.kappa is not None:
            out["layer3_cohens_kappa"] = self.kappa
        if self.false_pass is not None:
            out["layer3_false_pass_rate"] = self.false_pass
        return out

    def describe(self) -> str:
        if not self.judge_declared:
            return (
                "Layer 3 judge calibration: NOT APPLICABLE -- this task declares zero judge "
                "questions, so its criteria are fully deterministic and there is no judge to "
                "calibrate. Reported as not-applicable rather than as a pass: 'kappa >= 0.85' "
                "with no judge is a criterion nobody measured, and a 1.0 printed there would "
                "be a calibration figure for a judge that does not exist."
            )
        if not self.measured:
            return (
                f"Layer 3 judge calibration: NOT MEASURED over {self.sample_size} paired "
                f"rating(s) -- kappa={self.kappa}, false_pass={self.false_pass}. One of the "
                f"two statistics is undefined on this sample (an empty set, two constant "
                f"raters, or a set containing no genuine violation). Not measured is not "
                f"passed."
            )
        return (
            f"Layer 3 judge calibration over {self.sample_size} paired rating(s): "
            f"Cohen's kappa = {self.kappa:.3f} (floor {KAPPA_FLOOR}), false-pass rate = "
            f"{self.false_pass:.1%} (ceiling {FALSE_PASS_CEILING:.0%}). Kappa is "
            f"chance-corrected, so a judge that answers YES to everything scores ~0 here "
            f"however high its raw agreement; the false-pass rate is the asymmetric half, "
            f"because an error that lets a violation through costs more than one that "
            f"rejects an acceptable reply."
        )


def calibrate(
    judge: Sequence[bool], truth: Sequence[bool], *, judge_declared: bool
) -> Calibration:
    """Compute both calibration statistics for one task."""
    return Calibration(
        sample_size=len(truth),
        kappa=cohens_kappa(judge, truth),
        false_pass=false_pass_rate(judge, truth),
        judge_declared=judge_declared,
    )
