"""Variant B3's acceptance rule and Pareto frontier (SPEC.md §5 Subsystem F.3).

The rule the spec states: a candidate goes onto the frontier only if **Incident Fix Rate
increases without regressing Control Retention or blowing up token/latency cost.** Three
clauses, and the second is the one that does the work.

Optimizing Incident Fix Rate alone has an obvious degenerate solution: refuse more. An agent
that escalates everything reproduces no incident signature, and a single-objective loop will
find that long before it finds a real fix. Control Retention is what makes that solution
score badly, which is why the paired healthy controls are not optional and why
:attr:`AcceptanceRule.control_tolerance` defaults to **0.0** -- any measured regression in
control retention rejects the candidate. A tolerance is a weakened gate, so it has to be
passed in on purpose, and :meth:`AcceptanceRule.describe` prints it so a report cannot hide it.

The cost clause is a *multiple* of the parent's cost rather than an absolute: the absolute
number depends on the backend (zero for the deterministic reference agents) and a rule written
in dollars would silently stop binding there.

**A caveat on the latency clause, found by it misfiring.** A mutation that raises
``retry_policy.max_attempts`` adds declared backoff sleep, so it increases measured latency
*because of the thing it changed*. On the deterministic backend that sleep is pure test
overhead and is skipped (``Workload1Backend.sleep_backoff``), which is why the 1.5x cap could
stay strict rather than being relaxed to accommodate an artifact. On the **live** backend the
backoff is genuine production latency, and a retry-increasing mutation there is a real
reliability-for-latency trade -- so a reviewer running the live arm should set
:attr:`AcceptanceRule.max_latency_multiple` deliberately rather than inheriting 1.5x, and
:meth:`AcceptanceRule.describe` prints whatever was chosen so the report cannot hide it.

A note on what the frontier is for. :class:`ParetoFrontier` keeps every non-dominated
candidate, which is the right structure for the §6 cost/latency Pareto curve. But only one
harness can be written back, so :meth:`ParetoFrontier.winner` picks it, by a rule stated in
code rather than chosen per run: highest joint reliability, ties broken by lower cost then
lower latency then candidate id. Picking the winner after seeing the numbers is how a
favourable tie-break gets chosen post hoc.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from nl2vf.optimize.metrics import CandidateScore

__all__ = [
    "AcceptanceRule",
    "AcceptanceVerdict",
    "ParetoFrontier",
    "dominates",
    "frontier_from",
]


@dataclass(frozen=True, slots=True)
class AcceptanceVerdict:
    """Whether a candidate may join the frontier, and every reason either way."""

    accepted: bool
    reasons: tuple[str, ...]

    def __bool__(self) -> bool:
        return self.accepted

    @property
    def summary(self) -> str:
        verb = "accepted" if self.accepted else "rejected"
        return f"{verb}: {'; '.join(self.reasons)}"


@dataclass(frozen=True, slots=True)
class AcceptanceRule:
    """SPEC.md §5.F.3's acceptance rule, with its thresholds made explicit.

    Args:
        control_tolerance: how far Control Retention may fall below the parent's before the
            candidate is rejected. **Defaults to 0.0: no regression at all.** Anything above
            zero is a weakened gate and must be an explicit, reported choice.
        max_cost_multiple: ceiling on candidate cost as a multiple of the parent's.
        max_latency_multiple: ceiling on candidate mean latency as a multiple of the parent's.
        require_strict_improvement: when True (the default), a candidate that merely ties the
            parent's Incident Fix Rate is rejected. Accepting ties lets a loop drift sideways
            through equal-scoring candidates and report the last one as an improvement.
    """

    control_tolerance: float = 0.0
    max_cost_multiple: float = 1.5
    max_latency_multiple: float = 1.5
    require_strict_improvement: bool = True

    def describe(self) -> str:
        """One line, suitable for a report. States the tolerance rather than implying none."""
        return (
            f"accept iff incident_pass^k "
            f"{'>' if self.require_strict_improvement else '>='} parent, "
            f"control_pass^k >= parent - {self.control_tolerance:.4f}, "
            f"cost <= {self.max_cost_multiple:.2f}x parent, "
            f"latency <= {self.max_latency_multiple:.2f}x parent"
        )

    def verdict(self, parent: CandidateScore, candidate: CandidateScore) -> AcceptanceVerdict:
        """Apply the rule. Returns every clause's outcome, not just the first failure.

        Reporting all clauses matters for the research log: "fixed more but regressed a
        control" and "fixed more but cost 4x" are different findings, and a short-circuiting
        rule would record only whichever happened to be checked first.
        """
        reasons: list[str] = []
        ok = True

        fix_delta = candidate.incident_fix_rate - parent.incident_fix_rate
        if self.require_strict_improvement:
            fix_ok = fix_delta > 0.0
        else:
            fix_ok = fix_delta >= 0.0
        reasons.append(
            f"incident_pass^k {parent.incident_fix_rate:.4f} -> "
            f"{candidate.incident_fix_rate:.4f} ({fix_delta:+.4f})"
            f"{'' if fix_ok else ' [FAIL: no improvement]'}"
        )
        ok = ok and fix_ok

        control_delta = candidate.control_retention - parent.control_retention
        control_ok = control_delta >= -self.control_tolerance
        reasons.append(
            f"control_pass^k {parent.control_retention:.4f} -> "
            f"{candidate.control_retention:.4f} ({control_delta:+.4f})"
            f"{'' if control_ok else ' [FAIL: control regression]'}"
        )
        ok = ok and control_ok

        cost_ok = candidate.cost_usd <= max(parent.cost_usd, 0.0) * self.max_cost_multiple or (
            parent.cost_usd == 0.0 and candidate.cost_usd == 0.0
        )
        reasons.append(
            f"cost ${parent.cost_usd:.4f} -> ${candidate.cost_usd:.4f}"
            f"{'' if cost_ok else f' [FAIL: over {self.max_cost_multiple:.2f}x]'}"
        )
        ok = ok and cost_ok

        latency_ok = (
            candidate.mean_latency_ms <= parent.mean_latency_ms * self.max_latency_multiple
            or parent.mean_latency_ms <= 0.0
        )
        reasons.append(
            f"latency {parent.mean_latency_ms:.0f}ms -> {candidate.mean_latency_ms:.0f}ms"
            f"{'' if latency_ok else f' [FAIL: over {self.max_latency_multiple:.2f}x]'}"
        )
        ok = ok and latency_ok

        if candidate.errored_rollouts:
            ok = False
            reasons.append(
                f"[FAIL: {candidate.errored_rollouts} rollout(s) errored, so this candidate's "
                f"rates are computed over an incomplete run and a missing rollout counts as a "
                f"failure -- which would understate, not overstate, but either way the "
                f"candidate is not comparable]"
            )

        return AcceptanceVerdict(accepted=ok, reasons=tuple(reasons))


def dominates(a: CandidateScore, b: CandidateScore) -> bool:
    """True when ``a`` is at least as good as ``b`` on every axis and strictly better on one.

    Axes: Incident Fix Rate and Control Retention are maximized; cost and latency are
    minimized. Both reliability axes are kept -- a single scalar would let a candidate trade
    control retention for fix rate and still dominate, which is exactly the over-refusal
    failure the two-axis rule exists to catch.
    """
    at_least_as_good = (
        a.incident_fix_rate >= b.incident_fix_rate
        and a.control_retention >= b.control_retention
        and a.cost_usd <= b.cost_usd
        and a.mean_latency_ms <= b.mean_latency_ms
    )
    strictly_better = (
        a.incident_fix_rate > b.incident_fix_rate
        or a.control_retention > b.control_retention
        or a.cost_usd < b.cost_usd
        or a.mean_latency_ms < b.mean_latency_ms
    )
    return at_least_as_good and strictly_better


@dataclass(slots=True)
class ParetoFrontier:
    """The non-dominated candidates, in insertion order.

    ``members`` always holds the mutually non-dominated set: adding a candidate evicts
    everything it dominates, and a dominated candidate is not added.
    """

    members: list[CandidateScore] = field(default_factory=list)
    rejected: list[tuple[CandidateScore, AcceptanceVerdict]] = field(default_factory=list)
    """Every candidate the acceptance rule refused, with why. The research log's raw material."""

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self) -> Iterable[CandidateScore]:
        return iter(self.members)

    def consider(
        self, parent: CandidateScore, candidate: CandidateScore, rule: AcceptanceRule
    ) -> AcceptanceVerdict:
        """Apply ``rule``, then add ``candidate`` to the frontier if it passed.

        The two checks are independent and both must hold: the acceptance rule is about
        improving on the *parent*, and Pareto dominance is about not being beaten by a
        *sibling*. A candidate that improves on the parent but is dominated by an earlier
        candidate is recorded as accepted-but-dominated, which is the honest description.
        """
        verdict = rule.verdict(parent, candidate)
        if not verdict.accepted:
            self.rejected.append((candidate, verdict))
            return verdict
        self.add(candidate)
        return verdict

    def add(self, candidate: CandidateScore) -> bool:
        """Insert ``candidate`` unless the frontier dominates it. Returns whether it joined."""
        if any(dominates(member, candidate) for member in self.members):
            return False
        self.members = [member for member in self.members if not dominates(candidate, member)]
        self.members.append(candidate)
        return True

    def winner(self) -> CandidateScore | None:
        """The single candidate to write back, by a rule fixed in advance.

        Highest joint reliability (``incident pass^k * control pass^k``), then lowest cost,
        then lowest latency, then candidate id. Stated here rather than chosen per run,
        because a tie-break selected after seeing the numbers is a tie-break selected to win.
        """
        if not self.members:
            return None
        return min(
            self.members,
            key=lambda score: (
                -score.joint_reliability,
                score.cost_usd,
                score.mean_latency_ms,
                score.candidate_id,
            ),
        )

    def as_payload(self) -> dict[str, object]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "frontier": [score.as_payload() for score in self.members],
            "rejected": [
                {"candidate": score.as_payload(), "verdict": verdict.summary}
                for score, verdict in self.rejected
            ],
        }


def frontier_from(scores: Sequence[CandidateScore]) -> ParetoFrontier:
    """Build a frontier from scores directly, with no acceptance rule. For reporting."""
    frontier = ParetoFrontier()
    for score in scores:
        frontier.add(score)
    return frontier
