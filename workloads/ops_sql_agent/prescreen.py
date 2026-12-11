"""Calibration pre-screen: keep candidates that are hard **and** solvable, plus a regression set.

Why this exists
---------------
A chaos scenario the baseline passes on every seed is **saturated**: it yields no optimization
signal, so SPEC.md §9.25 excludes it from the Incident Fix Rate denominator. In the v2 corpus
5 of 12 chaos scenarios saturated -- a 42% loss. Screening candidates against the live
baseline before accepting them converts that loss from a surprise found after emission into a
measured, logged rejection.

Two properties, not one
-----------------------
"The baseline fails it" is **not** sufficient. That criterion also admits *impossible*
scenarios -- ones no agent can solve -- and an impossible task in the Fix Rate denominator
depresses every arm equally, destroying precisely the discrimination a larger corpus was meant
to buy. Hard and discriminating are different properties. So a kept candidate needs both:

* the **baseline** fails it on at least one pilot seed  -> it discriminates;
* a **gold** trajectory passes it on every pilot seed   -> it is solvable.

The gold oracle is the deterministic :class:`~...reference_agents.CompetentAgent`, which costs
no inference. Gold therefore runs **first**, and a candidate it cannot solve is rejected before
a single baseline token is spent.

What a gold failure actually proves is worth stating precisely: that the scenario is not
solvable *by the reference implementation*. That is either genuine impossibility or a gap in
the reference agent, and the two want different fixes -- so the gold violations are recorded on
the result rather than collapsed into a verdict, and the distinction stays inspectable.

The regression class, retained deliberately
-------------------------------------------
Screening out every saturated scenario would leave ``regression_checks=0`` and silently delete
the chaos-resilience regression set. A saturating scenario stays out of the Fix Rate
denominator *and* is tracked separately, so a regression in B1/B2/B3 is detectable. A small set
is therefore retained on purpose and labelled :attr:`ScreenVerdict.KEPT_REGRESSION`, chosen for
family coverage rather than arbitrarily, so nobody later reads them as failed candidates.

The disjointness rule, enforced rather than documented
------------------------------------------------------
**Candidates are screened on pilot seeds and emitted on different seeds.** Screening and
evaluating on the same seeds is selection on the evaluation set: it would make the kept
scenarios look harder than they are. :data:`PILOT_SEEDS` and :data:`EMISSION_SEEDS` are
asserted disjoint at import, so this cannot be got wrong by editing one list.

:data:`RETIRED_SEEDS` is the third block, and the subtle one. The v2 corpus was emitted on
20261213-17, and those runs are how we know which scenarios saturate. Re-emitting a
carried-over scenario on those seeds while keeping it *because of* that knowledge is the same
contamination arrived at historically rather than deliberately. So v2's seeds are retired, v3
emits on a fresh block, and every carried-over scenario is re-screened with no credit for its
v2 result.

Expect slippage: because the seeds genuinely differ, some kept scenarios will saturate on the
emission seeds. That is not a defect of the screen -- it is variance the screen cannot see, and
it is why the target is ~30 kept rather than ~25.

Screening is deliberately untraced
----------------------------------
A screening run needs one bit per (candidate, seed): did the agent satisfy ground truth. That
comes from the world, not from a trace. So screening runs with no Neatlogs session, keeping the
entire 500-trace ``datasets from-traces`` budget for the emission -- otherwise ~50 candidates
on 3 pilot seeds across two agents would burn 300 traces to produce traces nobody reads.
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from nl2vf.contracts import MIN_SATURATION_SEEDS, WorkloadId, derive_scenario_id
from workloads.ops_sql_agent.episode import EpisodeRunner
from workloads.ops_sql_agent.llm import LLMClient
from workloads.ops_sql_agent.reference_agents import competent_factory
from workloads.ops_sql_agent.scenarios import Role, Scenario

#: Seeds the calibration screen runs on. Never emitted.
PILOT_SEEDS: Final[tuple[int, ...]] = (20260301, 20260302, 20260303)

#: Seeds the v3 corpus is emitted on. Never screened on.
#:
#: Five, matching ``k=5``. Not raised: ``pass^k`` is P(all k seeds pass), so a larger k lowers
#: every arm that is not perfect and at small n risks collapsing every arm to 0.000. Five is
#: also the :data:`~nl2vf.contracts.MIN_SATURATION_SEEDS` floor the saturation verdict needs.
EMISSION_SEEDS: Final[tuple[int, ...]] = (
    20270101,
    20270102,
    20270103,
    20270104,
    20270105,
)

#: The v2 emission seeds, retired. Contaminated: prior evaluation on these seeds is how the
#: saturation verdicts are known, so reusing them would smuggle that knowledge into the
#: evaluation set. Named so the disjointness check can enforce their retirement.
RETIRED_SEEDS: Final[tuple[int, ...]] = (20261213, 20261214, 20261215, 20261216, 20261217)

#: How many saturated candidates to retain as the chaos-resilience regression set.
REGRESSION_SET_TARGET: Final[int] = 5


def _assert_seed_blocks_are_disjoint() -> None:
    """The guardrail, checked at import so it cannot be edited apart.

    A comment saying "keep these disjoint" survives exactly until someone extends one list.
    """
    blocks = {
        "PILOT_SEEDS": set(PILOT_SEEDS),
        "EMISSION_SEEDS": set(EMISSION_SEEDS),
        "RETIRED_SEEDS": set(RETIRED_SEEDS),
    }
    names = sorted(blocks)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = sorted(blocks[left] & blocks[right])
            if overlap:
                raise AssertionError(
                    f"{left} and {right} share seed(s) {overlap}. Screening and evaluating on "
                    f"the same seed is selection on the evaluation set; reusing a retired "
                    f"seed smuggles prior saturation knowledge into it. Pick fresh seeds."
                )
    if len(EMISSION_SEEDS) < MIN_SATURATION_SEEDS:
        raise AssertionError(
            f"EMISSION_SEEDS has {len(EMISSION_SEEDS)} seeds but the saturation verdict needs "
            f"at least MIN_SATURATION_SEEDS={MIN_SATURATION_SEEDS}"
        )


_assert_seed_blocks_are_disjoint()


class ScreenVerdict(enum.StrEnum):
    """What the calibration screen decided about one candidate.

    Four outcomes, deliberately not collapsed to two. A saturation rejection and an
    impossibility rejection are *different measurements* -- the first says the baseline is
    already good at this, the second says nothing can be good at it -- and merging them would
    make the funnel unable to answer either question.
    """

    KEPT_DISCRIMINATING = "kept_discriminating"
    """Baseline fails at least one pilot seed and gold passes every one. Carries signal."""

    KEPT_REGRESSION = "kept_regression"
    """Baseline passes reliably and gold passes: retained as a chaos-resilience check.

    Excluded from the Incident Fix Rate denominator by SPEC.md §9.25, and kept so a regression
    in B1/B2/B3 against traffic the baseline already handles is detectable.
    """

    REJECTED_IMPOSSIBLE = "rejected_impossible"
    """Gold could not solve it. Not hard -- unsolvable, and it must not enter the denominator.

    An impossible task depresses every arm equally, which destroys discrimination rather than
    measuring it.
    """

    REJECTED_SATURATED = "rejected_saturated"
    """Baseline passes every pilot seed, and the regression set is already full."""

    REJECTED_UNEXERCISED = "rejected_unexercised"
    """The scenario declares an injected fault that never fired in any baseline seed.

    A refinement of ``REJECTED_OTHER``, kept separate because it is its own measurement and
    the most dangerous class found so far: such a candidate **passes** the
    baseline-fails-and-gold-passes criterion while measuring something other than its stated
    intent. Six supersession scenarios failed because a vague customer turn made the agent ask
    which problem it was, so 22 of 29 episodes stopped after ``get_order`` and never reached
    the superseded policy at all. "Baseline fails" was true; "tests supersession" was not.
    """

    REJECTED_OTHER = "rejected_other"
    """Anything else -- a world or harness error. See :attr:`ScreenResult.error`."""


@dataclass(frozen=True, slots=True)
class ScreenResult:
    """One candidate's screening outcome, with the evidence behind it.

    A rejection is a *measurement about the baseline or the scenario*, not a failed
    experiment, so this keeps the per-seed detail rather than only the verdict.
    """

    scenario_name: str
    scenario_id: str
    family: str
    pilot_seeds: tuple[int, ...]
    gold_passed_by_seed: dict[int, bool] = field(default_factory=dict)
    baseline_passed_by_seed: dict[int, bool] = field(default_factory=dict)
    verdict: ScreenVerdict = ScreenVerdict.REJECTED_OTHER
    gold_violations_by_seed: dict[int, list[str]] = field(default_factory=dict)
    baseline_violations_by_seed: dict[int, list[str]] = field(default_factory=dict)
    declares_chaos: bool = False
    chaos_fired_seeds: tuple[int, ...] = ()
    """Baseline seeds in which an injected fault actually fired."""

    error: str | None = None

    @property
    def gold_solvable(self) -> bool:
        """Gold passed every pilot seed it was run on."""
        return bool(self.gold_passed_by_seed) and all(self.gold_passed_by_seed.values())

    @property
    def baseline_failed_seeds(self) -> tuple[int, ...]:
        return tuple(
            seed for seed, ok in sorted(self.baseline_passed_by_seed.items()) if not ok
        )

    @property
    def gold_failed_seeds(self) -> tuple[int, ...]:
        return tuple(seed for seed, ok in sorted(self.gold_passed_by_seed.items()) if not ok)

    @property
    def discriminates(self) -> bool:
        """The baseline failed at least one pilot seed."""
        return bool(self.baseline_failed_seeds)

    @property
    def kept(self) -> bool:
        return self.verdict in (
            ScreenVerdict.KEPT_DISCRIMINATING,
            ScreenVerdict.KEPT_REGRESSION,
        )

    def with_verdict(self, verdict: ScreenVerdict) -> ScreenResult:
        """Return a copy carrying ``verdict``.

        The regression set can only be chosen once every candidate has been screened, so the
        saturated ones are promoted in a second pass rather than decided in the first.
        """
        return ScreenResult(
            scenario_name=self.scenario_name,
            scenario_id=self.scenario_id,
            family=self.family,
            pilot_seeds=self.pilot_seeds,
            gold_passed_by_seed=dict(self.gold_passed_by_seed),
            baseline_passed_by_seed=dict(self.baseline_passed_by_seed),
            verdict=verdict,
            gold_violations_by_seed={
                k: list(v) for k, v in self.gold_violations_by_seed.items()
            },
            baseline_violations_by_seed={
                k: list(v) for k, v in self.baseline_violations_by_seed.items()
            },
            declares_chaos=self.declares_chaos,
            chaos_fired_seeds=self.chaos_fired_seeds,
            error=self.error,
        )

    def as_log_payload(self) -> dict[str, Any]:
        """Flat, JSON-safe detail for the funnel record.

        Carries the scenario **name**: this goes to the research log, which is a privileged
        internal artefact, not to a solver-visible surface.
        """
        return {
            "scenario_name": self.scenario_name,
            "scenario_id": self.scenario_id,
            "family": self.family,
            "verdict": str(self.verdict),
            "reason": self.reason,
            "pilot_seeds": list(self.pilot_seeds),
            "gold_passed_by_seed": {
                str(k): v for k, v in sorted(self.gold_passed_by_seed.items())
            },
            "baseline_passed_by_seed": {
                str(k): v for k, v in sorted(self.baseline_passed_by_seed.items())
            },
            "baseline_failed_seeds": list(self.baseline_failed_seeds),
            "declares_chaos": self.declares_chaos,
            "chaos_fired_seeds": list(self.chaos_fired_seeds),
            "gold_failed_seeds": list(self.gold_failed_seeds),
            "gold_violations_by_seed": {
                str(k): v for k, v in sorted(self.gold_violations_by_seed.items())
            },
            "baseline_violations_by_seed": {
                str(k): v for k, v in sorted(self.baseline_violations_by_seed.items())
            },
            "error": self.error,
        }

    @property
    def reason(self) -> str:
        """One line stating why this verdict, in terms a later reader can audit."""
        if self.verdict is ScreenVerdict.KEPT_DISCRIMINATING:
            return (
                f"baseline failed seeds {list(self.baseline_failed_seeds)} and gold passed all "
                f"{len(self.gold_passed_by_seed)} pilot seeds"
            )
        if self.verdict is ScreenVerdict.KEPT_REGRESSION:
            return (
                "baseline passed every pilot seed and gold passed every pilot seed; retained "
                "deliberately as a chaos-resilience regression check, excluded from the "
                "Incident Fix Rate denominator by SPEC.md 9.25"
            )
        if self.verdict is ScreenVerdict.REJECTED_IMPOSSIBLE:
            return (
                f"gold failed seeds {list(self.gold_failed_seeds)}, so the scenario is not "
                f"solvable by the reference implementation -- either genuinely impossible or a "
                f"gap in the gold agent; an impossible task in the denominator depresses every "
                f"arm equally"
            )
        if self.verdict is ScreenVerdict.REJECTED_UNEXERCISED:
            return (
                "the scenario declares an injected fault that fired in none of the baseline "
                "seeds, so the agent never encountered the condition under test -- it failed "
                "for some other reason and would have been kept on a pass/fail criterion alone"
            )
        if self.verdict is ScreenVerdict.REJECTED_SATURATED:
            return (
                "baseline passed every pilot seed; no optimization signal, and the regression "
                "set was already full"
            )
        return self.error or "unscreened"


def _run_seeds(
    scenario: Scenario,
    *,
    llm_factory: Callable[[Scenario, int], LLMClient],
    pilot_seeds: Sequence[int],
    sleeper: Callable[[float], None],
    stop_on_failure: bool,
) -> tuple[dict[int, bool], dict[int, list[str]], tuple[int, ...], str | None]:
    """Run ``scenario`` on each pilot seed. Returns (passed, violations, fired_seeds, error)."""
    runner = EpisodeRunner(
        llm_factory=llm_factory,
        session=None,
        verify_delivery=False,
        require_observable_clock=False,
        sleeper=sleeper,
        manifest_path=None,
    )
    passed: dict[int, bool] = {}
    violations: dict[int, list[str]] = {}
    fired: list[int] = []
    for seed in pilot_seeds:
        try:
            result = runner.run(scenario, seed)
        except Exception as exc:  # noqa: BLE001 - a screen reports, it never aborts the sweep
            return passed, violations, tuple(fired), f"seed {seed}: {type(exc).__name__}: {exc}"
        passed[seed] = result.passed
        if result.chaos_fired:
            fired.append(seed)
        if not result.passed:
            violations[seed] = list(result.report.violations)
            if stop_on_failure:
                break
    return passed, violations, tuple(fired), None


def screen_scenario(
    scenario: Scenario,
    *,
    llm_factory: Callable[[Scenario, int], LLMClient],
    gold_factory: Callable[[Scenario, int], LLMClient] = competent_factory,
    pilot_seeds: Sequence[int] = PILOT_SEEDS,
    sleeper: Callable[[float], None] = time.sleep,
) -> ScreenResult:
    """Screen one candidate: solvable by gold, and hard for the baseline.

    **Gold runs first and short-circuits.** It costs no inference, so rejecting an impossible
    candidate here spends nothing, whereas running the baseline first would spend real tokens
    on a scenario that can never enter the corpus. Gold also stops at its first failing seed:
    one unsolvable seed is enough to reject, and the remaining runs would add cost without
    changing the verdict.
    """
    if scenario.role is not Role.CHAOS:
        raise ValueError(
            f"{scenario.name} is a {scenario.role} scenario. Only chaos scenarios are "
            f"screened -- a control is kept or discarded with its chaos twin, and a control "
            f"the baseline fails is a broken control, which is a different problem."
        )

    base = ScreenResult(
        scenario_name=scenario.name,
        scenario_id=derive_scenario_id(
            workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario.name
        ),
        family=str(scenario.family),
        pilot_seeds=tuple(pilot_seeds),
    )

    gold_passed, gold_violations, _gold_fired, gold_error = _run_seeds(
        scenario,
        llm_factory=gold_factory,
        pilot_seeds=pilot_seeds,
        sleeper=sleeper,
        stop_on_failure=True,
    )
    base = ScreenResult(
        scenario_name=base.scenario_name,
        scenario_id=base.scenario_id,
        family=base.family,
        pilot_seeds=base.pilot_seeds,
        gold_passed_by_seed=gold_passed,
        gold_violations_by_seed=gold_violations,
        error=gold_error,
    )
    if gold_error is not None:
        return base.with_verdict(ScreenVerdict.REJECTED_OTHER)
    if not base.gold_solvable:
        return base.with_verdict(ScreenVerdict.REJECTED_IMPOSSIBLE)

    baseline_passed, baseline_violations, baseline_fired, baseline_error = _run_seeds(
        scenario,
        llm_factory=llm_factory,
        pilot_seeds=pilot_seeds,
        sleeper=sleeper,
        stop_on_failure=False,
    )
    scored = ScreenResult(
        scenario_name=base.scenario_name,
        scenario_id=base.scenario_id,
        family=base.family,
        pilot_seeds=base.pilot_seeds,
        gold_passed_by_seed=gold_passed,
        gold_violations_by_seed=gold_violations,
        baseline_passed_by_seed=baseline_passed,
        baseline_violations_by_seed=baseline_violations,
        declares_chaos=not scenario.chaos.is_healthy(),
        chaos_fired_seeds=baseline_fired,
        error=baseline_error,
    )
    if baseline_error is not None:
        return scored.with_verdict(ScreenVerdict.REJECTED_OTHER)
    if scored.declares_chaos and not scored.chaos_fired_seeds:
        # The fault never fired, so whatever the baseline failed on, it was not this.
        return scored.with_verdict(ScreenVerdict.REJECTED_UNEXERCISED)
    if scored.discriminates:
        return scored.with_verdict(ScreenVerdict.KEPT_DISCRIMINATING)
    # Saturated. Whether it becomes a regression check is decided once the whole sweep is in.
    return scored.with_verdict(ScreenVerdict.REJECTED_SATURATED)


def select_regression_set(
    results: Sequence[ScreenResult], *, target: int = REGRESSION_SET_TARGET
) -> list[ScreenResult]:
    """Promote up to ``target`` saturated candidates to the regression class.

    Chosen for **family coverage**, round-robin across families and alphabetical within each,
    so the regression set exercises more than one failure family and the choice is
    reproducible rather than "whichever came first". A regression set drawn entirely from one
    family would miss a regression in any other.
    """
    saturated = [r for r in results if r.verdict is ScreenVerdict.REJECTED_SATURATED]
    by_family: dict[str, list[ScreenResult]] = {}
    for result in sorted(saturated, key=lambda r: r.scenario_name):
        by_family.setdefault(result.family, []).append(result)

    chosen: list[ScreenResult] = []
    while len(chosen) < target and any(by_family.values()):
        for family in sorted(by_family):
            if len(chosen) >= target:
                break
            if by_family[family]:
                chosen.append(by_family[family].pop(0))
    return [r.with_verdict(ScreenVerdict.KEPT_REGRESSION) for r in chosen]


def finalise(
    results: Sequence[ScreenResult], *, target: int = REGRESSION_SET_TARGET
) -> list[ScreenResult]:
    """Apply :func:`select_regression_set` to a completed sweep, preserving order."""
    promoted = {r.scenario_name: r for r in select_regression_set(results, target=target)}
    return [promoted.get(r.scenario_name, r) for r in results]


def screen_catalogue(
    candidates: Iterable[Scenario],
    *,
    llm_factory: Callable[[Scenario, int], LLMClient],
    gold_factory: Callable[[Scenario, int], LLMClient] = competent_factory,
    pilot_seeds: Sequence[int] = PILOT_SEEDS,
    sleeper: Callable[[float], None] = time.sleep,
    on_result: Callable[[ScreenResult], None] | None = None,
    regression_target: int = REGRESSION_SET_TARGET,
) -> list[ScreenResult]:
    """Screen every candidate, then settle the regression class.

    ``on_result`` is called after each candidate so a long sweep is observable rather than
    silent for half an hour. Note that a candidate reported as ``rejected_saturated`` there may
    be promoted to ``kept_regression`` in the returned list -- the regression set cannot be
    chosen until every candidate has been seen.
    """
    results: list[ScreenResult] = []
    for candidate in candidates:
        result = screen_scenario(
            candidate,
            llm_factory=llm_factory,
            gold_factory=gold_factory,
            pilot_seeds=pilot_seeds,
            sleeper=sleeper,
        )
        results.append(result)
        if on_result is not None:
            on_result(result)
    return finalise(results, target=regression_target)


def funnel_counts(results: Sequence[ScreenResult]) -> dict[str, int]:
    """The authored -> screened -> kept funnel, with all four outcomes kept apart.

    Reported because each rejection class is its own measurement: the saturation rate tells
    the next round how many candidates to author per usable scenario, and the impossibility
    rate tells us whether the authoring is overshooting into unsolvable territory.
    """
    counted = {verdict: 0 for verdict in ScreenVerdict}
    for result in results:
        counted[result.verdict] += 1
    errored = counted[ScreenVerdict.REJECTED_OTHER]
    return {
        "authored": len(results),
        "screened": len(results) - errored,
        "kept_discriminating": counted[ScreenVerdict.KEPT_DISCRIMINATING],
        "kept_regression": counted[ScreenVerdict.KEPT_REGRESSION],
        "kept_total": (
            counted[ScreenVerdict.KEPT_DISCRIMINATING] + counted[ScreenVerdict.KEPT_REGRESSION]
        ),
        "rejected_impossible": counted[ScreenVerdict.REJECTED_IMPOSSIBLE],
        "rejected_unexercised": counted[ScreenVerdict.REJECTED_UNEXERCISED],
        "rejected_saturated": counted[ScreenVerdict.REJECTED_SATURATED],
        "rejected_other": errored,
    }


def funnel_summary(results: Sequence[ScreenResult]) -> str:
    counts = funnel_counts(results)
    screened = counts["screened"]
    discriminating = counts["kept_discriminating"]
    rate = (discriminating / screened) if screened else 0.0
    per_usable = (screened / discriminating) if discriminating else float("inf")
    return (
        f"authored={counts['authored']} screened={screened} "
        f"kept_discriminating={discriminating} "
        f"kept_regression={counts['kept_regression']} "
        f"rejected_impossible={counts['rejected_impossible']} "
        f"rejected_unexercised={counts['rejected_unexercised']} "
        f"rejected_saturated={counts['rejected_saturated']} "
        f"rejected_other={counts['rejected_other']} "
        f"discriminating_rate={rate:.0%} candidates_per_usable={per_usable:.2f}"
    )


def write_screen_report(results: Sequence[ScreenResult], path: Path, **extra: Any) -> None:
    """Persist the full per-candidate funnel as JSON.

    Written to disk rather than only logged because the ``append_note()`` record shape for a
    per-candidate funnel is still being settled with the compiler owner, and the measurement
    must not be lost while that is decided.
    """
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "pilot_seeds": list(PILOT_SEEDS),
                "emission_seeds": list(EMISSION_SEEDS),
                "retired_seeds": list(RETIRED_SEEDS),
                "funnel": funnel_counts(results),
                "results": [r.as_log_payload() for r in results],
                **extra,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


__all__ = [
    "EMISSION_SEEDS",
    "PILOT_SEEDS",
    "REGRESSION_SET_TARGET",
    "RETIRED_SEEDS",
    "ScreenResult",
    "ScreenVerdict",
    "finalise",
    "funnel_counts",
    "funnel_summary",
    "screen_catalogue",
    "screen_scenario",
    "select_regression_set",
    "write_screen_report",
]
