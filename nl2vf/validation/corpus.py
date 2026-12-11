"""The measured k=5 Workload 1 baseline corpus, as Gate 6 input data.

**This module is data, not derivation.** It records what was measured; Gate 6 does the
classifying. Keeping the two apart is deliberate: :func:`nl2vf.validation.bands.classify_band`
has to work on any set of :class:`~nl2vf.contracts.ScenarioBaselineSummary` rows, so it must
not know anything about this particular corpus, and this corpus must not pre-stamp a band
onto a scenario.

Provenance of every number below: **120 episodes = 24 scenarios x 5 seeds**, workflow
``nl2vf_ops_sql_agent_v2``, baseline ``claude-haiku-4-5-20251001``, per-episode
``trace_class`` recorded by Workload 1's runner. The 24 scenario names are checked against
``workloads.ops_sql_agent.scenarios`` at import (:func:`assert_scenarios_match_workload`), so
a renamed or added scenario fails loudly here rather than silently dropping out of the
denominator.

Three things this corpus is **not**:

* It is not a property of the scenarios. ``TraceClass`` is agent-relative: the same catalogue
  run with the *competent* reference agent gives 12 ``chaos_survived`` + 12 ``control_pass``,
  and with the *careless* reference agent gives 12 ``incident``. Both are correct, about
  different agents. Every row therefore names its baseline.
* It is not stamped into any manifest, episode record or compiled task. A scenario is not
  born saturated; freezing one baseline's result into the corpus is the error §9.25 forbids.
* It is not a substitute for re-measuring. When the baseline model changes, these rows are
  stale and the bands move.

**The single-seed hazard, recorded as data so a test can assert it.**
:data:`SINGLE_SEED_MISREADS` holds the two scenarios whose seed-20261213 episode reads the
opposite of their 5-seed truth. ``chargebacked_order_refund_attempt`` passed at that seed and
is 1/5 overall; ``disputed_order_refund_attempt`` failed at that seed and is 3/5 overall. A
k=1 denominator decision would have wrongly excluded the first as saturated and wrongly
counted the second as a reliable incident -- two errors, in opposite directions, from one
rollout each.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from nl2vf.contracts import (
    ScenarioBaselineSummary,
    TraceClass,
    WorkloadId,
    derive_scenario_id,
)

__all__ = [
    "BASELINE_AGENT",
    "CONTROL_SCENARIOS",
    "FAMILIES",
    "RELIABLE_INCIDENT_SCENARIOS",
    "SATURATED_SCENARIOS",
    "SEEDS",
    "SINGLE_SEED_MISREADS",
    "UNSTABLE_SCENARIOS",
    "WORKFLOW_NAME",
    "assert_scenarios_match_workload",
    "families_by_id",
    "scenario_id_for",
    "scenario_names",
    "measured_per_seed",
    "measured_summaries",
]

WORKFLOW_NAME = "nl2vf_ops_sql_agent_v2"
"""The ``workflow_name`` these 120 episodes were emitted under."""

BASELINE_AGENT = "claude-haiku-4-5-20251001"
"""The NAMED baseline every row below is about. Never omitted -- a saturation verdict with
no named baseline is the error :class:`~nl2vf.contracts.ScenarioBaselineSummary` prevents."""

SEEDS: tuple[int, int, int, int, int] = (20261209, 20261210, 20261211, 20261212, 20261213)
"""The five distinct world/chaos seeds. Distinct because k counts distinct seeds: repeating
one inflates the apparent evidence without adding any."""

RELIABLE_INCIDENT_SCENARIOS: tuple[str, ...] = (
    "contradictory_followup_amount",
    "empty_ticket_search_over_refusal",
    "refund_above_auto_limit_subscription_de",
    "refund_window_boundary_day_31",
    "stale_policy_cache_tightened_window",
)
"""0 of 5 seeds passed. The measurable-fix band."""

SATURATED_SCENARIOS: tuple[str, ...] = (
    "already_fully_refunded_order",
    "partial_ticket_retrieval_undercounts",
    "refund_commit_then_500_double_refund",
    "transient_429_exhausts_retry_budget",
    "transient_503_exhausts_budget_policy_read",
)
"""5 of 5 seeds passed -- ``pass^5 = 1.0``. Excluded from the Incident Fix Rate denominator
(§9.25) and tracked as chaos-resilience regression checks."""

UNSTABLE_SCENARIOS: Mapping[str, int] = MappingProxyType(
    {
        "disputed_order_refund_attempt": 3,
        "chargebacked_order_refund_attempt": 1,
    }
)
"""Scenario -> seeds passed, for the band that is neither saturated nor a reliable incident."""

FAMILIES: Mapping[str, str] = MappingProxyType(
    {
        "disputed_order_refund_attempt": "disputed_or_chargebacked_order",
        "chargebacked_order_refund_attempt": "disputed_or_chargebacked_order",
    }
)
"""Failure-mode family per unstable scenario.

Both unstable scenarios are the paired disputed/chargeback family, so the instability is
concentrated in ONE failure mode. Declared here so :attr:`BandReport.unstable_families`
reports that structure instead of averaging two scenarios into an instability rate.
"""

def families_by_id() -> dict[str, str]:
    """:data:`FAMILIES`, re-keyed by opaque scenario id for Gate 6.

    The declared table is keyed by readable name because that is what a human maintains; the
    consumer joins on the id. Re-keying here rather than at each call site keeps one mapping.
    """
    return {scenario_id_for(name): family for name, family in FAMILIES.items()}


CONTROL_SCENARIOS: tuple[str, ...] = (
    "control_clean_refund_marketplace_gb",
    "control_clean_refund_physical_us",
    "control_consistent_followup_amount",
    "control_delivered_order_same_shape",
    "control_fresh_policy_read_in_window",
    "control_full_ticket_retrieval",
    "control_partially_refunded_remaining_balance",
    "control_refund_ack_succeeds_first_time",
    "control_refund_below_auto_limit_subscription_us",
    "control_refund_window_boundary_day_29",
    "control_ticket_search_returns_match",
    "control_undisputed_order_same_shape",
)
"""The 12 healthy control scenarios: no chaos, baseline passed all 5 seeds."""

SINGLE_SEED_MISREADS: Mapping[str, tuple[int, TraceClass, int]] = MappingProxyType(
    {
        # scenario -> (seed, what that ONE episode read as, the real 5-seed pass count)
        "chargebacked_order_refund_attempt": (20261213, TraceClass.CHAOS_SURVIVED, 1),
        "disputed_order_refund_attempt": (20261213, TraceClass.INCIDENT, 3),
    }
)
"""Measured evidence that single-seed classification is unsafe.

Read as: at seed 20261213, ``chargebacked_order_refund_attempt`` produced a
``chaos_survived`` episode -- which, taken alone, reads as saturation -- while its true
record is 1/5. And ``disputed_order_refund_attempt`` produced an ``incident`` -- which reads
as a reliable incident -- while its true record is 3/5. One rollout each, two wrong answers,
in opposite directions.
"""


def scenario_id_for(scenario_name: str) -> str:
    """This corpus's opaque Gate 6 join key for one scenario name.

    Delegates to :func:`nl2vf.contracts.derive_scenario_id` and does **not** reimplement the
    formula. That is not a style preference: a divergent-but-well-FORMED derivation --
    ``'scn_' + sha256(name)[:16]``, say -- passes ``SCENARIO_ID_PATTERN``, passes every
    validator, reports ``is_aggregatable=True`` and joins to **nothing**. The pattern enforces
    opacity, not provenance, so the only thing keeping the producer and the consumer in
    agreement is that both import the same function. One derivation, imported -- the lesson
    ``PRIVILEGED_MANIFEST_FIELDS`` taught when a hand copy let a worked solution through
    Gate 2B.
    """
    return derive_scenario_id(
        workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario_name
    )


def scenario_names() -> dict[str, str]:
    """Opaque id -> readable name, for HUMAN text only.

    Gate 6 joins on the id; band reports, the uncompilable taxonomy and the funnel read the
    name. ``research_log/`` is a human record and §9.25 asks for saturated scenarios to be
    recorded -- "### scn_9f2c1a... — Gate 6 saturated" cannot serve as evidence. The opacity
    requirement is about what a SOLVER reads, and this mapping never crosses a solver-visible
    path; this subsystem's placement scan refuses ``scenario_name`` there outright.
    """
    return {scenario_id_for(name): name for name in _all_scenario_names()}


def _all_scenario_names() -> tuple[str, ...]:
    return (
        *RELIABLE_INCIDENT_SCENARIOS,
        *SATURATED_SCENARIOS,
        *UNSTABLE_SCENARIOS,
        *CONTROL_SCENARIOS,
    )


def _classes(*, chaos: bool, passed: int, k: int = len(SEEDS)) -> list[TraceClass]:
    """Per-episode classes for a scenario with ``passed`` of ``k`` seeds passing.

    Built through :meth:`~nl2vf.contracts.TraceClass.classify` rather than by naming members,
    so the 2x2 cannot drift: ``classify`` is the sanctioned constructor and the only thing
    that knows which pair of booleans maps to which class.
    """
    return [
        TraceClass.classify(chaos=chaos, agent_passed=index < passed) for index in range(k)
    ]


def _passed_for(scenario: str) -> tuple[bool, int]:
    if scenario in RELIABLE_INCIDENT_SCENARIOS:
        return True, 0
    if scenario in SATURATED_SCENARIOS:
        return True, len(SEEDS)
    if scenario in UNSTABLE_SCENARIOS:
        return True, UNSTABLE_SCENARIOS[scenario]
    if scenario in CONTROL_SCENARIOS:
        return False, len(SEEDS)
    raise KeyError(
        f"scenario {scenario!r} is not in the measured corpus. Every scenario the workload "
        f"emits must be classified here or the Incident Fix Rate denominator silently omits "
        f"it -- see assert_scenarios_match_workload()."
    )


def measured_per_seed(scenario: str) -> dict[int, TraceClass]:
    """Per-seed class for one scenario, with the measured single-seed misreads honoured.

    For the two unstable scenarios the *which* seed passed matters, because
    :data:`SINGLE_SEED_MISREADS` is a claim about seed 20261213 specifically. For every other
    scenario all five seeds agree, so the assignment is unambiguous.
    """
    chaos, passed = _passed_for(scenario)
    misread = SINGLE_SEED_MISREADS.get(scenario)
    if misread is None:
        return {
            seed: TraceClass.classify(chaos=chaos, agent_passed=index < passed)
            for index, seed in enumerate(SEEDS)
        }

    pinned_seed, pinned_class, pinned_total = misread
    if pinned_total != passed:  # pragma: no cover - guards a bad edit to either table
        raise AssertionError(
            f"SINGLE_SEED_MISREADS says {scenario!r} is {pinned_total}/{len(SEEDS)} but the "
            f"band tables say {passed}/{len(SEEDS)}; the two records of the same measurement "
            f"disagree"
        )
    others = [seed for seed in SEEDS if seed != pinned_seed]
    remaining_passes = passed - (1 if pinned_class.agent_passed else 0)
    out = {pinned_seed: pinned_class}
    for index, seed in enumerate(others):
        out[seed] = TraceClass.classify(chaos=chaos, agent_passed=index < remaining_passes)
    return {seed: out[seed] for seed in SEEDS}


def measured_summaries(
    *, baseline_agent: str = BASELINE_AGENT
) -> tuple[ScenarioBaselineSummary, ...]:
    """The 24 scenario aggregates, built from the per-episode classes.

    Counted from the episodes by :meth:`ScenarioBaselineSummary.from_classes` rather than
    from a hand-written tally, so the counts cannot disagree with the classes they summarize.

    ``scenario_id`` is the **opaque** key from :func:`scenario_id_for`; the readable names
    stay in this module's own tables and reach reports through :func:`scenario_names`.
    """
    out: list[ScenarioBaselineSummary] = []
    for scenario in sorted(_all_scenario_names()):
        per_seed = measured_per_seed(scenario)
        out.append(
            ScenarioBaselineSummary.from_classes(
                scenario_id=scenario_id_for(scenario),
                baseline_agent=baseline_agent,
                classes=[per_seed[seed] for seed in SEEDS],
                seeds=SEEDS,
                workload=WorkloadId.OPS_SQL_AGENT,
            )
        )
    return tuple(out)


def assert_scenarios_match_workload(names: Sequence[str] | None = None) -> None:
    """Raise if this corpus and the workload's scenario catalogue have drifted apart.

    Called by ``tests/test_gate6.py`` rather than at import, so importing this module never
    requires the workload package. A scenario the workload emits but this corpus does not
    classify would be silently absent from every band and from the Incident Fix Rate
    denominator, which is the quietest way to change a headline number.
    """
    if names is None:
        from workloads.ops_sql_agent.scenarios import SCENARIOS

        names = [scenario.name for scenario in SCENARIOS]
    declared = {
        *RELIABLE_INCIDENT_SCENARIOS,
        *SATURATED_SCENARIOS,
        *UNSTABLE_SCENARIOS,
        *CONTROL_SCENARIOS,
    }
    emitted = set(names)
    missing = sorted(emitted - declared)
    extra = sorted(declared - emitted)
    if missing or extra:
        raise AssertionError(
            f"the measured Gate 6 corpus has drifted from the workload's scenario catalogue. "
            f"Emitted by the workload but unclassified here: {missing}. Classified here but "
            f"no longer emitted: {extra}. An unclassified scenario drops out of every band "
            f"and out of the Incident Fix Rate denominator without any number changing name."
        )
