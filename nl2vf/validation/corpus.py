"""Gate 6's input corpus, **read from Workload 1's committed measurement**.

This module used to *declare* the corpus: four hand-written tables of scenario names and
seeds-passed counts, plus a hardcoded seed tuple. That shape was wrong in a way no test in
this repository could catch, and the way it was wrong is worth stating plainly because it is
the clearest instance of a defect family recorded in ``research_log/``:

**The seed tuple ``(20261209..20261213)`` corresponded to no corpus that was ever emitted.**
Not v3's emission seeds, not v2's, not the pre-screen pilot seeds. It satisfied ``k == 5``,
distinctness, type and length; it was used to build ``ScenarioBaselineSummary`` rows that
every validator in ``nl2vf.contracts`` accepted; and it described episodes that did not
exist. It reached ``main``. The only reason it produced no wrong published number is that
nobody had yet run the gauntlet against real emitted data -- the v3 artefact did not break
it, it *revealed* it. That is "structurally valid, semantically empty": no shape check can
ask **where did this value come from**, and that is the only question with an answer that can
be wrong detectably.

Worse, the per-seed detail was *synthesized* from the aggregate (``index < passed``), which
always puts the passes first. For the 11 scenarios whose passes are interleaved that is wrong
at every single seed while the aggregate stays right -- and the aggregate was all the old
tests ever compared. ``disputed_order_refund_attempt`` really ran ``f f P P P``; the old
module reported ``P P P f f``.

So the fix is not better numbers. It is a different relationship to the numbers:

* **Every scalar is read from the artefact.** Seeds, baseline agent, k, workflow tag and the
  pilot/retired seed sets all come from
  ``workloads/ops_sql_agent/corpus_v3_band_inputs.json``, which Workload 1 emits and commits
  and which refuses to summarize more than one baseline agent. Nothing here restates them.
* **Per-seed classes are read, never derived from a count.** ``TraceClass`` values in the file
  are the enum's own values, so the mapping is ``TraceClass(value)`` rather than a second
  table that can drift.
* **:func:`nl2vf.validation.bands.classify_band` remains the single band derivation.** The
  artefact also carries three band lists; those are a **cross-check**, not a second source.
  :func:`assert_declared_bands_match_derivation` asserts this module's derivation reproduces
  them. Workload 1's own tests independently require those lists to be derivable from the
  per-scenario detail, so the two-views-one-source discipline is enforced at both ends.
* **The k=1 hazard is measured, not asserted.** The old table pinned it to seed 20261213 --
  a seed that never ran -- and guarded the claim only against its own band table, so it could
  never disagree with reality. :func:`single_seed_misreads` now derives it from the real
  episodes.

Three things this corpus is still **not**:

* It is not a property of the scenarios. ``TraceClass`` is agent-relative: the same catalogue
  run with the *competent* reference agent gives ``chaos_survived`` where a cheap baseline
  gives ``incident``. Both are correct, about different agents. Every row names its baseline.
* It is not stamped into any manifest, episode record or compiled task. A scenario is not
  born saturated; freezing one baseline's result into the corpus is the error §9.25 forbids.
* It is not a substitute for re-measuring. When the baseline model changes these rows are
  stale and the bands move -- which is now detectable, because the artefact names the agent
  it measured.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from nl2vf.contracts import (
    ScenarioBaselineSummary,
    TraceClass,
    WorkloadId,
    derive_scenario_id,
)
from nl2vf.validation.bands import Band, classify_band

__all__ = [
    "BAND_INPUTS_RESOURCE",
    "BASELINE_AGENT",
    "CONTROL_SCENARIOS",
    "FAMILIES",
    "K",
    "PILOT_SEEDS",
    "RELIABLE_INCIDENT_SCENARIOS",
    "RETIRED_SEEDS",
    "SATURATED_SCENARIOS",
    "SEEDS",
    "SINGLE_SEED_MISREADS",
    "UNSTABLE_SCENARIOS",
    "WORKFLOW_NAME",
    "WORKLOAD",
    "SingleSeedMisread",
    "assert_band_inputs_match_gate6",
    "assert_declared_bands_match_derivation",
    "assert_scenario_ids_match_the_artefact",
    "assert_scenarios_match_workload",
    "band_for",
    "band_inputs_path",
    "control_regression_scenarios",
    "control_replay_eligible_scenarios",
    "families_by_id",
    "measured_per_seed",
    "measured_summaries",
    "per_seed_by_id",
    "scenario_id_for",
    "scenario_names",
    "single_seed_misreads",
    "summary_for",
]

WORKLOAD = WorkloadId.OPS_SQL_AGENT
"""The workload whose corpus this is. Threaded into every :func:`derive_scenario_id` call so
the opaque key is the same one Workload 1's manifest carries."""

BAND_INPUTS_RESOURCE = "corpus_v3_band_inputs.json"
"""Filename of Workload 1's committed band-inputs artefact, inside its package."""

SCREEN_FUNNEL_RESOURCE = "corpus_v3_screen_funnel.json"
"""Filename of Workload 1's committed pre-screen funnel, inside its package.

Needed because the corpus is **pre-screened**: the scenario catalogue authors more scenarios
than the corpus measures, and the screen's rejections are the only record of why. Without it
every deliberate rejection is indistinguishable from a scenario that fell out silently -- and
a scenario that falls out silently leaves the Incident Fix Rate denominator without any
number changing name."""


def _workload_resource(filename: str) -> Path:
    """Locate a committed Workload 1 artefact through the package, so a wheel works too.

    Deliberately not a path relative to this file's parents: ``nl2vf`` and ``workloads`` are
    separate top-level packages in the wheel, and a ``../../workloads`` walk resolves only in
    an editable checkout. An install-only failure that an editable install hides is a trap
    this project has been bitten by once already (see ``[tool.hatch]`` in ``pyproject.toml``).
    """
    from importlib.resources import files

    path = Path(str(files("workloads.ops_sql_agent") / filename))
    if not path.is_file():
        raise FileNotFoundError(
            f"Gate 6's corpus artefact is missing at {path}. This module reads the corpus "
            f"rather than declaring it, so there is no fallback table to fall back to -- and "
            f"that is deliberate: the superseded fallback described seeds that were never "
            f"emitted. Emit it with `python -m workloads.ops_sql_agent.cli band-inputs`."
        )
    return path


def band_inputs_path() -> Path:
    """The committed per-scenario measurement Gate 6 bands from."""
    return _workload_resource(BAND_INPUTS_RESOURCE)


def screen_funnel_path() -> Path:
    """The committed pre-screen funnel that accounts for every authored scenario."""
    return _workload_resource(SCREEN_FUNNEL_RESOURCE)


@lru_cache(maxsize=1)
def _inputs() -> Mapping[str, Any]:
    """The parsed artefact. Cached because it is immutable committed data."""
    return json.loads(band_inputs_path().read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _screen() -> Mapping[str, Any]:
    return json.loads(screen_funnel_path().read_text(encoding="utf-8"))


def _scenarios() -> Mapping[str, Any]:
    return _inputs()["scenarios"]


def _require(name: str) -> Any:
    """Read a top-level key, refusing to invent a default.

    A default here would be the old defect with extra steps: the whole point is that a value
    this module cannot source from the measurement is a value it must not supply.
    """
    inputs = _inputs()
    if name not in inputs:
        raise KeyError(
            f"the band-inputs artefact carries no {name!r}. Gate 6 will not substitute one: "
            f"an unsourced scalar is how a corpus comes to describe episodes that never ran."
        )
    return inputs[name]


SEEDS: tuple[int, ...] = tuple(_require("emission_seeds"))
"""The distinct world/chaos seeds the corpus was **actually emitted under**.

Distinct because k counts distinct seeds: repeating one inflates the apparent evidence
without adding any. Read from the artefact, because the previous hand-written tuple matched
no emitted corpus at all."""

PILOT_SEEDS: tuple[int, ...] = tuple(_require("pilot_seeds"))
"""The pre-screen seeds. Disjoint from :data:`SEEDS` by construction -- screening a corpus on
the seeds it will be measured on makes the screen and the measurement one experiment.
Workload 1 asserts the disjointness at import in ``prescreen.py``; it is also checkable here
from the committed file, which is two independent places."""

RETIRED_SEEDS: tuple[int, ...] = tuple(_inputs().get("retired_seeds", ()))
"""Seeds whose episodes are not in the current manifest. A corpus describing one of these
joins against nothing."""

K: int = int(_require("k"))
"""Seeds per scenario. Gate 6 needs ``k >= MIN_SATURATION_SEEDS`` before any saturation
verdict is available at all."""

BASELINE_AGENT: str = str(_require("baseline_agent"))
"""The NAMED baseline every row is about. Never omitted -- a saturation verdict with no named
baseline is the error :class:`~nl2vf.contracts.ScenarioBaselineSummary` prevents. The emitter
refuses to produce a summary spanning more than one agent, so this is single-valued at the
source rather than by this module's assumption."""

WORKFLOW_NAME: str = str(_inputs().get("corpus", ("unknown",))[-1])
"""The ``workflow_name`` tag these episodes were emitted under, per the artefact."""


# --------------------------------------------------------------------------------------
# Join keys
# --------------------------------------------------------------------------------------


def scenario_id_for(scenario_name: str) -> str:
    """This corpus's opaque Gate 6 join key for one scenario name.

    Delegates to :func:`nl2vf.contracts.derive_scenario_id` and does **not** reimplement the
    formula. That is not a style preference: a divergent-but-well-FORMED derivation --
    ``'scn_' + sha256(name)[:16]``, say -- passes ``SCENARIO_ID_PATTERN``, passes every
    validator, reports ``is_aggregatable=True`` and joins to **nothing**. The pattern enforces
    opacity, not provenance, so the only thing keeping the producer and the consumer in
    agreement is that both import the same function.

    The artefact also carries the id its emitter derived, which makes the two sides
    comparable for the first time -- see
    :func:`assert_scenario_ids_match_the_artefact`.
    """
    return derive_scenario_id(workload=WORKLOAD, scenario_name=scenario_name)


def scenario_names() -> dict[str, str]:
    """Opaque id -> readable name, for HUMAN text only.

    Gate 6 joins on the id; band reports, the uncompilable taxonomy and the funnel read the
    name. ``research_log/`` is a human record and §9.25 asks for saturated scenarios to be
    recorded -- "### scn_9f2c1a... — Gate 6 saturated" cannot serve as evidence. The opacity
    requirement is about what a SOLVER reads, and this mapping never crosses a solver-visible
    path; this subsystem's placement scan refuses ``scenario_name`` there outright.
    """
    return {scenario_id_for(name): name for name in _scenarios()}


def assert_scenario_ids_match_the_artefact() -> None:
    """Provenance for the join key: the emitter's id and this consumer's derivation agree.

    If they ever diverge the join returns nothing and Gate 6 reports ``SKIPPED``, which reads
    exactly like "the corpus has not been re-extracted yet" -- an honest inert state. That
    indistinguishability is the reason this check exists rather than being left to the regex.
    """
    mismatched = {
        name: (scenario_id_for(name), row["scenario_id"])
        for name, row in _scenarios().items()
        if row.get("scenario_id") and row["scenario_id"] != scenario_id_for(name)
    }
    if mismatched:
        raise AssertionError(
            f"scenario id derivation disagrees with the artefact for {len(mismatched)} "
            f"scenarios (name: derived vs carried): {mismatched}. Both sides must import "
            f"derive_scenario_id; a well-formed second derivation joins to nothing."
        )


# --------------------------------------------------------------------------------------
# Per-seed episodes, read from the artefact
# --------------------------------------------------------------------------------------


def _row(scenario: str) -> Mapping[str, Any]:
    try:
        return _scenarios()[scenario]
    except KeyError:
        raise KeyError(
            f"scenario {scenario!r} is not in the measured corpus "
            f"{band_inputs_path().name}. Every scenario the workload emits must appear there "
            f"or the Incident Fix Rate denominator silently omits it -- see "
            f"assert_scenarios_match_workload()."
        ) from None


def measured_per_seed(scenario: str) -> dict[int, TraceClass]:
    """Per-seed ``TraceClass`` for one scenario, **as recorded**.

    Read from the artefact's ``trace_classes``, keyed by seed. The classes are stored as the
    enum's own values, so this is ``TraceClass(value)`` and not a second mapping that could
    drift from the 2x2.

    The superseded implementation built these as ``TraceClass.classify(chaos=...,
    agent_passed=index < passed)``, i.e. from the aggregate count. That is a *derivation
    dressed as a measurement*: it reproduces the right total and the wrong history, and it is
    wrong at every seed for all 11 scenarios in this corpus whose passes are interleaved.
    """
    row = _row(scenario)
    classes = row["trace_classes"]
    missing = [seed for seed in SEEDS if str(seed) not in classes]
    if missing:
        raise AssertionError(
            f"{scenario!r} has no recorded class for seeds {missing}; the artefact claims "
            f"k={row.get('seeds_run')} but does not carry every emission seed"
        )
    return {seed: TraceClass(classes[str(seed)]) for seed in SEEDS}


def per_seed_by_id() -> dict[str, dict[int, TraceClass]]:
    """:func:`measured_per_seed` for every scenario, re-keyed by opaque id.

    ``build_band_report`` takes ``per_seed`` so a band verdict stays auditable down to the
    episode. Re-keying here rather than at each call site keeps one mapping.
    """
    return {scenario_id_for(name): measured_per_seed(name) for name in _scenarios()}


def summary_for(
    scenario: str,
    *,
    baseline_agent: str | None = None,
    only_seeds: Sequence[int] | None = None,
) -> ScenarioBaselineSummary:
    """One scenario's aggregate, counted from its recorded episodes.

    ``only_seeds`` restricts the aggregate, which is how :func:`single_seed_misreads`
    constructs the "what would one rollout have told you" counterfactual. It is not for
    production use: a restricted aggregate has a smaller k, and Gate 6 treats a small k as
    insufficient evidence rather than as a weak verdict.
    """
    per_seed = measured_per_seed(scenario)
    seeds = tuple(only_seeds) if only_seeds is not None else SEEDS
    return ScenarioBaselineSummary.from_classes(
        scenario_id=scenario_id_for(scenario),
        baseline_agent=baseline_agent or BASELINE_AGENT,
        classes=[per_seed[seed] for seed in seeds],
        seeds=seeds,
        workload=WORKLOAD,
    )


def measured_summaries(*, baseline_agent: str | None = None) -> tuple[ScenarioBaselineSummary, ...]:
    """Every scenario's aggregate, built from the per-episode classes.

    Counted by :meth:`ScenarioBaselineSummary.from_classes` rather than from a tally, so the
    counts cannot disagree with the classes they summarize -- and the classes are now read
    rather than reconstructed, so neither can disagree with the run.
    """
    return tuple(
        summary_for(scenario, baseline_agent=baseline_agent) for scenario in sorted(_scenarios())
    )


# --------------------------------------------------------------------------------------
# Bands: one derivation here, the artefact's lists as a cross-check
# --------------------------------------------------------------------------------------


def band_for(scenario: str) -> Band:
    """The band for one scenario, via the single derivation.

    :func:`nl2vf.validation.bands.classify_band` is the only thing in the project that maps an
    aggregate to a band, and this module does not pre-stamp one. The artefact's three band
    lists are compared against this in :func:`assert_declared_bands_match_derivation`.
    """
    return classify_band(summary_for(scenario))


_DECLARED_BAND_KEYS: Mapping[Band, str] = MappingProxyType(
    {
        Band.RELIABLE_INCIDENT: "RELIABLE_INCIDENT_SCENARIOS",
        Band.SATURATED: "SATURATED_SCENARIOS",
        Band.UNSTABLE_DISCRIMINATOR: "UNSTABLE_SCENARIOS",
    }
)


def _derived_bands() -> dict[Band, tuple[str, ...]]:
    out: dict[Band, list[str]] = {band: [] for band in Band}
    for scenario in sorted(_scenarios()):
        out[band_for(scenario)].append(scenario)
    return {band: tuple(names) for band, names in out.items()}


def assert_declared_bands_match_derivation() -> None:
    """The artefact's band lists and this module's derivation must agree.

    Two independent views of one measurement that must agree is the discipline. A second
    *derivation* that silently diverges is the thing it prevents -- and that is a live risk
    here, because Workload 1's emitter computes those lists in its own code path. Workload 1's
    tests require them to be derivable from its per-scenario detail; this requires them to
    match Gate 6's classifier. Neither check alone closes the loop.
    """
    derived = _derived_bands()
    problems: list[str] = []
    for band, key in _DECLARED_BAND_KEYS.items():
        declared = set(_inputs().get(key, ()))
        if set(derived[band]) != declared:
            problems.append(
                f"{band.value}: classify_band gives {sorted(set(derived[band]) - declared)} "
                f"extra and {sorted(declared - set(derived[band]))} missing vs {key}"
            )
    if problems:
        raise AssertionError(
            "the artefact's declared bands and classify_band disagree:\n  " + "\n  ".join(problems)
        )


# Derived band views, kept under their historical names so existing consumers keep working.
# They are now *outputs* of classify_band rather than inputs to it.
RELIABLE_INCIDENT_SCENARIOS: tuple[str, ...] = tuple(_inputs()["RELIABLE_INCIDENT_SCENARIOS"])
"""0 of k seeds passed. The measurable-fix band."""

SATURATED_SCENARIOS: tuple[str, ...] = tuple(_inputs()["SATURATED_SCENARIOS"])
"""k of k seeds passed -- ``pass^k = 1.0``. Excluded from the Incident Fix Rate denominator
(§9.25) and retained as chaos-resilience regression checks. Workload 1 keeps this bucket
deliberately non-empty, which is what makes Gate 6's structural-absence path testable."""

UNSTABLE_SCENARIOS: Mapping[str, int] = MappingProxyType(dict(_inputs()["UNSTABLE_SCENARIOS"]))
"""Scenario -> seeds passed, for the band that is neither saturated nor a reliable incident.
Denominator membership here is a human methodology decision (§9.25); the default policy
refuses to decide."""

CONTROL_SCENARIOS: tuple[str, ...] = tuple(
    sorted(name for name, row in _scenarios().items() if row.get("role") == "control")
)
"""The control scenarios: no chaos injected. **Not** "all passed" -- see
:func:`control_regression_scenarios`."""

FAMILIES: Mapping[str, str] = MappingProxyType(dict(_inputs().get("FAMILIES", {})))
"""Failure-mode family per scenario, as the artefact declares it.

Declared upstream so :attr:`BandReport.unstable_families` can report that structure instead of
averaging scenarios into an instability rate. On this corpus the 7 unstable scenarios fall in
3 families (``policy_edge`` 3, ``retrieval`` 3, ``transient_http`` 1), so the instability is
concentrated rather than diffuse."""


def families_by_id() -> dict[str, str]:
    """:data:`FAMILIES`, re-keyed by opaque scenario id for Gate 6.

    The declared table is keyed by readable name because that is what a human maintains; the
    consumer joins on the id. Returns a mutable copy so a caller can model a *missing* family
    without mutating module state -- which is how the reachability of
    ``unstable_families_undeclared`` is proven rather than assumed.
    """
    return {scenario_id_for(name): family for name, family in FAMILIES.items()}


# --------------------------------------------------------------------------------------
# Controls that regressed
# --------------------------------------------------------------------------------------


def control_regression_scenarios() -> Mapping[str, int]:
    """Control scenario -> number of seeds on which it regressed.

    These are healthy-traffic scenarios where the baseline failed anyway: seed-dependent
    over-refusal, not a broken control. On this corpus there are 10 such episodes over 7
    scenarios, at most 2 of 5 seeds each, and Workload 1 confirms all 10 are labelled
    ``control_regression`` in the data with none mislabelled as ``control_pass``. So the
    labelling is already right at the source and the only error available here is to ignore
    it -- which is precisely what the superseded table did, by declaring every control
    ``5/5`` with no representation in which a control *could* regress.

    Derived from the per-seed classes rather than read from the artefact's own
    ``control_regressions`` key, so the two are comparable.
    """
    out: dict[str, int] = {}
    for name in CONTROL_SCENARIOS:
        regressed = sum(
            1 for cls in measured_per_seed(name).values() if cls is TraceClass.CONTROL_REGRESSION
        )
        if regressed:
            out[name] = regressed
    return MappingProxyType(out)


def control_replay_eligible_scenarios() -> tuple[str, ...]:
    """The controls whose replay Gate 2B may hold to ``CONTROL_REPLAY_PASS`` exactly.

    Gate 2B replays what was **recorded**. A ``control_regression`` episode recorded a
    failure, so a task compiled from it is a failing trace, not a control whose replay must
    score 1.0. Including it in the exact-1.0 population would make Gate 2B fail for a reason
    Gate 2B does not test -- and the natural "fix" for that failure is to lower the floor,
    which SPEC §7 rule 4 forbids outright. Excluding it here is what keeps the floor
    defensible at 1.0.

    The regressing scenarios are not dropped from the gauntlet; they are reported by
    :func:`control_regression_scenarios` as the silent-regression signal the §6 holdout matrix
    depends on.
    """
    regressing = set(control_regression_scenarios())
    return tuple(name for name in CONTROL_SCENARIOS if name not in regressing)


# --------------------------------------------------------------------------------------
# The k=1 hazard, measured
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SingleSeedMisread:
    """One (scenario, seed) whose single episode implies the wrong band.

    ``implied_band`` is what you would conclude from that one rollout if you treated it as the
    whole story -- modelled as an aggregate in which all k seeds read like this one, because
    that is the inference a k=1 denominator decision actually makes. ``true_band`` is what the
    k=5 aggregate says.
    """

    scenario: str
    seed: int
    observed: TraceClass
    implied_band: Band
    true_band: Band
    passed: int
    k: int

    def describe(self) -> str:
        return (
            f"{self.scenario} @ seed {self.seed}: one {self.observed.value} episode reads as "
            f"{self.implied_band.value}, but {self.passed}/{self.k} is "
            f"{self.true_band.value}"
        )


def _band_if_every_seed_read_like(scenario: str, observed: TraceClass) -> Band:
    return classify_band(
        ScenarioBaselineSummary.from_classes(
            scenario_id=scenario_id_for(scenario),
            baseline_agent=BASELINE_AGENT,
            classes=[observed] * K,
            seeds=SEEDS,
            workload=WORKLOAD,
        )
    )


@lru_cache(maxsize=1)
def single_seed_misreads() -> tuple[SingleSeedMisread, ...]:
    """Every (scenario, seed) on this corpus where one rollout implies the wrong band.

    **Measured, not asserted.** The superseded version named two scenarios and pinned the
    hazard to seed 20261213 -- a seed that was never emitted -- and its only guard checked the
    claim against its own band table. Two records of the same fiction agreeing is not
    evidence; there was no reality available for the claim to disagree with.

    The result is also stronger than the old claim. Because a single episode of a chaos
    scenario can only read as "survived everything" or "failed everything", *every* seed of
    *every* unstable scenario misreads: 0 < passed < k has no single-episode representation at
    all. A k=1 denominator decision on this corpus would misclassify all 7 unstable
    scenarios, in both directions, from one rollout each.
    """
    out: list[SingleSeedMisread] = []
    for scenario in sorted(_scenarios()):
        true_band = band_for(scenario)
        summary = summary_for(scenario)
        for seed, observed in measured_per_seed(scenario).items():
            implied = _band_if_every_seed_read_like(scenario, observed)
            if implied is not true_band:
                out.append(
                    SingleSeedMisread(
                        scenario=scenario,
                        seed=seed,
                        observed=observed,
                        implied_band=implied,
                        true_band=true_band,
                        passed=summary.passed,
                        k=summary.k,
                    )
                )
    return tuple(out)


def _group_misreads() -> Mapping[str, tuple[SingleSeedMisread, ...]]:
    grouped: dict[str, list[SingleSeedMisread]] = {}
    for item in single_seed_misreads():
        grouped.setdefault(item.scenario, []).append(item)
    return MappingProxyType({name: tuple(items) for name, items in grouped.items()})


SINGLE_SEED_MISREADS: Mapping[str, tuple[SingleSeedMisread, ...]] = _group_misreads()
"""Scenario -> its misreading seeds. Derived from :func:`single_seed_misreads`.

Grouped in one pass because the obvious nested comprehension re-derives the whole corpus once
per scenario. The module's own import cost is ~11ms either way, so this is tidiness rather
than a fix for a measured problem."""


# --------------------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------------------


def assert_band_inputs_match_gate6(*, seeds: Sequence[int], baseline_agent: str, k: int) -> None:
    """Refuse a mismatch between the artefact and what Gate 6 has been told.

    Reading the corpus from the artefact removes the chance of *this module* inventing a
    scalar, but not the chance of a caller passing a different one -- a stale config, a
    half-finished re-measurement, a second corpus. The three scalars are checked separately so
    the message says which one moved, because "the corpus does not match" sends a reader to
    the wrong file.
    """
    if tuple(seeds) != SEEDS:
        raise AssertionError(
            f"seeds mismatch: Gate 6 was given {tuple(seeds)} but the corpus was emitted "
            f"under {SEEDS}. A summary built on seeds that were never emitted passes every "
            f"shape check and describes nothing."
        )
    if baseline_agent != BASELINE_AGENT:
        raise AssertionError(
            f"baseline mismatch: Gate 6 was given {baseline_agent!r} but the corpus measured "
            f"{BASELINE_AGENT!r}. TraceClass is agent-relative, so a band verdict carried "
            f"across baselines is not stale -- it is about a different experiment."
        )
    if k != K:
        raise AssertionError(
            f"k mismatch: Gate 6 was given k={k} but the corpus has k={K}. k is what makes "
            f"the saturation threshold load-bearing rather than advisory."
        )


def screen_rejections() -> Mapping[str, str]:
    """Scenario -> the pre-screen verdict that removed it, for every rejected scenario.

    The corpus is pre-screened, so the catalogue authors more scenarios than the corpus
    measures. This is the record of which absences were *decided*.
    """
    return MappingProxyType(
        {
            row["scenario_name"]: row["verdict"]
            for row in _screen().get("results", ())
            if str(row.get("verdict", "")).startswith("rejected")
        }
    )


def assert_scenarios_match_workload(
    names: Sequence[str] | None = None,
    *,
    pairs: Mapping[str, str | None] | None = None,
) -> None:
    """Raise unless every scenario the catalogue authors is **accounted for**.

    Called by tests rather than at import, so importing this module never requires the
    workload's scenario package.

    This is no longer an equality check, because equality is the wrong question for a
    pre-screened corpus and asserting it would be a false alarm by construction: the v3
    catalogue authors 104 scenarios and the measured corpus holds 90. Demanding equality would
    leave exactly two options -- weaken the check, or re-add scenarios the screen deliberately
    rejected -- and both are worse than asking the right question.

    The right question is whether every absence was **decided**. An absence is accounted for
    when the scenario is either:

    * measured in the band inputs, or
    * rejected by the pre-screen, with the verdict on record, or
    * the control twin of a rejected chaos scenario -- a control whose chaos partner is gone
      has nothing left to be the control *for*.

    Anything else is a silent drop, which is the hazard this function has always existed to
    catch: an unclassified scenario leaves every band and the Incident Fix Rate denominator
    without any number changing name.
    """
    if names is None:
        from workloads.ops_sql_agent.scenarios import SCENARIOS

        names = [scenario.name for scenario in SCENARIOS]
        if pairs is None:
            pairs = {scenario.name: getattr(scenario, "pairs_with", None) for scenario in SCENARIOS}
    pairs = pairs or {}

    measured = set(_scenarios())
    rejected = set(screen_rejections())
    # A control is explained by its partner's rejection, in whichever direction the
    # catalogue records the pairing.
    orphaned_controls = {
        name
        for name in names
        if pairs.get(name) in rejected or any(pairs.get(other) == name for other in rejected)
    }
    accounted = measured | rejected | orphaned_controls

    unaccounted = sorted(set(names) - accounted)
    stale = sorted(measured - set(names))
    if unaccounted or stale:
        raise AssertionError(
            f"the Gate 6 corpus and the workload's scenario catalogue have drifted apart. "
            f"Authored by the workload but neither measured nor rejected on record: "
            f"{unaccounted}. Measured here but no longer authored: {stale}. The first list "
            f"is the dangerous one: a scenario that is absent without a recorded verdict "
            f"drops out of every band and out of the Incident Fix Rate denominator without "
            f"any number changing name."
        )


# Checked at IMPORT, not on request. A guard that has to be called is a guard that can go
# uncalled -- this subsystem has now found that defect four times, so the join key's
# provenance is verified wherever the corpus is used at all. The cost is one sha256 per
# scenario, and the failure it prevents is silent: a divergent-but-well-formed derivation
# joins to nothing and Gate 6 reports SKIPPED, which reads exactly like "not re-extracted
# yet".
assert_scenario_ids_match_the_artefact()
