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
    "EMISSION_SEEDS",
    "EMITTED_SCENARIOS",
    "UNSTABLE_SCENARIOS",
    "WORKFLOW_NAME",
    "WORKLOAD",
    "NotEmitted",
    "NotEmittedError",
    "SingleSeedMisread",
    "assert_band_inputs_match_gate6",
    "assert_declared_bands_match_derivation",
    "assert_scenario_ids_match_the_artefact",
    "assert_scenarios_match_workload",
    "band_for",
    "band_inputs_path",
    "control_regression_scenarios",
    "not_emitted_scenarios",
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


@lru_cache(maxsize=1)
def _inputs() -> Mapping[str, Any]:
    """The parsed artefact. Cached because it is immutable committed data."""
    return json.loads(band_inputs_path().read_text(encoding="utf-8"))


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


EMISSION_SEEDS: tuple[int, ...] = tuple(_require("emission_seeds"))
"""The distinct world/chaos seeds the corpus was **actually emitted under**.

Named for its provenance rather than called ``SEEDS``, and that is the point rather than
pedantry. The superseded module exposed a bare ``SEEDS`` whose value matched no corpus ever
emitted; a reader had no reason to ask *which* seeds, because the name did not raise the
question. The fourth instance of this subsystem's recurring defect was a FUNCTION whose name
asserted provenance its body did not have (``measured_per_seed``, which reconstructed classes
by index), so names here state where a value came from.

Distinct because k counts distinct seeds: repeating one inflates the apparent evidence
without adding any."""

PILOT_SEEDS: tuple[int, ...] = tuple(_require("pilot_seeds"))
"""The pre-screen seeds. Disjoint from :data:`EMISSION_SEEDS` by construction -- screening
a corpus on the seeds it will be measured on makes the screen and the measurement one
experiment.
Workload 1 asserts the disjointness at import in ``prescreen.py``; it is also checkable here
from the committed file, which is two independent places."""

EMITTED_SCENARIOS: tuple[str, ...] = tuple(
    sorted(name for name, row in _scenarios().items() if row.get("emitted"))
)
"""The scenarios that produced episodes, and therefore the only ones Gate 6 can band.

The artefact describes the whole **catalogue**; this is the subset with evidence. The
distinction is load-bearing rather than tidy: a non-emitted row carries ``seeds_passed: 0``
alongside ``seeds_run: 0``, and ``seeds_passed == 0`` is exactly the RELIABLE_INCIDENT
criterion. Iterating the catalogue instead of this tuple would silently report 14
measurable-fix incidents that were never measured."""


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


class NotEmittedError(LookupError):
    """Asked for episode evidence from a scenario that produced no episodes.

    Raised rather than returning an empty mapping, because an empty result is the dangerous
    answer here. A non-emitted row carries ``seeds_passed: 0`` **and** ``seeds_run: 0``, and
    ``seeds_passed == 0`` is precisely the RELIABLE_INCIDENT criterion -- so a consumer that
    reads the first field without the second turns 14 scenarios with NO EVIDENCE into 14
    measurable-fix incidents and grows the Incident Fix Rate denominator by 14 without any
    number changing name.

    Zero-because-nothing-ran and zero-because-everything-failed are different facts. This
    exception is how the corpus refuses to let them read alike.
    """


@dataclass(frozen=True)
class NotEmitted:
    """Why a catalogue scenario has no episodes. Absence with a reason attached.

    "Do not band it, but do not treat it as missing either": a scenario the pre-screen
    rejected is accounted for, and a scenario that simply vanished is a defect. Only a
    recorded verdict tells the two apart.
    """

    scenario: str
    role: str
    verdict: str | None
    """The pre-screen verdict, when this scenario was itself screened."""

    twin_of: str | None
    """The rejected chaos scenario this is the control for, when that is the reason.

    A control whose chaos partner is gone has nothing left to be the control *for*, so it is
    not emitted either. Read from the artefact's ``pairs_with`` rather than inferred from the
    name.
    """

    def describe(self) -> str:
        if self.verdict:
            return f"{self.scenario}: not emitted -- pre-screen verdict {self.verdict}"
        return (
            f"{self.scenario}: not emitted -- control twin of {self.twin_of}, which the "
            f"pre-screen rejected"
        )


def _row(scenario: str) -> Mapping[str, Any]:
    try:
        return _scenarios()[scenario]
    except KeyError:
        raise KeyError(
            f"scenario {scenario!r} is not described in {band_inputs_path().name}. The "
            f"artefact covers the whole catalogue, so an absent name means the catalogue and "
            f"the corpus have drifted -- see assert_scenarios_match_workload()."
        ) from None


def _emitted_row(scenario: str) -> Mapping[str, Any]:
    """The row for a scenario that produced episodes, refusing one that did not."""
    row = _row(scenario)
    if not row.get("emitted"):
        reason = not_emitted_scenarios().get(scenario)
        raise NotEmittedError(
            f"{scenario!r} was never emitted, so it has no per-seed evidence to read. "
            f"{reason.describe() if reason else 'No verdict is on record'}. Its "
            f"seeds_passed=0 is 'nothing ran', NOT 'the baseline failed all five' -- banding "
            f"it would report a measurable-fix incident that was never measured."
        )
    return row


def measured_per_seed(scenario: str) -> dict[int, TraceClass]:
    """Per-seed ``TraceClass`` for one scenario, **as recorded**.

    Read from the artefact's ``trace_classes``, keyed by seed. The classes are stored as the
    enum's own values, so this is ``TraceClass(value)`` and not a second mapping that could
    drift from the 2x2.

    The superseded implementation built these as ``TraceClass.classify(chaos=...,
    agent_passed=index < passed)``, i.e. from the aggregate count -- "the first N seeds
    passed". That is a *derivation dressed as a measurement*, and the function's NAME was
    part of the defect: a reader calling ``measured_per_seed`` has no reason to check whether
    anything was measured, and its docstring actively reassured them that "for every other
    scenario all five seeds agree, so the assignment is unambiguous". That was true of the
    corpus it was written against and false of the corpus it would be used on. Because
    ``pass^k`` is invariant to the mis-attribution, nothing looked broken while every
    seed-specific claim pointed at a seed that did not produce it -- wrong seeds for 11 of
    the 45 emitted scenarios.

    Raises :class:`NotEmittedError` for a scenario that produced no episodes, rather than
    returning an empty mapping.
    """
    row = _emitted_row(scenario)
    classes = row["trace_classes"]
    missing = [seed for seed in EMISSION_SEEDS if str(seed) not in classes]
    if missing:
        raise AssertionError(
            f"{scenario!r} is marked emitted but carries no recorded class for seeds "
            f"{missing}; the artefact claims seeds_run={row.get('seeds_run')}"
        )
    return {seed: TraceClass(classes[str(seed)]) for seed in EMISSION_SEEDS}


def per_seed_by_id() -> dict[str, dict[int, TraceClass]]:
    """:func:`measured_per_seed` for every scenario, re-keyed by opaque id.

    ``build_band_report`` takes ``per_seed`` so a band verdict stays auditable down to the
    episode. Re-keying here rather than at each call site keeps one mapping.
    """
    return {scenario_id_for(name): measured_per_seed(name) for name in EMITTED_SCENARIOS}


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
    seeds = tuple(only_seeds) if only_seeds is not None else EMISSION_SEEDS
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
        summary_for(scenario, baseline_agent=baseline_agent) for scenario in EMITTED_SCENARIOS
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
    for scenario in EMITTED_SCENARIOS:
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
    name for name in EMITTED_SCENARIOS if _scenarios()[name].get("role") == "control"
)
"""The **emitted** control scenarios: no chaos injected, and episodes on record.

Emitted only, because a control whose chaos twin the pre-screen rejected produced no
episodes either -- there is nothing to replay and nothing to retain. **Not** "all passed":
see :func:`control_regression_scenarios`."""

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
            seeds=EMISSION_SEEDS,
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
    for scenario in EMITTED_SCENARIOS:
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


# :data:`SINGLE_SEED_MISREADS` is deliberately GONE, along with the index reconstruction it
# depended on. It was a claim about seed 20261213 -- in the retired v2 block and absent from
# v3 entirely -- keyed off a seed tuple that matched no corpus ever emitted, and its only
# guard compared it against this module's own band table. Two records of the same fiction
# agreeing is not evidence. :func:`single_seed_misreads` replaces it by MEASURING the hazard
# from the recorded episodes, and is a function rather than a constant so there is no cached
# value whose provenance a reader has to reconstruct.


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
    if tuple(seeds) != EMISSION_SEEDS:
        raise AssertionError(
            f"seeds mismatch: Gate 6 was given {tuple(seeds)} but the corpus was emitted "
            f"under {EMISSION_SEEDS}. A summary built on seeds never emitted passes every "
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

    Read from the band-inputs artefact's own ``screen_verdict``, which now covers the whole
    catalogue. The previous version parsed a second committed file, the screen funnel; one
    artefact that describes every scenario is strictly better than two that have to agree.

    These verdicts are measured on the **pilot** seeds and are NOT the same judgement as
    Gate 6's saturated band, which is measured on the emission seeds. On this corpus the two
    sets are disjoint -- see :func:`assert_screen_and_band_are_distinct`.
    """
    return MappingProxyType(
        {
            name: row["screen_verdict"]
            for name, row in _scenarios().items()
            if str(row.get("screen_verdict") or "").startswith("rejected")
        }
    )


@lru_cache(maxsize=1)
def not_emitted_scenarios() -> Mapping[str, NotEmitted]:
    """Catalogue scenario -> why it has no episodes, for every scenario that has none.

    Absence with a reason attached. Every entry is either a scenario the pre-screen rejected
    on record, or the control twin of one -- read from the artefact's ``screen_verdict`` and
    ``pairs_with`` rather than inferred. An earlier version of this module reconstructed the
    same facts from the screen funnel plus the catalogue's pairing, which worked but put a
    second derivation of "why is this scenario absent" in the consumer; the artefact now
    states it, so the consumer reads.
    """
    out: dict[str, NotEmitted] = {}
    for name in sorted(_scenarios()):
        row = _scenarios()[name]
        if row.get("emitted"):
            continue
        verdict = row.get("screen_verdict")
        twin = row.get("pairs_with")
        twin_rejected = (
            twin
            if verdict is None
            and twin
            and str(_scenarios().get(twin, {}).get("screen_verdict") or "").startswith("rejected")
            else None
        )
        out[name] = NotEmitted(
            scenario=name, role=row.get("role", ""), verdict=verdict, twin_of=twin_rejected
        )
    return MappingProxyType(out)


def assert_screen_and_band_are_distinct() -> None:
    """The pre-screen's saturation rejections and Gate 6's saturated band must not be fused.

    They are the same question asked at different seeds, and on this corpus they disagree
    completely: the screen rejected 7 chaos scenarios as saturated on 3 pilot seeds, a
    different 5 saturate on the 5 emission seeds, and the overlap is zero. Conflating them
    would put pilot-seed rejections -- which produced no episodes at all -- into the
    regression class that is retained as chaos-resilience checks, and into the funnel.
    """
    overlap = sorted(set(screen_rejections()) & set(SATURATED_SCENARIOS))
    if overlap:
        raise AssertionError(
            f"{overlap} are both pre-screen saturation rejections and members of Gate 6's "
            f"saturated band. A pilot-seed rejection produced no episodes, so it cannot also "
            f"be an emission-seed saturation verdict; one of the two readings is wrong."
        )


def assert_scenarios_match_workload(names: Sequence[str] | None = None) -> None:
    """Raise unless the artefact describes exactly the scenarios the catalogue authors.

    Called by tests rather than at import, so importing this module never requires the
    workload's scenario package.

    This is plain equality again, and that is an improvement rather than a relaxation. The
    artefact used to describe only the 90 EMITTED scenarios while this check validated
    against the 104-scenario CATALOGUE, so I accounted for the 14 absences by reading the
    screen funnel and following the catalogue's ``pairs_with`` -- a second derivation of
    "why is this absent", living in the consumer, which is the shape this subsystem keeps
    getting wrong. The artefact now covers the catalogue and marks each row ``emitted``, so
    the question splits cleanly: this function asks whether the two sets of NAMES agree, and
    :data:`EMITTED_SCENARIOS` answers which of them have evidence.

    A scenario the catalogue authors but the artefact omits would drop out of every band and
    out of the Incident Fix Rate denominator without any number changing name.
    """
    if names is None:
        from workloads.ops_sql_agent.scenarios import SCENARIOS

        names = [scenario.name for scenario in SCENARIOS]
    described = set(_scenarios())
    authored = set(names)
    undescribed = sorted(authored - described)
    stale = sorted(described - authored)
    if undescribed or stale:
        raise AssertionError(
            f"the Gate 6 corpus and the workload's scenario catalogue have drifted apart. "
            f"Authored by the workload but not described in the artefact: {undescribed}. "
            f"Described but no longer authored: {stale}. The first list is the dangerous "
            f"one: a scenario absent from the artefact entirely has neither evidence nor a "
            f"recorded reason, so it leaves every band and the Incident Fix Rate denominator "
            f"without any number changing name."
        )


# Checked at IMPORT, not on request. A guard that has to be called is a guard that can go
# uncalled -- this subsystem has now found that defect four times, so the join key's
# provenance is verified wherever the corpus is used at all. The cost is one sha256 per
# scenario, and the failure it prevents is silent: a divergent-but-well-formed derivation
# joins to nothing and Gate 6 reports SKIPPED, which reads exactly like "not re-extracted
# yet".
assert_scenario_ids_match_the_artefact()
