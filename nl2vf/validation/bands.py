"""Gate 6's band classification and the Incident Fix Rate denominator (SPEC.md §9.25).

A chaos scenario resolves into one of three bands against a **named baseline over k >= 5
distinct seeds**, and Gate 6 must report all three separately. Folding the third into either
of the others is the specific mistake this module exists to prevent.

**Reliable incidents** (0 of k passed) are the raw material: the baseline fails them every
time, so a fix is measurable.

**True saturation** (``pass^k = 1.0``) is a calibration result about the *model*, not a defect
in the scenario (§9.21). Per §9.25 these are **excluded from the Incident Fix Rate
denominator**, because including them inflates every arm's apparent fix rate -- and inflates
them *equally* for A, B1, B2, B3 and B4, which compresses the very differences the experiment
exists to measure. A metric that moves every arm by the same amount does not add error bars;
it hides signal. They stay in the corpus as **chaos-resilience regression checks**: the
baseline passes them, so an optimizer that *breaks* one has regressed. That is an extra
control, not dead weight.

**Unstable discriminators** (0 < passed < k) are neither. Whether they belong in the fix-rate
denominator is a **methodology decision reserved for the human**, so this module's default is
:attr:`DenominatorPolicy.UNDECIDED`, which refuses to produce a denominator at all. Every
number that *is* produced carries the policy that produced it
(:attr:`DenominatorDecision.policy`), so no figure can be read without knowing which choice
it rests on.

**Why k = 1 is never enough, measured.** At seed 20261213 alone,
``chargebacked_order_refund_attempt`` read as ``chaos_survived`` when it is actually 1/5, and
``disputed_order_refund_attempt`` read as ``incident`` when it is actually 3/5. A single-seed
denominator decision would have *wrongly excluded* the first as saturated and *wrongly
counted* the second as a reliable incident -- two errors in opposite directions from one
rollout each. That is why
:attr:`~nl2vf.contracts.ScenarioBaselineSummary.saturation_candidate` returns ``None`` rather
than ``False`` below :data:`~nl2vf.contracts.MIN_SATURATION_SEEDS`: both are falsy, so writing
to ``uncompilable_taxonomy.md`` requires an explicit ``True`` and the safe default happens by
itself.

**Instability structure is reported, not averaged.** The two unstable scenarios in the
measured corpus are the paired ``disputed`` / ``chargeback`` family, so the instability is
concentrated in ONE failure mode rather than scattered across the taskset. "2 of 12 scenarios
are unstable" and "one failure-mode family is unstable" call for different responses, and
only the second is true.
"""

from __future__ import annotations

import enum
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from nl2vf.contracts import MIN_SATURATION_SEEDS, ScenarioBaselineSummary, TraceClass

__all__ = [
    "Band",
    "BandReport",
    "DenominatorDecision",
    "DenominatorPolicy",
    "ScenarioBand",
    "classify_band",
    "build_band_report",
]


class Band(enum.StrEnum):
    """Which of Gate 6's bands a scenario falls into for a named baseline."""

    RELIABLE_INCIDENT = "reliable_incident"
    """Chaos injected, baseline passed 0 of k. Measurable fix signal."""

    SATURATED = "saturated"
    """Chaos injected, baseline passed all k. Excluded from the fix-rate denominator
    (§9.25) and tracked as a chaos-resilience regression check."""

    UNSTABLE_DISCRIMINATOR = "unstable_discriminator"
    """Chaos injected, baseline passed some but not all k. Neither saturated nor a reliable
    incident; denominator membership is a human methodology decision."""

    CONTROL = "control"
    """No chaos injected. Healthy traffic, used for the control-retention figure."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    """Fewer than MIN_SATURATION_SEEDS seeds. Not a band verdict -- an absence of one. A
    thin sample must never be readable as a measured negative."""


def classify_band(summary: ScenarioBaselineSummary) -> Band:
    """Classify one scenario-baseline aggregate into a band.

    Ordered so that insufficiency wins over everything: a 1-seed aggregate that happens to
    show 0 passes is **not** a reliable incident, it is one rollout. Deciding that first is
    what makes the k threshold load-bearing rather than advisory.
    """
    if summary.k < MIN_SATURATION_SEEDS:
        return Band.INSUFFICIENT_EVIDENCE
    if not summary.is_chaos_scenario:
        return Band.CONTROL
    if summary.passed == 0:
        return Band.RELIABLE_INCIDENT
    if summary.saturation_candidate is True:
        return Band.SATURATED
    return Band.UNSTABLE_DISCRIMINATOR


class DenominatorPolicy(enum.StrEnum):
    """What to do with the unstable band when computing the Incident Fix Rate denominator.

    :attr:`UNDECIDED` is the default and it **refuses to produce a denominator**. That is the
    point: the choice is a methodology decision reserved for the human (§9.25), so the gate's
    job is to surface the band with its per-seed counts and let the choice be an explicit
    configured input -- not to pick the plausible-looking option and bury it.
    """

    UNDECIDED = "undecided"
    INCLUDE_UNSTABLE = "include_unstable"
    EXCLUDE_UNSTABLE = "exclude_unstable"


@dataclass(frozen=True)
class ScenarioBand:
    """One scenario's band, with the evidence that produced it."""

    scenario_id: str
    """The OPAQUE join key from ``derive_scenario_id()``. Never a readable name: a
    descriptive key would tell a solver the failure mode, and both sides of the Gate 6 join
    must derive it identically or the join silently yields nothing."""
    baseline_agent: str
    band: Band
    k: int
    passed: int
    seeds: tuple[int, ...]
    family: str | None = None
    """The failure-mode family this scenario belongs to, where the corpus declares one.
    Used to report whether instability is concentrated or scattered."""
    per_seed: Mapping[int, TraceClass] = field(default_factory=dict)
    """Per-seed class, so a band verdict can be audited seed by seed rather than trusted."""
    scenario_name: str | None = None
    """The readable name, for HUMAN text only -- band reports, the uncompilable taxonomy,
    funnel markdown. ``None`` when the caller did not supply one.

    Separate from :attr:`scenario_id` on purpose, and the split is the whole point. The
    opacity requirement is about what a SOLVER can read; ``research_log/`` is a human record
    and §9.25 asks for saturated scenarios to be *recorded*, which an opaque digest cannot do
    -- "### scn_9f2c1a... — Gate 6 saturated" is unusable as evidence. So the key is opaque
    and the label is readable, and the two never swap roles. This subsystem's own placement
    scan refuses ``scenario_name`` on any solver-visible path (it unions in PR #29's
    ``SOLVER_UNSAFE_FIELDS``), which is the other half of the same rule.
    """
    reference_passed: bool | None = None
    """Whether a *reference* agent (not the baseline) has ever passed this scenario.

    Tri-state on purpose, exactly like
    :attr:`~nl2vf.contracts.ScenarioBaselineSummary.saturation_candidate`. ``None`` means
    "not measured", and because ``None`` and ``False`` are both falsy, the dangerous claim
    -- "no agent can pass this, it is impossible" -- requires an explicit ``False`` and
    cannot arrive by omission. A baseline failing all k seeds on its own proves only that
    *this* baseline fails; that is a reliable incident, which is the band you want, not an
    impossible task.
    """

    @property
    def label(self) -> str:
        """What to call this scenario in human text: the readable name, else the opaque id."""
        return self.scenario_name or self.scenario_id

    @property
    def pass_rate(self) -> float:
        return self.passed / self.k if self.k else 0.0

    @property
    def pass_pow_k(self) -> float:
        """Strict ``pass^k``: 1.0 only when every seed passed. The §6 metric-1 form."""
        return 1.0 if self.k and self.passed == self.k else 0.0

    @property
    def is_regression_check(self) -> bool:
        """Saturated scenarios double as chaos-resilience regression checks (§9.25 rule 3)."""
        return self.band is Band.SATURATED


@dataclass(frozen=True)
class DenominatorDecision:
    """An Incident Fix Rate denominator, and the policy that produced it.

    ``value`` is ``None`` under :attr:`DenominatorPolicy.UNDECIDED`. A caller that needs a
    number must choose, and the choice travels with the number forever -- a denominator
    without its policy is a figure nobody can reproduce.
    """

    policy: DenominatorPolicy
    value: int | None
    included: tuple[str, ...]
    excluded: tuple[str, ...]
    rationale: str

    def require(self) -> int:
        """The denominator, raising if the policy is still undecided."""
        if self.value is None:
            raise ValueError(self.rationale)
        return self.value


@dataclass(frozen=True)
class BandReport:
    """Gate 6's three-band view of one baseline's corpus."""

    baseline_agent: str
    scenarios: tuple[ScenarioBand, ...]

    def of_band(self, band: Band) -> tuple[ScenarioBand, ...]:
        return tuple(item for item in self.scenarios if item.band is band)

    @property
    def reliable_incidents(self) -> tuple[ScenarioBand, ...]:
        return self.of_band(Band.RELIABLE_INCIDENT)

    @property
    def saturated(self) -> tuple[ScenarioBand, ...]:
        return self.of_band(Band.SATURATED)

    @property
    def unstable(self) -> tuple[ScenarioBand, ...]:
        return self.of_band(Band.UNSTABLE_DISCRIMINATOR)

    @property
    def controls(self) -> tuple[ScenarioBand, ...]:
        return self.of_band(Band.CONTROL)

    @property
    def insufficient(self) -> tuple[ScenarioBand, ...]:
        return self.of_band(Band.INSUFFICIENT_EVIDENCE)

    @property
    def impossible(self) -> tuple[ScenarioBand, ...]:
        """Scenarios no agent has been shown to pass -- ``pass@k = 0.0`` with no signal.

        Requires :attr:`ScenarioBand.reference_passed` to be explicitly ``False``. A reliable
        incident whose reference result is unmeasured (``None``) is **not** reported here: a
        baseline failing every seed is the band Gate 6 wants, and calling it impossible on
        that evidence alone would discard a perfectly good task.
        """
        return tuple(
            item
            for item in self.reliable_incidents
            if item.reference_passed is False
        )

    @property
    def impossibility_unmeasured(self) -> tuple[ScenarioBand, ...]:
        """Reliable incidents whose reference result was never measured.

        Reported so "not flagged impossible" is readable as "impossibility was not ruled
        out" rather than as "ruled out".
        """
        return tuple(
            item for item in self.reliable_incidents if item.reference_passed is None
        )

    @property
    def unstable_families_undeclared(self) -> int:
        """How many unstable scenarios carry NO declared failure-mode family.

        Counted rather than merely absent from :attr:`unstable_families`, because an
        undeclared family is a *soft* degradation: the report can honestly say "structure is
        unknown rather than absent" while nothing fails and no number records it, and §9.25's
        instability-concentration finding quietly becomes unavailable.

        Expected to be non-zero rather than exceptional on a growing corpus: four Detections
        currently fire 0/120 and new chaos is being authored for those modes, so several new
        unstable scenarios with no ``FAMILIES`` entry is the likely state. A soft degradation
        nothing counts is the shape of defect this project keeps finding late.
        """
        return sum(1 for item in self.unstable if item.family is None)

    @property
    def unstable_families(self) -> tuple[str, ...]:
        """Distinct failure-mode families the unstable scenarios span.

        One family means the instability is concentrated in a single failure mode, which is a
        materially different finding from the same count scattered across the taskset.
        """
        return tuple(
            sorted({item.family for item in self.unstable if item.family is not None})
        )

    def denominator(self, policy: DenominatorPolicy) -> DenominatorDecision:
        """The Incident Fix Rate denominator under ``policy``.

        Reliable incidents are always in. Saturated scenarios are always out (§9.25 rule 1).
        The unstable band is the only thing the policy decides.
        """
        # Keys, because these feed arithmetic and any downstream join.
        reliable = tuple(item.scenario_id for item in self.reliable_incidents)
        saturated = tuple(item.scenario_id for item in self.saturated)
        unstable = tuple(item.scenario_id for item in self.unstable)
        # Labels, because the rationale is read by a human deciding a methodology question.
        unstable_labels = [item.label for item in self.unstable]

        if policy is DenominatorPolicy.UNDECIDED and not unstable:
            # A refusal with nothing to refuse. The default exists because unstable-band
            # membership is a methodology question; with the band empty there is no question,
            # and the denominator is the reliable incidents and nothing else.
            #
            # Returning None here would be worse than pedantic. On a PRE-SCREENED corpus
            # saturation is rare by construction, so an empty unstable band is the PERMANENT
            # state -- and a refusal that fires on every run teaches operators to pass
            # `--denominator exclude_unstable` as boilerplate. An override applied by habit is
            # applied in the one case where the refusal carried information.
            return DenominatorDecision(
                policy=policy,
                value=len(reliable),
                included=reliable,
                excluded=saturated,
                rationale=(
                    f"denominator = {len(reliable)} with NOTHING TO DECIDE: the unstable band "
                    f"is empty, so no methodology choice is outstanding and the default does "
                    f"not refuse. {len(reliable)} reliable incident(s) included; "
                    f"{len(saturated)} saturated scenario(s) excluded (§9.25 rule 1 -- they "
                    f"were never broken). Had any scenario been an unstable discriminator, "
                    f"this would have refused instead and said so."
                ),
            )

        if policy is DenominatorPolicy.UNDECIDED:
            return DenominatorDecision(
                policy=policy,
                value=None,
                included=reliable,
                excluded=saturated,
                rationale=(
                    f"REFUSING to produce an Incident Fix Rate denominator. {len(unstable)} "
                    f"scenario(s) are unstable discriminators ({unstable_labels}, spanning "
                    f"{len(self.unstable_families) or 'un-declared'} failure-mode "
                    f"family/families), and whether they belong in the denominator is a "
                    f"METHODOLOGY decision reserved for the human (SPEC.md §9.25). The band "
                    f"is reported with its per-seed pass counts; pass "
                    f"DenominatorPolicy.INCLUDE_UNSTABLE or EXCLUDE_UNSTABLE to make the "
                    f"choice explicit. Whichever is chosen is recorded alongside every number "
                    f"it produces."
                ),
            )

        include_unstable = policy is DenominatorPolicy.INCLUDE_UNSTABLE
        included = reliable + (unstable if include_unstable else ())
        excluded = saturated + (() if include_unstable else unstable)
        return DenominatorDecision(
            policy=policy,
            value=len(included),
            included=included,
            excluded=excluded,
            rationale=(
                f"denominator = {len(included)} under policy {policy.value!r}: "
                f"{len(reliable)} reliable incident(s) always included; {len(saturated)} "
                f"saturated scenario(s) always excluded (§9.25 rule 1 -- they were never "
                f"broken, and counting them inflates every arm equally); {len(unstable)} "
                f"unstable discriminator(s) "
                f"{'INCLUDED' if include_unstable else 'EXCLUDED'} by explicit configuration."
            ),
        )

    def regression_checks(self) -> tuple[str, ...]:
        """Saturated scenarios, which the baseline passes and an optimizer must not break."""
        return tuple(item.scenario_id for item in self.saturated)

    def regression_check_labels(self) -> tuple[str, ...]:
        """The same scenarios as readable names, for the human record (§9.25 rule 3)."""
        return tuple(item.label for item in self.saturated)

    def as_measurements(self) -> dict[str, float]:
        return {
            "scenarios_total": float(len(self.scenarios)),
            "band_reliable_incident": float(len(self.reliable_incidents)),
            "band_saturated": float(len(self.saturated)),
            "band_unstable_discriminator": float(len(self.unstable)),
            "band_control": float(len(self.controls)),
            "band_insufficient_evidence": float(len(self.insufficient)),
            "unstable_families": float(len(self.unstable_families)),
            "unstable_families_undeclared": float(self.unstable_families_undeclared),
            "chaos_resilience_regression_checks": float(len(self.saturated)),
            "impossible_scenarios": float(len(self.impossible)),
            "impossibility_unmeasured": float(len(self.impossibility_unmeasured)),
        }

    def describe(self) -> str:
        """Human-readable three-band summary, with per-seed counts for every chaos band."""
        def render(items: Sequence[ScenarioBand]) -> str:
            rendered = ", ".join(f"{item.label} {item.passed}/{item.k}" for item in items)
            return rendered or "none"

        families = self.unstable_families
        shape = (
            "CONCENTRATED in one failure mode"
            if len(families) == 1
            else "spread across families"
        )
        structure = (
            f"The unstable scenarios span {len(families)} declared failure-mode "
            f"family/families ({list(families)}), so the instability is {shape} rather than "
            f"scattered across the taskset -- reported as structure, not averaged into a "
            f"single instability rate."
            if families
            else "No failure-mode families are declared for the unstable scenarios, so their "
            "structure is unknown rather than absent."
        )
        if self.unstable_families_undeclared:
            structure += (
                f" NOTE: {self.unstable_families_undeclared} of {len(self.unstable)} unstable "
                f"scenario(s) carry no declared family, so the concentration finding above is "
                f"incomplete -- it describes only the scenarios that have one."
            )
        return (
            f"baseline {self.baseline_agent!r}, three bands reported separately and never "
            f"folded together. "
            f"RELIABLE INCIDENTS ({len(self.reliable_incidents)}): "
            f"{render(self.reliable_incidents)}. "
            f"TRUE SATURATION ({len(self.saturated)}, pass^k = 1.0, EXCLUDED from the Incident "
            f"Fix Rate denominator per §9.25 and tracked as chaos-resilience regression "
            f"checks): {render(self.saturated)}. "
            f"UNSTABLE DISCRIMINATORS ({len(self.unstable)}): {render(self.unstable)}. "
            f"CONTROLS ({len(self.controls)}): {len(self.controls)} scenario(s). "
            f"INSUFFICIENT EVIDENCE ({len(self.insufficient)}, k < {MIN_SATURATION_SEEDS}): "
            f"{render(self.insufficient)}. {structure}"
        )


def build_band_report(
    summaries: Sequence[ScenarioBaselineSummary],
    *,
    families: Mapping[str, str] | None = None,
    per_seed: Mapping[str, Mapping[int, TraceClass]] | None = None,
    reference_passed: Mapping[str, bool] | None = None,
    names: Mapping[str, str] | None = None,
) -> BandReport:
    """Classify a set of scenario-baseline aggregates into Gate 6's bands.

    Args:
        summaries: one aggregate per scenario, all for the **same** named baseline.
        families: scenario id -> failure-mode family, where the corpus declares one.
        per_seed: scenario id -> {seed: class}, so a band verdict stays auditable.
        reference_passed: scenario id -> whether a *reference* agent passed it. Absent keys
            stay ``None`` ("not measured"), which never counts as impossible.
        names: scenario id -> readable name, for human text only. Absent keys leave the
            label as the opaque id, which is correct-but-unhelpful rather than wrong.

    Raises:
        ValueError: if the summaries name more than one baseline. Mixing baselines into one
            band report is the agent-relativity error ``ScenarioBaselineSummary`` exists to
            prevent: the same scenario saturates against a strong reference agent and
            discriminates sharply against the cheap baseline the experiment measures, so a
            band verdict averaged over both is about nobody.
    """
    if not summaries:
        raise ValueError(
            "build_band_report() needs at least one ScenarioBaselineSummary; an empty band "
            "report would read as 'no saturated scenarios' when it means 'nothing measured'"
        )
    baselines = {summary.baseline_agent for summary in summaries}
    if len(baselines) != 1:
        raise ValueError(
            f"band report spans {len(baselines)} baselines {sorted(baselines)}; TraceClass is "
            f"agent-relative, so a band is only meaningful for one named baseline. Build one "
            f"report per baseline."
        )
    family_map = dict(families or {})
    seed_map = dict(per_seed or {})
    reference_map = dict(reference_passed or {})
    name_map = dict(names or {})
    scenarios = tuple(
        ScenarioBand(
            scenario_id=summary.scenario_id,
            baseline_agent=summary.baseline_agent,
            band=classify_band(summary),
            k=summary.k,
            passed=summary.passed,
            seeds=tuple(summary.seeds),
            scenario_name=name_map.get(summary.scenario_id),
            family=family_map.get(summary.scenario_id),
            per_seed=dict(seed_map.get(summary.scenario_id, {})),
            reference_passed=reference_map.get(summary.scenario_id),
        )
        for summary in sorted(summaries, key=lambda item: item.scenario_id)
    )
    return BandReport(baseline_agent=next(iter(baselines)), scenarios=scenarios)
