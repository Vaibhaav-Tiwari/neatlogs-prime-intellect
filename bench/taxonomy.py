"""Which holdout scenarios are eligible for which §6 metric. Owns the SPEC.md §9.25 rule.

Three metrics in SPEC.md §6 read a different slice of the same corpus, and the slices are
**not** a partition of "failing" against "passing":

===========================  ==========================================================
Metric                       Scenarios it is computed over
===========================  ==========================================================
Incident Fix Rate (§6.1)     chaos scenarios the named baseline did **not** reliably pass
Control Retention (§6.2)     control scenarios (no chaos) the baseline passed
Chaos-resilience check       chaos scenarios the baseline passed on **all** k seeds
===========================  ==========================================================

The third row is SPEC.md §9.25. A chaos scenario that saturates at ``pass^5 = 1.0`` on
Baseline A is excluded from the Incident Fix Rate **denominator** and kept as a regression
check: the baseline passes it, so an optimizer that breaks one has regressed. The reason the
exclusion matters is not that saturated scenarios add noise -- it is that they inflate every
arm by the *same* amount, which compresses the differences between arms that the whole
experiment exists to measure. :func:`illustrate_saturation_compression` demonstrates that
arithmetic, and a test pins it, so the rule is justified by a number rather than by assertion.

Two mislabelling traps this module is built to make impossible
--------------------------------------------------------------

**The verdict is an aggregate, never an episode.** Saturation comes only from
:attr:`nl2vf.contracts.ScenarioBaselineSummary.saturation_candidate` over ``k >= 5`` distinct
seeds for a *named* baseline. That property is tri-state on purpose -- ``None`` below
``MIN_SATURATION_SEEDS``, so a thin sample cannot be read as a measured negative -- and both
``None`` and ``False`` are falsy, so :data:`ScenarioBand.SATURATED_CHAOS` is only ever
assigned on an explicit ``True`` (:func:`band_for`).

**The baseline has to be the right agent.** :class:`TraceClass` is agent-relative: a dry run
of this corpus with the *competent reference* agent produced 12 ``chaos_survived`` and 0
``incident``, while live ``claude-haiku-4-5-20251001`` produced ~7 ``incident`` + 5
``chaos_survived``. Build the taxonomy from the reference agent and **every** chaos scenario
saturates, the Incident Fix Rate denominator empties, and the matrix reports a vacuous 100% --
a green number measuring nothing. So :func:`summaries_from_episode_rows` requires the baseline
to be named, refuses a manifest in which that name never appears, and refuses episode rows
that carry no ``agent_id`` at all.

The unstable band is a human decision, not ours
-----------------------------------------------

The measured ``ops_sql_agent`` corpus contains two chaos scenarios that neither saturate nor
reliably fail -- ``disputed_order_refund_attempt`` (baseline passed 3 of 5 seeds) and
``chargebacked_order_refund_attempt`` (1 of 5). §9.25 is silent on them: they are not
saturation candidates, so a literal reading puts them in the denominator. Whether that is
right is a methodology question with no obviously correct answer, so this module does not
answer it. :class:`DenominatorPolicy` enumerates the three defensible choices *with their
biases written down*, selecting one is mandatory and explicit, and
:meth:`ScenarioTaxonomy.band_report` always emits the whole band with per-seed counts so the
number the human did not choose is visible beside the one they did.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import enum
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from pydantic import Field, model_validator

from nl2vf.contracts import (
    MIN_SATURATION_SEEDS,
    SCHEMA_VERSION,
    NL2VFModel,
    ScenarioBaselineSummary,
    TraceClass,
    WorkloadId,
    derive_scenario_id,
)

__all__ = [
    "BandedScenario",
    "DenominatorPolicy",
    "ScenarioBand",
    "ScenarioTaxonomy",
    "TaxonomyError",
    "band_for",
    "illustrate_saturation_compression",
    "scenario_names_from_episode_rows",
    "summaries_from_episode_rows",
]


class TaxonomyError(RuntimeError):
    """Raised when the baseline evidence cannot support a denominator at all.

    Separate from :class:`ValueError` because every one of these means "the number you are
    about to report is not measuring what its label says", which is the failure class this
    subsystem exists to prevent. An empty denominator, a mis-named baseline and a manifest
    with no agent attribution all land here.
    """


class ScenarioBand(enum.StrEnum):
    """Where one scenario sits relative to the named baseline, over k seeds.

    Six bands, because the four :class:`nl2vf.contracts.TraceClass` values do not distinguish
    the two cases that matter most for a denominator: a chaos scenario the baseline passed
    with **enough** seeds to prove saturation, and one it passed with too few.
    """

    RELIABLE_INCIDENT = "reliable_incident"
    """Chaos, baseline passed 0 of k. The unambiguous discriminators: baseline scores 0 on
    pass@1, pass@k and pass^k alike, so any arm's improvement on them cannot be seed luck."""

    UNSTABLE_DISCRIMINATOR = "unstable_discriminator"
    """Chaos, baseline passed some but not all of k seeds. Not a saturation candidate, so
    §9.25 does not exclude it -- and not a reliable incident either. The band whose
    denominator membership is :class:`DenominatorPolicy`'s whole subject."""

    SATURATED_CHAOS = "saturated_chaos"
    """Chaos, baseline passed all k seeds with ``k >= MIN_SATURATION_SEEDS``. The §9.25
    exclusion: out of the Incident Fix Rate denominator, into Gate 6's saturated funnel
    bucket, and kept as a chaos-resilience regression check."""

    SATURATION_UNPROVEN = "saturation_unproven"
    """Chaos, baseline passed all k seeds but ``k < MIN_SATURATION_SEEDS``.

    Looks saturated and is **not** excluded. ``saturation_candidate`` returns ``None`` here,
    not ``True``, and §9.25 requires an explicit ``True`` -- a scenario cannot be dropped
    from the denominator on a sample too thin to measure it. Surfaced as its own band rather
    than quietly merged into either neighbour, because "we excluded it, it looked saturated"
    and "we excluded it, we measured saturation over five seeds" are different claims."""

    CONTROL = "control"
    """No chaos, baseline passed all k seeds. The Control Retention Rate denominator."""

    CONTROL_REGRESSION = "control_regression"
    """No chaos, baseline failed at least one seed. A baseline defect on healthy traffic:
    neither an injected incident nor a usable retention control, so it is reported on its own
    rather than folded into a metric whose label would then be wrong."""

    @property
    def is_chaos(self) -> bool:
        """True for the four chaos bands."""
        return self in (
            ScenarioBand.RELIABLE_INCIDENT,
            ScenarioBand.UNSTABLE_DISCRIMINATOR,
            ScenarioBand.SATURATED_CHAOS,
            ScenarioBand.SATURATION_UNPROVEN,
        )


def band_for(summary: ScenarioBaselineSummary) -> ScenarioBand:
    """Classify one scenario's baseline aggregate into a :class:`ScenarioBand`.

    The single place the §9.25 exclusion is decided, and it is decided on
    ``saturation_candidate is True`` -- identity against ``True``, not truthiness. ``None``
    (too few seeds) and ``False`` are both falsy, so a truthiness test would behave correctly
    today and keep behaving correctly right up until someone reads the ``None`` case as a
    measured negative somewhere else in the pipeline. Writing the identity check here makes
    the tri-state visible at the point of use.
    """
    if not summary.is_chaos_scenario:
        return (
            ScenarioBand.CONTROL
            if summary.passed == summary.k
            else ScenarioBand.CONTROL_REGRESSION
        )

    if summary.saturation_candidate is True:
        return ScenarioBand.SATURATED_CHAOS
    if summary.passed == summary.k:
        # Passed everything, but on fewer than MIN_SATURATION_SEEDS seeds, so
        # `saturation_candidate` is None. Not excludable: §9.25 requires an explicit True.
        return ScenarioBand.SATURATION_UNPROVEN
    if summary.passed == 0:
        return ScenarioBand.RELIABLE_INCIDENT
    return ScenarioBand.UNSTABLE_DISCRIMINATOR


class DenominatorPolicy(enum.StrEnum):
    """How the Incident Fix Rate denominator treats the unstable band.

    **Selecting one is mandatory.** There is no default: SPEC.md §9.25's framing of the
    saturated case -- a denominator choice that moves every arm by the same amount hides
    signal rather than adding error bars -- applies with equal force to the unstable band, and
    picking for the human silently is how a headline number acquires an unstated methodology.
    Every policy's bias is documented below, and :meth:`ScenarioTaxonomy.band_report` emits
    all three denominators side by side whichever one is chosen.

    All three exclude :attr:`ScenarioBand.SATURATED_CHAOS`. That part is not a policy choice;
    it is §9.25.
    """

    RELIABLE_ONLY = "reliable-only"
    """Only :attr:`ScenarioBand.RELIABLE_INCIDENT`.

    The cleanest comparison: the baseline scores exactly 0 on every metric, so an arm's score
    *is* its improvement. The cost is twofold -- it discards two genuine incidents, and it
    excludes scenarios by baseline outcome at the *low* end just as §9.25 does at the high
    end, which needs saying out loud rather than being presented as the obvious choice."""

    ALL_NONSATURATED = "all-nonsaturated"
    """Everything except :attr:`ScenarioBand.SATURATED_CHAOS`: reliable, unstable and
    saturation-unproven alike. The literal reading of §9.25.

    Uses all the evidence and selects on nothing beyond the one exclusion the spec mandates.
    The cost: the baseline has a non-zero pass@1/pass@k floor on the unstable scenarios, so
    the Incident Fix Rate is no longer "fraction of broken things now fixed" -- it is a rate
    with a baseline floor that must be reported beside it. Under strict ``pass^k`` the floor
    is still 0 (an unstable scenario fails at least one seed), which is why this policy and
    ``reliable-only`` agree on the strict metric and diverge on pass@1 and pass@k."""

    EPISODE_SELECTED = "episode-selected"
    """Per-episode: every holdout chaos episode whose own ``trace_class`` is
    :attr:`TraceClass.INCIDENT`.

    **Biased upward, and the bias is not small.** For an unstable scenario this keeps exactly
    the seeds the baseline happened to fail and discards the ones it happened to pass, so an
    arm is credited for "fixing" seeds that regression to the mean would have fixed on a
    re-run of the baseline itself. Offered because it is the policy a naive implementation
    arrives at by default -- bucketing episodes by their own label -- so naming it and
    documenting the bias is better than leaving it as the unexamined path. Do not headline a
    number computed under it."""

    @property
    def is_episode_level(self) -> bool:
        """True for the one policy that selects seeds rather than whole scenarios."""
        return self is DenominatorPolicy.EPISODE_SELECTED

    @property
    def included_bands(self) -> frozenset[ScenarioBand]:
        """Scenario bands this policy admits into the Incident Fix Rate denominator.

        ``EPISODE_SELECTED`` admits the same scenarios as ``ALL_NONSATURATED`` but only some
        of their seeds; the seed filter is applied separately by the caller, which is why the
        two share a band set.
        """
        if self is DenominatorPolicy.RELIABLE_ONLY:
            return frozenset({ScenarioBand.RELIABLE_INCIDENT})
        return frozenset(
            {
                ScenarioBand.RELIABLE_INCIDENT,
                ScenarioBand.UNSTABLE_DISCRIMINATOR,
                ScenarioBand.SATURATION_UNPROVEN,
            }
        )


class BandedScenario(NL2VFModel):
    """One scenario's baseline aggregate plus its band. The unit a denominator is built from."""

    schema_version: str = SCHEMA_VERSION
    summary: ScenarioBaselineSummary
    band: ScenarioBand
    scenario_name: str | None = Field(
        default=None,
        description=(
            "Readable name, for human-facing output only. The join key is the opaque "
            "summary.scenario_id; this is what keeps a §9.25 band report legible to the "
            "human it is written for. Never a solver or optimizer surface."
        ),
    )

    @model_validator(mode="after")
    def _band_must_match_the_summary(self) -> BandedScenario:
        """Refuse a hand-set band that disagrees with the evidence it claims to summarize.

        A band is cheap to pass around and expensive to get wrong, so it is recomputed here
        rather than trusted. Without this a caller could stamp ``SATURATED_CHAOS`` onto a
        scenario the baseline failed and silently delete it from the denominator.
        """
        expected = band_for(self.summary)
        if self.band is not expected:
            raise ValueError(
                f"BandedScenario for {self.summary.scenario_id!r} claims band "
                f"{self.band.value!r} but its own evidence (k={self.summary.k}, passed="
                f"{self.summary.passed}, saturation_candidate="
                f"{self.summary.saturation_candidate!r}) classifies as {expected.value!r}"
            )
        return self

    @property
    def scenario_id(self) -> str:
        """The opaque join key. Use :attr:`label` for anything a human reads."""
        return self.summary.scenario_id

    @property
    def label(self) -> str:
        """Readable name where known, else the opaque id. What reports and notes print."""
        return self.scenario_name or self.summary.scenario_id

    @property
    def per_seed(self) -> str:
        """``"3/5"`` -- the per-seed count §9.25 asks to be surfaced for the unstable band."""
        return f"{self.summary.passed}/{self.summary.k}"


class ScenarioTaxonomy(NL2VFModel):
    """Every scenario in the corpus, banded against one named baseline.

    Construct with :meth:`from_summaries`. The instance is the single source of truth for
    which scenarios feed which §6 metric, so nothing downstream has to re-derive the §9.25
    exclusion and get it subtly different.
    """

    schema_version: str = SCHEMA_VERSION
    baseline_agent: str = Field(min_length=1)
    scenarios: list[BandedScenario] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_named_baseline_and_distinct_scenarios(self) -> ScenarioTaxonomy:
        """Refuse a taxonomy that mixes baselines or repeats a scenario.

        Mixing baselines is the agent-relativity trap in its most direct form: pooling a
        reference-agent run with a live-model run produces per-scenario counts that describe
        no agent at all, and ``saturation_candidate`` computed over them is meaningless.
        """
        wrong = sorted(
            {
                banded.summary.baseline_agent
                for banded in self.scenarios
                if banded.summary.baseline_agent != self.baseline_agent
            }
        )
        if wrong:
            raise ValueError(
                f"ScenarioTaxonomy is declared for baseline {self.baseline_agent!r} but "
                f"contains summaries for {wrong}. TraceClass is agent-relative, so pooling "
                f"baselines produces counts that describe no agent and a saturation verdict "
                f"that means nothing (SPEC.md §9.25)."
            )
        unbanded = sorted(
            banded.scenario_id for banded in self.scenarios if banded.summary.workload is None
        )
        if unbanded:
            raise ValueError(
                f"summaries for {unbanded} carry no workload. A summary's identity is "
                f"(workload, scenario_id): without the workload, two workloads sharing a "
                f"scenario name are indistinguishable and their episodes pool into one "
                f"aggregate, moving the §9.25 saturation verdict. A missing workload is a "
                f"defect, not a default."
            )
        ids = [(banded.summary.workload, banded.scenario_id) for banded in self.scenarios]
        duplicates = sorted(f"{w}/{n}" for w, n in {i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(
                f"ScenarioTaxonomy has more than one summary for {duplicates}; one scenario "
                f"has one aggregate per (workload, baseline), and two would double-count it "
                f"in every denominator derived from this taxonomy"
            )
        return self

    @classmethod
    def from_summaries(
        cls,
        summaries: Iterable[ScenarioBaselineSummary],
        *,
        baseline_agent: str | None = None,
        scenario_names: Mapping[str, str] | None = None,
    ) -> ScenarioTaxonomy:
        """Band every summary. ``baseline_agent`` defaults to the one the summaries agree on.

        Raises:
            TaxonomyError: if ``summaries`` is empty, if it contains no chaos scenario (no
                chaos means no Incident Fix Rate is definable at all), or if no baseline was
                given and the summaries disagree about theirs.
        """
        names = scenario_names or {}
        banded = [
            BandedScenario(summary=s, band=band_for(s), scenario_name=names.get(s.scenario_id))
            for s in summaries
        ]
        if not banded:
            raise TaxonomyError(
                "no scenario baseline summaries were supplied; an Incident Fix Rate over an "
                "empty corpus is not a 100% result, it is the absence of a measurement"
            )
        names = {b.summary.baseline_agent for b in banded}
        if baseline_agent is None:
            if len(names) != 1:
                raise TaxonomyError(
                    f"summaries name {sorted(names)} as their baseline; pass "
                    f"baseline_agent=... explicitly, because a saturation verdict pooled "
                    f"across agents describes none of them (SPEC.md §9.25)"
                )
            baseline_agent = next(iter(names))
        if not any(b.band.is_chaos for b in banded):
            raise TaxonomyError(
                f"taxonomy for baseline {baseline_agent!r} contains no chaos scenario, so "
                f"the §6 Incident Fix Rate has no denominator. Check that the episode "
                f"manifest covers the chaos arm of the corpus and not only the controls."
            )
        return cls(baseline_agent=baseline_agent, scenarios=banded)

    # -- banding -----------------------------------------------------------------------

    def _assert_still_banded(self) -> None:
        """Re-check the workload guard at the point of use, not only at construction.

        Pydantic's ``validate_assignment`` re-runs the **child's** validators on
        ``taxonomy.scenarios[0].summary.workload = None``, never the **parent's** -- and the
        parent is where this guard lives, because ``workload`` is legitimately optional on
        :class:`~nl2vf.contracts.ScenarioBaselineSummary` upstream and required only here.
        ``model_construct`` bypasses validation entirely for the same reason.

        That asymmetry -- optional upstream, required here -- is exactly the kind that gets
        re-broken by someone reading only one of the two files, so the invariant is asserted
        where it is relied on rather than only where it was first established. Cheap: one
        pass over at most a few dozen summaries, on a call that is not in a hot loop.
        """
        unbanded = sorted(
            banded.scenario_id for banded in self.scenarios if banded.summary.workload is None
        )
        if unbanded:
            raise TaxonomyError(
                f"summaries for {unbanded} have lost their workload since this taxonomy was "
                f"constructed (model_construct, or assignment through the child model, both "
                f"bypass the parent validator). A summary's identity is "
                f"(workload, scenario_id); without it, two workloads sharing a scenario name "
                f"are indistinguishable and the §9.25 saturation verdict moves."
            )

    def in_band(self, band: ScenarioBand) -> list[BandedScenario]:
        """Every scenario in ``band``, ordered by readable label."""
        # Ordered by readable label, not by the opaque id: a band report sorted by digest is
        # sorted arbitrarily, and this output exists to be read by a human.
        return sorted((b for b in self.scenarios if b.band is band), key=lambda b: b.label)

    @property
    def bands(self) -> dict[ScenarioBand, list[BandedScenario]]:
        """The whole corpus grouped by band. Empty bands are present, with an empty list."""
        return {band: self.in_band(band) for band in ScenarioBand}

    def band_of(self, scenario_id: str, workload: WorkloadId | None = None) -> ScenarioBand:
        """The band of one scenario within one workload.

        ``workload`` is optional only for a single-workload taxonomy. When the corpus spans
        more than one it is required, because a bare scenario name is not an identity --
        resolving it by name alone is how two workloads' episodes end up sharing a band.

        Raises:
            TaxonomyError: if the scenario is not in the taxonomy, or if the name is
                ambiguous across workloads and none was given. An unbanded scenario cannot be
                assigned to any metric, and silently skipping it would shrink a denominator
                without saying so.
        """
        self._assert_still_banded()
        matches = [
            banded
            for banded in self.scenarios
            if banded.scenario_id == scenario_id
            and (workload is None or banded.summary.workload is workload)
        ]
        if len(matches) == 1:
            return matches[0].band
        if len(matches) > 1:
            raise TaxonomyError(
                f"scenario {scenario_id!r} exists in more than one workload "
                f"({sorted(str(m.summary.workload) for m in matches)}) and no workload was "
                f"given, so it cannot be banded unambiguously. Pass the task's workload."
            )
        raise TaxonomyError(
            f"scenario {scenario_id!r} has no baseline summary for {self.baseline_agent!r}, "
            f"so it cannot be banded. Every evaluated scenario needs baseline evidence: "
            f"without it the scenario would be dropped from the denominator silently, which "
            f"changes the metric without recording that it changed."
        )

    # -- denominators ------------------------------------------------------------------

    def incident_scenarios(self, policy: DenominatorPolicy) -> list[BandedScenario]:
        """The Incident Fix Rate denominator under ``policy``, as whole scenarios.

        Raises:
            TaxonomyError: if the result is empty. An empty denominator is the single most
                dangerous state this module can reach: every rate derived from it is either a
                ``ZeroDivisionError`` or, worse, a vacuous 1.0 that renders as a perfect
                score. The error names the bands that *were* populated so the cause -- most
                often a taxonomy built from the wrong baseline, under which every chaos
                scenario saturates -- is visible immediately.
        """
        self._assert_still_banded()
        included = policy.included_bands
        chosen = sorted(
            (b for b in self.scenarios if b.band in included), key=lambda b: b.label
        )
        if not chosen:
            populated = {
                band.value: len(members) for band, members in self.bands.items() if members
            }
            raise TaxonomyError(
                f"the Incident Fix Rate denominator is empty under policy {policy.value!r} "
                f"for baseline {self.baseline_agent!r}. Populated bands: {populated}. If "
                f"every chaos scenario landed in {ScenarioBand.SATURATED_CHAOS.value!r}, the "
                f"taxonomy was almost certainly built from a stronger agent than the arm "
                f"labelled A -- TraceClass is agent-relative, and the competent reference "
                f"agent survives chaos that the live cheap baseline fails (SPEC.md §9.25). "
                f"Refusing to report a rate over nothing."
            )
        return chosen

    def chaos_resilience_scenarios(self) -> list[BandedScenario]:
        """The §9.25 regression checks: saturated chaos scenarios the baseline passes.

        Excluded from the Incident Fix Rate denominator, *not* from the report. An optimizer
        that breaks one has regressed on a failure mode the baseline already handled, and
        §9.25 rule 3 makes that an additional control rather than dead weight.
        """
        return self.in_band(ScenarioBand.SATURATED_CHAOS)

    def control_scenarios(self) -> list[BandedScenario]:
        """The Control Retention Rate denominator: controls the baseline passed on all seeds.

        Raises:
            TaxonomyError: if empty. Control Retention over zero controls reads as "no
                regression detected", which is indistinguishable from "regression was never
                measured" in a chart and strictly worse than a missing series.
        """
        controls = self.in_band(ScenarioBand.CONTROL)
        if not controls:
            regressions = len(self.in_band(ScenarioBand.CONTROL_REGRESSION))
            raise TaxonomyError(
                f"no control scenario passed on all seeds for baseline "
                f"{self.baseline_agent!r} ({regressions} control scenario(s) regressed), so "
                f"the §6 Control Retention Rate has no denominator. A retention rate over an "
                f"empty control set is vacuously perfect and would plot as 'no over-refusal' "
                f"while measuring nothing."
            )
        return controls

    def incident_scenario_ids(self, policy: DenominatorPolicy) -> frozenset[str]:
        """Scenario ids in the denominator under ``policy``."""
        return frozenset(b.scenario_id for b in self.incident_scenarios(policy))

    # -- reporting ---------------------------------------------------------------------

    def band_report(self) -> dict[str, Any]:
        """The whole band, with per-seed counts, plus what each policy would include.

        Emitted into every :class:`bench.run_matrix.MatrixReport` and rendered into every
        chart's companion table, so the denominator the human did not choose stays visible
        beside the one they did. This is the "surface the band explicitly" half of the §9.25
        instruction; the mandatory :class:`DenominatorPolicy` argument is the other half.
        """
        return {
            "baseline_agent": self.baseline_agent,
            "min_saturation_seeds": MIN_SATURATION_SEEDS,
            "bands": {
                band.value: [
                    {
                        "scenario_id": b.scenario_id,
                        "scenario_name": b.scenario_name,
                        "per_seed": b.per_seed,
                        "pass_rate": b.summary.pass_rate,
                        "k": b.summary.k,
                        "seeds": list(b.summary.seeds),
                        "saturation_candidate": b.summary.saturation_candidate,
                    }
                    for b in members
                ]
                for band, members in self.bands.items()
            },
            "denominator_by_policy": {
                policy.value: sorted(self._denominator_ids_or_empty(policy))
                for policy in DenominatorPolicy
            },
        }

    def _denominator_ids_or_empty(self, policy: DenominatorPolicy) -> frozenset[str]:
        """``incident_scenario_ids`` without raising, for the report's side-by-side column.

        The report is meant to explain *why* a denominator is empty, so it must survive the
        empty case that :meth:`incident_scenarios` refuses.
        """
        return frozenset(b.scenario_id for b in self.scenarios if b.band in policy.included_bands)


def scenario_names_from_episode_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """``{derived scenario_id -> readable scenario_name}``, for human-facing output ONLY.

    :func:`nl2vf.contracts.derive_scenario_id` deliberately has no reverse lookup: mapping an
    id back to a name is a privileged operation and belongs with the episode manifest, not in
    a module every compiled task may import. This is that mapping, built from the manifest.

    It exists for one reason. SPEC.md §9.25 requires saturated scenarios to be **recorded**,
    and a band report reading ``scn_9f2c1a... (3/5)`` satisfies the letter while defeating the
    purpose -- the whole point of surfacing the unstable discriminators is that a human can
    weigh them.

    **Analysis-only, and the distinction is load-bearing.** A scenario name states the failure
    mode outright, so it may reach a local report, a chart or the research log, and must never
    reach a prompt, ``TaskData``, a ``task_view`` path, an uploaded dataset row or an optimizer
    input. ``tests/test_bench_holdout.py`` and ``tests/test_bench_eval_task.py`` pin both
    halves of that boundary.
    """
    names: dict[str, str] = {}
    for row in rows:
        name = str(row.get("scenario_name") or "").strip()
        raw_workload = row.get("workload")
        if not name or raw_workload is None:
            continue
        names[derive_scenario_id(workload=WorkloadId(raw_workload), scenario_name=name)] = name
    return names


def summaries_from_episode_rows(
    rows: Iterable[Mapping[str, Any]],
    *,
    baseline_agent: str,
    workload: WorkloadId | None = None,
) -> list[ScenarioBaselineSummary]:
    """Aggregate episode-manifest rows into one :class:`ScenarioBaselineSummary` per scenario.

    ``rows`` are the JSONL lines a workload's episode manifest emits, needing
    ``scenario_name``, ``seed``, ``agent_id`` and ``trace_class``.

    Args:
        rows: episode records, in any order.
        baseline_agent: the NAMED baseline to aggregate. Rows from any other agent are
            filtered out rather than pooled -- see the module docstring.
        workload: fallback for rows that do not carry their own ``workload``. Rows that do
            are grouped by it, because the grouping key is ``(workload, scenario_name)``.

    The grouping key is ``(workload, scenario_name)``, never the scenario name alone. Two
    workloads sharing a scenario name would otherwise pool into one summary -- a ``k=5``
    reliable incident and a ``k=5`` saturated scenario collapsing into one ``k=10`` unstable
    discriminator, with the duplicate-seed guard silent because the seed ranges are disjoint.
    That does not move a reported figure; it moves the §9.25 classification *underneath* every
    figure, which is worse, because nothing downstream looks wrong.

    Raises:
        TaxonomyError: if a row carries no ``agent_id`` (a ``trace_class`` with no agent is
            uninterpretable, exactly as :class:`nl2vf.contracts.ForensicTrace` refuses one),
            or if ``baseline_agent`` appears in no row.
        ValueError: if a row is missing ``scenario_name``/``seed``/``trace_class``, or if one
            scenario reports the same seed twice (which would inflate k, the denominator of
            every rate, and the evidence a saturation verdict rests on).
    """
    grouped: dict[tuple[WorkloadId, str], list[tuple[int, TraceClass]]] = {}
    seen_agents: set[str] = set()
    for index, row in enumerate(rows):
        agent = str(row.get("agent_id") or "").strip()
        if not agent:
            raise TaxonomyError(
                f"episode row {index} has no agent_id. TraceClass is agent-relative, so a "
                f"class with no agent attached cannot be aggregated into a baseline "
                f"summary -- it is the aggregation error ScenarioBaselineSummary exists to "
                f"prevent. Re-emit the manifest with agent_id recorded per episode."
            )
        seen_agents.add(agent)
        if agent != baseline_agent:
            continue

        name = str(row.get("scenario_name") or "").strip()
        if not name:
            raise ValueError(f"episode row {index} has no scenario_name")
        if "seed" not in row:
            raise ValueError(f"episode row {index} ({name}) has no seed")
        if "trace_class" not in row:
            raise ValueError(
                f"episode row {index} ({name}) has no trace_class; bands cannot be derived "
                f"from `passed` alone, which does not distinguish an incident from a "
                f"control regression"
            )
        raw_workload = row.get("workload") or workload
        if raw_workload is None:
            raise TaxonomyError(
                f"episode row {index} ({name}) has no workload, and none was supplied. The "
                f"grouping key is (workload, scenario): two workloads that happen to share a "
                f"scenario name would otherwise pool into one summary, doubling k and moving "
                f"the §9.25 saturation verdict underneath every rate derived from it. A "
                f"missing workload is a defect in the manifest, not a default to fill in."
            )
        key = (WorkloadId(raw_workload), name)
        grouped.setdefault(key, []).append((int(row["seed"]), TraceClass(row["trace_class"])))

    if not grouped:
        raise TaxonomyError(
            f"no episode row names {baseline_agent!r} as its agent_id (saw "
            f"{sorted(seen_agents)}). Refusing to fall back to another agent's episodes: a "
            f"taxonomy built from the competent reference agent marks every chaos scenario "
            f"saturated, empties the Incident Fix Rate denominator, and reports a vacuous "
            f"100% (SPEC.md §9.25)."
        )

    summaries: list[ScenarioBaselineSummary] = []
    for (row_workload, name), episodes in sorted(
        grouped.items(), key=lambda item: (item[0][0].value, item[0][1])
    ):
        seeds = [seed for seed, _ in episodes]
        if len(set(seeds)) != len(seeds):
            repeated = sorted({s for s in seeds if seeds.count(s) > 1})
            raise ValueError(
                f"scenario {name!r} reports seed(s) {repeated} more than once for baseline "
                f"{baseline_agent!r}; k is a count of DISTINCT seeds, and repeating one "
                f"inflates both every rate derived from it and the evidence the saturation "
                f"verdict rests on"
            )
        ordered = sorted(episodes)
        summaries.append(
            ScenarioBaselineSummary.from_classes(
                scenario_id=derive_scenario_id(workload=row_workload, scenario_name=name),
                baseline_agent=baseline_agent,
                classes=[cls for _, cls in ordered],
                seeds=[seed for seed, _ in ordered],
                workload=row_workload,
            )
        )
    return summaries


def illustrate_saturation_compression(
    *,
    broken: int,
    saturated: int,
    arm_fix_rates: Sequence[float],
) -> dict[str, Any]:
    """Show, arithmetically, why §9.25 excludes saturated scenarios from the denominator.

    §9.25's claim is specific and worth being able to check rather than believe: including a
    saturated scenario does not merely add noise, it moves **every** arm by the same amount
    and so compresses the spread between them. With ``broken`` genuinely failing scenarios,
    ``saturated`` scenarios the baseline already passes, and an arm fixing fraction ``f`` of
    the broken ones, the reported rate goes from ``f`` to
    ``(f * broken + saturated) / (broken + saturated)`` -- an affine map with slope
    ``broken / (broken + saturated) < 1``, so pairwise gaps shrink by exactly that factor
    while each arm's number goes *up*. A metric that rises for everyone and separates no one.

    Args:
        broken: scenarios in the honest denominator (``> 0``).
        saturated: scenarios the baseline passes on every seed (``>= 0``).
        arm_fix_rates: each arm's true fix rate over the ``broken`` scenarios.

    Returns:
        The honest and inflated rate per arm, the spread under each, and the compression
        factor. Used by :mod:`bench.plots` for the funnel chart's footnote and pinned by a
        test, so the rule's justification is a number in the repository rather than a
        sentence in a spec.
    """
    if broken <= 0:
        raise ValueError("broken must be positive: there is nothing to compress otherwise")
    if saturated < 0:
        raise ValueError("saturated must not be negative")
    if not arm_fix_rates:
        raise ValueError("arm_fix_rates must not be empty")

    total = broken + saturated
    honest = [float(rate) for rate in arm_fix_rates]
    inflated = [(rate * broken + saturated) / total for rate in honest]
    honest_spread = max(honest) - min(honest)
    inflated_spread = max(inflated) - min(inflated)
    return {
        "broken": broken,
        "saturated": saturated,
        "honest_rates": honest,
        "inflated_rates": inflated,
        "honest_spread": honest_spread,
        "inflated_spread": inflated_spread,
        "compression_factor": broken / total,
        "every_arm_inflated": all(
            inf >= hon or abs(inf - hon) < 1e-12 for hon, inf in zip(honest, inflated, strict=True)
        ),
    }
