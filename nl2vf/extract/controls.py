"""Counterfactual control mining (SPEC.md §5.B).

A compiled taskset measures two things: did the agent fix the incident, and did it stop
over-refusing healthy traffic. The second depends entirely on the controls paired with each
incident, so **a wrong pairing is worse than no pairing** -- it reports non-regression against
a world that was never comparable. Every criterion below is therefore explicit, ordered,
weighted, and recorded per candidate in :class:`ControlMatch`, so a reviewer can read why any
given trace was or was not accepted.

Why ``search_traces``' own filters cannot do this alone
-------------------------------------------------------

* ``search_traces`` has a ``detection_name`` filter but **no negation**, so "traces where the
  incident's Detections did not fire" has to be decided client-side (§9.8).
* §9.8 suggests deciding it on each result's ``detections`` array. That array is **empty on
  all 55 live traces**, including the 8 that genuinely did fire ``Execution Failed``. So the
  search payload cannot answer it either; the authoritative per-trace Detection list comes
  from ``get_trace_context``.
* Each result's ``workflow_name`` field reports the **root span name**
  (``ops_sql_episode``), not the workflow. Cross-checking it against the requested
  ``workflow_name`` would reject every genuine hit. The ``workflow_name`` *filter* is honoured
  correctly (``nl2vf_ops_sql_agent`` -> 55 hits, ``ops_sql_episode`` -> 0), and
  ``get_trace_context``'s ``workflow`` field is authoritative, so the filter is trusted and
  the confirmation is done on the trace.
* Keyword mode is fuzzy/tokenized, so a non-zero ``total`` is not an exact-match hit. The
  query is used only to *reach* candidates; nothing is concluded from the fact that it matched.

Criteria, in precedence order
-----------------------------

**Hard gates** (a candidate failing any one is rejected, with the reason recorded):

1. Same ``workflow_name``, confirmed on the candidate's own ``get_trace_context.workflow``.
2. The candidate is labelled ``passing`` (``labels.py``) -- it is a healthy run.
3. No Detection **cited by the incident** fired on the candidate.
4. The candidate is not itself one of the incident's failing traces.
5. **The declared pairing, when the incident declares one.** If any of the incident's failing
   traces records a ``pairs_with`` scenario (``episodes.py``), the candidate's scenario must be
   one of those. Measured present on 55/55 live traces, so for Workload 1 this gate alone
   fixes the pairing exactly 1:1.

   This is a *gate* and not merely a heavy weight, which is a correction made after measuring:
   with it scored instead, ``same_family`` alone cleared the acceptance floor and a
   ``policy_edge`` incident accepted all six ``policy_edge`` control scenarios -- 10 controls
   where 2 were correct. The workload states the intended pairing in the trace; no amount of
   circumstantial similarity should be able to outvote it, and "related but not the matched
   control" is exactly the plausible-looking mispairing that would corrupt the
   non-regression number.

**Acceptance requirement.** A survivor must additionally meet at least one of
:data:`REQUIRED_ANY_CRITERIA` -- ``declared_pairing`` or ``same_family``. This is structural,
not a score threshold, so no weight change can let a circumstantial match through.

**Scored affinity** (ranks the survivors, and is how the pairing is chosen when no
``pairs_with`` is declared -- Workload 2, or any third-party workflow; weights in
:data:`CRITERION_WEIGHTS`):

6. ``declared_pairing`` -- recorded as a met criterion too, so the score reflects it.
7. ``same_family`` -- same chaos family (``transient_http``, ``policy_edge``, ``retrieval``,
   ``multi_turn``). Family alone is *not* a sufficient pairing: ``policy_edge`` holds 6 chaos
   and 6 control scenarios, so family-only matching pairs 36 ways where 6 are correct.
8. ``same_order_type`` / ``same_region`` / ``same_order_status`` -- the world-shape fields,
   from the scenario repr. The workload's design rule is that a control "shares its world
   shape and differs only in the thing under test", so these are the observable expression of
   that rule.
9. ``similar_shape`` -- comparable span-tree size.

Temporal adjacency is deliberately **not** a criterion. The live runner does emit each chaos
episode immediately followed by its control, so wall-clock order would reproduce the pairing
today -- and would silently stop working the moment two runs interleave or run in parallel. A
criterion that is right by accident is worse than one that is merely incomplete.

If no candidate clears the hard gates, the incident gets **zero** controls and that is
reported. Padding with an unmatched "healthy" trace would manufacture a non-regression number
out of nothing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from nl2vf.contracts import TraceOutcome
from nl2vf.extract.episodes import EpisodeProvenance

__all__ = [
    "CRITERION_WEIGHTS",
    "ControlCandidate",
    "ControlMatch",
    "MIN_ACCEPT_SCORE",
    "REQUIRED_ANY_CRITERIA",
    "ControlMiningResult",
    "rank_controls",
]

CRITERION_WEIGHTS: MappingProxyType[str, float] = MappingProxyType(
    {
        "declared_pairing": 100.0,
        "same_family": 10.0,
        "same_order_type": 4.0,
        "same_region": 3.0,
        "same_order_status": 2.0,
        "similar_shape": 1.0,
    }
)
"""Affinity weights. ``declared_pairing`` dominates by an order of magnitude on purpose.

The workload records the exact intended pairing in the trace; when that is available, no
combination of circumstantial similarity should be able to outvote it. The remaining weights
only order candidates when the declared pairing is absent (Workload 2, or a third-party
workflow), and they are ordered by how directly each field expresses "same world".
"""

REQUIRED_ANY_CRITERIA: frozenset[str] = frozenset({"declared_pairing", "same_family"})
"""A candidate must meet at least one of these, as a **structural** requirement.

Expressed as a required-criterion set rather than a score threshold, which is a correction
made after a test caught the arithmetic: world-shape agreement alone
(``same_order_type`` 4 + ``same_region`` 3 + ``same_order_status`` 2 + ``similar_shape`` 1)
sums to exactly 10.0, which was the old floor -- so a candidate sharing neither the declared
pairing nor the family cleared it by coincidence. Two scenarios can share a world shape while
testing entirely unrelated behaviour, and that is precisely the pairing most likely to look
right and be wrong.

Scores now only *rank* survivors. Acceptance is a property of which criteria were met, so it
cannot be perturbed by re-tuning a weight.
"""

MIN_ACCEPT_SCORE = CRITERION_WEIGHTS["same_family"]
"""Secondary affinity floor, applied on top of :data:`REQUIRED_ANY_CRITERIA`.

Kept so that a weight set which ever drops below the family weight still fails closed, and so
the report can show the floor a candidate was measured against.
"""


@dataclass(slots=True)
class ControlCandidate:
    """A trace being considered as a control for one incident."""

    trace_id: str
    workflow_name: str
    outcome: TraceOutcome | None
    fired_detection_ids: tuple[str, ...]
    provenance: EpisodeProvenance
    span_count: int = 0
    declared_tool_count: int | None = None


@dataclass(slots=True)
class ControlMatch:
    """The full, inspectable verdict on one candidate."""

    trace_id: str
    accepted: bool
    score: float
    criteria_met: list[str] = field(default_factory=list)
    rejected_by: list[str] = field(default_factory=list)
    detail: dict[str, object] = field(default_factory=dict)

    def as_record(self) -> dict[str, object]:
        return {
            "trace_id": self.trace_id,
            "accepted": self.accepted,
            "score": round(self.score, 3),
            "criteria_met": list(self.criteria_met),
            "rejected_by": list(self.rejected_by),
            **self.detail,
        }


@dataclass(slots=True)
class ControlMiningResult:
    """Accepted controls plus the verdict on every candidate that was considered."""

    incident_id: str
    accepted_trace_ids: list[str] = field(default_factory=list)
    matches: list[ControlMatch] = field(default_factory=list)
    criteria_version: str = "nl2vf-control-match-v1"

    @property
    def considered(self) -> int:
        return len(self.matches)

    def as_record(self) -> dict[str, object]:
        return {
            "incident_id": self.incident_id,
            "criteria_version": self.criteria_version,
            "weights": dict(CRITERION_WEIGHTS),
            "min_accept_score": MIN_ACCEPT_SCORE,
            "required_any_criteria": sorted(REQUIRED_ANY_CRITERIA),
            "considered": self.considered,
            "accepted": list(self.accepted_trace_ids),
            "matches": [m.as_record() for m in self.matches],
        }


def _shape_is_similar(incident_span_count: int, candidate_span_count: int) -> bool:
    """Whether two traces are of comparable size.

    A 2x band, not an exact count: a control legitimately differs in step count (it is the run
    that does *not* hit the fault), so requiring equality would reject every real control.
    """
    if incident_span_count <= 0 or candidate_span_count <= 0:
        return False
    low, high = sorted((incident_span_count, candidate_span_count))
    return high <= low * 2


def _score_candidate(
    candidate: ControlCandidate,
    *,
    incident_workflow: str,
    incident_detection_ids: frozenset[str],
    failing_trace_ids: frozenset[str],
    declared_pairings: frozenset[str],
    incident_families: frozenset[str],
    incident_world: Mapping[str, object],
    reference_span_count: int,
) -> ControlMatch:
    match = ControlMatch(trace_id=candidate.trace_id, accepted=False, score=0.0)
    prov = candidate.provenance
    match.detail = {
        "scenario": prov.scenario,
        "role": prov.role,
        "family": prov.family,
        "world_shape": prov.world_shape(),
        "span_count": candidate.span_count,
    }

    # -- hard gates -------------------------------------------------------------------
    if candidate.trace_id in failing_trace_ids:
        match.rejected_by.append("is one of the incident's own failing traces")
    if candidate.workflow_name != incident_workflow:
        match.rejected_by.append(
            f"workflow_name {candidate.workflow_name!r} != incident's {incident_workflow!r}"
        )
    if candidate.outcome is not TraceOutcome.PASSING:
        label = candidate.outcome.value if candidate.outcome else "unlabelled"
        match.rejected_by.append(f"not a passing trace (labelled {label})")
    fired_cited = sorted(set(candidate.fired_detection_ids) & incident_detection_ids)
    if fired_cited:
        match.rejected_by.append(
            f"Detection(s) cited by this incident fired on it: {fired_cited}"
        )
    # The declared pairing is a hard gate whenever the incident declares one: the workload
    # records the exact intended control in the trace, so a candidate that is merely similar
    # is a mispairing, not a weaker match.
    if declared_pairings:
        if not prov.scenario:
            match.rejected_by.append(
                f"incident declares its paired control scenario(s) {sorted(declared_pairings)} "
                f"but this candidate's trace records no scenario to compare"
            )
        elif prov.scenario not in declared_pairings:
            match.rejected_by.append(
                f"scenario {prov.scenario!r} is not the control this incident declares "
                f"({sorted(declared_pairings)})"
            )
    if match.rejected_by:
        return match

    # -- scored affinity --------------------------------------------------------------
    if prov.scenario and prov.scenario in declared_pairings:
        match.criteria_met.append("declared_pairing")
    if prov.family and prov.family in incident_families:
        match.criteria_met.append("same_family")
    for criterion, key in (
        ("same_order_type", "order_type"),
        ("same_region", "region"),
        ("same_order_status", "order_status"),
    ):
        expected = incident_world.get(key)
        actual = prov.world_shape().get(key)
        if expected is not None and actual is not None and expected == actual:
            match.criteria_met.append(criterion)
    if _shape_is_similar(reference_span_count, candidate.span_count):
        match.criteria_met.append("similar_shape")

    match.score = sum(CRITERION_WEIGHTS[name] for name in match.criteria_met)
    if not REQUIRED_ANY_CRITERIA & set(match.criteria_met):
        match.rejected_by.append(
            f"meets none of {sorted(REQUIRED_ANY_CRITERIA)}: shares neither the declared "
            f"pairing nor the chaos family, so any resemblance is circumstantial "
            f"(criteria met: {match.criteria_met or 'none'})"
        )
        return match
    if match.score < MIN_ACCEPT_SCORE:  # pragma: no cover - unreachable with current weights
        match.rejected_by.append(
            f"affinity score {match.score:g} is below the floor {MIN_ACCEPT_SCORE:g}"
        )
        return match
    match.accepted = True
    return match


def rank_controls(
    incident_id: str,
    *,
    incident_workflow: str,
    incident_detection_ids: Sequence[str],
    failing_trace_ids: Sequence[str],
    failing_provenance: Sequence[EpisodeProvenance],
    candidates: Sequence[ControlCandidate],
    max_controls: int | None = None,
    reference_span_count: int = 0,
) -> ControlMiningResult:
    """Score every candidate against one incident and return the accepted controls.

    Deterministic: survivors are ordered by descending score and then by ``trace_id``
    ascending, so two runs over the same inputs accept the same controls in the same order --
    which the holdout split then depends on.

    Args:
        max_controls: cap on accepted controls. The highest-scoring are kept. ``None`` keeps
            all of them.
        reference_span_count: typical span count of the incident's failing traces, for the
            ``similar_shape`` criterion.
    """
    declared = frozenset(
        p.pairs_with for p in failing_provenance if p.pairs_with
    )
    families = frozenset(p.family for p in failing_provenance if p.family)
    world: dict[str, object] = {}
    for prov in failing_provenance:
        for key, value in prov.world_shape().items():
            if value is not None:
                world.setdefault(key, value)

    result = ControlMiningResult(incident_id=incident_id)
    for candidate in candidates:
        result.matches.append(
            _score_candidate(
                candidate,
                incident_workflow=incident_workflow,
                incident_detection_ids=frozenset(str(d) for d in incident_detection_ids),
                failing_trace_ids=frozenset(failing_trace_ids),
                declared_pairings=declared,
                incident_families=families,
                incident_world=world,
                reference_span_count=reference_span_count,
            )
        )
    result.matches.sort(key=lambda m: (-m.score, m.trace_id))
    accepted = [m for m in result.matches if m.accepted]
    if max_controls is not None:
        for surplus in accepted[max_controls:]:
            surplus.accepted = False
            surplus.rejected_by.append(
                f"capped at --controls {max_controls}; ranked {accepted.index(surplus) + 1}"
            )
        accepted = accepted[:max_controls]
    result.accepted_trace_ids = [m.trace_id for m in accepted]
    return result
