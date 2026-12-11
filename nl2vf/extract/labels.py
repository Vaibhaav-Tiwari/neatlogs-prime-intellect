"""Deciding whether a trace is ``failing`` or ``passing``, and recording why.

The spec's definition does not survive contact with the data
------------------------------------------------------------

``TraceOutcome`` is documented as "did the incident's Detections fire on it?", and §5.B's
control-mining step says to find traces "where the incident's Detections did **NOT** fire".
Measured against the live corpus, that criterion carries **no signal at all** for this
project's own workflow:

* The project has **15 active Detections**. Eleven are ``curator-*`` code detections whose own
  descriptions bind them to someone else's workflows (``claude-code``, ``Name the task
  described by the user's prompt``, ``Suggest the single most useful next message...``). They
  cannot fire on ``nl2vf_ops_sql_agent`` by construction.
* Of the remaining four project defaults, three target ``span_types: ["LLM"]`` thresholds
  (``Expensive LLM Call`` > $0.50, ``Slow LLM Response`` > 10 s, ``Rate Limited``) and one is
  ``Execution Failed`` -- "status = ERROR on any span".
* Across all 55 live ``nl2vf_ops_sql_agent`` traces, the **only** Detection that ever fires is
  ``Execution Failed``, on 8 traces. All 8 are chaos episodes with an *injected* HTTP 429/503.

So ``Execution Failed`` does not mark an agent mistake -- it marks the chaos injection, which
is a property of the scenario, not of the agent's behaviour. Worse, it is actively misleading:
trace ``7c0510d6…`` fires ``Execution Failed`` and the agent in it behaved **correctly** (it
retried the 429, read the order, refunded, audited). Meanwhile the four most interesting
failure modes -- refunding a 31-day-old order under a 30-day window, refunding a disputed
order, double-refunding, under-paying on truncated retrieval -- produce **no errored span and
no Detection whatsoever**.

Labelling on Detections would therefore have put a correct episode in ``failing`` and every
genuine policy violation in ``passing``. That is not a tuning problem; it inverts the corpus.

What is used instead
--------------------

An **ordered, recorded policy**. Each source is tried in turn, and the one that answered is
written onto the trace (``attributes["nl2vf.label_provenance"]``) and into the extraction
report, so every label in the corpus is auditable back to its reason:

=======================  ============================================================
Source                   Rule
=======================  ============================================================
``incident_detections``  A Detection **the incident itself cites** fired -> ``failing``.
                         The spec's criterion, kept and used first, because where it
                         does discriminate it is the right answer.
``episode_role``         The workload's own ``role=chaos|control`` marker (see
                         ``episodes.py``): chaos -> ``failing``, control -> ``passing``.
``unlabelled``           Nothing identified it. The trace is **not** given a label;
                         the caller excludes it and reports it.
=======================  ============================================================

What ``episode_role`` means, precisely
--------------------------------------

It labels the **arm**, not a verdict. ``failing`` means "this trace is a run of the scenario
under which the incident's failure mode is reachable", and ``passing`` means "this is the
matched healthy run". It does *not* claim the agent erred on this particular rollout.

That is the correct semantics for building a taskset, and it is deliberately weaker than a
verdict. A compiled task's job is to re-run the chaos world and grade the attempt against
withheld Layer 2 assertions; whether the *recorded* rollout happened to succeed changes
nothing about the task. Conversely the control arm measures non-regression and over-refusal.
Asserting more than this from Neatlogs alone is not possible: **the traces carry no
pass/fail verdict**. The expected post-episode state lives only in the workload's episode
manifests, which are a test oracle and gitignored, so no amount of MCP reading recovers it.

Anything downstream that needs a true verdict must obtain it from reward Layer 2 at grading
time, not from this label. :data:`LABEL_CAVEAT` is attached to every ``episode_role`` label so
that constraint travels with the data.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nl2vf.contracts import TraceClass, TraceOutcome
from nl2vf.extract.episodes import EpisodeProvenance, EpisodeRole

__all__ = [
    "LABEL_CAVEAT",
    "TRACE_CLASS_CAVEAT",
    "LabelSource",
    "TraceLabel",
    "label_trace",
    "resolve_detection_ids",
]

TRACE_CLASS_CAVEAT = (
    "trace_class is AGENT-RELATIVE: it describes a (scenario, agent, seed) triple, not the "
    "scenario. The same scenario yields 'incident' under a weak agent and 'chaos_survived' "
    "under a strong one (measured: reference-competent gave 12 chaos_survived, "
    "reference-careless gave 12 incident, over the same catalogue). Never read a scenario-level "
    "verdict from it; saturation lives only on ScenarioBaselineSummary over k>=5 seeds for a "
    "NAMED baseline, and is None rather than False below that so a thin sample cannot read as "
    "a measured negative."
)
"""Attached to every ``trace_class``-derived label so the relativity travels with the data."""

LABEL_CAVEAT = (
    "outcome labels the scenario ARM, not a verdict on this rollout: 'failing' means the "
    "incident's failure mode is reachable in this world, not that the agent erred here. "
    "Neatlogs records no pass/fail verdict for these traces. A true verdict must come from "
    "reward Layer 2 at grading time."
)


class LabelSource(str):
    """Which rule produced a label."""

    TRACE_CLASS = "trace_class"
    INCIDENT_DETECTIONS = "incident_detections"
    EPISODE_ROLE = "episode_role"
    UNLABELLED = "unlabelled"


@dataclass(frozen=True, slots=True)
class TraceLabel:
    """A label plus the complete reason for it."""

    outcome: TraceOutcome | None
    """``None`` when no source could label the trace. The caller must then exclude it."""
    source: str
    detail: str
    trace_class: TraceClass | None = None
    """The richer 2x2 class, when the manifest recorded one. Carries ``agent_id``/``seed``."""
    agent_id: str | None = None
    """Who produced the episode. ``TraceClass`` is uninterpretable without it."""
    seed: int | None = None
    fired_detection_ids: tuple[str, ...] = ()
    """Resolved ids of Detections that fired, whether or not they drove the label."""
    matched_incident_detection_ids: tuple[str, ...] = ()
    """The subset that the incident itself cites -- the only subset that can set ``failing``."""

    def provenance(self) -> dict[str, object]:
        """The dict recorded on the normalized trace's root span."""
        record: dict[str, object] = {
            "outcome": self.outcome.value if self.outcome else None,
            "source": self.source,
            "detail": self.detail,
            "fired_detection_ids": list(self.fired_detection_ids),
            "matched_incident_detection_ids": list(self.matched_incident_detection_ids),
        }
        if self.trace_class is not None:
            record["trace_class"] = self.trace_class.value
            record["agent_id"] = self.agent_id
            record["seed"] = self.seed
            record["caveat"] = TRACE_CLASS_CAVEAT
        elif self.source == LabelSource.EPISODE_ROLE:
            record["caveat"] = LABEL_CAVEAT
        return record


def resolve_detection_ids(
    fired: Sequence[object], detections_by_name: Mapping[str, str]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Resolve ``get_trace_context``'s fired-Detection **names** to Detection ids.

    ``get_trace_context`` returns ``detections`` as a list of display *names*
    (``["Execution Failed"]``), not ids, while ``ForensicTrace.fired_detection_ids`` and
    ``DetectionRule.detection_id`` are ids. ``list_detections`` is the only thing that bridges
    them, which is a second reason to call it beyond "list the active rules".

    (``search_traces`` also has a ``detections`` field, but it is empty on all 55 live traces
    including the 8 that genuinely fired one -- so it cannot be used for this, and §9.8's
    suggestion to negate client-side on the search result's ``detections`` array does not work
    against real data.)

    Returns:
        ``(resolved_ids, unresolved_names)``. An unresolved name is kept and reported rather
        than dropped: it means ``list_detections`` and the trace disagree, which is worth
        knowing.
    """
    resolved: list[str] = []
    unresolved: list[str] = []
    for entry in fired:
        if isinstance(entry, Mapping):
            detection_id = entry.get("id") or entry.get("detection_id")
            name = entry.get("display_name") or entry.get("name")
            if detection_id:
                resolved.append(str(detection_id))
                continue
            entry = name
        if not isinstance(entry, str) or not entry.strip():
            continue
        name = entry.strip()
        detection_id = detections_by_name.get(name) or detections_by_name.get(name.casefold())
        if detection_id:
            resolved.append(str(detection_id))
        else:
            unresolved.append(name)
    return tuple(dict.fromkeys(resolved)), tuple(dict.fromkeys(unresolved))


def label_trace(
    *,
    fired_detection_ids: Sequence[str] = (),
    incident_detection_ids: Sequence[str] = (),
    provenance: EpisodeProvenance | None = None,
    unresolved_detection_names: Sequence[str] = (),
    trace_class: TraceClass | None = None,
    agent_id: str | None = None,
    seed: int | None = None,
) -> TraceLabel:
    """Apply the ordered label policy to one trace.

    Args:
        fired_detection_ids: ids of Detections that fired on this trace.
        incident_detection_ids: ids of Detections the incident cites. Only these can set
            ``failing`` -- an unrelated Detection firing says nothing about this incident, and
            this project has 15 active Detections that mostly belong to other workflows.
        provenance: episode provenance recovered from the trace's own spans.
        unresolved_detection_names: fired names ``list_detections`` could not resolve.
        trace_class: the manifest's recorded 2x2 class. **Highest precedence**, because it is
            the only source that knows whether the agent actually passed.
        agent_id: who produced the episode. Required with ``trace_class``.
        seed: the episode seed, recorded alongside.

    Raises:
        ValueError: if ``trace_class`` is given without ``agent_id``. The classification is
            agent-relative and uninterpretable without the identity that produced it, which is
            why :class:`~nl2vf.contracts.ForensicTrace` refuses the same combination.
    """
    if trace_class is not None and not agent_id:
        raise ValueError(
            f"trace_class={trace_class.value!r} was given without agent_id. TraceClass is "
            f"AGENT-RELATIVE -- the same scenario yields 'incident' under one agent and "
            f"'chaos_survived' under another -- so a class with no named agent cannot be "
            f"interpreted and must not be recorded."
        )

    if trace_class is not None:
        return TraceLabel(
            outcome=trace_class.outcome,
            source=LabelSource.TRACE_CLASS,
            detail=(
                f"episode manifest records trace_class={trace_class.value!r} for agent "
                f"{agent_id!r} (seed {seed}); chaos_injected="
                f"{trace_class.chaos_injected}, agent_passed={trace_class.agent_passed}, so "
                f"outcome={trace_class.outcome.value!r}"
            ),
            trace_class=trace_class,
            agent_id=agent_id,
            seed=seed,
            fired_detection_ids=tuple(dict.fromkeys(str(d) for d in fired_detection_ids)),
        )

    fired = tuple(dict.fromkeys(str(d) for d in fired_detection_ids))
    cited = {str(d) for d in incident_detection_ids}
    matched = tuple(d for d in fired if d in cited)

    if matched:
        return TraceLabel(
            outcome=TraceOutcome.FAILING,
            source=LabelSource.INCIDENT_DETECTIONS,
            detail=(
                f"{len(matched)} Detection(s) cited by this incident fired on the trace: "
                f"{list(matched)}"
            ),
            fired_detection_ids=fired,
            matched_incident_detection_ids=matched,
            agent_id=agent_id,
            seed=seed,
        )

    if provenance is not None and provenance.role in (EpisodeRole.CHAOS, EpisodeRole.CONTROL):
        is_chaos = provenance.role == EpisodeRole.CHAOS
        unrelated = ""
        if fired:
            unrelated = (
                f" {len(fired)} unrelated Detection(s) fired and were recorded but not used "
                f"for labelling: {list(fired)}."
            )
        unresolved_note = ""
        if unresolved_detection_names:
            unresolved_note = (
                f" Fired names absent from list_detections: "
                f"{sorted(unresolved_detection_names)}."
            )
        return TraceLabel(
            outcome=TraceOutcome.FAILING if is_chaos else TraceOutcome.PASSING,
            source=LabelSource.EPISODE_ROLE,
            detail=(
                f"workload instrumentation declares role={provenance.role!r} for scenario "
                f"{provenance.scenario!r} (sources: {provenance.sources}); no Detection cited "
                f"by this incident fired.{unrelated}{unresolved_note}"
            ),
            fired_detection_ids=fired,
            matched_incident_detection_ids=(),
            agent_id=agent_id,
            seed=seed,
        )

    return TraceLabel(
        outcome=None,
        source=LabelSource.UNLABELLED,
        detail=(
            "no Detection cited by this incident fired and the trace carries no episode role "
            "marker, so neither label can be justified; excluded from the corpus rather than "
            "guessed at"
        ),
        fired_detection_ids=fired,
        matched_incident_detection_ids=(),
        agent_id=agent_id,
        seed=seed,
    )
