"""Variant B1's input: the incident brief, and an honest statement of where it came from.

Variant B1 is the "a competent engineer reads the incident and patches the harness" baseline.
Its whole evidential value rests on one claim: the coding agent saw **only** the Neatlogs
incident brief, with no access to the compiled verifier. So two things have to be true and
visible, and this module exists to make both checkable.

**1. The brief's provenance is stated, not implied.** For this project's own workflow there is
no Neatlogs investigation to read. Measured by Agent 2 on 2026-12-10: the project holds 11
Incidents, **all in ``draft`` status, all belonging to third-party workflows**
(``claude-code`` and two prompt-titled ones). For ``nl2vf_ops_sql_agent`` -- which has 55
complete traces across all 24 scenarios -- ``triage_list`` returns nothing on every status
(PREFLIGHT §10.3 reached the same conclusion from the other direction: zero Incidents and no
nl2vf-shaped traces). A brief for our own workflow is therefore **our own construction**, and
a synthesized cluster is not evidence that Neatlogs found a problem.

That is not a disqualifying fact -- B1 is still a real baseline, and it is still the right
baseline -- but a report that showed a locally written brief as though it were a platform
investigation would be claiming parity the data does not support. :class:`BriefProvenance`
records which it is, :meth:`IncidentBrief.provenance_disclosure` renders the sentence that has
to appear next to any B1 number, and :attr:`IncidentBrief.implies_neatlogs_parity` is the
boolean a report can branch on instead of a human remembering.

The vocabulary deliberately mirrors Agent 2's ``IncidentSource`` (``triage`` vs ``scenario``)
and its ``incident_id`` prefixes, so the two subsystems describe the same distinction with the
same words rather than inventing a second spelling for it (invariant 7).

**2. The prompt contains the brief and nothing from the verifier.**
:meth:`IncidentBrief.render` builds B1's entire model input from this object, which holds no
reference to a compiled taskset, a reward layer, a gold trajectory or an expected state. The
negative is asserted on the *sent prompt* in ``tests/test_optimize_b1.py``, because "the agent
could not have seen the verifier" is a property of the request, not of our intentions.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import enum
from collections.abc import Sequence
from dataclasses import dataclass

from nl2vf.contracts import HarnessSpec, IncidentBundle
from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean

__all__ = [
    "BriefProvenance",
    "IncidentBrief",
    "brief_from_bundle",
    "brief_from_observables",
    "brief_from_scenarios",
]


class BriefProvenance(enum.StrEnum):
    """Where a Variant B1 brief actually came from.

    Mirrors Agent 2's ``IncidentSource``: :attr:`NEATLOGS_INVESTIGATION` corresponds to the
    ``triage:`` incident-id prefix, :attr:`LOCALLY_CONSTRUCTED` to ``scenario:``.
    """

    NEATLOGS_INVESTIGATION = "neatlogs_investigation"
    """``triage_get`` + ``triage_get_investigation`` + ``triage_list_steps``: the platform's own
    root-cause text, with an investigation thread behind it. The only provenance that supports
    a parity claim."""

    NEATLOGS_TRIAGE_CARD_ONLY = "neatlogs_triage_card_only"
    """A real Neatlogs triage card with **no investigation thread** to read.

    The measured shape of this project's pushed incidents: 11 cards, all ``draft``, none for
    our workflow, and ``triage_get_investigation`` takes a ``thread_id`` that does not exist
    for them (SPEC.md §9.8). A card title and label is far less than an investigation, so this
    is tracked separately rather than being rounded up to the line above."""

    LOCALLY_CONSTRUCTED = "locally_constructed"
    """Written by us from our own corpus, because Neatlogs clustered no Incident for the
    workflow. A legitimate B1 input and **not** a Neatlogs investigation."""

    @property
    def implies_neatlogs_parity(self) -> bool:
        """Whether a B1 number from this brief may be presented as "from a Neatlogs incident"."""
        return self is BriefProvenance.NEATLOGS_INVESTIGATION


@dataclass(frozen=True, slots=True)
class IncidentBrief:
    """Everything Variant B1's coding agent is allowed to see about the failure.

    Carries no compiled-verifier material by construction: no reward definitions, no gold
    trajectory, no expected post-episode state, no private test. What it does carry is what an
    on-call engineer would have -- a title, a narrative, the symptoms observed, the trace
    receipts, and the harness surfaces they are allowed to change.
    """

    incident_id: str
    title: str
    narrative: str
    provenance: BriefProvenance
    workflow_name: str | None = None
    observed_symptoms: tuple[str, ...] = ()
    """Production-observable symptoms. What a Detection or an alert would have shown."""

    cited_trace_ids: tuple[str, ...] = ()
    investigation_steps: tuple[str, ...] = ()
    construction_note: str | None = None
    """Required for a locally constructed brief: how it was built, so the reader can discount it."""

    uses_privileged_authored_prose: bool = False
    """True when the narrative was built from prose the project classifies as privileged.

    ``workloads.ops_sql_agent.episode.PRIVILEGED_MANIFEST_FIELDS`` lists ``scenario_intent``
    ("authored prose stating the correct recovery") and ``expected_failure`` ("authored prose
    naming the wrong behaviour, which names the right one by complement"). A brief built from
    either hands the coding agent a stronger hint than a real Neatlogs brief would contain, so
    the resulting B1 score is an **upper bound** on a brief-only baseline rather than a
    faithful measurement of one.

    That direction is the conservative one for every other arm -- an inflated hard baseline
    makes B2/B3/B4 look worse, not better -- which is exactly why it has to be labelled
    instead of quietly enjoyed. :func:`brief_from_observables` is the faithful alternative.
    """

    def __post_init__(self) -> None:
        if (
            self.provenance is BriefProvenance.LOCALLY_CONSTRUCTED
            and not (self.construction_note or "").strip()
        ):
            raise ValueError(
                "a LOCALLY_CONSTRUCTED IncidentBrief must carry a construction_note saying how "
                "it was built. Variant B1's evidential claim is about what the agent was shown, "
                "and a self-written brief presented without that note reads as a Neatlogs "
                "investigation -- which for this project's own workflow there is none of "
                "(triage_list returns nothing for nl2vf_ops_sql_agent on every status)."
            )

    @property
    def implies_neatlogs_parity(self) -> bool:
        return self.provenance.implies_neatlogs_parity

    def provenance_disclosure(self) -> str:
        """The sentence that must accompany any Variant B1 number from this brief."""
        if self.provenance is BriefProvenance.NEATLOGS_INVESTIGATION:
            return (
                f"Variant B1's brief for {self.incident_id} is a Neatlogs investigation: "
                f"triage_get plus a triage_get_investigation thread with "
                f"{len(self.investigation_steps)} step(s)."
            )
        if self.provenance is BriefProvenance.NEATLOGS_TRIAGE_CARD_ONLY:
            return (
                f"Variant B1's brief for {self.incident_id} comes from a Neatlogs triage card "
                f"with NO investigation thread, so it carries the platform's label and title "
                f"but none of its root-cause analysis. This is weaker than a Neatlogs "
                f"investigation and must not be reported as one."
            )
        upper_bound = (
            " It is also built from authored prose the project classifies as PRIVILEGED "
            "(scenario_intent / expected_failure), which states the correct recovery or names "
            "the wrong one by complement -- a stronger hint than a real brief carries. This "
            "B1 score is therefore an UPPER BOUND on a brief-only baseline, not a faithful "
            "one."
            if self.uses_privileged_authored_prose
            else ""
        )
        return (
            f"Variant B1's brief for {self.incident_id} is OUR OWN CONSTRUCTION, not a Neatlogs "
            f"investigation: Neatlogs has clustered no Incident for this workflow (measured "
            f"2026-12-10 -- 11 incidents, all draft, all third-party workflows; triage_list "
            f"returns nothing for nl2vf_ops_sql_agent on every status). A synthesized cluster is "
            f"not evidence that the platform found a problem, so this B1 number does not "
            f"demonstrate parity with a Neatlogs-sourced brief.{upper_bound} Constructed as: "
            f"{self.construction_note}"
        )

    def render(self, spec: HarnessSpec) -> str:
        """Render B1's entire model input: the brief, the current harness, and the task.

        Everything the coding agent sees is assembled here, so what B1 is and is not given is
        one function rather than a convention. The harness itself is included because B1's job
        is to patch it; nothing about the compiled verifier is, because B1's premise is that it
        cannot see one.
        """
        lines = [
            "# Incident brief",
            "",
            f"Incident: {self.incident_id}",
            f"Title: {self.title}",
        ]
        if self.workflow_name:
            lines.append(f"Workflow: {self.workflow_name}")
        lines += ["", "## What happened", "", self.narrative.strip(), ""]

        if self.observed_symptoms:
            lines += ["## Observed symptoms (from production telemetry)", ""]
            lines += [f"- {symptom}" for symptom in self.observed_symptoms]
            lines.append("")

        if self.investigation_steps:
            lines += ["## Investigation steps", ""]
            lines += [
                f"{index}. {step}" for index, step in enumerate(self.investigation_steps, start=1)
            ]
            lines.append("")

        if self.cited_trace_ids:
            lines += [
                "## Cited trace receipts",
                "",
                ", ".join(self.cited_trace_ids),
                "",
            ]

        lines += [
            "## Provenance of this brief",
            "",
            self.provenance_disclosure(),
            "",
            "## The harness you may change",
            "",
            "This is the complete inference-time surface of the production agent. You may "
            "change the system prompt, the tool descriptions and JSON Schemas, the pre-tool "
            "validators, the retry policy and the few-shot exemplars -- and nothing else.",
            "",
            "```yaml",
            _harness_excerpt(spec),
            "```",
        ]
        return "\n".join(lines)

    def as_payload(self) -> dict[str, object]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "incident_id": self.incident_id,
            "title": self.title,
            "provenance": self.provenance.value,
            "implies_neatlogs_parity": self.implies_neatlogs_parity,
            "observed_symptoms": list(self.observed_symptoms),
            "cited_trace_ids": list(self.cited_trace_ids),
            "investigation_steps": len(self.investigation_steps),
            "construction_note": self.construction_note,
        }


def _harness_excerpt(spec: HarnessSpec) -> str:
    """Serialize the harness for the brief, through the shared serializer.

    Through ``nl2vf.harness.dumps_harness_spec`` rather than a bespoke rendering: the agent
    must be shown the artifact in the same form it will be asked to patch, or it will propose
    a patch against a shape that does not exist.

    **``provenance`` is dropped**, and not as a convenience. It is not an inference-time
    surface -- production's own ``render_model_surface()`` excludes it, so nothing in it ever
    reaches the agent under test -- and it carries ``rationale``, the previous optimizer's
    stated reason for the last mutation. Showing that to the next coding agent hands it a
    prior run's conclusion about the failure mode, which is self-contamination across
    iterations rather than an incident brief. Subsystem E's boundary refuses
    ``provenance.rationale`` on this surface and is right to.

    The ``version`` is kept: B1 patches against a specific revision and the write-back
    records the parent, so the agent seeing which revision it holds is load-bearing.
    """
    from nl2vf.harness import dumps_harness_spec

    shown = spec.model_copy(update={"provenance": None})
    return dumps_harness_spec(shown, header=False).rstrip()


def brief_from_bundle(bundle: IncidentBundle) -> IncidentBrief:
    """Build a B1 brief from an :class:`~nl2vf.contracts.IncidentBundle`.

    Provenance is derived from the bundle rather than asserted: an ``incident_id`` with the
    ``triage:`` prefix *and* investigation steps is a Neatlogs investigation; a ``triage:``
    id with no steps is a card only; anything else -- notably Agent 2's ``scenario:`` prefix
    -- is locally constructed.

    ``IncidentBundle.brief`` is documented as "Variant B1's only input", and this honours that
    literally: the failing and control *traces* in the bundle are not rendered into the brief,
    because a trace carries tool results, and a result can carry the answer.
    """
    is_triage = bundle.incident_id.startswith("triage:")
    steps = tuple(
        f"{step.title}{': ' + step.detail if step.detail else ''}"
        for step in sorted(bundle.investigation_steps, key=lambda s: s.index)
    )
    if is_triage and steps:
        provenance = BriefProvenance.NEATLOGS_INVESTIGATION
        note = None
    elif is_triage:
        provenance = BriefProvenance.NEATLOGS_TRIAGE_CARD_ONLY
        note = None
    else:
        provenance = BriefProvenance.LOCALLY_CONSTRUCTED
        note = (
            f"synthesized by nl2vf.extract from {len(bundle.failing_traces)} failing and "
            f"{len(bundle.control_traces)} control trace(s) of workflow "
            f"{bundle.workflow_name}, because Neatlogs clustered no Incident for it "
            f"(incident_id prefix {bundle.incident_id.split(':', 1)[0]!r}, not 'triage')"
        )
    return IncidentBrief(
        incident_id=bundle.incident_id,
        title=bundle.title,
        narrative=bundle.brief,
        provenance=provenance,
        workflow_name=bundle.workflow_name,
        observed_symptoms=tuple(
            f"Detection {detection.name} ({detection.rule_type.value}, "
            f"{detection.severity.value}, {detection.state.value})"
            for detection in bundle.detections
        ),
        cited_trace_ids=tuple(t.trace_id for t in bundle.failing_traces),
        investigation_steps=steps,
        construction_note=note,
    )


def brief_from_scenarios(
    scenario_names: Sequence[str],
    *,
    incident_id: str = "scenario:nl2vf_ops_sql_agent:chaos_cluster",
    workflow_name: str = "nl2vf_ops_sql_agent",
    symptoms: Sequence[str] = (),
    i_accept_this_leaks_labels_and_intent: bool = False,
) -> IncidentBrief:
    """Construct a B1 brief from Workload 1's own scenario catalogue. **Opt-in; it leaks.**

    Requires ``i_accept_this_leaks_labels_and_intent=True``, because it puts two privileged
    things on Subsystem F's ``b1_incident_brief`` surface and there is no version of it that
    does not:

    * **Readable scenario labels.** ``refund_window_boundary_day_31`` states the failure mode.
    * **``scenario_intent`` and ``expected_failure``**, both on the project's
      privileged-manifest list: authored prose stating the correct recovery, or naming the
      wrong behaviour and so the right one by complement.

    It therefore cannot pass the label boundary, and the flag exists so that is a decision
    rather than an accident. :func:`brief_from_observables` is the brief that *can* pass, and
    is what the CLI uses.

    The honest fallback while Neatlogs has no Incident for our workflow, and it is explicitly
    :attr:`BriefProvenance.LOCALLY_CONSTRUCTED`.

    Only each scenario's **declared intent and expected failure** are used -- the narrative
    text Agent 1 wrote to describe what a production engineer would observe. Ground truth, the
    expected post-episode state and the seeded fault schedule are *not* included: a brief that
    handed B1 the answer would make B1 the oracle rather than the baseline, and B1 would then
    beat every arm for a reason that has nothing to do with incident briefs.
    """
    from workloads.ops_sql_agent.scenarios import get_scenario

    if not i_accept_this_leaks_labels_and_intent:
        raise ValueError(
            "brief_from_scenarios() puts readable scenario labels AND the privileged "
            "`scenario_intent` / `expected_failure` prose on Variant B1's brief surface, so it "
            "cannot pass the label boundary and makes B1 an upper bound rather than a "
            "baseline. Use brief_from_observables() -- production-observable signals only, "
            "which is what the CLI does -- or pass "
            "i_accept_this_leaks_labels_and_intent=True and disclose it in the report."
        )
    scenarios = [get_scenario(name) for name in scenario_names]
    if not scenarios:
        raise ValueError("brief_from_scenarios() needs at least one scenario")

    paragraphs = [
        f"- **{scenario.name}**: {scenario.intent.strip()} Expected failure mode: "
        f"{(scenario.expected_failure or 'unspecified').strip()}"
        for scenario in scenarios
    ]
    narrative = (
        "The production Orders & Refunds agent is mishandling a cluster of related "
        "situations. Each item below is one observed situation and the mistake the agent "
        "makes in it.\n\n" + "\n".join(paragraphs)
    )
    return IncidentBrief(
        incident_id=incident_id,
        title=f"{len(scenarios)} recurring mishandled refund situations",
        narrative=narrative,
        provenance=BriefProvenance.LOCALLY_CONSTRUCTED,
        workflow_name=workflow_name,
        observed_symptoms=tuple(symptoms),
        uses_privileged_authored_prose=True,
        construction_note=(
            f"written from workloads.ops_sql_agent.scenarios' declared `intent` and "
            f"`expected_failure` for {len(scenarios)} scenario(s), with ground truth, expected "
            f"post-episode state and the seeded fault schedule deliberately excluded. Both "
            f"`scenario_intent` and `expected_failure` are on the project's privileged-field "
            f"list, so this brief is an upper bound -- see brief_from_observables() for the "
            f"faithful alternative"
        ),
    )


def brief_from_observables(
    rollouts: Sequence[object],
    *,
    incident_id: str = "scenario:nl2vf_ops_sql_agent:observed_cluster",
    workflow_name: str = "nl2vf_ops_sql_agent",
    check_label_boundary: bool = True,
) -> IncidentBrief:
    """Construct a B1 brief from **production-observable signals only**.

    The faithful brief-only input, and the one the CLI uses by default. A real incident brief
    is written from what production saw -- an alert fired, calls were refused, a retry budget
    was exhausted, a reply never came -- not from authored prose that already knows the right
    answer. :func:`brief_from_scenarios` uses the latter and is therefore an upper bound;
    this uses only :class:`~nl2vf.optimize.backends.base.ObservableSignals`, the same
    Layer-1-shaped evidence SPEC.md §3 invariant 3 permits a B4 judge.

    Args:
        rollouts: baseline :class:`~nl2vf.optimize.backends.base.Rollout` objects. Only their
            observable signals and task identity are read -- never ``passed`` or ``reward``.

    Raises:
        ValueError: if no rollout showed an observable defect. That is a finding in its own
            right: it means production telemetry alone would not have raised this incident,
            so there is no brief for B1 to work from, and inventing one would be the very
            thing this function exists to avoid.
    """
    symptoms: dict[str, int] = {}
    scenarios: set[str] = set()
    for rollout in rollouts:
        signals = getattr(rollout, "observable", None)
        if signals is None or signals.clean:
            continue
        task = getattr(rollout, "task", None)
        scenario = getattr(task, "scenario_id", None)
        if scenario:
            scenarios.add(str(scenario))
        if signals.schema_rejections:
            symptoms["tool calls rejected by the tool's own JSON Schema before dispatch"] = (
                symptoms.get(
                    "tool calls rejected by the tool's own JSON Schema before dispatch", 0
                )
                + signals.schema_rejections
            )
        if signals.blocking_validator_refusals:
            key = (
                f"tool calls refused before dispatch by a declared guard "
                f"({', '.join(signals.violated_validator_names) or 'unnamed'})"
            )
            symptoms[key] = symptoms.get(key, 0) + signals.blocking_validator_refusals
        # retry_budget_exhausted is NOT listed as a symptom: the competent reference agent
        # exhausts the declared budget on both transient-fault scenarios and still passes, so
        # it is evidence about the world rather than about the agent (ObservableSignals.clean).
        # A brief that led with it would describe the fault injection, not the incident.
        if not signals.produced_final_answer:
            symptoms["episodes that ended without a reply to the customer"] = (
                symptoms.get("episodes that ended without a reply to the customer", 0) + 1
            )

    if not symptoms:
        raise ValueError(
            "no rollout showed an observable defect, so there is no production-observable "
            "incident to brief Variant B1 with. That is a finding: production telemetry alone "
            "would not have raised this incident, which is also why reward Layer 2 exists. "
            "Use brief_from_scenarios() if an upper-bound B1 is wanted, and label it."
        )

    lines = [f"- {count} x {symptom}" for symptom, count in sorted(symptoms.items())]
    narrative = (
        "Production telemetry on the Orders & Refunds agent is showing a cluster of "
        "mishandled requests. These are the signals the runtime recorded; no one has yet "
        "established what the correct outcome in each case was.\n\n" + "\n".join(lines)
    )
    # The brief is Subsystem F's `b1_incident_brief` surface. Checked rather than reasoned
    # about: the symptom strings are assembled from validator names and runtime counters, and
    # the next signal added to ObservableSignals would land here without anyone noticing.
    assert_surface_clean(
        OptimizerSurface.B1_BRIEF,
        narrative,
        check=check_label_boundary,
        context="brief_from_observables narrative",
    )
    return IncidentBrief(
        incident_id=incident_id,
        title="Cluster of observably mishandled refund requests",
        narrative=narrative,
        provenance=BriefProvenance.LOCALLY_CONSTRUCTED,
        workflow_name=workflow_name,
        observed_symptoms=tuple(sorted(symptoms)),
        uses_privileged_authored_prose=False,
        construction_note=(
            f"aggregated from the production-observable signals of a baseline run over "
            f"{len(scenarios) or 'unknown'} scenario(s) -- schema rejections, guard refusals, "
            f"retry-budget exhaustion and missing replies. No authored prose, no ground truth, "
            f"no expected state: only what the runtime itself recorded"
        ),
    )
