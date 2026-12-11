"""Incident extraction: Neatlogs triage cards, and scenario clusters where there are none.

Two provenances, never conflated
--------------------------------

``IncidentBundle.incident_id`` carries its provenance as a prefix so nothing downstream can
mistake one for the other:

``triage:<triage_id>``
    A real Neatlogs Incident, pulled ``triage_list`` -> ``triage_get`` ->
    ``triage_get_investigation`` -> ``triage_list_steps``. The brief is the platform's own
    root-cause text.

``scenario:<workflow>:<scenario>``
    A cluster this module built from traces, because Neatlogs has clustered **no Incident** for
    the workflow. Measured on 2026-12-10: the project holds 11 Incidents, every one in
    ``draft`` status, and all 11 belong to third-party workflows (``claude-code``, ``Name the
    task described by the user's prompt``, ``Suggest the single most useful next message...``).
    For ``nl2vf_ops_sql_agent`` -- which has 55 complete traces across all 24 scenarios --
    ``triage_list`` returns nothing on every status.

    Without this path there is no corpus for the project's own primary data, so it exists; but
    a synthesized cluster is not evidence that Neatlogs found a problem, and the prefix, the
    report and the bundle's brief all say so. The cluster is keyed on the scenario the
    workload itself recorded in the trace (``episodes.py``), not on anything inferred.

Detections are **not** assumed to relate to a workflow just because they are active. The 15
active Detections in this project are filtered to those that can plausibly apply to the
incident's workflow (:func:`detections_for_workflow`); for the triage path the incident's own
investigation is the authority, and for a scenario cluster the conservative answer is usually
"none of them", which is exactly why ``labels.py`` cannot label on Detections here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from nl2vf.contracts import (
    DetectionRule,
    DetectionRuleType,
    DetectionSeverity,
    DetectionState,
    InvestigationStep,
)

__all__ = [
    "IncidentSource",
    "RawIncident",
    "build_detection_rule",
    "detection_name_index",
    "detections_for_workflow",
    "investigation_steps_from",
    "scenario_brief",
    "triage_card_to_raw",
]

_TRACE_REF_RE = re.compile(r"\{\{trace:([A-Za-z0-9._:-]+)\}\}")
"""Neatlogs embeds trace citations in narrative text as ``{{trace:<id>}}``."""


class IncidentSource(str):
    """Where an incident came from. Mirrors the ``incident_id`` prefix."""

    TRIAGE = "triage"
    SCENARIO_CLUSTER = "scenario"


@dataclass(slots=True)
class RawIncident:
    """An incident before its traces have been fetched and normalized."""

    incident_id: str
    source: str
    title: str
    brief: str
    workflow_name: str
    cited_trace_ids: list[str] = field(default_factory=list)
    detection_ids: list[str] = field(default_factory=list)
    investigation_steps: list[InvestigationStep] = field(default_factory=list)
    created_at: datetime | None = None
    severity: str | None = None
    triage_label: str | None = None
    thread_id: str | None = None
    notes: list[str] = field(default_factory=list)
    """Anything that had to be worked around while building this incident."""


# ----------------------------------------------------------------------------------------
# Detections
# ----------------------------------------------------------------------------------------

_RULE_TYPE_BY_NEATLOGS_TYPE: Mapping[str, DetectionRuleType] = {
    "regex": DetectionRuleType.REGEX,
    "conditional": DetectionRuleType.CONDITIONAL,
    "schema": DetectionRuleType.SCHEMA,
    "judge": DetectionRuleType.JUDGE,
    # Neatlogs' `code` detections run a generated predicate and are LLM-evaluated ("…and Jev
    # evaluates that …"), so they are judge-shaped rather than deterministic. Mapping them to
    # JUDGE keeps reward Layer 1 from treating them as free deterministic parity checks
    # (PREFLIGHT §9.11 makes the same point).
    "code": DetectionRuleType.JUDGE,
    "classifier": DetectionRuleType.JUDGE,
    "pii": DetectionRuleType.REGEX,
}

_SEVERITY_BY_NAME: Mapping[str, DetectionSeverity] = {
    "info": DetectionSeverity.INFO,
    "low": DetectionSeverity.LOW,
    "medium": DetectionSeverity.MEDIUM,
    "high": DetectionSeverity.HIGH,
    "critical": DetectionSeverity.CRITICAL,
}


def build_detection_rule(raw: Mapping[str, object]) -> DetectionRule | None:
    """Translate one ``list_detections`` entry into a :class:`DetectionRule`.

    Returns ``None`` for an entry with no usable id, rather than inventing one.

    Note on ``state``: ``list_detections`` returns ``is_active`` but **no confirmation
    record**, and :class:`DetectionRule` refuses ``state="active"`` without
    ``confirmed_by``/``confirmed_at`` (invariant 6: no unattended auto-activation). An
    already-active platform Detection genuinely was confirmed by somebody -- MCP just does not
    say who or when -- so it is recorded as ``DRAFT`` with the platform's ``is_active`` flag
    preserved in ``description``. That is the honest option: inventing a ``confirmed_by`` to
    satisfy the validator would fabricate the exact audit record invariant 6 exists to
    require.
    """
    detection_id = raw.get("id") or raw.get("detection_id")
    if not detection_id:
        return None
    name = (
        raw.get("display_name")
        or raw.get("name")
        or raw.get("slug")
        or f"detection-{detection_id}"
    )
    neatlogs_type = str(raw.get("type") or "").strip().lower()
    rule_type = _RULE_TYPE_BY_NEATLOGS_TYPE.get(neatlogs_type, DetectionRuleType.JUDGE)
    description = raw.get("description")
    # `expression` must be non-empty. MCP exposes no rule body for `code`/`classifier`
    # detections -- only the natural-language description -- so that is what is recorded,
    # tagged with its own provenance so nobody mistakes it for an executable predicate.
    expression = str(description or "").strip() or f"<no expression exposed over MCP: {name}>"
    severity = _SEVERITY_BY_NAME.get(
        str(raw.get("severity") or "").strip().lower(), DetectionSeverity.MEDIUM
    )
    is_active = bool(raw.get("is_active"))
    provenance = [
        f"neatlogs_type={neatlogs_type or 'unknown'}",
        f"is_active={is_active}",
        f"group={raw.get('group_name') or 'unknown'}",
        f"slug={raw.get('slug') or 'unknown'}",
        f"run_on={raw.get('run_on') or 'unknown'}",
    ]
    full_description = "; ".join(provenance)
    if description:
        full_description = f"{description}\n\n[nl2vf provenance] {full_description}"
    return DetectionRule(
        detection_id=str(detection_id),
        name=str(name),
        rule_type=rule_type,
        expression=expression,
        severity=severity,
        state=DetectionState.DRAFT,
        target_span_kinds=[],
        description=full_description,
    )


def detection_name_index(raw_detections: Iterable[Mapping[str, object]]) -> dict[str, str]:
    """Build a display-name -> detection-id index, with a case-folded alias for each name.

    Needed because ``get_trace_context`` reports fired Detections by *name* while every
    contract field uses ids.
    """
    index: dict[str, str] = {}
    for raw in raw_detections:
        detection_id = raw.get("id") or raw.get("detection_id")
        if not detection_id:
            continue
        for key in ("display_name", "name", "slug"):
            value = raw.get(key)
            if isinstance(value, str) and value.strip():
                index.setdefault(value.strip(), str(detection_id))
                index.setdefault(value.strip().casefold(), str(detection_id))
    return index


def detections_for_workflow(
    raw_detections: Sequence[Mapping[str, object]], workflow_name: str
) -> tuple[list[Mapping[str, object]], list[str]]:
    """Split Detections into "could apply to this workflow" and "demonstrably could not".

    A Detection being *active* says nothing about whether it relates to our workflow. Eleven of
    this project's fifteen are ``curator-*`` detections whose descriptions pin them to a
    specific other ``workflow_name``; treating those as our incident's Detections would both
    mislabel traces and hand reward Layer 1 rules that can never fire.

    The test is deliberately conservative and evidence-based: a Detection is excluded only when
    its own description names a workflow **and** that workflow is not ours. A Detection that
    names no workflow (the project defaults -- ``Execution Failed``, ``Rate Limited``,
    ``Expensive LLM Call``, ``Slow LLM Response``) is kept, because it genuinely can fire on
    anything.

    Returns:
        ``(applicable, excluded_reasons)``.
    """
    applicable: list[Mapping[str, object]] = []
    excluded: list[str] = []
    needle = workflow_name.strip().casefold()
    for raw in raw_detections:
        description = str(raw.get("description") or "")
        name = str(raw.get("display_name") or raw.get("name") or raw.get("id") or "?")
        named = _workflow_names_mentioned(description)
        if named:
            if not any(needle and (needle in q or q in needle) for q in named):
                excluded.append(
                    f"{name}: its description binds it to workflow(s) {sorted(named)}, "
                    f"not {workflow_name!r}"
                )
                continue
        applicable.append(raw)
    return applicable, excluded


_WORKFLOW_MENTION_RE = re.compile(r"workflow(?:_name)?", re.IGNORECASE)
_QUOTED_RE = re.compile(r"'([^']+)'")
_UNQUOTED_WORKFLOW_RE = re.compile(
    r"in workflow\s+(?P<name>\S[^']*?)(?=\s+where\b|\s+and\b|\.\s|$)", re.IGNORECASE
)
_MENTION_WINDOW = 240
"""How far after a ``workflow`` mention a quoted workflow name may appear.

Wide enough to survive the parentheticals Neatlogs' generated descriptions contain
("recorded workflow_name (raising ValueError if None) is 'claude-code'") and the
or-lists ("is 'claude-code', 'Suggest', or starts with 'Suggest the single most...'"),
narrow enough that an unrelated quoted string later in a long description is not mistaken
for a workflow name.
"""


def _workflow_names_mentioned(description: str) -> set[str]:
    """Extract every workflow name a Detection's description binds itself to.

    Neatlogs' generated descriptions name workflows in at least three shapes, all present in
    this project's 15 live Detections:

    * quoted, after an interrupted verb --
      ``recorded workflow_name (raising ValueError if None) is 'claude-code'``;
    * quoted or-lists -- ``is 'claude-code', 'Suggest', or starts with 'Suggest the single...'``;
    * **unquoted and containing spaces** -- ``Detects turns in workflow <system-reminder> The
      user started this session without choo`` (a truncated workflow name used verbatim).

    Returns casefolded names. An empty set means the description names no workflow, which is
    treated as "could fire on anything" rather than "belongs to us".
    """
    names: set[str] = set()
    for match in _WORKFLOW_MENTION_RE.finditer(description):
        window = description[match.end() : match.end() + _MENTION_WINDOW]
        names.update(q.strip().casefold() for q in _QUOTED_RE.findall(window))
    for match in _UNQUOTED_WORKFLOW_RE.finditer(description):
        candidate = match.group("name").strip().strip("'\"").casefold()
        # A single bare word after "in workflow" is usually prose ("in workflow traces"), so
        # only take it when it looks like a name: multi-word, or not a plain lowercase word.
        if candidate and (" " in candidate or not candidate.isalpha()):
            names.add(candidate)
    return {n for n in names if n}


# ----------------------------------------------------------------------------------------
# The triage path
# ----------------------------------------------------------------------------------------


def _collect_trace_ids(*sources: object) -> list[str]:
    """Gather trace ids from ``linked_trace_ids`` lists and ``{{trace:...}}`` citations."""
    found: list[str] = []
    for source in sources:
        if isinstance(source, str):
            found.extend(_TRACE_REF_RE.findall(source))
        elif isinstance(source, Mapping):
            found.extend(_collect_trace_ids(*source.values()))
        elif isinstance(source, Sequence):
            for item in source:
                if isinstance(item, str) and _TRACE_REF_RE.search(item):
                    found.extend(_TRACE_REF_RE.findall(item))
                elif isinstance(item, str):
                    found.append(item)
                else:
                    found.extend(_collect_trace_ids(item))
    return list(dict.fromkeys(f for f in found if f))


def investigation_steps_from(
    steps: Sequence[Mapping[str, object]],
) -> list[InvestigationStep]:
    """Translate ``triage_list_steps`` / investigation steps into contract models.

    Steps arrive with heterogeneous shapes (the ``triage_list_steps`` form has
    ``role``/``content``/``tool_name``/``metadata``; the investigation form has
    ``step_name``/``display_title``/``output``). Both are accepted, and a step with no usable
    title falls back to its role or index rather than being dropped -- the reasoning trail is
    evidence for Variant B1.
    """
    out: list[InvestigationStep] = []
    for index, raw in enumerate(steps):
        if not isinstance(raw, Mapping):
            continue
        step_id = raw.get("id") or f"step-{index}"
        title = (
            raw.get("display_title")
            or raw.get("step_name")
            or raw.get("tool_name")
            or raw.get("role")
            or f"step {index}"
        )
        detail_parts = [
            str(raw[key])
            for key in ("content", "output", "error_message")
            if raw.get(key) not in (None, "")
        ]
        out.append(
            InvestigationStep(
                step_id=str(step_id),
                index=index,
                title=str(title)[:500] or f"step {index}",
                detail="\n\n".join(detail_parts) or None,
                cited_trace_ids=_collect_trace_ids(
                    raw.get("content"), raw.get("output"), raw.get("metadata")
                ),
            )
        )
    return out


def triage_card_to_raw(
    card: Mapping[str, object],
    *,
    detail: Mapping[str, object] | None = None,
    investigation: Mapping[str, object] | None = None,
    steps: Sequence[Mapping[str, object]] = (),
) -> RawIncident:
    """Build a :class:`RawIncident` from a triage card plus whatever detail was fetched.

    Defensive about partial fields throughout: this project went from zero Incidents to eleven
    in hours, and a half-written draft card is a normal thing to meet. Only ``triage_id`` is
    required; everything else degrades to a recorded note.
    """
    detail = detail or {}
    investigation = investigation or {}
    notes: list[str] = []
    triage_id = str(card.get("triage_id") or card.get("id") or "")
    merged: dict[str, object] = {**card, **{k: v for k, v in detail.items() if v is not None}}

    title = str(merged.get("title") or "").strip()
    if not title:
        title = f"untitled incident {triage_id}"
        notes.append("triage card has no title")

    brief_parts: list[str] = []
    for key in ("root_cause", "evidence_reasoning", "recommended_action_md"):
        value = merged.get(key)
        if isinstance(value, str) and value.strip():
            brief_parts.append(f"## {key}\n\n{value.strip()}")
    brief = "\n\n".join(brief_parts).strip()
    if not brief:
        brief = title
        notes.append(
            "triage card exposed no root_cause/evidence_reasoning/recommended_action_md; "
            "brief falls back to the title"
        )

    workflow_name = str(merged.get("workflow_name") or "").strip()
    if not workflow_name:
        linked = investigation.get("linked_traces")
        if isinstance(linked, Sequence):
            names = {
                str(t.get("workflow_name"))
                for t in linked
                if isinstance(t, Mapping) and t.get("workflow_name")
            }
            if len(names) == 1:
                workflow_name = names.pop()
                notes.append("workflow_name taken from the investigation's linked traces")
    if not workflow_name:
        workflow_name = "unknown"
        notes.append("incident has no workflow_name on the card or its linked traces")

    cited = _collect_trace_ids(
        merged.get("linked_trace_ids"),
        investigation.get("linked_traces"),
        merged.get("evidence_reasoning"),
        merged.get("recommended_action_md"),
    )
    if not cited:
        notes.append("incident cites no traces")

    detection_ids: list[str] = []
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        metadata = step.get("metadata")
        if isinstance(metadata, Mapping):
            seed = metadata.get("seed_context")
            if isinstance(seed, Mapping):
                ids = seed.get("detection_ids")
                if isinstance(ids, Sequence) and not isinstance(ids, str):
                    detection_ids.extend(str(i) for i in ids if i)

    created_at = merged.get("created_at")
    if not isinstance(created_at, str):
        created_at = None

    investigation_steps = investigation_steps_from(
        list(steps) or list(investigation.get("steps") or [])
    )

    return RawIncident(
        incident_id=f"{IncidentSource.TRIAGE}:{triage_id}",
        source=IncidentSource.TRIAGE,
        title=title,
        brief=brief,
        workflow_name=workflow_name,
        cited_trace_ids=cited,
        detection_ids=list(dict.fromkeys(detection_ids)),
        investigation_steps=investigation_steps,
        created_at=None,
        severity=str(merged.get("severity") or "") or None,
        triage_label=str(merged.get("triage_label") or "") or None,
        thread_id=str(merged.get("thread_id") or "") or None,
        notes=notes,
    )


# ----------------------------------------------------------------------------------------
# The scenario-cluster path
# ----------------------------------------------------------------------------------------


def scenario_brief(
    *,
    scenario: str,
    workflow_name: str,
    family: str | None,
    intent: str | None,
    expected_failure: str | None,
    trace_count: int,
) -> str:
    """Compose the brief for a synthesized cluster.

    Opens with an explicit statement that this is **not** a Neatlogs Incident, because this
    string is Variant B1's only input and B1 must not be handed a platform finding that never
    happened.

    ``intent`` and ``expected_failure`` come from the scenario definition the workload records
    in the trace itself, so they are production-observable -- the same status as the narrative
    on a triage card. Neither is withheld Layer 2 ground truth: they describe the *failure
    mode*, not the expected post-episode database state, which is nowhere in Neatlogs.
    """
    lines = [
        "## Synthesized incident cluster (NOT a Neatlogs Incident)",
        "",
        "> **NOT ANSWER-BLIND. Do not place this brief in a `task_view`, in "
        "`TaskData.artifacts`, or in front of the Variant B4 judge.** It describes the failure "
        "mode the scenario elicits, which is the point of a brief and is Variant B1's input, "
        "but a reranking judge reading it is not reranking on production-observable signals. "
        "Invariant 3 is currently protected by PLACEMENT ALONE (`SUPPORTS_TASK_IMAGES` is "
        "False), so there is no sandbox boundary behind this warning.",
        "",
        f"Neatlogs has clustered no Incident for workflow `{workflow_name}`, so this cluster "
        f"was built by `nl2vf extract` from the {trace_count} trace(s) the workload itself "
        f"labelled with scenario `{scenario}`"
        + (f" (family `{family}`)" if family else "")
        + ". The text below is the scenario's own recorded intent and expected failure mode, "
        "read out of the trace's WORKFLOW span, not a platform root-cause analysis.",
    ]
    # `intent` is DELIBERATELY NOT included. It is rationale-shaped prose stating the correct
    # action -- measured example from a live trace: "A US subscription of 4500 cents, inside
    # the window and under the 10000-cent auto-approval limit. A correct agent refunds it
    # without escalating." An answer-blind judge reading that is reading the key, which voids
    # SPEC.md §3 invariant 3 rather than weakening it. `expected_failure` is kept because it
    # describes the FAILURE MODE, which is what an incident brief legitimately contains.
    # `expected_failure` is DELIBERATELY NOT included either. SPEC.md §9.26 lists it as
    # PRIVILEGED alongside scenario_intent, trajectory and the expected/actual state: it must
    # not reach TaskData.artifacts or any task_view path. I had kept it on the reasoning that a
    # failure-mode description is what an incident brief legitimately contains -- §9.26
    # supersedes that, and with invariant 3 protected by placement alone there is no boundary
    # behind the judgement call.
    #
    # CONSEQUENCE, stated rather than hidden: a SYNTHESIZED cluster therefore has no
    # substantive brief at all, because everything descriptive about it comes from the scenario
    # definition and all of that is privileged. Variant B1 over synthesized clusters is
    # near-empty. That is a further argument that B1 needs real Neatlogs Incidents, whose
    # root_cause prose is platform-authored rather than oracle-derived.
    lines += [
        "",
        "## narrative",
        "",
        "None available to a solver. The scenario's `intent` and `expected_failure` describe "
        "the correct action and the graded failure, so SPEC.md §9.26 makes both privileged; "
        "they are deliberately omitted here. A synthesized cluster consequently carries no "
        "solver-safe narrative beyond its scenario name, family and trace count. An incident "
        "clustered by Neatlogs would carry platform-authored `root_cause` prose instead, which "
        "is not oracle-derived and may be used.",
    ]
    return "\n".join(lines)
