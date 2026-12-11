"""The ``nl2vf extract`` pipeline (SPEC.md §5 Subsystem B).

Order of operations, and why:

1. **Detections** (``list_detections``) -- needed first, because fired Detections arrive on
   traces as display *names* and only this call maps them to ids.
2. **Incidents** -- real triage cards across *every* status (``triage_list`` defaults to
   ``open`` and would hide all of this project's, which are all ``draft``), then their
   investigations and steps.
3. **Candidate traces** (``search_traces``) -- one sweep per workflow, which both supplies
   control candidates and, where triage clustered nothing, supplies the traces that
   scenario clusters are built from.
4. **Normalization** (``get_trace_context`` per trace, all span pages) -- with labels assigned
   by the recorded policy in ``labels.py``.
5. **Control mining** -- per incident, against the explicit criteria in ``controls.py``.
6. **Split and seal** -- stratified 60/40 by ``(incident, outcome)``, then
   ``nl2vf.firewall.write_holdout_lock``.
7. **Report** -- an ``extraction_report.json`` sidecar recording every label's reason, every
   control verdict, every anomaly and everything that could not be extracted.

Nothing here reads ``workloads/``. The episode manifests there are a **test oracle**; the
extractor must work from Neatlogs alone or it is not measuring the production surface.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import (
    SCHEMA_VERSION,
    DetectionRule,
    ForensicTrace,
    IncidentBundle,
    TraceClass,
    TraceOutcome,
    WorkloadId,
)
from nl2vf.extract.controls import ControlCandidate, ControlMiningResult, rank_controls
from nl2vf.extract.episodes import EpisodeProvenance, parse_episode_provenance
from nl2vf.extract.errors import (
    ExtractionError,
    IncompleteTraceError,
    McpError,
    SpanTreeError,
)
from nl2vf.extract.incidents import (
    IncidentSource,
    RawIncident,
    build_detection_rule,
    detection_name_index,
    detections_for_workflow,
    scenario_brief,
    triage_card_to_raw,
)
from nl2vf.extract.labels import LabelSource, TraceLabel, label_trace, resolve_detection_ids
from nl2vf.extract.manifest import (
    OPS_SQL_AGENT_V1_WORKFLOW,
    ManifestSelection,
    assert_pair_level_clock,
    cross_check,
    load_manifest,
    select_trace_ids,
)
from nl2vf.extract.mcp import NeatlogsMcpClient
from nl2vf.extract.normalize import NormalizedTrace, normalize_trace
from nl2vf.extract.split import SplitPlan, Stratum, plan_split

__all__ = [
    "WORKFLOWS_BY_WORKLOAD",
    "ExtractionResult",
    "ExtractionSettings",
    "extract",
]

WORKFLOWS_BY_WORKLOAD: Mapping[WorkloadId, str] = {
    WorkloadId.OPS_SQL_AGENT: "nl2vf_ops_sql_agent",
    WorkloadId.ORGANIC_CODE_AGENT: "nl2vf_organic_code_agent",
}
"""The stable ``workflow_name`` each workload instruments itself with.

``nl2vf_ops_sql_agent`` is verified live (55 traces). ``nl2vf_organic_code_agent`` is the name
Workload 2 declares; it had emitted nothing at the time of writing, which the report states
rather than silently returning an empty corpus.
"""

_DEFAULT_SEARCH_QUERIES: tuple[str, ...] = (
    "refund",
    "order",
    "policy",
    "ticket",
    "escalate",
    "error",
)
"""Several broad queries, union'd.

``search_traces`` *requires* a ``query`` and its keyword mode is BM25 over span text, so there
is no "list every trace" call. Issuing several broad queries and taking the union is the only
way to approach completeness; the ``workflow_name`` filter is what actually scopes the result,
and nothing is concluded from the fact that a query matched (keyword mode is fuzzy -- §9.8).
The report records how many traces each query contributed so under-coverage is visible.
"""


@dataclass(slots=True)
class ExtractionSettings:
    """Inputs to :func:`extract`."""

    workload: WorkloadId
    incident_ids: tuple[str, ...] = ()
    """Restrict to these incident ids. Empty means every incident found."""
    controls_per_incident: int | None = 10
    holdout_fraction: float = 0.4
    seed: int = 20261210
    max_traces: int | None = None
    search_queries: tuple[str, ...] = _DEFAULT_SEARCH_QUERIES
    require_complete: bool = True
    allow_scenario_clusters: bool = True
    """Synthesize scenario clusters when triage has clustered nothing for the workflow."""
    workflow_name_override: str | None = None
    """Use this ``workflow_name`` instead of the workload's default.

    Needed because the re-emitted corpus lives under ``nl2vf_ops_sql_agent_v2`` while v1 stays
    visible under the old name. Overriding rather than editing
    :data:`WORKFLOWS_BY_WORKLOAD` keeps the v1 extraction reproducible for audit.
    """
    manifest_path: Path | None = None
    """Episode manifest whose trace ids are the selection allowlist (v2 onward).

    When set, ``workflow_name`` becomes a **narrowing filter only**: the corpus is exactly the
    manifest's trace ids. See :mod:`nl2vf.extract.manifest` for why name-based selection is
    unsafe once a namespace contains orphans.
    """

    @property
    def workflow_name(self) -> str:
        if self.workflow_name_override:
            return self.workflow_name_override
        return WORKFLOWS_BY_WORKLOAD[self.workload]


@dataclass(slots=True)
class ExtractionResult:
    """Everything one extraction run produced, including what it could not produce."""

    settings: ExtractionSettings
    bundles: list[IncidentBundle] = field(default_factory=list)
    split: SplitPlan | None = None
    traces: dict[str, ForensicTrace] = field(default_factory=dict)
    labels: dict[str, TraceLabel] = field(default_factory=dict)
    provenance: dict[str, EpisodeProvenance] = field(default_factory=dict)
    normalization: dict[str, NormalizedTrace] = field(default_factory=dict)
    control_mining: list[ControlMiningResult] = field(default_factory=list)
    detections_seen: list[Mapping[str, object]] = field(default_factory=list)
    excluded_detections: list[str] = field(default_factory=list)
    unextractable: list[dict[str, object]] = field(default_factory=list)
    """Every incident or trace that could NOT be extracted, with the reason. Never empty-ish
    by accident: this is the honest half of the report."""
    transport_losses: list[dict[str, object]] = field(default_factory=list)
    """Traces lost to a RATE LIMIT or transport error rather than to their own content.

    Tracked separately from :attr:`unextractable` because the two mean opposite things. A trace
    that cannot be normalized because its span tree is truncated is a fact about the corpus. A
    trace lost to a rate limit is a fact about *this run*, and a split computed without it is
    silently a split of a different corpus -- which is exactly how a smaller corpus becomes
    indistinguishable from a corpus that was always small.

    Measured: at ``min_interval_s=0.5`` a full 55-trace extraction lost 3 traces to
    ``McpRateLimitError`` after exhausting the retry budget, and produced a 52-trace split with
    a different digest. At 0.6 the same run lost none. Hence :attr:`corpus_complete`.
    """
    warnings: list[str] = field(default_factory=list)
    query_coverage: dict[str, int] = field(default_factory=dict)
    manifest: ManifestSelection | None = None
    orphan_trace_ids: list[str] = field(default_factory=list)
    """In the namespace but not the manifest. Expected, and deliberately NOT extracted."""
    missing_trace_ids: list[str] = field(default_factory=list)
    """In the manifest but not visible in the namespace. Always a problem."""
    pair_clock_verdicts: list[dict[str, object]] = field(default_factory=list)
    manifest_disagreements: list[dict[str, object]] = field(default_factory=list)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def corpus_complete(self) -> bool:
        """``False`` if any trace was lost to a rate limit or transport error.

        The splitter must not be sealed from an incomplete corpus: the partition is a function
        of the trace-id set, so a run that silently dropped traces yields a valid-looking lock
        over the wrong corpus.
        """
        return not self.transport_losses

    def report(self) -> dict[str, object]:
        """The ``extraction_report.json`` sidecar: every decision, inspectable."""
        unknown_kinds = sorted(
            {k for n in self.normalization.values() for k in n.unknown_span_types}
        )
        return {
            "schema_version": SCHEMA_VERSION,
            "generated_at": self.started_at.isoformat(),
            "workload": self.settings.workload.value,
            "workflow_name": self.settings.workflow_name,
            "settings": {
                "controls_per_incident": self.settings.controls_per_incident,
                "holdout_fraction": self.settings.holdout_fraction,
                "seed": self.settings.seed,
                "require_complete": self.settings.require_complete,
                "allow_scenario_clusters": self.settings.allow_scenario_clusters,
                "search_queries": list(self.settings.search_queries),
            },
            "totals": {
                "incidents": len(self.bundles),
                "failing_traces": sum(len(b.failing_traces) for b in self.bundles),
                "control_traces": sum(len(b.control_traces) for b in self.bundles),
                "traces_normalized": len(self.traces),
                "unextractable": len(self.unextractable),
            },
            "incident_sources": {
                source: sum(1 for b in self.bundles if b.incident_id.startswith(f"{source}:"))
                for source in (IncidentSource.TRIAGE, IncidentSource.SCENARIO_CLUSTER)
            },
            "label_sources": {
                source: sum(1 for label in self.labels.values() if label.source == source)
                for source in (
                    LabelSource.INCIDENT_DETECTIONS,
                    LabelSource.EPISODE_ROLE,
                    LabelSource.UNLABELLED,
                )
            },
            "labels": {
                trace_id: label.provenance() for trace_id, label in sorted(self.labels.items())
            },
            "span_kinds": {
                "unknown_raw_types": unknown_kinds,
                "note": (
                    "contracts.SpanKind now carries all 15 receivable kinds plus UNKNOWN, so "
                    "every recognized kind is represented exactly and no projection is "
                    "involved. A raw type listed here was not recognized at all: its span is "
                    "still kept, with kind=UNKNOWN and its raw spelling under "
                    "attributes['nl2vf.span_type_raw'], so the contract table can be "
                    "corrected from committed evidence. No span is ever dropped."
                ),
            },
            "structural_anomalies": {
                trace_id: norm.anomalies
                for trace_id, norm in sorted(self.normalization.items())
                if norm.anomalies
            },
            "control_mining": [m.as_record() for m in self.control_mining],
            "detections": {
                "total_active": len(self.detections_seen),
                "excluded_as_other_workflows": self.excluded_detections,
            },
            "query_coverage": dict(sorted(self.query_coverage.items())),
            "manifest_selection": self.manifest.as_record() if self.manifest else None,
            "orphan_trace_ids": list(self.orphan_trace_ids),
            "missing_trace_ids": list(self.missing_trace_ids),
            "pair_level_clock": {
                "note": (
                    "clock_observable=False is a VALID per-episode state and is never filtered "
                    "on; the guarantee checked here is that each (pair, seed) exposes "
                    "evaluated_as_of across its failing trace AND its paired control together"
                ),
                "pairs_checked": len(self.pair_clock_verdicts),
                "pairs_unsatisfied": sum(
                    1 for v in self.pair_clock_verdicts if not v.get("satisfied")
                ),
                "verdicts": list(self.pair_clock_verdicts),
            },
            "manifest_disagreements": list(self.manifest_disagreements),
            "split": self.split.as_record() if self.split else None,
            "unextractable": self.unextractable,
            "corpus_complete": self.corpus_complete,
            "transport_losses": list(self.transport_losses),
            "warnings": self.warnings,
        }


def _as_int_seed(raw: object) -> int | None:
    """Coerce a manifest seed to int. Seeds are recorded as ``seed20261213`` or as an int."""
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        digits = "".join(ch for ch in raw if ch.isdigit())
        if digits:
            return int(digits)
    return None


def _cited_detection_ids(
    raw: RawIncident, workflow_detections: Sequence[DetectionRule]
) -> list[str]:
    """Which Detection ids this incident *cites* -- the only ones that can set ``failing``.

    A **triage** incident cites whatever its investigation named; failing that, the active
    Detections that could apply to its workflow, since the platform clustered it off those
    signals.

    A **scenario cluster** cites **nothing**, deliberately. It was synthesized by us, not by
    Neatlogs, so it has no Detection evidence behind it -- and the one Detection that does fire
    on this workflow (``Execution Failed``) marks the injected HTTP fault rather than an agent
    mistake, so letting it label would be right only by coincidence. Those labels come from the
    recorded episode role instead (``labels.py``), and fired Detections are still recorded on
    every trace either way.
    """
    if raw.source != IncidentSource.TRIAGE:
        return []
    return list(raw.detection_ids) or [r.detection_id for r in workflow_detections]


def _candidate_from(
    trace_id: str,
    *,
    trace: ForensicTrace,
    label: TraceLabel,
    provenance: EpisodeProvenance,
    span_count: int,
) -> ControlCandidate:
    return ControlCandidate(
        trace_id=trace_id,
        workflow_name=trace.workflow_name,
        outcome=label.outcome,
        fired_detection_ids=label.fired_detection_ids,
        provenance=provenance,
        span_count=span_count,
    )


def _normalize_one(
    client: NeatlogsMcpClient,
    trace_id: str,
    *,
    settings: ExtractionSettings,
    detections_by_name: Mapping[str, str],
    incident_detection_ids: Sequence[str],
    result: ExtractionResult,
) -> tuple[ForensicTrace, TraceLabel, EpisodeProvenance, int] | None:
    """Fetch, label and normalize one trace. Returns ``None`` if it cannot be used."""
    cached = result.traces.get(trace_id)
    if cached is not None:
        return (
            cached,
            result.labels[trace_id],
            result.provenance[trace_id],
            result.normalization[trace_id].span_count_received,
        )
    try:
        payload = client.get_trace_context(trace_id)
    except ExtractionError as exc:
        record = {
            "kind": "trace",
            "trace_id": trace_id,
            "reason": f"{type(exc).__name__}: {exc}",
        }
        result.unextractable.append(record)
        # A rate limit or transport fault says nothing about the trace; it says this run did
        # not finish reading the corpus. Seal nothing from it.
        if isinstance(exc, McpError):
            result.transport_losses.append(record)
            result.warnings.append(
                f"trace {trace_id} was lost to {type(exc).__name__}, not to its own content. "
                f"The corpus is INCOMPLETE and must not be sealed; re-run with a larger "
                f"--rate-limit-interval."
            )
        return None

    provenance = parse_episode_provenance(payload)
    fired_raw = payload.get("detections") or []
    fired_ids, unresolved = resolve_detection_ids(fired_raw, detections_by_name)
    # The manifest is the ONLY source of trace_class: the traces record scenario, role,
    # family, seed and pairs_with, but nothing about whether the agent passed.
    entry = result.manifest.by_trace_id().get(trace_id) if result.manifest else None
    manifest_class: TraceClass | None = None
    if entry is not None and entry.trace_class:
        try:
            manifest_class = TraceClass(entry.trace_class)
        except ValueError:
            result.warnings.append(
                f"trace {trace_id}: manifest trace_class {entry.trace_class!r} is not a known "
                f"TraceClass; falling back to the recorded episode role"
            )
    # Resolved BEFORE labelling, so every label branch carries them: they are facts about the
    # episode, independent of which rule decided the outcome. The manifest wins where it
    # exists; otherwise both are recoverable from the trace -- the seed from the
    # `episode {id} scenario=...` log span, the agent from the LLM span's name. Leaving them
    # None made ScenarioBaselineSummary unformable (it keys on a NAMED baseline over k
    # DISTINCT seeds), which is part of why Gate 6 was inert.
    resolved_agent_id = (entry.agent_id if entry and entry.agent_id else provenance.agent_id)
    resolved_seed = (
        _as_int_seed(entry.seed) if entry and entry.seed else _as_int_seed(provenance.seed)
    )
    label = label_trace(
        fired_detection_ids=fired_ids,
        incident_detection_ids=incident_detection_ids,
        provenance=provenance,
        unresolved_detection_names=unresolved,
        trace_class=manifest_class,
        # Fall back to what the TRACE itself carries when there is no manifest row. Both are
        # recoverable: the seed from the `episode {id} scenario=...` log span, and the agent
        # from the LLM span's name. Leaving them None forced
        # ScenarioBaselineSummary -- which keys on a NAMED baseline over k DISTINCT seeds --
        # to be unformable from an extraction run that had no manifest, which also left Gate 6
        # inert. The manifest still wins where it exists.
        agent_id=resolved_agent_id,
        seed=resolved_seed,
    )
    if label.outcome is None:
        result.unextractable.append(
            {
                "kind": "trace",
                "trace_id": trace_id,
                "reason": f"unlabelled: {label.detail}",
            }
        )
        return None
    try:
        normalized = normalize_trace(
            payload,
            workload=settings.workload,
            outcome=label.outcome,
            label_provenance=label.provenance(),
            fired_detection_ids=fired_ids,
            require_complete=settings.require_complete,
            trace_class=label.trace_class,
            agent_id=label.agent_id,
            seed=label.seed,
        )
    except (IncompleteTraceError, SpanTreeError) as exc:
        result.unextractable.append(
            {"kind": "trace", "trace_id": trace_id, "reason": f"{type(exc).__name__}: {exc}"}
        )
        return None

    result.traces[trace_id] = normalized.trace
    result.labels[trace_id] = label
    result.provenance[trace_id] = provenance
    result.normalization[trace_id] = normalized
    return normalized.trace, label, provenance, normalized.span_count_received


def _collect_triage_incidents(
    client: NeatlogsMcpClient, settings: ExtractionSettings, result: ExtractionResult
) -> list[RawIncident]:
    """Pull every triage card, across every status, and keep the ones for our workflow."""
    raws: list[RawIncident] = []
    cards = client.triage_list_all()
    for card in cards:
        triage_id = str(card.get("triage_id") or card.get("id") or "")
        if not triage_id:
            result.unextractable.append(
                {"kind": "incident", "incident_id": "<missing>", "reason": "card has no triage_id"}
            )
            continue
        incident_id = f"{IncidentSource.TRIAGE}:{triage_id}"
        if settings.incident_ids and not any(
            wanted in (incident_id, triage_id) for wanted in settings.incident_ids
        ):
            continue
        try:
            detail = client.triage_get(triage_id)
        except ExtractionError as exc:
            detail = {}
            result.warnings.append(f"triage_get({triage_id}) failed: {exc}")
        thread_id = detail.get("thread_id") or card.get("thread_id")
        investigation: Mapping[str, object] = {}
        if thread_id:
            try:
                investigation = client.triage_get_investigation(str(thread_id))
            except ExtractionError as exc:
                result.warnings.append(f"triage_get_investigation({thread_id}) failed: {exc}")
        try:
            steps = client.triage_list_steps(triage_id)
        except ExtractionError as exc:
            steps = []
            result.warnings.append(f"triage_list_steps({triage_id}) failed: {exc}")
        raw = triage_card_to_raw(
            card, detail=detail, investigation=investigation, steps=steps
        )
        if raw.workflow_name != settings.workflow_name:
            result.warnings.append(
                f"incident {incident_id} belongs to workflow {raw.workflow_name!r}, not "
                f"{settings.workflow_name!r}; skipped"
            )
            continue
        raws.append(raw)
    return raws


def _collect_candidate_trace_ids(
    client: NeatlogsMcpClient, settings: ExtractionSettings, result: ExtractionResult
) -> list[str]:
    """Union several broad ``search_traces`` queries, scoped by ``workflow_name``."""
    found: dict[str, None] = {}
    for query in settings.search_queries:
        before = len(found)
        try:
            for hit in client.iter_search_traces(
                query,
                workflow_name=settings.workflow_name,
                preview_chars=1,
                max_results=settings.max_traces,
            ):
                trace_id = hit.get("trace_id")
                if isinstance(trace_id, str) and trace_id:
                    found.setdefault(trace_id, None)
        except ExtractionError as exc:
            result.warnings.append(f"search_traces({query!r}) failed: {exc}")
            continue
        result.query_coverage[query] = len(found) - before
        if settings.max_traces is not None and len(found) >= settings.max_traces:
            break
    ids = list(found)
    if settings.max_traces is not None:
        ids = ids[: settings.max_traces]
    return ids


def _scenario_clusters(
    candidate_ids: Sequence[str], result: ExtractionResult, settings: ExtractionSettings
) -> list[RawIncident]:
    """Group chaos traces by the scenario the workload recorded in them."""
    by_scenario: dict[str, list[str]] = {}
    for trace_id in candidate_ids:
        prov = result.provenance.get(trace_id)
        label = result.labels.get(trace_id)
        if prov is None or label is None or not prov.scenario:
            continue
        if label.outcome is not TraceOutcome.FAILING:
            continue
        by_scenario.setdefault(prov.scenario, []).append(trace_id)

    raws: list[RawIncident] = []
    for scenario, trace_ids in sorted(by_scenario.items()):
        incident_id = f"{IncidentSource.SCENARIO_CLUSTER}:{settings.workflow_name}:{scenario}"
        if settings.incident_ids and not any(
            wanted in (incident_id, scenario) for wanted in settings.incident_ids
        ):
            continue
        provs = [result.provenance[t] for t in trace_ids]
        first = provs[0]
        raws.append(
            RawIncident(
                incident_id=incident_id,
                source=IncidentSource.SCENARIO_CLUSTER,
                title=f"{scenario} ({settings.workflow_name})",
                brief=scenario_brief(
                    scenario=scenario,
                    workflow_name=settings.workflow_name,
                    family=first.family,
                    intent=next((p.intent for p in provs if p.intent), None),
                    expected_failure=next(
                        (p.expected_failure for p in provs if p.expected_failure), None
                    ),
                    trace_count=len(trace_ids),
                ),
                workflow_name=settings.workflow_name,
                cited_trace_ids=sorted(trace_ids),
                detection_ids=[],
                investigation_steps=[],
                notes=[
                    "synthesized by nl2vf extract: Neatlogs clustered no Incident for this "
                    "workflow"
                ],
            )
        )
    return raws


def extract(client: NeatlogsMcpClient, settings: ExtractionSettings) -> ExtractionResult:
    """Run the whole extraction. Never raises for a *single* unextractable item.

    Anything that cannot be extracted lands in
    :attr:`ExtractionResult.unextractable` with a reason, because a corpus that silently
    shrank is indistinguishable from a corpus that was always small.
    """
    result = ExtractionResult(settings=settings)

    # 1. Detections -------------------------------------------------------------------
    try:
        raw_detections = client.list_detections()
    except ExtractionError as exc:
        raw_detections = []
        result.warnings.append(f"list_detections failed: {exc}")
    result.detections_seen = list(raw_detections)
    detections_by_name = detection_name_index(raw_detections)
    applicable_raw, excluded = detections_for_workflow(raw_detections, settings.workflow_name)
    result.excluded_detections = excluded
    workflow_detections = [
        rule for rule in (build_detection_rule(raw) for raw in applicable_raw) if rule is not None
    ]

    # 2. Incidents --------------------------------------------------------------------
    try:
        raws = _collect_triage_incidents(client, settings, result)
    except ExtractionError as exc:
        raws = []
        result.warnings.append(f"triage listing failed: {exc}")

    # 3. Candidate traces -------------------------------------------------------------
    if settings.workflow_name == OPS_SQL_AGENT_V1_WORKFLOW and settings.manifest_path:
        result.warnings.append(
            f"workflow {OPS_SQL_AGENT_V1_WORKFLOW!r} is the QUARANTINED v1 namespace; a "
            f"manifest was supplied, so selection is by manifest id and the namespace filter "
            f"is advisory only"
        )
    namespace_ids = _collect_candidate_trace_ids(client, settings, result)
    if settings.manifest_path is not None:
        result.manifest = load_manifest(settings.manifest_path)
        candidate_ids, orphans, missing = select_trace_ids(
            result.manifest, namespace_trace_ids=namespace_ids
        )
        result.orphan_trace_ids = orphans
        result.missing_trace_ids = missing
        if orphans:
            result.warnings.append(
                f"{len(orphans)} trace(s) in namespace {settings.workflow_name!r} are absent "
                f"from the manifest and were NOT extracted (expected: control-only clock "
                f"retries leave orphans): {orphans[:5]}"
                + (" ..." if len(orphans) > 5 else "")
            )
        if missing:
            result.warnings.append(
                f"{len(missing)} manifest episode(s) have no visible trace in namespace "
                f"{settings.workflow_name!r}; the manifest claims an episode whose trace "
                f"cannot be read: {missing[:5]}" + (" ..." if len(missing) > 5 else "")
            )
        for bad in result.manifest.unusable_entries:
            result.unextractable.append({"kind": "manifest_entry", **bad})
        if settings.max_traces is not None:
            candidate_ids = candidate_ids[: settings.max_traces]
    else:
        candidate_ids = namespace_ids
    if not candidate_ids:
        result.warnings.append(
            f"search_traces returned no traces for workflow {settings.workflow_name!r}; "
            f"there is nothing to extract"
        )

    # 4. Normalize every candidate once, so labels and provenance exist for clustering.
    #
    # No Detection ids are cited here. A Detection can only set `failing` when the *incident*
    # cites it (labels.py), and at this point no incident has claimed these traces. Passing the
    # workflow's whole active Detection set instead would label on `Execution Failed` -- which
    # fires on the injected HTTP fault, not on an agent mistake -- and that label would then be
    # right only by coincidence. Fired Detections are still resolved and recorded on every
    # trace; only the label's *source* is withheld.
    for trace_id in candidate_ids:
        _normalize_one(
            client,
            trace_id,
            settings=settings,
            detections_by_name=detections_by_name,
            incident_detection_ids=(),
            result=result,
        )

    if result.manifest is not None:
        payloads = {
            trace_id: {
                "spans": [
                    {
                        "name": node.name,
                        "output_value": json.dumps(node.outputs)
                        if node.outputs
                        else "",
                    }
                    for node in result.traces[trace_id].root_span.walk()
                ]
            }
            for trace_id in result.traces
        }
        result.pair_clock_verdicts = [
            v.as_record() for v in assert_pair_level_clock(result.manifest, payloads)
        ]
        unsatisfied = [v for v in result.pair_clock_verdicts if not v["satisfied"]]
        if unsatisfied:
            result.warnings.append(
                f"{len(unsatisfied)} pair(s) expose no world clock on EITHER the failing "
                f"trace or its paired control; tasks compiled from them are unsolvable at a "
                f"moving clock: {[v['pair_key'] for v in unsatisfied][:5]}"
            )
        result.manifest_disagreements = cross_check(
            result.manifest,
            {
                trace_id: {
                    "scenario": prov.scenario,
                    "role": prov.role,
                    "pairs_with": prov.pairs_with,
                }
                for trace_id, prov in result.provenance.items()
            },
        )
        if result.manifest_disagreements:
            result.warnings.append(
                f"{len(result.manifest_disagreements)} manifest/trace disagreement(s); the "
                f"value DERIVED FROM THE TRACE is kept in every case and the disagreement is "
                f"reported as a finding"
            )

    if not raws and settings.allow_scenario_clusters:
        result.warnings.append(
            f"Neatlogs has clustered no Incident for workflow {settings.workflow_name!r} on any "
            f"status; synthesizing scenario clusters from the traces instead. These are NOT "
            f"Neatlogs Incidents and their incident_ids are prefixed 'scenario:'."
        )
        raws = _scenario_clusters(candidate_ids, result, settings)

    # 5. Build a bundle per incident --------------------------------------------------
    for raw in raws:
        failing: list[ForensicTrace] = []
        failing_provs: list[EpisodeProvenance] = []
        span_counts: list[int] = []
        for trace_id in raw.cited_trace_ids:
            got = _normalize_one(
                client,
                trace_id,
                settings=settings,
                detections_by_name=detections_by_name,
                incident_detection_ids=_cited_detection_ids(raw, workflow_detections),
                result=result,
            )
            if got is None:
                continue
            trace, label, prov, span_count = got
            if label.outcome is not TraceOutcome.FAILING:
                continue
            failing.append(trace)
            failing_provs.append(prov)
            span_counts.append(span_count)

        if not failing:
            result.unextractable.append(
                {
                    "kind": "incident",
                    "incident_id": raw.incident_id,
                    "reason": (
                        f"none of its {len(raw.cited_trace_ids)} cited trace(s) could be "
                        f"normalized and labelled failing; IncidentBundle requires at least one "
                        f"failing trace"
                    ),
                    "cited_trace_ids": raw.cited_trace_ids,
                    "notes": raw.notes,
                }
            )
            continue

        failing_ids = {t.trace_id for t in failing}
        candidates = [
            _candidate_from(
                trace_id,
                trace=result.traces[trace_id],
                label=result.labels[trace_id],
                provenance=result.provenance[trace_id],
                span_count=result.normalization[trace_id].span_count_received,
            )
            for trace_id in candidate_ids
            if trace_id in result.traces and trace_id not in failing_ids
        ]
        mining = rank_controls(
            raw.incident_id,
            incident_workflow=settings.workflow_name,
            incident_detection_ids=_cited_detection_ids(raw, workflow_detections),
            failing_trace_ids=sorted(failing_ids),
            failing_provenance=failing_provs,
            candidates=candidates,
            max_controls=settings.controls_per_incident,
            reference_span_count=(
                sorted(span_counts)[len(span_counts) // 2] if span_counts else 0
            ),
        )
        result.control_mining.append(mining)
        controls = [result.traces[t] for t in mining.accepted_trace_ids]
        if not controls:
            result.warnings.append(
                f"incident {raw.incident_id} has ZERO matched controls out of "
                f"{mining.considered} candidate(s); it can measure incident remediation but "
                f"not non-regression. Padding with unmatched traces was refused."
            )

        try:
            bundle = IncidentBundle(
                incident_id=raw.incident_id,
                title=raw.title,
                brief=raw.brief,
                workflow_name=settings.workflow_name,
                workload=settings.workload,
                detections=workflow_detections if raw.source == IncidentSource.TRIAGE else [],
                failing_traces=failing,
                control_traces=controls,
                investigation_steps=raw.investigation_steps,
                created_at=raw.created_at,
            )
        except Exception as exc:  # pydantic ValidationError and anything else
            result.unextractable.append(
                {
                    "kind": "incident",
                    "incident_id": raw.incident_id,
                    "reason": f"IncidentBundle rejected it: {type(exc).__name__}: {exc}",
                }
            )
            continue
        result.bundles.append(bundle)

    # 6. Stratified split -------------------------------------------------------------
    strata = [
        Stratum(bundle.incident_id, outcome, tuple(t.trace_id for t in traces))
        for bundle in result.bundles
        for outcome, traces in (
            (TraceOutcome.FAILING, bundle.failing_traces),
            (TraceOutcome.PASSING, bundle.control_traces),
        )
        if traces
    ]
    # One trace can legitimately be a control for several incidents. The holdout partition is
    # over trace ids, so such a trace must be assigned once, not twice; it is attributed to the
    # first incident that claimed it (incident ids sort deterministically) and the duplication
    # is reported.
    claimed: dict[str, str] = {}
    deduped: list[Stratum] = []
    for stratum in sorted(strata, key=lambda s: s.key):
        keep: list[str] = []
        for trace_id in stratum.trace_ids:
            owner = claimed.get(trace_id)
            if owner is None:
                claimed[trace_id] = stratum.key
                keep.append(trace_id)
            elif owner != stratum.key:
                result.warnings.append(
                    f"trace {trace_id} appears in stratum {stratum.key!r} and {owner!r}; "
                    f"split-assigned once, under {owner!r}"
                )
        if keep:
            deduped.append(Stratum(stratum.incident_id, stratum.outcome, tuple(keep)))

    if deduped:
        result.split = plan_split(
            deduped, seed=settings.seed, holdout_fraction=settings.holdout_fraction
        )
    else:
        result.warnings.append("no strata to split; holdout lock not planned")
    return result


def write_bundles(result: ExtractionResult, out_dir: Path) -> list[Path]:
    """Write one ``IncidentBundle`` JSON per incident, plus the extraction report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for bundle in result.bundles:
        safe = bundle.incident_id.replace(":", "__").replace("/", "_")
        path = out_dir / f"{safe}.json"
        path.write_text(
            json.dumps(bundle.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(path)
    report_path = out_dir / "extraction_report.json"
    report_path.write_text(
        json.dumps(result.report(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    written.append(report_path)
    return written
