"""[Agent 2] Neatlogs client, span normalizer, control miner, splitter (SPEC.md §5.B).

Public surface, in pipeline order:

* :mod:`nl2vf.extract.mcp` -- the read-only Neatlogs MCP client (JSON-RPC over streamable
  HTTP). Handles SSE responses, rate limiting, span pagination and the ``triage_list``
  status-default trap.
* :mod:`nl2vf.extract.span_kinds` -- span-kind normalization. The table itself now lives in
  :mod:`nl2vf.contracts` (``SpanKind`` carries all 15 receivable kinds plus ``UNKNOWN``), and
  this module re-exports it so the import path documented to reward Layer 1 keeps working. A
  second copy of the mapping that disagrees would be a silent Detection-parity bug, so there is
  exactly one.
* :mod:`nl2vf.extract.normalize` -- ``get_trace_context`` payload -> ``ForensicTrace``, with
  structural repairs that never drop a span.
* :mod:`nl2vf.extract.episodes` -- recovers scenario / role / control-pairing provenance from a
  trace's own spans.
* :mod:`nl2vf.extract.labels` -- the ordered, recorded failing/passing label policy.
* :mod:`nl2vf.extract.incidents` -- triage cards and Detections -> contract models.
* :mod:`nl2vf.extract.controls` -- counterfactual control mining with explicit criteria.
* :mod:`nl2vf.extract.split` -- the deterministic stratified 60/40 holdout split.
* :mod:`nl2vf.extract.freeze` -- the Neatlogs Dataset freeze command (needs human OAuth).
* :mod:`nl2vf.extract.pipeline` -- orchestration behind ``nl2vf extract``.
"""

from nl2vf.extract.controls import ControlCandidate, ControlMatch, rank_controls
from nl2vf.extract.episodes import EpisodeProvenance, parse_episode_provenance
from nl2vf.extract.errors import (
    ExtractionError,
    IncompleteTraceError,
    McpError,
    McpRateLimitError,
    MissingCredentialError,
    SpanTreeError,
)
from nl2vf.extract.freeze import FreezePlan, plan_dataset_freeze
from nl2vf.extract.labels import LabelSource, TraceLabel, label_trace
from nl2vf.extract.mcp import NeatlogsMcpClient, load_project_auth_key
from nl2vf.extract.normalize import NormalizedTrace, normalize_trace
from nl2vf.extract.pipeline import ExtractionResult, ExtractionSettings, extract, write_bundles
from nl2vf.extract.span_kinds import (
    SPAN_KIND_ROWS,
    SpanKindResolution,
    resolve_span_kind,
)
from nl2vf.extract.split import SplitPlan, Stratum, plan_split, seal_split

__all__ = [
    "SPAN_KIND_ROWS",
    "ControlCandidate",
    "ControlMatch",
    "EpisodeProvenance",
    "ExtractionError",
    "ExtractionResult",
    "ExtractionSettings",
    "FreezePlan",
    "IncompleteTraceError",
    "LabelSource",
    "McpError",
    "McpRateLimitError",
    "MissingCredentialError",
    "NeatlogsMcpClient",
    "NormalizedTrace",
    "SpanKindResolution",
    "SpanTreeError",
    "SplitPlan",
    "Stratum",
    "TraceLabel",
    "extract",
    "label_trace",
    "load_project_auth_key",
    "normalize_trace",
    "plan_split",
    "resolve_span_kind",
    "parse_episode_provenance",
    "plan_dataset_freeze",
    "rank_controls",
    "seal_split",
    "write_bundles",
]
