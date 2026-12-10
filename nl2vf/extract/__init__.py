"""[Agent 2] Neatlogs client, span normalizer, control miner, splitter (SPEC.md §5.B).

Public surface, in pipeline order:

* :mod:`nl2vf.extract.mcp` -- the read-only Neatlogs MCP client (JSON-RPC over streamable
  HTTP). Handles SSE responses, rate limiting, span pagination and the ``triage_list``
  status-default trap.
* :mod:`nl2vf.extract.span_kinds` -- **the** span-kind table. Bidirectional, explicit, and the
  single place either MCP read path is translated to a canonical kind. Reward Layer 1 should
  import :func:`~nl2vf.extract.span_kinds.resolve_span_kind` from here rather than
  reimplementing the mapping; a second copy that disagrees is a silent Detection-parity bug.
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
    CanonicalSpanKind,
    SpanKindResolution,
    resolve_span_kind,
)
from nl2vf.extract.split import SplitPlan, Stratum, plan_split, seal_split

__all__ = [
    "SPAN_KIND_ROWS",
    "CanonicalSpanKind",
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
