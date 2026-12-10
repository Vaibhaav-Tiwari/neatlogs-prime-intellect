"""Manifest-driven corpus selection for the re-emitted (v2) corpus.

Why selection stops being name-based
------------------------------------

For v1, ``search_traces(workflow_name=...)`` was a safe way to enumerate the corpus. For v2 it
is not, for two measured reasons:

* **v1 is quarantined, not superseded in place.** The clock cut that made v1 unusable is clean
  in time but lands *mid-namespace*, and nothing is deleted from Neatlogs, so v1 traces stay
  visible forever under ``nl2vf_ops_sql_agent``. v2 lives under
  ``nl2vf_ops_sql_agent_v2`` precisely so the two cannot be confused.
* **The v2 namespace contains orphans by design.** Control-only clock retries leave traces in
  the namespace that are deliberately absent from the episode manifest. A name-based selection
  would ingest them silently: they look like episodes, they would pair wrongly, and they would
  inflate the strata the holdout split is computed over.

So the manifest's ``neatlogs_trace_id`` values are the **selection allowlist**, and
``workflow_name`` is a **narrowing filter only**.

The line this module does not cross
-----------------------------------

Subsystem B's standing rule is that the extractor works from Neatlogs alone and treats the
episode manifests as a *test oracle, not an input*. Selecting by manifest id looks like it
breaks that rule, so the boundary is drawn explicitly and enforced by the code below:

* **Permitted — selection.** Which trace ids to fetch. That is a question about *which rows of
  the corpus exist*, which no amount of trace reading can answer (an orphan is
  indistinguishable from an episode from inside the trace).
* **Still forbidden — interpretation.** Scenario, role, family, the control pairing and the
  failing/passing label continue to be derived from the traces' own spans by
  :mod:`nl2vf.extract.episodes` and :mod:`nl2vf.extract.labels`. This module never supplies
  them.

The manifest's own scenario/role/pairing fields are read for **cross-checking only**:
:func:`cross_check` compares them against what was derived from the traces and reports
disagreements. A disagreement is a finding, not an override — if the two ever diverge, that is
evidence about the instrumentation, and silently preferring the manifest would destroy it.

The clock is a PAIR-level guarantee, not a per-trace one
--------------------------------------------------------

``clock_observable=False`` is a **valid and expected** state for some failing episodes, not a
defect, and this module must never filter on it. Workload 1 measured that a per-episode clock
gate would have re-rolled 3 of 12 chaos scenarios -- a quarter of the failure corpus, including
both transient-HTTP failures and the over-refusal -- and that in one scenario the failing policy
read *is* the injected chaos, so the gate would have been retrying against its own fault
injection until the agent happened to escape it. Whether the agent observed the clock is part of
the behaviour under study.

The guarantee to rely on is at the pair level: for each ``(pair, seed)``, the failing trace and
its paired control **together** expose ``evaluated_as_of``.
:func:`assert_pair_level_clock` checks exactly that, and nothing stronger.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "CLOCK_FIELD",
    "EpisodeManifestEntry",
    "ManifestSelection",
    "OPS_SQL_AGENT_V1_WORKFLOW",
    "OPS_SQL_AGENT_V2_WORKFLOW",
    "PairClockVerdict",
    "assert_pair_level_clock",
    "cross_check",
    "load_manifest",
    "select_trace_ids",
]

OPS_SQL_AGENT_V1_WORKFLOW = "nl2vf_ops_sql_agent"
"""**QUARANTINED.** The v1 namespace. Retained only so it can be recognized and refused.

v1's ``lookup_refund_policy`` output lacks ``evaluated_as_of`` on 22 of its 55 traces (and 9
more have no policy read at all), and the cut lands mid-namespace, so the namespace cannot be
filtered into a usable corpus by name. Nothing is deleted from Neatlogs, so these traces remain
visible: selection must not pick them up.
"""

OPS_SQL_AGENT_V2_WORKFLOW = "nl2vf_ops_sql_agent_v2"
"""The re-emitted corpus's workflow name. A narrowing filter, never the selector."""

CLOCK_FIELD = "evaluated_as_of"
"""The only read-tool-observable world clock, returned by ``lookup_refund_policy``."""

_TRACE_ID_KEYS = ("neatlogs_trace_id", "trace_id", "neatlogsTraceId")
"""Accepted spellings of the manifest's trace-id field, in precedence order.

Tolerant on purpose: this module was written before the v2 manifest existed, against a
described schema rather than a captured file. An entry whose id cannot be found is **reported,
never skipped silently** -- see :attr:`ManifestSelection.unusable_entries`.
"""

_TRACE_CLASS_KEYS = ("trace_class", "traceClass", "class")
_AGENT_KEYS = ("agent_id", "agentId", "agent", "baseline_agent")
_PAIR_KEYS = ("pair", "pair_id", "pairs_with", "control_of", "scenario_pair")
_SEED_KEYS = ("seed", "episode_seed")
_ROLE_KEYS = ("role", "arm")
_SCENARIO_KEYS = ("scenario", "scenario_name")


def _first(entry: Mapping[str, object], keys: Sequence[str]) -> object:
    for key in keys:
        if key in entry and entry[key] not in (None, ""):
            return entry[key]
    return None


@dataclass(slots=True)
class EpisodeManifestEntry:
    """One manifest line, reduced to the fields selection and cross-checking need."""

    trace_id: str
    scenario: str | None = None
    role: str | None = None
    pair: str | None = None
    seed: str | None = None
    trace_class: str | None = None
    """The 2x2 class. **Only the manifest has this** -- the traces do not carry it.

    Verified on the live v2 namespace: a v2 trace's spans expose scenario, role, family, seed
    and ``pairs_with``, but nothing about whether the agent passed. So ``trace_class`` cannot
    be recovered from Neatlogs, and without it the only fallback is ``role=chaos -> failing``,
    which would mislabel all 29 ``chaos_survived`` episodes as incidents.
    """
    agent_id: str | None = None
    """Who produced the episode. Required alongside ``trace_class`` -- the class is relative
    to it."""
    clock_observable: bool | None = None
    clock_evidence: object = None
    clock_gate_retries: int | None = None
    raw: Mapping[str, object] = field(default_factory=dict)

    @property
    def pair_key(self) -> str:
        """The ``(pair, seed)`` grouping key the clock guarantee is stated over.

        Falls back to the scenario pairing, then the scenario itself, so a manifest that spells
        the pairing differently still groups rather than collapsing every episode into one
        bucket.
        """
        pair = self.pair or self.scenario or "unknown"
        return f"{pair}\x1f{self.seed or 'unknown'}"


@dataclass(slots=True)
class ManifestSelection:
    """The outcome of reading a manifest: what to select, and what could not be used."""

    entries: list[EpisodeManifestEntry] = field(default_factory=list)
    unusable_entries: list[dict[str, object]] = field(default_factory=list)
    """Lines with no recoverable trace id, with the reason. Never silently dropped."""
    duplicate_trace_ids: list[str] = field(default_factory=list)
    path: Path | None = None

    @property
    def trace_ids(self) -> list[str]:
        """The selection allowlist, deduplicated, in manifest order."""
        return list(dict.fromkeys(e.trace_id for e in self.entries))

    def by_trace_id(self) -> dict[str, EpisodeManifestEntry]:
        return {e.trace_id: e for e in self.entries}

    def as_record(self) -> dict[str, object]:
        return {
            "path": str(self.path) if self.path else None,
            "episodes": len(self.entries),
            "distinct_trace_ids": len(self.trace_ids),
            "duplicate_trace_ids": list(self.duplicate_trace_ids),
            "unusable_entries": list(self.unusable_entries),
            "clock_observable_false": sum(
                1 for e in self.entries if e.clock_observable is False
            ),
            "trace_class_counts": {
                cls: sum(1 for e in self.entries if e.trace_class == cls)
                for cls in sorted({e.trace_class for e in self.entries if e.trace_class})
            },
            "entries_without_trace_class": sum(
                1 for e in self.entries if not e.trace_class
            ),
            "agent_ids": sorted({e.agent_id for e in self.entries if e.agent_id}),
            "clock_gate_retries_total": sum(
                e.clock_gate_retries or 0 for e in self.entries
            ),
        }


def load_manifest(path: Path | str) -> ManifestSelection:
    """Read an append-only episode manifest (JSONL) into a :class:`ManifestSelection`.

    Blank lines are skipped. A line that is not JSON, or carries no recoverable trace id, is
    recorded in :attr:`ManifestSelection.unusable_entries` rather than raising -- the manifest
    is append-only and may have a torn final line, and one bad line must not cost the corpus.

    Raises:
        FileNotFoundError: if ``path`` does not exist. Selection cannot proceed without it, and
            falling back to name-based selection would ingest quarantined v1 traces and v2
            orphans.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"episode manifest not found at {target}. v2 selection is by manifest trace id; "
            f"falling back to workflow_name alone would ingest v2 orphan traces (deliberately "
            f"absent from the manifest) and risk the quarantined v1 namespace."
        )
    selection = ManifestSelection(path=target)
    seen: set[str] = set()
    for lineno, raw_line in enumerate(
        target.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            selection.unusable_entries.append(
                {"line": lineno, "reason": f"not valid JSON ({exc.msg})"}
            )
            continue
        if not isinstance(payload, Mapping):
            selection.unusable_entries.append(
                {"line": lineno, "reason": f"not a JSON object (got {type(payload).__name__})"}
            )
            continue
        trace_id = _first(payload, _TRACE_ID_KEYS)
        if not isinstance(trace_id, str) or not trace_id.strip():
            selection.unusable_entries.append(
                {
                    "line": lineno,
                    "reason": f"no trace id under any of {list(_TRACE_ID_KEYS)}",
                    "scenario": _first(payload, _SCENARIO_KEYS),
                }
            )
            continue
        trace_id = trace_id.strip()
        if trace_id in seen:
            selection.duplicate_trace_ids.append(trace_id)
        seen.add(trace_id)
        retries = payload.get("clock_gate_retries")
        clock = payload.get("clock_observable")
        raw_class = _first(payload, _TRACE_CLASS_KEYS)
        raw_agent = _first(payload, _AGENT_KEYS)
        selection.entries.append(
            EpisodeManifestEntry(
                trace_id=trace_id,
                scenario=_as_str(_first(payload, _SCENARIO_KEYS)),
                role=_as_str(_first(payload, _ROLE_KEYS)),
                pair=_as_str(_first(payload, _PAIR_KEYS)),
                seed=_as_str(_first(payload, _SEED_KEYS)),
                trace_class=_as_str(raw_class),
                agent_id=str(raw_agent).strip() if raw_agent else None,
                clock_observable=clock if isinstance(clock, bool) else None,
                clock_evidence=payload.get("clock_evidence"),
                clock_gate_retries=retries if isinstance(retries, int) else None,
                raw=payload,
            )
        )
    return selection


def _as_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text.lower() if text else None


def select_trace_ids(
    selection: ManifestSelection, *, namespace_trace_ids: Iterable[str] = ()
) -> tuple[list[str], list[str], list[str]]:
    """Reconcile the manifest allowlist against what the namespace actually contains.

    Args:
        selection: the loaded manifest.
        namespace_trace_ids: every trace id ``search_traces`` returned for the narrowing
            ``workflow_name``. Used only to *explain* the difference, never to widen selection.

    Returns:
        ``(selected, orphans, missing)``.

        * ``selected`` -- manifest ids to extract. This is the corpus.
        * ``orphans`` -- in the namespace but **not** in the manifest. Expected (control-only
          clock retries) and deliberately **not** extracted. Reported so the difference is
          asserted rather than guessed at.
        * ``missing`` -- in the manifest but **not** found in the namespace. Always a problem:
          the manifest claims an episode whose trace cannot be seen, which usually means a
          delivery failure the workload did not catch.
    """
    allow = selection.trace_ids
    namespace = list(dict.fromkeys(str(t) for t in namespace_trace_ids))
    allow_set = set(allow)
    namespace_set = set(namespace)
    orphans = [t for t in namespace if t not in allow_set]
    missing = [t for t in allow if namespace and t not in namespace_set]
    return allow, orphans, missing


@dataclass(slots=True)
class PairClockVerdict:
    """Whether one ``(pair, seed)`` group satisfies the pair-level clock guarantee."""

    pair_key: str
    trace_ids: list[str]
    satisfied: bool
    traces_with_clock: list[str] = field(default_factory=list)
    traces_without_clock: list[str] = field(default_factory=list)
    detail: str = ""

    def as_record(self) -> dict[str, object]:
        return {
            "pair_key": self.pair_key,
            "satisfied": self.satisfied,
            "trace_ids": list(self.trace_ids),
            "with_clock": list(self.traces_with_clock),
            "without_clock": list(self.traces_without_clock),
            "detail": self.detail,
        }


def trace_exposes_clock(payload: Mapping[str, object]) -> bool:
    """Whether any ``lookup_refund_policy`` read in this trace exposed the world clock.

    Reads the span payloads directly rather than trusting the manifest's ``clock_observable``,
    so the check is a measurement of the trace and not a restatement of what the workload
    believed.
    """
    spans = payload.get("spans")
    if not isinstance(spans, list):
        return False
    for span in spans:
        if not isinstance(span, Mapping):
            continue
        if span.get("name") != "lookup_refund_policy":
            continue
        raw = span.get("output_value")
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping) and parsed.get(CLOCK_FIELD):
            return True
    return False


def assert_pair_level_clock(
    selection: ManifestSelection,
    trace_payloads: Mapping[str, Mapping[str, object]],
) -> list[PairClockVerdict]:
    """Check the PAIR-level clock guarantee, and nothing stronger.

    For each ``(pair, seed)`` group, at least one of its traces must expose
    ``evaluated_as_of``. A single trace lacking it is **not** a failure -- that is the
    documented and expected state for some failing episodes, and filtering on it would discard
    a quarter of the failure corpus including both transient-HTTP failures and the
    over-refusal.

    Returns one verdict per group. The caller decides what to do with an unsatisfied group;
    this function does not raise, because a pair that genuinely has no clock anywhere is a
    finding to report, not a reason to abandon the extraction.
    """
    groups: dict[str, list[EpisodeManifestEntry]] = {}
    for entry in selection.entries:
        groups.setdefault(entry.pair_key, []).append(entry)

    verdicts: list[PairClockVerdict] = []
    for pair_key in sorted(groups):
        members = groups[pair_key]
        with_clock: list[str] = []
        without: list[str] = []
        for entry in members:
            payload = trace_payloads.get(entry.trace_id)
            if payload is None:
                without.append(entry.trace_id)
                continue
            (with_clock if trace_exposes_clock(payload) else without).append(entry.trace_id)
        satisfied = bool(with_clock)
        if satisfied:
            detail = (
                f"{len(with_clock)}/{len(members)} trace(s) in this pair expose "
                f"{CLOCK_FIELD}; the pair-level guarantee holds"
            )
        else:
            detail = (
                f"NO trace in this pair exposes {CLOCK_FIELD}. The refund-versus-escalate "
                f"decision is unanswerable from read tools anywhere in this pair, so any task "
                f"compiled from it is unsolvable at a moving clock"
            )
        verdicts.append(
            PairClockVerdict(
                pair_key=pair_key,
                trace_ids=[e.trace_id for e in members],
                satisfied=satisfied,
                traces_with_clock=with_clock,
                traces_without_clock=without,
                detail=detail,
            )
        )
    return verdicts


def cross_check(
    selection: ManifestSelection,
    derived: Mapping[str, Mapping[str, object]],
) -> list[dict[str, object]]:
    """Compare manifest fields against what was derived from the traces. Reports, never overrides.

    Args:
        selection: the loaded manifest.
        derived: ``trace_id -> {"scenario": ..., "role": ..., "pairs_with": ...}`` as recovered
            from the traces' own spans by :mod:`nl2vf.extract.episodes`.

    Returns:
        One record per disagreement. An empty list means the instrumentation and the manifest
        agree, which is the expected case and worth asserting in tests.

    A disagreement is deliberately **not** resolved in the manifest's favour. The manifest is
    the test oracle; if the traces say something different, that difference is the finding, and
    overwriting the derived value would destroy the only evidence of it.
    """
    problems: list[dict[str, object]] = []
    for entry in selection.entries:
        got = derived.get(entry.trace_id)
        if got is None:
            problems.append(
                {
                    "trace_id": entry.trace_id,
                    "field": "*",
                    "manifest": entry.scenario,
                    "derived": None,
                    "reason": "manifest lists this episode but nothing was derived for it",
                }
            )
            continue
        for field_name, manifest_value in (
            ("scenario", entry.scenario),
            ("role", entry.role),
        ):
            derived_value = got.get(field_name)
            if manifest_value is None or derived_value is None:
                continue
            if str(derived_value).strip().lower() != manifest_value:
                problems.append(
                    {
                        "trace_id": entry.trace_id,
                        "field": field_name,
                        "manifest": manifest_value,
                        "derived": derived_value,
                        "reason": (
                            "manifest and trace instrumentation disagree; the derived value is "
                            "kept, and this disagreement is the finding"
                        ),
                    }
                )
    return problems
