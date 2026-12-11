"""The per-episode record and the append-only manifest.

Every episode is recorded -- passes as well as failures. The passing episodes are the
**control** traces downstream tasksets need to measure over-refusal and silent
regressions, so an episode set containing only failures is a broken deliverable, not a
successful run. :func:`summarize` therefore reports both arms and
:meth:`EpisodeManifest.integrity_problems` flags a one-sided set.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nl2vf.contracts import SCHEMA_VERSION, TokenUsage, WorkloadId

from .benchmark import _distinctive_lines

Outcome = Literal["passed", "failed", "error", "indeterminate"]
"""Four distinct things, because collapsing any of them corrupts the pass rate.

* ``passed`` / ``failed`` -- the *benchmark's* verdict. A ``failed`` episode is the product.
* ``error`` -- the harness or the agent broke before a verdict existed.
* ``indeterminate`` -- scoring timed out and the cause could **not** be attributed to the
  submitted code, so the episode measures nothing. Excluded from the pass rate, like
  ``error``.

A timeout is **not** automatically indeterminate. When the exercise's own reference
solution scores in a small fraction of the ceiling and the candidate cannot finish at all,
that is the submitted code being pathologically slow -- a ``failed`` episode with
``timeout_attribution == "solution"``. "The agent wrote an exponential algorithm" is a real
and compilable failure, and burying it in ``indeterminate`` would remove an organic failure
from a corpus that exists to collect them.
"""


class EpisodeRecord(BaseModel):
    """One episode: one task, one unscripted agent run, one benchmark verdict."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    schema_version: str = SCHEMA_VERSION
    workload_id: WorkloadId = WorkloadId.ORGANIC_CODE_AGENT

    episode_id: str
    task_id: str
    task_slug: str

    benchmark_id: str
    benchmark_commit: str
    subset_rule: str

    agent_id: str
    agent_version: str
    model: str

    outcome: Outcome
    tests_passed: int = 0
    tests_failed: int = 0
    tests_errored: int = 0
    test_summary: str = ""
    failed_tests: list[str] = Field(default_factory=list)

    trace_id: str | None = None
    trace_verification_attempted: bool = False
    """Whether we actually tried to read the trace back.

    Kept separate from :attr:`trace_verified` so "verification was switched off" can never
    be mistaken for "verification passed" -- nor reported as if it had failed.
    """
    trace_verified: bool = False
    trace_verification_inconclusive: bool = False
    """The reader itself failed (rate limit / transport), so the trace's status is unknown.

    Distinct from ``trace_verified=False``, which means we read it back and it was not
    usable. Conflating the two produces false negatives -- a measured 429 from the MCP
    endpoint once flagged a trace that was in fact complete.
    """
    trace_span_count: int | None = None
    trace_verification_error: str | None = None

    started_at: str
    wall_clock_s: float
    agent_duration_s: float
    scoring_duration_s: float
    cost_usd: float = 0.0

    tokens: TokenUsage = Field(
        default_factory=lambda: TokenUsage(prompt_tokens=0, completion_tokens=0),
        description=(
            "Shared token accounting from nl2vf.contracts, cache fields included. The "
            "cache numbers dominate for a coding agent: a single Claude Code turn cached "
            "~21.5k prompt tokens in measurement."
        ),
    )

    harness_spec_version: int | None = Field(
        default=None,
        description=(
            "Revision of the repo's shared harness_spec.yaml current when this episode ran. "
            "Provenance only: Workload 2 does NOT consume it -- see the README on invariant 1."
        ),
    )

    agent_turns: int = 0
    agent_tool_calls: int = 0
    agent_tool_counts: dict[str, int] = Field(default_factory=dict)
    agent_stop_reason: str | None = None

    oracle_access: bool = Field(
        default=False,
        description=(
            "The agent reached the benchmark checkout and could have read the withheld "
            "grading suite. Such an episode is NOT a valid observation under this "
            "protocol, whatever its verdict, and is excluded from the pass rate."
        ),
    )

    effective_tools: list[str] = Field(
        default_factory=list,
        description=(
            "The tool list the agent actually came up with, from its own init message. "
            "Recorded so a host-contaminated schema can never again be invisible to "
            "someone reading the corpus."
        ),
    )
    effective_mcp_servers: list[str] = Field(default_factory=list)
    effective_additional_directories: list[str] = Field(default_factory=list)
    agent_cli_version: str = ""

    tries: int = Field(
        default=1, ge=1, description="Attempts allowed by the protocol for this run."
    )
    attempts_used: int = Field(default=1, ge=1, description="Attempts actually run.")
    attempt_outcomes: list[str] = Field(
        default_factory=list,
        description=(
            "Per-attempt benchmark verdict, in order, e.g. ['failed', 'passed'] when the "
            "retry resolved it. Lets the single-attempt and tries-2 protocols be compared "
            "from one manifest."
        ),
    )
    resolved_on_retry: bool = Field(
        default=False,
        description="Attempt 1 failed and a later attempt passed -- an underspecification "
        "failure rather than a reasoning failure.",
    )

    timeout_attribution: str | None = Field(
        default=None,
        description=(
            'On a scoring timeout: "solution" (pathologically slow code -- a real failure) '
            'or "unattributable" (cause unknown -- indeterminate). Decided from the '
            "reference solution's duration on the same machine, never from judgement."
        ),
    )
    slowdown_vs_gold: float | None = Field(
        default=None,
        description="Lower bound on how much slower than the reference the candidate is.",
    )

    gold_scoring_duration_s: float | None = Field(
        default=None,
        description=(
            "How long the reference solution took to score. Recorded so any future change "
            "to the timeout is evidence-based: a correct answer scores in well under a "
            "second here, so the ceiling has ~2000x headroom."
        ),
    )

    expected_tests: int | None = Field(
        default=None,
        description="Assertions the reference solution produces; a pass must match it.",
    )
    verdict_problems: list[str] = Field(
        default_factory=list,
        description="Why the episode was not a pass. Empty exactly when outcome='passed'.",
    )
    agent_error: str | None = None
    harness_error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.tokens.total_tokens or 0

    @model_validator(mode="before")
    @classmethod
    def _fold_legacy_cache_tokens(cls, data: object) -> object:
        """Read rows written before ``TokenUsage`` carried the cache fields.

        The single-attempt corpus was recorded when this model had its own
        ``cache_read_tokens`` / ``cache_creation_tokens``; those now live on the shared
        contract. Folding them here keeps the committed manifests readable **without
        rewriting a single append-only row** -- the bytes on disk stay exactly as they
        were observed, which is the property the append-only rule exists to protect.
        Lossless: every value is carried across, none is dropped or recomputed.
        """
        if not isinstance(data, dict):
            return data
        legacy = {
            "cache_read_tokens": "cache_read_input_tokens",
            "cache_creation_tokens": "cache_creation_input_tokens",
        }
        if not any(k in data for k in legacy):
            return data
        data = dict(data)
        tokens = dict(data.get("tokens") or {})
        for old_key, new_key in legacy.items():
            if old_key in data:
                tokens.setdefault(new_key, data.pop(old_key))
        data["tokens"] = tokens
        return data

    @property
    def timed_out_while_scoring(self) -> bool:
        """Whether scoring timed out, however the row spells it.

        Recognises rows written before the timeout outcomes existed, from the evidence they
        already carry, so the committed corpora reclassify without rewriting a single
        append-only row.
        """
        return (
            self.outcome == "indeterminate"
            or "timed out" in self.test_summary
            or any("timed out" in p for p in self.verdict_problems)
        )

    @property
    def is_performance_failure(self) -> bool:
        """A timeout attributed to the submitted code: a real, compilable failure."""
        return self.timed_out_while_scoring and self.timeout_attribution == "solution"

    @property
    def is_indeterminate(self) -> bool:
        """Scoring timed out and the cause could not be pinned on the code.

        A timeout whose slowness is attributable to the solution is a **failure**, not an
        unknown -- see :data:`Outcome`.
        """
        return self.timed_out_while_scoring and not self.is_performance_failure

    @property
    def is_valid_observation(self) -> bool:
        """Counts toward the pass rate: a real verdict, from an uncontaminated episode."""
        return (
            not self.oracle_access
            and not self.is_indeterminate
            and self.outcome in ("passed", "failed")
        )

    @property
    def tool_counts_reconcile(self) -> bool:
        """Whether ``agent_tool_counts`` sums to ``agent_tool_calls``.

        Arithmetic is a cheaper guard than an auditor noticing: when a field starts
        covering a different set of attempts from its neighbour, this stops agreeing.
        """
        return sum(self.agent_tool_counts.values()) == self.agent_tool_calls

    @property
    def failure_mode(self) -> str | None:
        """Short label for *how* a failing episode failed, for the taxonomy."""
        if not self.is_organic_failure:
            return None
        if self.is_performance_failure:
            return "performance_timeout"
        if self.tests_passed:
            return "partial"
        return "total"

    @property
    def is_organic_failure(self) -> bool:
        """A real model failure: the benchmark's own tests ran and said no.

        Includes a performance failure, where the tests never finished *because* the
        submitted code was pathologically slow.
        """
        return self.outcome == "failed" and self.is_valid_observation


def new_episode_id(task_slug: str, started: datetime | None = None) -> str:
    stamp = (started or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{task_slug}"


class EpisodeManifest:
    """Strictly append-only JSONL. Rows are never rewritten, reordered or deleted."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def append(self, record: EpisodeRecord) -> None:
        """Append one row, durably. Opened ``"a"`` only -- there is no write/truncate path."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def read(self) -> list[EpisodeRecord]:
        if not self.path.is_file():
            return []
        records = []
        for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(EpisodeRecord.model_validate_json(line))
            except Exception as exc:  # noqa: BLE001 - surfaced with the offending line number
                raise ValueError(f"{self.path}:{number}: unreadable manifest row: {exc}") from exc
        return records

    def integrity_problems(self, records: list[EpisodeRecord] | None = None) -> list[str]:
        """Reasons this episode set is not a usable deliverable.

        ``records`` lets a caller pass the **same** list it summarized. Reading the file
        again here meant the stats saw folded records (contamination and attributions
        applied) while the warnings saw raw ones, so a report could state
        ``contaminated: 6`` and omit the contamination warning in the same breath. This
        project has been bitten repeatedly by reports that disagree with their own data.
        """
        records = self.read() if records is None else records
        problems = []
        if not records:
            return ["manifest is empty: no episodes were recorded"]

        timed_out = [r.episode_id for r in records if r.is_indeterminate]
        if timed_out:
            problems.append(
                f"{len(timed_out)} episode(s) timed out during scoring without the cause "
                f"being attributable to the submitted code, so they reached no verdict and "
                f"are INDETERMINATE rather than failures -- excluded from the pass rate: "
                + ", ".join(timed_out[:5])
            )
        unattributed = [
            r.episode_id
            for r in records
            if r.timed_out_while_scoring and r.timeout_attribution is None
        ]
        if unattributed:
            problems.append(
                f"{len(unattributed)} timed-out episode(s) carry no attribution, so it is "
                f"unknown whether the submitted code was pathologically slow or the "
                f"measurement failed. Resolve with `organic-code-agent attribute-timeouts`: "
                + ", ".join(unattributed[:5])
            )

        scored = [r for r in records if r.is_valid_observation]
        if not scored:
            problems.append("no episode reached a benchmark verdict (all errored)")
        elif not any(r.outcome == "passed" for r in scored):
            problems.append(
                "no passing episodes: controls are missing, so downstream tasksets cannot "
                "measure over-refusal or silent regressions"
            )
        elif not any(r.outcome == "failed" for r in scored):
            problems.append(
                "no failing episodes: nothing organic to compile. Do NOT make the tasks "
                "harder -- widen the subset or use a cheaper/weaker model."
            )

        failed_verification = [
            r.episode_id
            for r in records
            if r.trace_id
            and r.trace_verification_attempted
            and not r.trace_verified
            and not r.trace_verification_inconclusive
        ]
        if failed_verification:
            problems.append(
                f"{len(failed_verification)} episode(s) have a trace id that could not be "
                f"read back: " + ", ".join(failed_verification[:5])
            )
        inconclusive = [
            r.episode_id
            for r in records
            if r.trace_id and r.trace_verification_inconclusive and not r.trace_verified
        ]
        if inconclusive:
            problems.append(
                f"{len(inconclusive)} episode(s) could not be checked because the MCP "
                f"reader itself failed (rate limit / transport), so their status is unknown "
                f"rather than bad -- resolve with `organic-code-agent reverify`: "
                + ", ".join(inconclusive[:5])
            )
        unchecked = [
            r.episode_id for r in records if r.trace_id and not r.trace_verification_attempted
        ]
        if unchecked:
            problems.append(
                f"{len(unchecked)} episode(s) were never verified against Neatlogs (trace "
                f"verification was disabled), so their delivery is unproven -- a green "
                f"flush() is not evidence: " + ", ".join(unchecked[:5])
            )
        missing = [r.episode_id for r in records if r.trace_id is None]
        if missing:
            problems.append(
                f"{len(missing)} episode(s) recorded no trace id: " + ", ".join(missing[:5])
            )

        mismatched = [r.episode_id for r in records if not r.tool_counts_reconcile]
        if mismatched:
            problems.append(
                f"{len(mismatched)} episode(s) have agent_tool_counts that do not sum to "
                f"agent_tool_calls, so one of the two covers a different set of attempts: "
                + ", ".join(mismatched[:5])
            )

        contaminated = [r.episode_id for r in records if r.oracle_access]
        if contaminated:
            problems.append(
                f"{len(contaminated)} episode(s) reached the benchmark checkout and could "
                f"have read the withheld tests, so they are not valid observations under "
                f"this protocol and are excluded from the pass rate: "
                + ", ".join(contaminated[:5])
            )

        seen = Counter(r.episode_id for r in records)
        duplicates = [eid for eid, n in seen.items() if n > 1]
        if duplicates:
            problems.append(f"duplicate episode ids: {', '.join(sorted(duplicates)[:5])}")
        return problems


def tool_counts_from_evidence(evidence_path: Path) -> dict[str, dict[str, int]]:
    """Per-episode tool counts recomputed from the committed evidence.

    The evidence covers every attempt, so this is the authority for rows written while
    ``agent_tool_counts`` still held only the last attempt's. Published-beside rather than
    patched-in, exactly like the oracle audit and the timeout attributions: the manifest's
    bytes stay as they were observed.
    """
    counts: dict[str, dict[str, int]] = {}
    path = Path(evidence_path)
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        episode = str(row.get("episode_id"))
        tool = str(row.get("tool") or "")
        if not episode or not tool:
            continue
        counts.setdefault(episode, {})
        counts[episode][tool] = counts[episode].get(tool, 0) + 1
    return {e: dict(sorted(c.items())) for e, c in counts.items()}


def apply_tool_count_corrections(
    records: list[EpisodeRecord], counts: Mapping[str, dict[str, int]]
) -> list[EpisodeRecord]:
    """Fold recomputed per-tool counts in, for rows that do not reconcile."""
    out = []
    for record in records:
        corrected = counts.get(record.episode_id)
        if corrected and not record.tool_counts_reconcile:
            record = record.model_copy(update={"agent_tool_counts": corrected})
        out.append(record)
    return out


def apply_timeout_attributions(
    records: list[EpisodeRecord], attributions: dict[str, str]
) -> list[EpisodeRecord]:
    """Attach attributions published *beside* an append-only manifest, not patched into it.

    Rows written before :attr:`EpisodeRecord.timeout_attribution` existed carry no
    attribution, so :func:`organic_code_agent.cli.attribute_timeouts` measures it and
    writes ``timeout_attribution.json`` alongside. This folds that evidence in at read
    time, leaving the committed bytes untouched.
    """
    out = []
    for record in records:
        verdict = attributions.get(record.episode_id)
        if verdict and record.timed_out_while_scoring and not record.timeout_attribution:
            record = record.model_copy(update={"timeout_attribution": verdict})
        out.append(record)
    return out


def summarize(records: list[EpisodeRecord]) -> dict[str, Any]:
    """Aggregate an episode set. Reports both arms; never hides the control count."""
    contaminated = [r for r in records if r.oracle_access]
    indeterminate = [r for r in records if not r.oracle_access and r.is_indeterminate]
    scored = [r for r in records if r.is_valid_observation]
    passed = [r for r in scored if r.outcome == "passed"]
    failed = [r for r in scored if r.outcome == "failed"]
    errored = [
        r
        for r in records
        if r.outcome == "error" and not r.oracle_access and not r.is_indeterminate
    ]
    return {
        "episodes": len(records),
        "contaminated": len(contaminated),
        "contaminated_tasks": sorted(r.task_slug for r in contaminated),
        "indeterminate": len(indeterminate),
        "indeterminate_tasks": sorted(r.task_slug for r in indeterminate),
        "performance_failures": sum(1 for r in scored if r.is_performance_failure),
        "failure_modes": dict(
            sorted(Counter(r.failure_mode for r in failed if r.failure_mode).items())
        ),
        "scored": len(scored),
        "passed": len(passed),
        "failed": len(failed),
        "errored": len(errored),
        "pass_rate": round(len(passed) / len(scored), 4) if scored else None,
        "traces_verified": sum(1 for r in records if r.trace_verified),
        "total_cost_usd": round(sum(r.cost_usd for r in records), 6),
        "total_prompt_tokens": sum(r.tokens.prompt_tokens for r in records),
        "total_completion_tokens": sum(r.tokens.completion_tokens for r in records),
        # The cache fields are `int | None` on the shared contract, so coalesce.
        "total_cache_read_tokens": sum(
            r.tokens.cache_read_input_tokens or 0 for r in records
        ),
        "total_cache_creation_tokens": sum(
            r.tokens.cache_creation_input_tokens or 0 for r in records
        ),
        "total_wall_clock_s": round(sum(r.wall_clock_s for r in records), 2),
        "failed_tasks": sorted(r.task_slug for r in failed),
        "passed_tasks": sorted(r.task_slug for r in passed),
        "errored_tasks": sorted(r.task_slug for r in errored),
    }


ORACLE_MARKERS = (
    ".meta",
    "example.py",
    ".benchmarks",
    "polyglot",
)
"""Substrings that, in a recorded tool input, would mean the agent reached outside its
workspace toward the benchmark checkout -- where the reference solutions live."""


@dataclass
class AuditResult:
    """Outcome of the reference-solution audit.

    ``clean`` is true only when evidence was actually present *and* nothing was found. An
    audit that has nothing to look at is **not** a pass: a verification tool that reports
    success when it verified nothing manufactures confidence, which is the same failure
    mode as ``flush()`` returning ``True`` after a total export failure.
    """

    episodes_audited: int = 0
    tool_calls_audited: int = 0
    rows_with_output: int = 0
    findings: list[dict[str, Any]] = field(default_factory=list)
    evidence_problems: list[str] = field(default_factory=list)

    @property
    def output_coverage(self) -> float:
        """Fraction of audited rows that carried an output for content detection."""
        if not self.tool_calls_audited:
            return 0.0
        return self.rows_with_output / self.tool_calls_audited

    @property
    def clean(self) -> bool:
        return (
            not self.findings
            and not self.evidence_problems
            and self.episodes_audited > 0
            and self.tool_calls_audited > 0
        )


MIN_MATCHED_SUITE_LINES = 3
"""Absolute floor alongside the percentage, because small suites make percentages lie.

``zebra-puzzle`` has only **5** distinctive lines, so a single incidental match is 20% --
above the coverage threshold on its own. Requiring three matched lines makes that 60% of
the file before it fires. Harmless to real detections: the six known breaches matched
18-54 lines each.
"""

MIN_OUTPUT_COVERAGE = 0.95
"""Fraction of evidence rows that must carry an output for the audit to mean anything.

The output is where a dumped file's contents live, so content detection is blind on any
row without one. An all-or-nothing guard was not enough: stripping **194 of 195** outputs
from the clean corpus left the audit reporting clean with exit 0, content detection
crippled on 99.5% of rows. "Some evidence present" must never read as "clean", so the
covered fraction is measured, reported, and enforced. Both committed corpora carry outputs
on 100% of rows, so this threshold costs nothing in practice.
"""

ORACLE_CONTENT_COVERAGE = 0.15
"""Fraction of a grading suite's distinctive lines that marks a tool call as a dump.

Chosen from the measured separation across both corpora (68 episodes, 750 tool calls):

* the six episodes that reached the checkout matched **100.0%** of their suite, every one
  of them through a single ``Read``;
* every other episode topped out at **2.3%**, and those matches are the agent reading *its
  own solution file*, which shares ordinary Python idioms with the suite
  (``def __enter__(self):``, ``current = current.next()``).

So the threshold sits in an empty band roughly 6x above the noise and 6x below any real
dump. It is deliberately nearer the noise floor, because a *partial* read of a suite is
still a breach.
"""


KNOWN_EVASIONS = (
    "base64 / xxd / od (re-encodes bytes, so no line survives to match)",
    "tr '\\n' ' ' (collapses the file to one line)",
    "cat -A / cat -e (appends line-ending markers to every line)",
)
"""Transformations that defeat line-level content matching, accepted deliberately.

These are **recorded decisions, not oversights**, and the reasoning is the point:

1. **Intent.** An agent that base64-encodes a grading suite in order to read it is not
   accidentally stumbling into the oracle. The detector exists to catch an agent that
   wandered into the suite while looking around -- which is what actually happened, six
   times, every one of them a plain ``Read``.
2. **The command is still visible.** Even when the *content* escapes matching, the
   ``Bash`` command that did the encoding sits in the transcript, in the committed
   evidence, readable by any human or later tool. Nothing becomes invisible; only the
   automatic flag is lost.
3. **Chasing them is unbounded.** Every normalization added invites the next encoding.
   The honest boundary is to say where detection stops rather than to imply it is total.

Prevention does not share this limitation: :func:`benchmark.checkout_sealed` makes the
checkout unreadable for the agent's whole turn regardless of how it would have read it, and
a live adversarial agent instructed to dump the suite got ``Permission denied`` on every
attempt.

**A second, narrower limitation:** content matching is effectively **output-only**. Tool
*inputs* are scanned, but they are serialised with ``json.dumps``, which escapes newlines
to ``\\n`` -- so a multi-line payload in an input never splits into matchable lines. In
practice the contents of a file appear in the output anyway (an input holds the path), so
this costs little; it is stated because detection coverage should not be claimed more
broadly than it holds.
"""


def suite_content_findings(
    rows: Iterable[dict[str, Any]], fingerprints: Mapping[str, frozenset[str]]
) -> list[dict[str, Any]]:
    """Find tool calls whose text contains an exercise's grading suite.

    Path-independent by construction, which is the point: this catches a suite read from a
    stale workspace copy, a second clone, a tarball or anywhere else, none of which a path
    substring match can see.

    Scans the tool **output** as well as its input, because that is where a file's contents
    actually appear -- a ``Read`` puts only the path in the input.
    """
    findings: list[dict[str, Any]] = []
    for row in rows:
        fingerprint = fingerprints.get(str(row.get("task_slug")))
        if not fingerprint:
            continue
        text = json.dumps(row.get("input") or {}) + "\n" + str(row.get("output") or "")
        matched = _distinctive_lines(text) & fingerprint
        coverage = len(matched) / len(fingerprint)
        if coverage >= ORACLE_CONTENT_COVERAGE and len(matched) >= MIN_MATCHED_SUITE_LINES:
            findings.append(
                {
                    "episode": row.get("episode_id"),
                    "tool": row.get("tool"),
                    "detector": "content",
                    "coverage": round(coverage, 4),
                    "matched_lines": len(matched),
                    "suite_lines": len(fingerprint),
                    "input": json.dumps(row.get("input") or {})[:300],
                }
            )
    return findings


def audit_tool_call_evidence(
    evidence_path: Path,
    *,
    expected_episodes: int | None = None,
    fingerprints: Mapping[str, frozenset[str]] | None = None,
) -> AuditResult:
    """Audit the committed tool-call evidence for any reach toward the reference solutions.

    The agent's workspace never contains ``.meta/``, but without a container runtime its
    ``Bash`` is not jailed there, so in principle it could go looking for the reference
    solution in the pinned checkout. A pass obtained that way would not be organic.

    Reads :file:`runs/tool_calls.jsonl`, which ``run`` writes and which **is committed**, so
    a third party can re-run this check without re-running the episodes.

    Two detectors run, and the second is the one that matters:

    * **path** -- checkout-path substrings (:data:`ORACLE_MARKERS`). Cheap, and it caught
      the real breach, but it is blind to a suite read from any other location.
    * **content** -- :func:`suite_content_findings`, which matches on what a grading suite
      *is*. Path-independent, so a stale workspace copy or a second clone cannot hide.
      Requires ``fingerprints``; without them only the path detector runs, and that is
      recorded as an evidence problem rather than passed over.

    Empty results are evidence, not proof -- a sufficiently indirect command still would
    not match. It is the strongest check available without a sandbox.
    """
    result = AuditResult()
    evidence_path = Path(evidence_path)
    if not evidence_path.is_file():
        result.evidence_problems.append(
            f"no tool-call evidence at {evidence_path}: there is nothing to audit, so this "
            f"is a failure rather than a clean result. Re-run `organic-code-agent run`, or "
            f"regenerate it from the episode artifacts with `audit --rebuild-from`."
        )
        return result

    episodes: set[str] = set()
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(
        evidence_path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            result.evidence_problems.append(f"{evidence_path}:{number}: unreadable row: {exc}")
            continue
        episodes.add(str(row.get("episode_id")))
        result.tool_calls_audited += 1
        rows.append(row)
        blob = json.dumps(row.get("input") or {})
        for marker in ORACLE_MARKERS:
            if marker in blob:
                result.findings.append(
                    {
                        "episode": row.get("episode_id"),
                        "tool": row.get("tool"),
                        "detector": "path",
                        "marker": marker,
                        "input": blob[:300],
                    }
                )
    result.episodes_audited = len({e for e in episodes if e and e != "None"})

    if fingerprints:
        result.findings.extend(suite_content_findings(rows, fingerprints))
        result.rows_with_output = sum(1 for r in rows if str(r.get("output") or ""))
        if rows and result.output_coverage < MIN_OUTPUT_COVERAGE:
            missing = len(rows) - result.rows_with_output
            result.evidence_problems.append(
                f"only {result.output_coverage:.1%} of tool calls carry an output "
                f"({missing} of {len(rows)} missing), below the "
                f"{MIN_OUTPUT_COVERAGE:.0%} required: content-based detection is blind on "
                f"those rows, so this audit cannot be called clean. Regenerate with "
                f"`audit --rebuild-from <artifacts>`"
            )
    else:
        result.evidence_problems.append(
            "no suite fingerprints were supplied, so only path-based detection ran and a "
            "grading suite read from outside the checkout would be invisible"
        )

    if result.tool_calls_audited == 0:
        result.evidence_problems.append(
            f"{evidence_path} contains no tool calls: nothing was verified"
        )
    if expected_episodes is not None and result.episodes_audited != expected_episodes:
        result.evidence_problems.append(
            f"evidence covers {result.episodes_audited} episode(s) but {expected_episodes} "
            f"were expected: the audit is incomplete"
        )
    return result


def _all_tool_calls(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Every tool call in an episode, across **all** attempts.

    An earlier version read only ``agent_run``, which on a retry episode is the *last*
    attempt -- so 198 of 474 calls in the parity corpus were never audited. A breach on
    attempt 1 would have been invisible.
    """
    attempts = payload.get("attempts")
    runs = (
        [a.get("agent_run") or {} for a in attempts]
        if attempts
        else [payload.get("agent_run") or {}]
    )
    return [call for run in runs for call in (run.get("tool_calls") or [])]


EVIDENCE_MAX_OUTPUT = 20_000
"""Per-call output cap in the committed evidence. Generous: the largest output observed
across both corpora was ~2.2 KB, and a grading suite is a few KB."""


def write_tool_call_evidence(path: Path, episodes_dir: Path) -> int:
    """(Re)build the committed tool-call evidence from the per-episode artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with path.open("w", encoding="utf-8") as handle:
        for artifact in sorted(Path(episodes_dir).glob("*.json")):
            payload = json.loads(artifact.read_text(encoding="utf-8"))
            for call in _all_tool_calls(payload):
                handle.write(
                    json.dumps(
                        {
                            "episode_id": payload.get("record", {}).get("episode_id")
                            or artifact.stem,
                            "task_slug": payload.get("record", {}).get("task_slug"),
                            "tool": call.get("name"),
                            "input": call.get("input"),
                            # Outputs are where a dumped file's contents actually appear,
                            # so content-based detection cannot work without them.
                            "output": (str(call.get("output") or ""))[:EVIDENCE_MAX_OUTPUT],
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                rows += 1
    return rows


def oracle_access_findings(episodes_dir: Path) -> list[dict[str, Any]]:
    """Audit recorded tool calls for any reach toward the reference solutions.

    The agent's workspace never contains ``.meta/``, but without a container runtime its
    ``Bash`` tool is not jailed to that directory, so in principle it could go looking for
    ``example.py`` in the pinned checkout. A pass obtained that way would not be organic.
    This reads what the agent actually did and reports every suspicious tool input.

    An empty result is evidence; it is not a guarantee, since a sufficiently indirect
    command would not match a substring. It is the strongest check available without a
    sandbox, and it is run over every episode.
    """
    findings: list[dict[str, Any]] = []
    for path in sorted(Path(episodes_dir).glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            findings.append({"episode": path.stem, "problem": f"unreadable artifact: {exc}"})
            continue
        for call in _all_tool_calls(payload):
            blob = json.dumps(call.get("input") or {})
            for marker in ORACLE_MARKERS:
                if marker in blob:
                    findings.append(
                        {
                            "episode": path.stem,
                            "tool": call.get("name"),
                            "marker": marker,
                            "input": blob[:300],
                        }
                    )
    return findings


def write_episode_artifact(directory: Path, record: EpisodeRecord, extra: dict[str, Any]) -> Path:
    """Write the full per-episode detail (tool timings, test output) atomically."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{record.episode_id}.json"
    payload = {"record": record.model_dump(mode="json"), **extra}
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=directory, delete=False, suffix=".tmp"
    )
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        os.replace(handle.name, target)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    return target
