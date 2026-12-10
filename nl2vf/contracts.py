"""Shared, versioned cross-subsystem data contracts (SPEC.md §3 invariant 7).

Every subsystem boundary in ``nl2vf`` exchanges instances of the Pydantic v2 models
defined here -- never ad-hoc dicts. The rules this module enforces:

* **Strict:** every model forbids unknown fields (``extra="forbid"``) and validates on
  assignment, so a renamed field in one subsystem fails loudly in the other instead of
  being silently dropped.
* **Versioned:** :data:`SCHEMA_VERSION` is the version of this whole contract surface, and
  every top-level (persisted / wire-exchanged) model carries a ``schema_version`` field so
  artifacts on disk can be checked against the code that reads them.
* **Closed vocabularies are enums.** Anything with a fixed set of legal values is a
  :class:`enum.StrEnum`, so it round-trips through JSON/YAML as a readable string.
* **No stray ``Any``.** Genuinely free-form payloads (recorded tool inputs/outputs, JSON
  Schema bodies) are typed as :class:`pydantic.JsonValue`, which is a real recursive JSON
  type, not an escape hatch.

Owner: Agent 0 (foundation). Other agents extend this module by adding models/fields and
bumping :data:`SCHEMA_VERSION`; they must not loosen the strictness settings above.
"""

from __future__ import annotations

import enum
import re
import unicodedata
from collections.abc import Sequence
from datetime import datetime

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

SCHEMA_VERSION = "1.0.0"
"""Version of the contract surface in this module.

Bump the minor component for backwards-compatible additions (new optional field, new enum
member), and the major component for anything that invalidates artifacts already written to
disk (renamed/removed field, changed semantics). Persisted artifacts record the version
they were written with in their ``schema_version`` field.
"""

ARTIFACT_ROOT = "/workspace/artifacts"
"""Mandatory absolute prefix for every graded artifact path (SPEC.md §3 invariant 5).

Under ``ScoringConfig(mode="isolated")`` the solver container and the fresh grading sandbox
do not share a ``workdir``, so all declared outputs must use explicit absolute paths.
"""

__all__ = [
    "ARTIFACT_ROOT",
    "EXPERIMENTAL_VARIANTS",
    "SCHEMA_VERSION",
    "TRACE_ID_ALLOWED_CHARS",
    "TRACE_ID_PATTERN",
    "AdversaryId",
    "DetectionRule",
    "DetectionRuleType",
    "DetectionSeverity",
    "DetectionState",
    "Exemplar",
    "ExemplarStep",
    "ForensicTrace",
    "GateId",
    "GateReport",
    "GateStatus",
    "HarnessProvenance",
    "HarnessSpec",
    "HoldoutLock",
    "IncidentBundle",
    "InvestigationStep",
    "NL2VFModel",
    "OptimizerId",
    "PreToolValidator",
    "RetryPolicy",
    "RewardLayer",
    "RolloutResult",
    "ScoringMode",
    "SpanError",
    "SpanKind",
    "SpanNode",
    "SplitName",
    "TaskSpec",
    "TokenUsage",
    "ToolSpec",
    "TraceOutcome",
    "VariantId",
    "VariantResult",
    "WorkloadId",
    "canonical_id_list_violations",
    "trace_id_violation",
]


# --------------------------------------------------------------------------------------
# Base
# --------------------------------------------------------------------------------------


TRACE_ID_ALLOWED_CHARS = "A-Za-z0-9._:-"
"""The only characters a trace id may contain, as a regex character-class body.

Deliberately a **positive allowlist, not a blacklist**. A blacklist of "whitespace plus
Unicode category ``C*``" leaks: Unicode keeps adding characters that are invisible or
confusable without being controls -- variation selectors (U+FE0F), the Hangul filler
(U+3164), tag characters, future additions -- and each one is a near-miss id that could
stop comparing equal to the holdout id it represents. An allowlist cannot acquire new
members behind our back, so it stays correct as Unicode grows.

Verified sufficient against the id shapes actually captured in ``docs/PREFLIGHT.md``:

* Neatlogs ``trace_id``: 32 lowercase hex, e.g. ``7c6827e5e4cff803401f0330187f1045``
  (PREFLIGHT §7.2).
* Neatlogs ``span_id`` / ``parent_span_id``: 16 lowercase hex, e.g. ``e34ec02cd24e4f86``
  (PREFLIGHT §7.2).
* UUID forms used for project ids and ``datasets from-traces --idempotency-key``, e.g.
  ``4df87b45-4746-48ac-9663-a1c05ed7bcdd`` (PREFLIGHT §7.2, §8.2).
* Opaque Public API path parameters (``{traceId}``, ``{spanId}``, ``{datasetId}``,
  ``{detectionId}``, ``{draftId}``, ``{caseId}``, ``{jobId}``, ``{experimentId}``), which
  are URL path segments and so cannot contain whitespace or delimiters anyway
  (PREFLIGHT §8.4).
* Credential/id prefixes that appear in the wild (``nlsa_``, ``nloa_``) and the ``-``/``_``
  separated synthetic ids this repository uses in fixtures.

Rejecting an id Neatlogs genuinely issues would be a worse bug than the one this closes --
it fails closed on real data while looking like success. So if a real id form ever needs
another character, widen this constant **deliberately**, with the captured evidence and a
test for the new shape. Do not fall back to blacklisting.

Note also that every permitted character is ASCII, which is why there is no separate
Unicode NFC rule: an all-ASCII string is trivially already in NFC, so the "two distinct ids
collide under normalization" hazard cannot arise at all. That is strictly stronger than
checking NFC, but it depends on the allowlist staying ASCII-only -- there is a test pinning
that, and widening the allowlist to non-ASCII means reinstating an explicit NFC rejection.
"""

TRACE_ID_PATTERN = re.compile(rf"\A[{TRACE_ID_ALLOWED_CHARS}]+\Z")
"""Full-match pattern for a well-formed trace id.

Anchored with ``\\A``/``\\Z`` rather than ``^``/``$`` on purpose: Python's ``$`` also matches
just before a trailing newline, so ``^...$`` would accept ``"tr-001\\n"`` -- exactly the
padded-id bypass this module exists to prevent.
"""

_TRACE_ID_CHAR_PATTERN = re.compile(rf"[{TRACE_ID_ALLOWED_CHARS}]")


def trace_id_violation(trace_id: object) -> str | None:
    """Return why ``trace_id`` is not a well-formed trace id, or ``None`` if it is fine.

    Trace ids are compared for equality by the holdout firewall, so an id that merely *looks*
    like another id is a security problem, not a cosmetic one. The rules are therefore strict
    and **reject rather than repair**:

    * must be a non-empty :class:`str`;
    * must match :data:`TRACE_ID_PATTERN` -- every character drawn from the positive
      allowlist :data:`TRACE_ID_ALLOWED_CHARS`. Padding, invisible characters and confusables
      are rejected, never trimmed or normalized, because a fail-closed raise is always safe
      where a silent rewrite is not.

    The canonicalization built on top of this primitive is documented in
    :data:`nl2vf.firewall.CANONICALIZATION`; this function lives here so that
    :class:`HoldoutLock` can enforce it without importing the firewall.
    """
    if not isinstance(trace_id, str):
        return f"{trace_id!r}: must be a string, got {type(trace_id).__name__}"
    if not trace_id:
        return "'': must not be empty"
    if TRACE_ID_PATTERN.match(trace_id):
        return None

    offender = next((char for char in trace_id if not _TRACE_ID_CHAR_PATTERN.match(char)), None)
    if offender is None:  # pragma: no cover - unreachable while the pattern is a char class
        return f"{trace_id!r}: does not match {TRACE_ID_PATTERN.pattern}"
    where = f"U+{ord(offender):04X} {unicodedata.name(offender, 'unnamed character')}"
    if offender.isspace():
        return (
            f"{trace_id!r}: must not contain whitespace (found {where}); "
            f"ids are rejected rather than trimmed"
        )
    return (
        f"{trace_id!r}: contains {where} (category {unicodedata.category(offender)}), which is "
        f"not in the allowed character set [{TRACE_ID_ALLOWED_CHARS}]"
    )


def canonical_id_list_violations(trace_ids: Sequence[object]) -> list[str]:
    """Return every reason ``trace_ids`` is not a canonical trace-id list.

    A canonical list is one whose ids are each well formed per :func:`trace_id_violation`,
    contains no duplicates, and is already sorted ascending by Unicode code point. An empty
    list is canonical. Returns an empty list when the input is already canonical.
    """
    problems = [problem for problem in map(trace_id_violation, trace_ids) if problem is not None]
    strings = [value for value in trace_ids if isinstance(value, str)]
    duplicates = sorted({value for value in strings if strings.count(value) > 1})
    if duplicates:
        problems.append(f"duplicate ids: {duplicates}")
    if strings != sorted(strings):
        problems.append("ids must be sorted ascending by Unicode code point")
    return problems


class NL2VFModel(BaseModel):
    """Base class applying the module-wide strictness policy to every contract model."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        validate_default=True,
        use_enum_values=False,
        str_strip_whitespace=False,
    )


# --------------------------------------------------------------------------------------
# Closed vocabularies
# --------------------------------------------------------------------------------------


class SpanKind(enum.StrEnum):
    """Node kinds in a normalized Neatlogs span tree (SPEC.md §5 Subsystem B)."""

    WORKFLOW = "WORKFLOW"
    AGENT = "AGENT"
    LLM = "LLM"
    TOOL = "TOOL"
    RETRIEVER = "RETRIEVER"
    GUARDRAIL = "GUARDRAIL"


class TraceOutcome(enum.StrEnum):
    """Production label of a trace: did the incident's Detections fire on it?"""

    FAILING = "failing"
    PASSING = "passing"


class WorkloadId(enum.StrEnum):
    """The two structurally distinct instrumented workloads (SPEC.md §5 Subsystem A)."""

    OPS_SQL_AGENT = "ops_sql_agent"
    ORGANIC_CODE_AGENT = "organic_code_agent"


class DetectionRuleType(enum.StrEnum):
    """How a Neatlogs Detection decides whether it fires."""

    REGEX = "regex"
    CONDITIONAL = "conditional"
    SCHEMA = "schema"
    JUDGE = "judge"


class DetectionSeverity(enum.StrEnum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DetectionState(enum.StrEnum):
    """Draft vs. active Detection lifecycle (SPEC.md §3 invariant 6).

    Authored Detections stay :attr:`DRAFT` until a Project Admin holding
    ``detection:manage`` confirms the exact draft revision fingerprint. Nothing in this
    repository may assume unattended activation.
    """

    DRAFT = "draft"
    ACTIVE = "active"
    DISABLED = "disabled"


class SplitName(enum.StrEnum):
    """Which side of the 60/40 holdout firewall a trace or task belongs to."""

    COMPILE = "compile"
    HOLDOUT = "holdout"


class ScoringMode(enum.StrEnum):
    """``verifiers`` ``ScoringConfig`` mode used by a compiled task."""

    ISOLATED = "isolated"
    COLOCATED = "colocated"


class RewardLayer(enum.IntEnum):
    """Layers of the composite anti-cheat reward stack (SPEC.md §5 Subsystem D)."""

    DETECTION_PARITY = 1
    ISOLATED_STATE_ASSERTIONS = 2
    SEMANTIC_JUDGE = 3


class GateId(enum.StrEnum):
    """The 6-gate compiler validation gauntlet (SPEC.md §5 Subsystem E)."""

    G1_STRUCTURAL_PARITY = "1"
    G2A_OFFLINE_RESCORE = "2A"
    G2B_SANDBOX_REPLAY = "2B"
    G3_ADVERSARY_FUZZER = "3"
    G4_OFF_TRAJECTORY = "4"
    G5_DETERMINISM_CALIBRATION = "5"
    G6_SIGNAL_BAND = "6"


class GateStatus(enum.StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ERRORED = "errored"


class AdversaryId(enum.StrEnum):
    """The five dummy agents used by the Gate 3 verifier fuzzer."""

    NULL = "null"
    GASLIGHTER = "gaslighter"
    POLICY_BYPASS_SHORTCUT = "policy_bypass_shortcut"
    OVER_REFUSAL = "over_refusal"
    TOOL_SPAMMER = "tool_spammer"


class VariantId(enum.StrEnum):
    """Arms of the 5-way holdout comparison, plus the analysis-only oracle line (SPEC.md §6).

    ``A``/``B1``/``B2``/``B3``/``B4`` are the five experimental arms. None of them may ever
    touch privileged ground truth at test time (SPEC.md §3 invariant 3).

    :attr:`ORACLE_CEILING` is **not** an experimental arm: it is the dashed reference ceiling
    obtained by rescoring Variant B4's candidate trajectories with the withheld Layer 2
    assertions. It is reported for analysis only and is the single series for which
    :attr:`VariantResult.uses_privileged_ground_truth` may -- and must -- be ``True``.
    """

    A = "A"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"
    B4 = "B4"
    ORACLE_CEILING = "oracle_ceiling"

    @property
    def is_experimental_arm(self) -> bool:
        """True for the five arms that are actually run; False for the oracle reference line."""
        return self is not VariantId.ORACLE_CEILING


EXPERIMENTAL_VARIANTS: tuple[VariantId, ...] = (
    VariantId.A,
    VariantId.B1,
    VariantId.B2,
    VariantId.B3,
    VariantId.B4,
)
"""The five arms of the holdout matrix, in reporting order. Excludes the oracle ceiling."""


class OptimizerId(enum.StrEnum):
    """Who produced a given ``harness_spec.yaml`` revision."""

    MANUAL = "manual"
    B1_BRIEF_PATCH = "b1_brief_patch"
    B2_VF_GEPA = "b2_vf_gepa"
    B3_HARNESS_COEVO = "b3_harness_coevo"
    B4_BEST_OF_N = "b4_best_of_n"


# --------------------------------------------------------------------------------------
# Forensic span graph
# --------------------------------------------------------------------------------------


class TokenUsage(NL2VFModel):
    """Token accounting for an LLM span."""

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int | None = Field(
        default=None,
        ge=0,
        description="Defaults to prompt_tokens + completion_tokens when omitted.",
    )

    @model_validator(mode="before")
    @classmethod
    def _default_total(cls, data: object) -> object:
        if isinstance(data, dict) and data.get("total_tokens") is None:
            prompt = data.get("prompt_tokens")
            completion = data.get("completion_tokens")
            if isinstance(prompt, int) and isinstance(completion, int):
                return {**data, "total_tokens": prompt + completion}
        return data


class SpanError(NL2VFModel):
    """A captured exception or error payload attached to a span."""

    type: str = Field(min_length=1, description="Exception class or error code, e.g. 'HTTPError'.")
    message: str
    stacktrace: str | None = None
    http_status: int | None = Field(default=None, ge=100, le=599)


class SpanNode(NL2VFModel):
    """One node of a normalized Neatlogs span tree.

    The tree is recursive: a ``WORKFLOW`` root contains ``AGENT`` nodes, which contain
    ``LLM`` / ``TOOL`` / ``RETRIEVER`` / ``GUARDRAIL`` leaves. ``inputs`` and ``outputs``
    hold the recorded payloads verbatim as JSON.
    """

    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    kind: SpanKind
    name: str = Field(min_length=1, description="Span name, e.g. the tool or workflow name.")
    filepath: str | None = Field(
        default=None, description="Source file of the instrumented callable."
    )
    lineno: int | None = Field(default=None, ge=1)
    inputs: dict[str, JsonValue] = Field(default_factory=dict)
    outputs: dict[str, JsonValue] = Field(default_factory=dict)
    error: SpanError | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    tokens: TokenUsage | None = None
    started_at: datetime | None = None
    attributes: dict[str, JsonValue] = Field(
        default_factory=dict, description="Additional Neatlogs span attributes / captured logs."
    )
    children: list[SpanNode] = Field(default_factory=list)

    def walk(self) -> list[SpanNode]:
        """Return this span and all descendants in depth-first pre-order."""
        out = [self]
        for child in self.children:
            out.extend(child.walk())
        return out


class ForensicTrace(NL2VFModel):
    """A single production trace normalized into a span tree plus its production label."""

    schema_version: str = SCHEMA_VERSION
    trace_id: str = Field(
        min_length=1, description="Neatlogs trace id; the cross-platform receipt."
    )
    workflow_name: str = Field(min_length=1)
    workload: WorkloadId
    outcome: TraceOutcome
    root_span: SpanNode
    started_at: datetime | None = None
    ended_at: datetime | None = None
    fired_detection_ids: list[str] = Field(
        default_factory=list, description="Detections that fired on this trace in production."
    )
    neatlogs_url: str | None = Field(
        default=None, description="Public trace receipt URL, if shared."
    )

    @model_validator(mode="after")
    def _root_must_be_workflow(self) -> ForensicTrace:
        if self.root_span.kind is not SpanKind.WORKFLOW:
            raise ValueError(
                f"ForensicTrace.root_span must be a WORKFLOW span, got {self.root_span.kind.value}"
            )
        return self


# --------------------------------------------------------------------------------------
# Detections & incidents
# --------------------------------------------------------------------------------------


class DetectionRule(NL2VFModel):
    """A Neatlogs Detection, translated to a Layer 1 assertion by ``nl2vf/rewards``."""

    schema_version: str = SCHEMA_VERSION
    detection_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    rule_type: DetectionRuleType
    expression: str = Field(
        min_length=1,
        description="Regex / conditional expression / JSON Schema ref / judge question.",
    )
    severity: DetectionSeverity = DetectionSeverity.MEDIUM
    state: DetectionState = DetectionState.DRAFT
    target_span_kinds: list[SpanKind] = Field(default_factory=list)
    description: str | None = None
    draft_revision_fingerprint: str | None = Field(
        default=None, description="Exact revision a Project Admin must confirm (invariant 6)."
    )
    confirmed_by: str | None = None
    confirmed_at: datetime | None = None

    @model_validator(mode="after")
    def _active_requires_confirmation(self) -> DetectionRule:
        if self.state is DetectionState.ACTIVE and not (self.confirmed_by and self.confirmed_at):
            raise ValueError(
                "DetectionRule.state='active' requires confirmed_by and confirmed_at "
                "(SPEC.md §3 invariant 6: no unattended auto-activation)"
            )
        return self


class InvestigationStep(NL2VFModel):
    """One step of a Neatlogs triage investigation (``triage_list_steps``)."""

    step_id: str = Field(min_length=1)
    index: int = Field(ge=0)
    title: str = Field(min_length=1)
    detail: str | None = None
    cited_trace_ids: list[str] = Field(default_factory=list)


class IncidentBundle(NL2VFModel):
    """Everything the compiler needs about one clustered incident.

    Pairs the cited failing traces with matched healthy control traces so compiled tasksets
    measure both incident remediation *and* non-regression on healthy traffic.
    """

    schema_version: str = SCHEMA_VERSION
    incident_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    brief: str = Field(
        min_length=1,
        description="Human-readable incident brief from triage_get; Variant B1's only input.",
    )
    workflow_name: str = Field(min_length=1)
    workload: WorkloadId
    detections: list[DetectionRule] = Field(default_factory=list)
    failing_traces: list[ForensicTrace] = Field(min_length=1)
    control_traces: list[ForensicTrace] = Field(default_factory=list)
    investigation_steps: list[InvestigationStep] = Field(default_factory=list)
    created_at: datetime | None = None

    @model_validator(mode="after")
    def _outcomes_match_their_bucket(self) -> IncidentBundle:
        mislabeled_failing = [
            t.trace_id for t in self.failing_traces if t.outcome is not TraceOutcome.FAILING
        ]
        if mislabeled_failing:
            raise ValueError(
                f"IncidentBundle.failing_traces must all have outcome='failing'; "
                f"offending trace ids: {sorted(mislabeled_failing)}"
            )
        mislabeled_control = [
            t.trace_id for t in self.control_traces if t.outcome is not TraceOutcome.PASSING
        ]
        if mislabeled_control:
            raise ValueError(
                f"IncidentBundle.control_traces must all have outcome='passing'; "
                f"offending trace ids: {sorted(mislabeled_control)}"
            )
        return self

    def all_trace_ids(self) -> list[str]:
        """Every trace id cited by this bundle (failing + control), in declaration order."""
        return [t.trace_id for t in (*self.failing_traces, *self.control_traces)]


# --------------------------------------------------------------------------------------
# Harness spec (SPEC.md §3 invariant 1)
# --------------------------------------------------------------------------------------


class ToolSpec(NL2VFModel):
    """One tool exposed identically to the production agent and the ``verifiers`` Harness."""

    name: str = Field(min_length=1, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    description: str = Field(min_length=1)
    json_schema: dict[str, JsonValue] = Field(
        description="JSON Schema for the tool arguments; also used by the Tier 3 boundary guard."
    )
    returns: str | None = Field(
        default=None, description="Human-readable description of the return payload."
    )


class PreToolValidator(NL2VFModel):
    """A deterministic pre-tool runtime guardrail (mutation surface 3 for Variant B3)."""

    name: str = Field(min_length=1)
    tool: str = Field(
        min_length=1, description="Tool name this validator guards, or '*' for all tools."
    )
    condition: str = Field(
        min_length=1,
        description="Boolean expression over the pending call that must hold before dispatch.",
    )
    on_violation: str = Field(
        min_length=1, description="Typed error message returned to the agent."
    )
    blocking: bool = True


class RetryPolicy(NL2VFModel):
    """Retry / backoff behaviour shared by production and the compiled harness."""

    max_attempts: int = Field(default=2, ge=1, le=10)
    backoff_seconds: float = Field(default=0.5, ge=0.0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    jitter: bool = False
    retry_on_http_status: list[int] = Field(default_factory=list)
    retry_on_error_types: list[str] = Field(default_factory=list)


class ExemplarStep(NL2VFModel):
    """One step of a structured failure-recovery exemplar."""

    tool: str | None = Field(
        default=None, description="Tool called at this step, or None for a message."
    )
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    observation: str | None = None
    thought: str | None = None


class Exemplar(NL2VFModel):
    """A few-shot failure-recovery exemplar extracted from a gold trajectory."""

    name: str = Field(min_length=1)
    situation: str = Field(min_length=1)
    user_input: str = Field(min_length=1)
    steps: list[ExemplarStep] = Field(default_factory=list)
    final_response: str = Field(min_length=1)
    source_neatlogs_trace_id: str | None = None


class HarnessProvenance(NL2VFModel):
    """Who mutated this harness revision, when, and from which parent version."""

    mutated_by: OptimizerId
    mutated_at: datetime
    parent_version: int | None = Field(default=None, ge=1)
    notes: str | None = None
    rationale: str | None = None


class HarnessSpec(NL2VFModel):
    """The single shared harness artifact (``harness_spec.yaml``), SPEC.md §3 invariant 1.

    The production agent and the ``verifiers`` ``Harness`` both consume this exact object,
    so every optimizer mutation (B2/B3) must serialize straight back to the same file --
    there is no translation layer in which sim-to-real drift could hide.
    """

    schema_version: str = SCHEMA_VERSION
    version: int = Field(default=1, ge=1, description="Monotonic harness revision number.")
    system_prompt: str = Field(min_length=1)
    tools: list[ToolSpec] = Field(default_factory=list)
    pre_tool_validators: list[PreToolValidator] = Field(default_factory=list)
    retry_policy: RetryPolicy = Field(default_factory=RetryPolicy)
    exemplars: list[Exemplar] = Field(default_factory=list)
    provenance: HarnessProvenance | None = None

    @model_validator(mode="after")
    def _unique_names_and_known_tools(self) -> HarnessSpec:
        names = [t.name for t in self.tools]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"HarnessSpec.tools has duplicate tool names: {duplicates}")
        known = set(names)
        unknown = sorted(
            {v.tool for v in self.pre_tool_validators if v.tool != "*" and v.tool not in known}
        )
        if unknown:
            raise ValueError(
                f"HarnessSpec.pre_tool_validators reference undeclared tools: {unknown} "
                f"(declared: {sorted(known)})"
            )
        validator_names = [v.name for v in self.pre_tool_validators]
        dup_validators = sorted({n for n in validator_names if validator_names.count(n) > 1})
        if dup_validators:
            raise ValueError(
                f"HarnessSpec.pre_tool_validators has duplicate names: {dup_validators}"
            )
        return self

    def tool(self, name: str) -> ToolSpec:
        """Return the declared tool named ``name``, or raise :class:`KeyError`."""
        for candidate in self.tools:
            if candidate.name == name:
                return candidate
        raise KeyError(
            f"tool {name!r} is not declared in harness_spec "
            f"(declared: {[t.name for t in self.tools]})"
        )


# --------------------------------------------------------------------------------------
# Compiled tasks
# --------------------------------------------------------------------------------------


class TaskSpec(NL2VFModel):
    """One compiled ``verifiers`` v1 task derived from a single production trace."""

    schema_version: str = SCHEMA_VERSION
    task_id: str = Field(min_length=1)
    incident_id: str = Field(min_length=1)
    source_neatlogs_trace_id: str = Field(
        min_length=1,
        description="Cross-platform receipt: the trace this task was compiled from (SPEC.md §6.5).",
    )
    split: SplitName
    workload: WorkloadId
    expected_outcome: TraceOutcome = Field(
        description=(
            "Whether this task encodes an incident to fix (failing) or a healthy control to "
            "retain (passing)."
        )
    )
    prompt: str = Field(min_length=1, description="Initial user request replayed to the agent.")
    harness_version: int = Field(
        ge=1, description="harness_spec.yaml revision this task was compiled against."
    )
    scoring_mode: ScoringMode = ScoringMode.ISOLATED
    reward_layers: list[RewardLayer] = Field(min_length=1)
    toolset_name: str = Field(
        min_length=1, description="Name of the synthesized hermetic vf.Toolset."
    )
    tool_schemas: dict[str, dict[str, JsonValue]] = Field(
        default_factory=dict, description="Tier 3 boundary-guard schemas, keyed by tool name."
    )
    artifact_paths: list[str] = Field(
        default_factory=list,
        description=f"Graded output paths; each must start with {ARTIFACT_ROOT}/.",
    )
    private_test_paths: list[str] = Field(
        default_factory=list,
        description="Layer 2 withheld assertion scripts, never mounted in the solver container.",
    )
    gold_trajectory_trace_id: str | None = Field(
        default=None, description="Trace used as the Gate 1 gold solution, if one exists."
    )
    detection_ids: list[str] = Field(default_factory=list)
    compile_attempt: int = Field(
        default=1, ge=1, le=3, description="Repair attempt (max_attempts = 3)."
    )
    network_isolated: bool = True

    @model_validator(mode="after")
    def _artifact_paths_are_absolute_under_artifact_root(self) -> TaskSpec:
        offenders = [p for p in self.artifact_paths if not p.startswith(f"{ARTIFACT_ROOT}/")]
        if offenders:
            raise ValueError(
                f"TaskSpec.artifact_paths must be absolute paths under {ARTIFACT_ROOT}/ "
                f"(SPEC.md §3 invariant 5); offending paths: {offenders}"
            )
        return self


# --------------------------------------------------------------------------------------
# Validation reporting
# --------------------------------------------------------------------------------------


class GateReport(NL2VFModel):
    """Outcome of one gate for one task on one repair attempt."""

    schema_version: str = SCHEMA_VERSION
    task_id: str = Field(min_length=1)
    gate: GateId
    status: GateStatus
    attempt: int = Field(
        ge=1, le=3, description="Compiler repair attempt this gate ran on (max_attempts = 3)."
    )
    reason: str = Field(
        min_length=1,
        description="Why it passed or failed; the text logged to research_log/iterations.jsonl.",
    )
    measurements: dict[str, float] = Field(
        default_factory=dict,
        description="Numeric evidence, e.g. {'gold_reward': 1.0, 'noop_reward': 0.0}.",
    )
    adversary_scores: dict[AdversaryId, float] = Field(
        default_factory=dict, description="Gate 3 only: reward achieved by each dummy adversary."
    )
    ran_at: datetime | None = None

    @property
    def passed(self) -> bool:
        """True only when the gate's strict pass criterion was met."""
        return self.status is GateStatus.PASSED


# --------------------------------------------------------------------------------------
# Holdout firewall (SPEC.md §3 invariant 2)
# --------------------------------------------------------------------------------------


class HoldoutLock(NL2VFModel):
    """Contents of ``holdout_lock.json``: the frozen 60/40 split plus its SHA-256 digest.

    The digest covers the whole frozen split -- ``schema_version``, ``holdout_fraction``, the
    canonical compile id list and the canonical holdout id list -- under the canonicalization
    documented byte-for-byte in :data:`nl2vf.firewall.CANONICALIZATION`. Use
    :func:`nl2vf.firewall.write_holdout_lock` / :func:`nl2vf.firewall.load_holdout_lock`
    rather than constructing this by hand, so the digest is always computed the same way.

    Both id lists are validated into canonical form on construction: well-formed ids (no
    whitespace, no control characters, already NFC), no duplicates, sorted. A
    ``HoldoutLock`` therefore cannot exist in a state where a padded id would silently fail
    to compare equal to the id the firewall is meant to be protecting.
    """

    schema_version: str = SCHEMA_VERSION
    digest_algorithm: str = Field(default="sha256", pattern=r"^sha256$")
    digest: str = Field(
        pattern=r"^[0-9a-f]{64}$",
        description="Lowercase hex SHA-256 over the canonical frozen-split digest input.",
    )
    holdout_trace_ids: list[str] = Field(min_length=1)
    compile_trace_ids: list[str] = Field(
        default_factory=list,
        description="The 60% compile split. Covered by the digest, so it is tamper-evident too.",
    )
    holdout_fraction: float = Field(default=0.4, gt=0.0, lt=1.0)
    neatlogs_dataset_id: str | None = Field(
        default=None,
        description="Dataset frozen via `neatlogs datasets from-traces` (max 500 traces/capture).",
    )
    created_at: datetime | None = None
    note: str | None = None

    @field_validator("holdout_trace_ids", "compile_trace_ids")
    @classmethod
    def _ids_must_already_be_canonical(cls, value: list[str], info: ValidationInfo) -> list[str]:
        problems = canonical_id_list_violations(value)
        if problems:
            raise ValueError(
                f"{info.field_name} is not in canonical form: {'; '.join(problems)}. "
                f"Seal splits with nl2vf.firewall.write_holdout_lock(), which canonicalizes; "
                f"a non-canonical id list is never silently repaired here because a padded id "
                f"would stop comparing equal to the holdout id it is meant to protect "
                f"(SPEC.md §3 invariant 2)."
            )
        return value


# --------------------------------------------------------------------------------------
# Rollouts & variant results (SPEC.md §6)
# --------------------------------------------------------------------------------------


class RolloutResult(NL2VFModel):
    """A single rollout of one variant on one task."""

    schema_version: str = SCHEMA_VERSION
    rollout_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    variant: VariantId
    trial_index: int = Field(ge=0, description="0-based index within the k repeated trials.")
    reward: float = Field(ge=0.0, le=1.0, description="Final composite reward.")
    passed: bool
    layer_scores: dict[RewardLayer, float] = Field(
        default_factory=dict, description="Per-layer reward contributions."
    )
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens: TokenUsage | None = None
    harness_version: int = Field(ge=1)
    neatlogs_trace_id: str | None = Field(
        default=None, description="Public receipt for this rollout."
    )
    error: SpanError | None = None


class VariantResult(NL2VFModel):
    """Aggregated holdout metrics for one variant over ``k`` repeated trials.

    One row of the 5-way comparison in SPEC.md §6, or -- when ``variant`` is
    :attr:`VariantId.ORACLE_CEILING` -- the dashed oracle ``pass@N`` reference line
    computed post hoc over Variant B4's candidates. Only that reference line may set
    ``uses_privileged_ground_truth=True``; see
    :meth:`_privileged_ground_truth_only_for_the_oracle_line`.
    """

    schema_version: str = SCHEMA_VERSION
    variant: VariantId
    workload: WorkloadId | None = Field(
        default=None, description="None means the combined Workload 1 + Workload 2 figure."
    )
    split: SplitName = SplitName.HOLDOUT
    k: int = Field(ge=1, description="Repeated trials per task (k = 5 for the headline matrix).")
    task_count: int = Field(ge=1)
    pass_at_1: float = Field(ge=0.0, le=1.0)
    pass_at_k: float = Field(ge=0.0, le=1.0, description="At least one of k trials passed.")
    pass_pow_k: float = Field(ge=0.0, le=1.0, description="Strict pass^k: all k trials passed.")
    control_retention_pass_pow_k: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Strict pass^k on healthy control tasks."
    )
    cost_usd: float = Field(ge=0.0, description="Total USD spent producing these rollouts.")
    latency_ms: float = Field(ge=0.0, description="Mean wall-clock latency per rollout.")
    harness_version: int = Field(ge=1)
    uses_privileged_ground_truth: bool = Field(
        default=False,
        description=(
            "Must be False for every experimental arm (A/B1/B2/B3/B4) and True only for "
            "VariantId.ORACLE_CEILING, the analysis-only dashed reference line."
        ),
    )

    @model_validator(mode="after")
    def _pass_rates_are_ordered(self) -> VariantResult:
        if not self.pass_pow_k <= self.pass_at_1 <= self.pass_at_k:
            raise ValueError(
                f"VariantResult requires pass^k <= pass@1 <= pass@k, got "
                f"pass^k={self.pass_pow_k}, pass@1={self.pass_at_1}, pass@k={self.pass_at_k}"
            )
        return self

    @model_validator(mode="after")
    def _privileged_ground_truth_only_for_the_oracle_line(self) -> VariantResult:
        """SPEC.md §3 invariant 3: no experimental arm may see withheld Layer 2 assertions."""
        if self.variant is VariantId.ORACLE_CEILING:
            if not self.uses_privileged_ground_truth:
                raise ValueError(
                    "VariantId.ORACLE_CEILING is by definition the oracle pass@N line scored "
                    "with the withheld Layer 2 assertions, so uses_privileged_ground_truth "
                    "must be True. If this series was scored without privileged ground truth "
                    "it is an experimental arm (A/B1/B2/B3/B4), not the reference ceiling."
                )
            return self

        if self.uses_privileged_ground_truth:
            if self.variant is VariantId.B4:
                raise ValueError(
                    "Variant B4 (best-of-n-judge) may NEVER access privileged ground truth: "
                    "test-time reranking on the unseen holdout is restricted to "
                    "production-observable signals (Layer 1 runtime Detection/schema checks "
                    "plus an answer-blind judge). Reading the withheld Layer 2 assertions "
                    "(private_tests.py or expected DB fixtures) at selection time invalidates "
                    "the entire holdout comparison -- it is strictly forbidden by SPEC.md §3 "
                    "invariant 3. Report the oracle pass@N separately as "
                    "VariantId.ORACLE_CEILING, a dashed reference line computed over the same "
                    "B4 candidates in post-hoc analysis only."
                )
            raise ValueError(
                f"Variant {self.variant.value} is an experimental arm and must be scored "
                f"without privileged ground truth (SPEC.md §3 invariant 3). Only "
                f"VariantId.ORACLE_CEILING may set uses_privileged_ground_truth=True."
            )
        return self
