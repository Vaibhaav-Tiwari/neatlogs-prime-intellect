"""Intra-subsystem models for the hermetic world compiler (SPEC.md §5 Subsystem C).

These models are **internal to Subsystem C/D**. The cross-subsystem contract surface is
:mod:`nl2vf.contracts` (invariant 7) and nothing here replaces it: an
:class:`~nl2vf.contracts.IncidentBundle` goes in and a
:class:`~nl2vf.contracts.TaskSpec` plus a :class:`PackagePlan` come out. What lives here is
the *compiled intermediate representation* -- the thing the emitter serializes into an
installable ``verifiers`` v1 package and the thing the runtime engine replays.

Why a declarative IR rather than generated Python:

* An emitted package whose behaviour is data (``plan.json`` + ``verifier.json``) can be
  diffed, reviewed and hashed. Generated Python can only be read.
* The engine that interprets the IR (:mod:`nl2vf.compiler.world`,
  :mod:`nl2vf.compiler.faults`, :mod:`nl2vf.compiler.toolkit`) is unit-testable offline
  without ``verifiers`` installed, which is what makes the adversarial reward tests in
  ``tests/`` runnable from a clean clone.
* One engine, many tasksets: a compiler bug is fixed once, not in every emitted copy. The
  cost is that a compiled taskset is not frozen against engine drift, which
  :attr:`PackagePlan.engine_digest` exists to detect -- see
  :func:`nl2vf.compiler.engine_digest`.

Every model is strict (``extra="forbid"``) for the same reason ``nl2vf.contracts`` is: a
renamed field must fail loudly rather than be silently dropped from a compiled artifact.
"""

from __future__ import annotations

import enum
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from nl2vf.contracts import (
    SCHEMA_VERSION,
    PreToolValidator,
    RetryPolicy,
    SplitName,
    TraceOutcome,
    WorkloadId,
    scenario_id_violation,
)

__all__ = [
    "PLAN_FORMAT_VERSION",
    "AntiHackSignature",
    "CompileOutcome",
    "CompileStatus",
    "DecisionInput",
    "DegradationRecord",
    "DerivedResponseField",
    "FaultScript",
    "FaultStep",
    "GradingProfile",
    "Layer1Signature",
    "Layer2Assertion",
    "Layer3Question",
    "MutationEffect",
    "PackagePlan",
    "PlanModel",
    "CREDENTIAL_SHAPED",
    "Predicate",
    "ResponseSurface",
    "SolverIsolation",
    "TableSpec",
    "TaskPlan",
    "ToolBinding",
    "ToolBindingKind",
    "ToolContract",
    "UncompilableReason",
    "VerifierBundle",
    "VerifierPlan",
    "WorldSpec",
]

PLAN_FORMAT_VERSION = "1.0.0"
"""Version of the compiled-IR format itself.

Separate from :data:`nl2vf.contracts.SCHEMA_VERSION`: the contract surface can gain a field
without invalidating an emitted package, but a change to how the engine *interprets* a plan
must make old packages fail loudly. The emitted ``taskset.py`` refuses a plan whose
``plan_format_version`` it does not recognize.
"""


class PlanModel(BaseModel):
    """Base class applying the strictness policy to every compiled-IR model."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        validate_default=True,
        use_enum_values=False,
    )


# --------------------------------------------------------------------------------------
# Grading placement (SPEC.md §9.16 Q3, and the measured facts behind it)
# --------------------------------------------------------------------------------------


class GradingProfile(enum.StrEnum):
    """Where reward Layer 2's withheld assertions execute.

    The two profiles differ in exactly one property -- whether the solver could reach the
    grader -- and that difference is recorded on every artifact the compiler emits so no
    reader has to guess which one ran.

    :attr:`SHARED_WORKSPACE` is the **working default**. ``ScoringConfig(mode="isolated")``
    is hard-blocked on the ``subprocess`` runtime: ``verifiers``'
    ``grading.verifier_runtime()`` raises *"isolated verification requires an isolated
    filesystem"* unless the backend sets ``SUPPORTS_TASK_IMAGES``, which only ``docker`` and
    ``prime`` do. Under ``mode="shared"`` the identical withheld SQLite/file assertions run
    against the identical post-episode world, so Layer 2's core job -- refusing a confident
    prose claim of success that never touched the world -- is fully intact. What is lost is
    *anti-tampering*: the grader shares the solver's box, so a solver that could execute
    arbitrary code there could in principle corrupt the evidence before it is read.

    :attr:`ISOLATED_CONTAINER` restores that property by grading in a fresh runtime that
    restores only collected artifacts. It needs an image-capable backend, so it is emitted
    and selectable but is not exercised by this repository's own validation runs; see
    :class:`DegradationRecord`.
    """

    SHARED_WORKSPACE = "shared_workspace"
    ISOLATED_CONTAINER = "isolated_container"

    @property
    def scoring_mode(self) -> Literal["shared", "isolated"]:
        """The literal ``ScoringConfig.mode`` this profile compiles to."""
        return "isolated" if self is GradingProfile.ISOLATED_CONTAINER else "shared"

    @property
    def enforces_anti_tampering(self) -> bool:
        """Whether the grader is unreachable from the solver under this profile."""
        return self is GradingProfile.ISOLATED_CONTAINER


CREDENTIAL_SHAPED = ("key", "token", "secret", "password", "passwd", "credential", "auth")
"""Substrings that make an environment variable name credential-shaped.

Matched case-insensitively against anything a compiled task asks to pass through to the
solver. This project's only working Neatlogs credential lives in the parent environment, and
a solver with a shell reads ``/proc/self/environ``, so an allowlist that waved one of these
through would hand it over -- and the leak would look exactly like a correctly-isolated run.
"""


class SolverIsolation(PlanModel):
    """What the compiled task demands of the runtime that executes its solver.

    **Every field here is required, deliberately.** The runtime's three isolation controls
    all default to the *unsafe* value -- ``isolate_filesystem=False``, ``isolate_pids=False``,
    and an ``env_allowlist`` of ``None`` meaning "pass the entire parent environment through".
    A compiled task that simply did not mention them would run fully unisolated while being
    byte-indistinguishable from one that had asked for isolation, which is the kind of footgun
    that works in every test anyone writes and fails in the one run that matters.

    Making the fields required moves that from a thing the compiler must remember to a thing
    the type system will not let it forget: a :class:`TaskPlan` whose isolation is unstated
    cannot be constructed, so there is no silent path. Defaults are the mechanism being
    defended against, so this model has none -- with one deliberate exception.

    ``task_view`` defaults to empty, and that asymmetry is the point rather than an
    oversight. For the two booleans the unsafe direction is **omission**, so omission must be
    impossible. For ``task_view`` the unsafe direction is **addition** -- every path added is
    a path a shell-capable solver can read -- so the empty set is the safe default and each
    entry has to be argued for. The paths are logical names the runtime resolves per episode,
    not host paths, because the world root is created fresh per rollout and a compiled
    artifact carrying absolute host paths would be both wrong and a disclosure.

    Note what this does **not** claim. ``SUPPORTS_TASK_IMAGES`` is still False -- a namespace
    view is not an OCI image -- so ``ScoringConfig(mode='isolated')`` remains unavailable and
    Gate 2B anti-tampering is still not achieved by the runtime. Withheld Layer 2 material is
    protected here by **placement**: it sits outside every ``task_view`` path and outside
    ``TaskData.artifacts``. That is a property of what this compiler emits, not a guarantee
    the sandbox provides, which is why ``tests/test_withheld_placement.py`` enumerates the
    solver-visible path set and proves nothing withheld is reachable from any of it.
    """

    isolate_filesystem: bool = Field(
        description=(
            "Require a mount namespace and pivot_root into the declared view, so the host "
            "filesystem is ABSENT rather than merely unreadable. Runtime default: False."
        )
    )
    isolate_pids: bool = Field(
        description=(
            "Require a PID namespace with a fresh /proc, so host processes are invisible. "
            "Runtime default: False."
        )
    )
    env_allowlist: tuple[str, ...] = Field(
        description=(
            "The ONLY environment variable names the solver may inherit. An empty tuple "
            "passes nothing. Runtime default is None, which passes everything -- including "
            "this project's Neatlogs credential."
        )
    )
    task_view: tuple[str, ...] = Field(
        default=(),
        description=(
            "Logical roots the solver may see, resolved per episode by the runtime. Empty "
            "means 'system paths only'. Each entry is a path a shell-capable solver can read, "
            "so each needs a reason."
        ),
    )

    @model_validator(mode="after")
    def _allowlist_carries_no_credentials(self) -> SolverIsolation:
        leaked = sorted(
            name
            for name in self.env_allowlist
            if any(shape in name.lower() for shape in CREDENTIAL_SHAPED)
        )
        if leaked:
            raise ValueError(
                f"env_allowlist contains credential-shaped name(s) {leaked}. A solver with "
                f"any shell-capable tool reads /proc/self/environ, so passing one through "
                f"hands it the credential -- and the run would look correctly isolated. If a "
                f"task genuinely needs a secret, the runtime must inject it out of band."
            )
        return self


class DegradationRecord(PlanModel):
    """One hermeticity or isolation property that is **not** enforced, and why.

    The compiler never silently downgrades. Every property it cannot enforce becomes one of
    these, and the record travels into the emitted package manifest, into every
    :class:`~nl2vf.contracts.GateReport` the compiler produces, and onto every rollout as a
    ``nl2vf/degraded/<property>`` metric. A number produced under a degradation is still a
    usable number -- it is just never mistakable for one produced without it.
    """

    property_name: str = Field(
        min_length=1,
        description="Stable slug, e.g. 'layer2_anti_tampering' or 'tier4_network_isolation'.",
    )
    tier_or_layer: str = Field(
        min_length=1, description="Which part of SPEC.md §5.C/§5.D this weakens, e.g. 'Tier 4'."
    )
    reason: str = Field(min_length=1, description="The measured fact that forces it.")
    evidence: str = Field(
        min_length=1, description="Where that fact is recorded (SPEC/PREFLIGHT section, or code)."
    )
    restored_by: str = Field(
        min_length=1,
        description="The concrete capability that would make this enforced again.",
    )

    @property
    def metric_name(self) -> str:
        """The per-rollout metric name that surfaces this degradation on every trace."""
        return f"nl2vf/degraded/{self.property_name}"


# --------------------------------------------------------------------------------------
# Tier 2: the synthesized stateful world
# --------------------------------------------------------------------------------------


class TableSpec(PlanModel):
    """One SQLite table of the synthesized world, with its seed rows.

    Column types are restricted to the three SQLite storage classes the engine needs, so a
    plan can never ask for an affinity the engine would silently coerce.
    """

    columns: dict[str, Literal["TEXT", "INTEGER", "REAL"]] = Field(min_length=1)
    primary_key: list[str] = Field(
        min_length=1, description="Column(s) forming the primary key; must exist in `columns`."
    )
    rows: list[dict[str, JsonValue]] = Field(default_factory=list)
    append_only: bool = Field(
        default=False,
        description="True for audit/ledger tables: the engine refuses UPDATE and DELETE.",
    )

    @model_validator(mode="after")
    def _keys_and_rows_match_columns(self) -> TableSpec:
        unknown_key = [column for column in self.primary_key if column not in self.columns]
        if unknown_key:
            raise ValueError(
                f"TableSpec.primary_key names columns that do not exist: {unknown_key} "
                f"(declared: {sorted(self.columns)})"
            )
        for index, row in enumerate(self.rows):
            unknown = sorted(set(row) - set(self.columns))
            if unknown:
                raise ValueError(
                    f"TableSpec.rows[{index}] has columns not in the schema: {unknown} "
                    f"(declared: {sorted(self.columns)})"
                )
            missing_key = [column for column in self.primary_key if row.get(column) is None]
            if missing_key:
                raise ValueError(
                    f"TableSpec.rows[{index}] is missing primary-key value(s) {missing_key}"
                )
        return self


class WorldSpec(PlanModel):
    """The seed of one task's hermetic world: relational tables plus a file workspace.

    Entities come from **both** the failing trace and its paired passing controls
    (SPEC.md §5.C Tier 2). That pairing is the point: seeding only from the failing
    trajectory reproduces exactly the lookups that trajectory made and nothing else, which
    is precisely the "exact-lookup mock collapse" the tier exists to defeat. Rows observed
    only in a control give an off-trajectory agent something real to find.
    """

    tables: dict[str, TableSpec] = Field(default_factory=dict)
    files: dict[str, str] = Field(
        default_factory=dict,
        description="Workspace files, keyed by path relative to the world's workspace dir.",
    )

    @model_validator(mode="after")
    def _file_paths_are_safe_relative(self) -> WorldSpec:
        offenders = [
            path
            for path in self.files
            if path.startswith("/") or ".." in path.split("/") or "\\" in path or not path.strip()
        ]
        if offenders:
            raise ValueError(
                f"WorldSpec.files keys must be safe relative paths (no leading '/', no '..', "
                f"no backslashes); offending keys: {sorted(offenders)}"
            )
        return self


# --------------------------------------------------------------------------------------
# Tier 1: exact fault & latency replay
# --------------------------------------------------------------------------------------


class FaultStep(PlanModel):
    """What the world does on one attempt of a matched tool call.

    ``kind="ok"`` means "behave normally" -- it is how a script says *the retry succeeds*,
    which is the whole point of replaying an HTTP 429 on attempt 1.
    """

    kind: Literal[
        "ok",
        "http_error",
        "truncated_json",
        "empty_result",
        "stale_timestamp",
        "timeout",
    ]
    http_status: int | None = Field(default=None, ge=400, le=599)
    error_type: str | None = Field(
        default=None, description="Error class name surfaced to the agent, e.g. 'HTTPError'."
    )
    message: str | None = None
    retry_after_ms: int | None = Field(default=None, ge=0)
    truncate_at: int | None = Field(
        default=None, ge=1, description="Byte offset to cut a JSON payload at."
    )
    stale_by_days: int | None = Field(
        default=None, description="Shift observed timestamps by this many days (may be negative)."
    )
    latency_ms: float | None = Field(
        default=None, ge=0.0, description="Replayed latency, recorded but never slept."
    )

    @model_validator(mode="after")
    def _kind_carries_its_payload(self) -> FaultStep:
        required: dict[str, tuple[str, ...]] = {
            "http_error": ("http_status",),
            "truncated_json": ("truncate_at",),
            "stale_timestamp": ("stale_by_days",),
        }
        for field in required.get(self.kind, ()):
            if getattr(self, field) is None:
                raise ValueError(f"FaultStep(kind={self.kind!r}) requires {field!r} to be set")
        return self


class FaultScript(PlanModel):
    """The recorded failure frontier for one tool: per-attempt behaviour, then steady state.

    ``match`` narrows the script to the arguments the fault was actually observed on, so a
    task with two orders does not rate-limit both. An empty ``match`` applies to every call
    of the tool.
    """

    tool: str = Field(min_length=1)
    match: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Argument subset that must match exactly for the script to apply.",
    )
    steps: list[FaultStep] = Field(
        min_length=1, description="Behaviour on attempt 1, 2, ... in order."
    )
    then: FaultStep = Field(
        default_factory=lambda: FaultStep(kind="ok"),
        description="Behaviour on every attempt after `steps` is exhausted.",
    )
    source_neatlogs_trace_id: str | None = Field(
        default=None, description="The trace this fault was observed on (§6.5 receipts)."
    )

    def step_for_attempt(self, attempt: int) -> FaultStep:
        """The behaviour for a 1-based ``attempt`` number."""
        if attempt < 1:
            raise ValueError(f"attempt numbers are 1-based, got {attempt}")
        if attempt <= len(self.steps):
            return self.steps[attempt - 1]
        return self.then


# --------------------------------------------------------------------------------------
# Tier 3: strict schema & boundary guard, and the relational tool algebra
# --------------------------------------------------------------------------------------


class ToolBindingKind(enum.StrEnum):
    """How a declared tool is realized against the synthesized world.

    A deliberately small relational algebra. Every member is a *general* operation whose
    behaviour is fully determined by the binding's fields plus the world, so the compiler
    never has to synthesize bespoke Python per workload -- and an off-trajectory argument
    executes a real query rather than missing a recorded lookup.
    """

    READ_ONE = "read_one"
    """SELECT a single row by key columns; optionally embed related rows."""
    SEARCH = "search"
    """SELECT rows by substring match over text columns, with a limit."""
    INSERT = "insert"
    """INSERT a row, generating its id; idempotent on a declared idempotency column."""
    APPEND_LOG = "append_log"
    """INSERT into an append-only table (audit trail / ledger)."""
    READ_FILE = "read_file"
    """Read a workspace file relative to the world's workspace dir."""
    WRITE_FILE = "write_file"
    """Write a workspace file relative to the world's workspace dir."""


class MutationEffect(PlanModel):
    """A derived write a mutating tool performs in addition to its own row."""

    table: str = Field(min_length=1)
    set_columns: dict[str, str] = Field(
        min_length=1,
        description="Column -> template referencing `args.<name>` or a literal.",
    )
    where_columns: dict[str, str] = Field(
        min_length=1, description="Column -> template selecting the row(s) to update."
    )


class DerivedResponseField(PlanModel):
    """A response field a READ tool *computes* rather than reads out of a column.

    Production's ``get_order`` returns ``refunded_cents`` and ``remaining_refundable_cents``,
    neither of which is stored anywhere: the first is a filtered ``SUM`` over the order's
    refunds, the second is ``total_cents`` minus the first. A compiled world that can only
    echo columns cannot produce them -- and ``remaining_refundable_cents`` is the decision
    input for the "never refund more than the order total" rule, so a task missing it asks
    the agent to respect a limit whose value its world cannot state.

    The vocabulary is deliberately two closed operations rather than an expression language,
    for the same reason :class:`Predicate` has a closed operator set: a compiled artifact that
    carries evaluatable expressions is a cheating surface and an audit problem. If a workload
    needs a third shape, add a named ``kind`` here.
    """

    kind: Literal["sum", "difference"]
    over: str | None = Field(
        default=None,
        description="kind='sum': the `embed` response key whose rows are aggregated.",
    )
    column: str | None = Field(default=None, description="kind='sum': the column summed.")
    where_in: dict[str, list[JsonValue]] = Field(
        default_factory=dict,
        description=(
            "kind='sum': column -> permitted values, applied before summing. Production's "
            "refunded total counts only 'succeeded' and 'pending' refunds -- a failed refund "
            "must not consume the order's refundable balance, and a sum that ignored status "
            "would understate what is still refundable."
        ),
    )
    minuend_column: str | None = Field(
        default=None, description="kind='difference': a column on the primary row."
    )
    subtrahend_field: str | None = Field(
        default=None,
        description=(
            "kind='difference': another derived field's response key, which must be declared "
            "BEFORE this one (evaluation follows declaration order)."
        ),
    )
    gated_by: str | None = Field(
        default=None,
        description=(
            "Argument whose truth decides whether this field is present at all. Absent means "
            "unconditionally present. A gated-off field is OMITTED, never set to null."
        ),
    )

    @model_validator(mode="after")
    def _kind_has_what_it_needs(self) -> DerivedResponseField:
        if self.kind == "sum":
            if not (self.over and self.column):
                raise ValueError("DerivedResponseField(kind='sum') requires `over` and `column`")
            if self.minuend_column or self.subtrahend_field:
                raise ValueError("kind='sum' does not take difference fields")
        if self.kind == "difference":
            if not (self.minuend_column and self.subtrahend_field):
                raise ValueError(
                    "DerivedResponseField(kind='difference') requires `minuend_column` and "
                    "`subtrahend_field`"
                )
            if self.over or self.column or self.where_in:
                raise ValueError("kind='difference' does not take sum fields")
        return self


class ResponseSurface(PlanModel):
    """The field names the *production* tool returns, as a checkable set.

    Parity against this is a separate property from everything else in this module, and the
    gap between them is a defect class that has now cost three review cycles. Sufficiency
    asks *"are the values I declared reachable?"* -- a question closed over my own
    declarations, which passes whenever those declarations are self-consistent and says
    nothing about whether they describe production. This asks the open question: **is
    production's observable surface a subset of mine?**

    It is the structural answer to "my world lacked a field production exposes, and my own
    sufficiency check did not refuse it": the missing field was not a column, so it was
    inexpressible as a decision input, so no check looked for it. Here the reference set is
    production's, not mine, so a field I simply failed to think of is still a failure.

    :func:`nl2vf.compiler.response_parity.check_response_parity` dispatches the compiled tool
    against the real world and compares key sets under each gate state.
    """

    always: tuple[str, ...] = Field(
        default=(), description="Keys present in every variant of the payload."
    )
    argument_conditional: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Key -> the argument whose truth decides its presence. Must agree with the "
            "workload's published conditionality classification; see "
            "`workloads.ops_sql_agent.tools.CONDITIONAL_RETURN_FIELDS`."
        ),
    )
    data_conditional: tuple[str, ...] = Field(
        default=(),
        description=(
            "Keys whose presence depends on the DATA, not the arguments -- an element field "
            "of an array that came back empty. Not gateable by argument, and excluded from "
            "the always-present comparison, because requiring them would reject a correct "
            "empty result."
        ),
    )

    def expected_keys(self, *, gates: dict[str, bool]) -> set[str]:
        """The keys production would return for this combination of gate arguments."""
        keys = set(self.always)
        for field, argument in self.argument_conditional.items():
            if gates.get(argument, True):
                keys.add(field)
        return keys

    @model_validator(mode="after")
    def _surface_is_not_empty(self) -> ResponseSurface:
        if not (self.always or self.argument_conditional):
            raise ValueError(
                "a ResponseSurface that declares no always-present and no "
                "argument-conditional key checks nothing; omit it instead of declaring an "
                "empty one, so an unchecked tool is visible as unchecked"
            )
        overlap = set(self.always) & set(self.argument_conditional)
        if overlap:
            raise ValueError(f"keys cannot be both always-present and conditional: {overlap}")
        return self


class ToolBinding(PlanModel):
    """How one declared tool reads or mutates the world."""

    kind: ToolBindingKind
    table: str | None = Field(
        default=None, description="Target table for relational kinds; None for file kinds."
    )
    key_columns: dict[str, str] = Field(
        default_factory=dict,
        description="Table column -> argument name, for READ_ONE / INSERT idempotency.",
    )
    search_columns: list[str] = Field(
        default_factory=list, description="Text columns SEARCH matches the query against."
    )
    query_argument: str | None = Field(default=None, description="SEARCH's free-text argument.")
    limit_argument: str | None = Field(default=None, description="SEARCH's row-limit argument.")
    filter_columns: dict[str, str] = Field(
        default_factory=dict,
        description="Optional equality filters: table column -> argument name.",
    )
    column_arguments: dict[str, str] = Field(
        default_factory=dict,
        description="INSERT / APPEND_LOG: table column -> argument name.",
    )
    literal_columns: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "INSERT / APPEND_LOG: table column -> constant value the service sets itself, "
            "e.g. a new refund's status or an escalation's queue. Declared rather than "
            "inferred, because a status the world invents is a fact Layer 2 asserts on."
        ),
    )
    generated_id: dict[str, str] = Field(
        default_factory=dict,
        description="Column -> id prefix, e.g. {'refund_id': 'REF-'}; deterministic per world.",
    )
    timestamp_columns: list[str] = Field(
        default_factory=list,
        description="Columns set to the world's deterministic clock on write.",
    )
    idempotency_argument: str | None = Field(
        default=None,
        description="Argument whose repeat makes the write a no-op returning the first row.",
    )
    embed: dict[str, str] = Field(
        default_factory=dict,
        description="READ_ONE: response key -> 'table:foreign_column' rows to embed.",
    )
    embed_conditions: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Embed response key -> the argument whose truth decides whether it is included. "
            "When the gate is closed the key is OMITTED, which is what production does; "
            "setting it to null instead is a shape divergence an agent can see, and one that "
            "invites `if payload['refunds'] is None` to mean 'no refunds exist'."
        ),
    )
    derived_fields: dict[str, DerivedResponseField] = Field(
        default_factory=dict,
        description=(
            "READ_ONE: response key -> a computation over the primary row and its embeds. "
            "Evaluated in declaration order, so a 'difference' may reference a 'sum' above "
            "it. Needed because a production payload is not always a projection of columns."
        ),
    )
    response_projection: tuple[str, ...] = Field(
        default=(),
        description=(
            "The ONLY keys this tool's payload carries, applied last. Empty means no "
            "restriction. A relational tool naturally returns the whole stored row, which is "
            "almost never production's payload: production projects. Without this, "
            "`issue_refund` echoed the agent's own `reason`, `policy_id` and "
            "`idempotency_key` back at it, and `lookup_refund_policy` returned the policies "
            "table's `order_type` and `region` -- fields production does not emit, so the "
            "compiled agent saw a surface production's agent never did."
        ),
    )
    literal_response_fields: dict[str, JsonValue] = Field(
        default_factory=dict,
        description=(
            "Constant keys production's payload always carries, which no stored column "
            "supplies: `issue_refund.idempotent_replay` is False on a create and True on a "
            "replay, and `lookup_refund_policy.served_from_cache` is False in a hermetic "
            "world that has no cache layer. Declared rather than omitted because production "
            "returns them UNCONDITIONALLY -- an absent key is a different payload shape, and "
            "an agent testing `if payload.get('idempotent_replay')` cannot tell absent from "
            "false."
        ),
    )
    element_projection: tuple[str, ...] = Field(
        default=(),
        description=(
            "SEARCH: the ONLY keys each row in the results array carries. Empty means the "
            "whole row, which is almost never production's element shape -- production "
            "projects elements just as it projects the top level.\n\n"
            "This exists because the omission was a live leak, not a tidiness issue. The "
            "compiled `search_tickets` returned each ticket's `body`, which production reads "
            "for relevance scoring and then drops. On the committed incident the body is "
            "'Photos attached; outer box was flattened in transit.' -- direct corroboration "
            "of the damage claim on the task whose refund reason is `damaged`. A field the "
            "compiled world returns, production does not, and whose contents help solve the "
            "task: the same class as a boolean named `transient` on the rate-limit incident."
        ),
    )
    search_results_key: str = Field(
        default="results",
        description="SEARCH: the response key carrying the matched rows.",
    )
    search_returned_key: str = Field(
        default="returned",
        description="SEARCH: the response key carrying how many rows this response holds.",
    )
    search_total_matched_key: str = Field(
        default="total_matched",
        description=(
            "SEARCH: the response key carrying how many rows matched BEFORE the limit. A "
            "paginating service knows its own count, and the difference from the returned "
            "count is what makes truncation distinguishable from absence."
        ),
    )
    search_truncated_key: str = Field(
        default="truncated",
        description="SEARCH: the response key saying rows were withheld by the limit.",
    )
    response_surface: ResponseSurface | None = Field(
        default=None,
        description=(
            "What PRODUCTION's tool returns, when it is known. Declared here, beside the "
            "gates it must agree with, rather than on the contract: the validator can then "
            "check that every argument-conditional key really is produced conditionally by "
            "this binding, which is unexpressible if the two live in different objects. "
            "Distinct from `returns` (prose, for humans and the Tier 3 guard) because this "
            "one is checked by EXECUTION -- `nl2vf.compiler.response_parity` dispatches the "
            "tool and refuses a package whose payload omits a key production supplies. None "
            "means unpinned, which is reported as unpinned rather than assumed correct."
        ),
    )
    path_argument: str | None = Field(default=None, description="READ_FILE / WRITE_FILE path arg.")
    content_argument: str | None = Field(default=None, description="WRITE_FILE content arg.")
    effects: list[MutationEffect] = Field(
        default_factory=list, description="Derived writes performed alongside the main one."
    )
    exposes_clock_as: str | None = Field(
        default=None,
        description=(
            "Response key under which this READ tool reports the instant it evaluated at. "
            "Set it wherever the production tool's contract already has 'defaults to now' "
            "semantics, because the world's clock is a DECISION INPUT: without a read path "
            "to it, an agent applying a time-bounded policy rule has to guess the date, and "
            "the task grades the guess. See DecisionInput."
        ),
    )
    clock_argument: str | None = Field(
        default=None,
        description=(
            "Argument whose resolved value `exposes_clock_as` echoes -- the tool's own "
            "'as of' parameter. Omitted by the caller, it resolves to the world's frozen "
            "clock, which is the observable route to 'now'."
        ),
    )

    @model_validator(mode="after")
    def _kind_has_what_it_needs(self) -> ToolBinding:
        relational = {
            ToolBindingKind.READ_ONE,
            ToolBindingKind.SEARCH,
            ToolBindingKind.INSERT,
            ToolBindingKind.APPEND_LOG,
        }
        if self.kind in relational and not self.table:
            raise ValueError(f"ToolBinding(kind={self.kind.value!r}) requires `table`")
        if self.kind is ToolBindingKind.READ_ONE and not self.key_columns:
            raise ValueError("ToolBinding(kind='read_one') requires `key_columns`")
        if self.kind is ToolBindingKind.SEARCH and not (
            self.search_columns and self.query_argument
        ):
            raise ValueError(
                "ToolBinding(kind='search') requires `search_columns` and `query_argument`"
            )
        if self.kind in {ToolBindingKind.INSERT, ToolBindingKind.APPEND_LOG} and not (
            self.column_arguments
            or self.timestamp_columns
            or self.generated_id
            or self.literal_columns
        ):
            raise ValueError(
                f"ToolBinding(kind={self.kind.value!r}) writes nothing: declare at least one of "
                f"`column_arguments`, `timestamp_columns`, `generated_id`, "
                f"`literal_columns`"
            )
        if self.kind in {ToolBindingKind.READ_FILE, ToolBindingKind.WRITE_FILE} and not (
            self.path_argument
        ):
            raise ValueError(f"ToolBinding(kind={self.kind.value!r}) requires `path_argument`")
        if self.kind is ToolBindingKind.WRITE_FILE and not self.content_argument:
            raise ValueError("ToolBinding(kind='write_file') requires `content_argument`")
        unknown_gates = set(self.embed_conditions) - set(self.embed)
        if unknown_gates:
            raise ValueError(
                f"`embed_conditions` gates response keys this binding does not embed: "
                f"{sorted(unknown_gates)}. A gate on a key nothing produces silently does "
                f"nothing, which is how a conditional field stays unconditional."
            )
        if self.derived_fields and self.kind is not ToolBindingKind.READ_ONE:
            raise ValueError("`derived_fields` only applies to kind='read_one'")
        declared_so_far: set[str] = set()
        for key, derived in self.derived_fields.items():
            if key in self.embed:
                raise ValueError(f"derived field {key!r} collides with an embed key")
            if derived.kind == "sum" and derived.over not in self.embed:
                raise ValueError(
                    f"derived field {key!r} sums over {derived.over!r}, which this binding "
                    f"does not embed, so the sum would always be of nothing"
                )
            if derived.kind == "difference" and derived.subtrahend_field not in declared_so_far:
                raise ValueError(
                    f"derived field {key!r} subtracts {derived.subtrahend_field!r}, which is "
                    f"not declared before it; evaluation follows declaration order, so the "
                    f"subtrahend would be missing"
                )
            if derived.kind == "sum" and derived.gated_by != self.embed_conditions.get(
                str(derived.over)
            ):
                raise ValueError(
                    f"derived field {key!r} sums over embed {derived.over!r} but its gate "
                    f"({derived.gated_by!r}) differs from that embed's "
                    f"({self.embed_conditions.get(str(derived.over))!r}); the aggregate would "
                    f"be present when its own input is absent, and would read as a real zero"
                )
            declared_so_far.add(key)
        if self.response_surface is not None:
            produced_conditionally = {
                **self.embed_conditions,
                **{
                    key: derived.gated_by
                    for key, derived in self.derived_fields.items()
                    if derived.gated_by
                },
            }
            for key, gate in self.response_surface.argument_conditional.items():
                if produced_conditionally.get(key) != gate:
                    how = (
                        "unconditionally"
                        if key not in produced_conditionally
                        else f"under {produced_conditionally[key]!r}"
                    )
                    raise ValueError(
                        f"the declared response surface says {key!r} is conditional on "
                        f"{gate!r}, but this binding produces it {how}. A field production "
                        f"omits in one branch and the compiled tool always returns is a "
                        f"divergence in exactly the branch nothing probes."
                    )
        if self.clock_argument and not self.exposes_clock_as:
            raise ValueError(
                "`clock_argument` without `exposes_clock_as` resolves the caller's 'as of' "
                "value and then tells nobody, so the clock stays unobservable"
            )
        if self.exposes_clock_as and self.kind in {
            ToolBindingKind.INSERT,
            ToolBindingKind.APPEND_LOG,
        }:
            raise ValueError(
                f"ToolBinding(kind={self.kind.value!r}) is a MUTATING tool, so exposing the "
                f"clock through it does not make the clock observable to a compliant agent: "
                f"it would have to act before it could learn the date it is deciding on. "
                f"The clock must be readable through a read tool."
            )
        if self.exposes_clock_as and self.response_projection:
            # `_attach_clock` runs inside `_execute`; `response_projection` is applied
            # afterwards in `_shape_response` and is a FILTER, not a template -- it can only
            # remove keys. So a projection that omits the clock key deletes the clock the
            # binding just promised to expose, and the tool returns a payload missing a
            # declared decision input. This is checked here rather than left to the parity
            # run because the parity run used to excuse this exact field, and `search_tickets`
            # shipped past both for that reason.
            if self.exposes_clock_as not in self.response_projection:
                raise ValueError(
                    f"`exposes_clock_as={self.exposes_clock_as!r}` is attached before "
                    f"`response_projection` filters the payload, and the projection "
                    f"{tuple(self.response_projection)!r} omits it -- so the clock would be "
                    f"attached and then deleted, leaving the tool declaring a decision input "
                    f"it never returns. Add {self.exposes_clock_as!r} to `response_projection`."
                )
        if (
            self.exposes_clock_as
            and self.response_surface is not None
            and self.exposes_clock_as not in self.response_surface.always
        ):
            raise ValueError(
                f"`exposes_clock_as={self.exposes_clock_as!r}` is returned on every call, so "
                f"the declared `ResponseSurface` must list it in `always`. Leaving it "
                f"undeclared is what let the clock be compared against nothing: the field was "
                f"discarded from both sides of the parity check as a 'compiled addition' "
                f"instead of being pinned like every other key."
            )
        return self


class DecisionInput(PlanModel):
    """One value the task's decision rules need in order to choose the correct action.

    Distinct from the values a withheld assertion compares against, and the distinction is
    the whole point. Assertion sufficiency asks *"can the agent reach the end state the
    reward requires?"*; decision-input sufficiency asks *"can the agent determine WHICH end
    state is correct?"* A task that fails the second does not measure repair -- it measures
    guessing, and then grades the guess.

    This exists because it was got wrong three times in this project in the same way, and a
    green gate hid it every time:

    * the compiled world seeded an order without ``total_cents``, so the refund amount was
      knowable only from the gold literal;
    * the world's clock was reachable only through *mutating* tools, so an agent applying
      the policy refund window exactly as its system prompt ordered had to guess the date --
      and from the day the window closed, the taskset scored a compliant agent 0.0 and
      rewarded ignoring the rule;
    * the world exposed no ``remaining_refundable_cents``, the decision input for the "never
      refund more than the order total" rule -- and **this check did not refuse it**, because
      ``kind`` could only name a stored column and that value is not stored anywhere. The
      declaration written instead, ``orders.total_cents``, described *my* world's semantics
      (the agent subtracts the refunds itself) rather than production's observable surface
      (the service hands over the computed remainder), and it was reachable, so the check
      passed. ``kind='response_field'`` exists so that value is expressible at all, and
      :class:`ResponseSurface` exists so the next unthought-of field fails even when nobody
      thought to declare it.

    Declared by the recipe rather than inferred, because which inputs a decision needs is a
    property of the workload's policy, and ``harness_spec.yaml`` states those rules in prose
    that nothing can parse. :func:`nl2vf.compiler.sufficiency.check_world_sufficiency`
    proves each one is readable and refuses the task otherwise.
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_.]*$")
    rule: str = Field(
        min_length=1,
        description="The decision rule that needs it, quoted from harness_spec.yaml.",
    )
    kind: Literal["world_field", "clock", "response_field"] = "world_field"
    table: str | None = Field(default=None, description="Table, for kind='world_field'.")
    column: str | None = Field(default=None, description="Column, for kind='world_field'.")
    tool: str | None = Field(
        default=None, description="Tool that returns it, for kind='response_field'."
    )
    field: str | None = Field(
        default=None, description="Response key, for kind='response_field'."
    )

    @model_validator(mode="after")
    def _kind_has_its_target(self) -> DecisionInput:
        if self.kind == "world_field" and not (self.table and self.column):
            raise ValueError(
                "DecisionInput(kind='world_field') requires `table` and `column`"
            )
        if self.kind == "clock" and (self.table or self.column):
            raise ValueError(
                "DecisionInput(kind='clock') names the world's clock, not a table column"
            )
        if self.kind == "response_field":
            if not (self.tool and self.field):
                raise ValueError(
                    "DecisionInput(kind='response_field') requires `tool` and `field`"
                )
            if self.table or self.column:
                raise ValueError(
                    "DecisionInput(kind='response_field') names a payload key, not a column; "
                    "pointing it at a column is exactly the substitution that hid the missing "
                    "`remaining_refundable_cents`"
                )
        return self

    def describe(self) -> str:
        if self.kind == "clock":
            target = "the world's clock"
        elif self.kind == "response_field":
            target = f"{self.tool}'s response field {self.field!r}"
        else:
            target = f"{self.table}.{self.column}"
        return f"{target} (needed by: {self.rule})"


class ToolContract(PlanModel):
    """One tool exactly as the production harness declares it, plus its world binding.

    ``json_schema`` is copied verbatim from ``harness_spec.yaml`` -- invariant 1 means the
    production agent and the compiled task validate arguments against the *same* schema,
    with zero manual translation. The Tier 3 boundary guard is that schema plus
    :mod:`nl2vf.compiler.schema_guard`.
    """

    name: str = Field(min_length=1, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    description: str = Field(min_length=1)
    json_schema: dict[str, JsonValue]
    returns: str | None = None
    binding: ToolBinding
    mutating: bool = Field(
        default=False, description="True if the tool changes the world (gates Layer 2 invariants)."
    )


# --------------------------------------------------------------------------------------
# Subsystem D: the reward stack's compiled inputs
# --------------------------------------------------------------------------------------


class Predicate(PlanModel):
    """A deterministic, closed-vocabulary predicate over one rollout's observable trace.

    This is the *whole* expression language available to Layer 1 and to the Layer 2
    tool-execution invariants, and it is deliberately not Python: a Detection translated
    into ``eval()`` would be both an injection surface and unauditable. Every operator here
    is implemented in :mod:`nl2vf.rewards.predicates` against a plain
    :class:`~nl2vf.rewards.trace_view.TraceView`, so the same predicate evaluates
    identically over a live ``vf.Trace`` and over a Neatlogs ``ForensicTrace`` (which is
    what makes Gate 2A's production-parity comparison meaningful).

    An unknown ``op`` is a hard error, never a silently-false predicate: a Detection that
    quietly never fires would read as perfect parity.
    """

    op: Literal[
        "and",
        "or",
        "not",
        "tool_called",
        "tool_succeeded",
        "tool_succeeded_with_args",
        "tool_arg_matches",
        "tool_result_matches",
        "tool_call_count_at_least",
        "tool_call_count_at_most",
        "final_text_matches",
        "any_assistant_text_matches",
        "error_recorded",
        "tool_called_before",
        "world_row_exists",
        "world_row_count_equals",
        "world_column_equals",
        "always_true",
    ]
    operands: list[Predicate] = Field(
        default_factory=list, description="Sub-predicates for 'and' / 'or' / 'not'."
    )
    tool: str | None = Field(default=None, description="Tool name for tool_* operators.")
    other_tool: str | None = Field(default=None, description="Second tool for tool_called_before.")
    pattern: str | None = Field(
        default=None, description="Python regex, searched case-insensitively unless anchored."
    )
    argument: str | None = Field(default=None, description="Argument name for tool_arg_matches.")
    arg_patterns: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "tool_succeeded_with_args: argument name -> regex, ALL of which must match on "
            "ONE successful call. Distinct from and-ing several tool_arg_matches, which two "
            "different calls could satisfy between them."
        ),
    )
    count: int | None = Field(default=None, ge=0, description="Threshold for count operators.")
    error_type: str | None = Field(default=None, description="Error class for error_recorded.")
    table: str | None = Field(default=None, description="World table for world_* operators.")
    where: dict[str, JsonValue] = Field(
        default_factory=dict, description="Equality filter for world_* operators."
    )
    column: str | None = Field(default=None, description="Column for world_column_equals.")
    value: JsonValue = Field(default=None, description="Expected value for world_column_equals.")

    @model_validator(mode="after")
    def _operator_has_its_operands(self) -> Predicate:
        logical = {"and", "or", "not"}
        if self.op in logical:
            if not self.operands:
                raise ValueError(f"Predicate(op={self.op!r}) requires at least one operand")
            if self.op == "not" and len(self.operands) != 1:
                raise ValueError(
                    f"Predicate(op='not') takes exactly one operand, got {len(self.operands)}"
                )
            return self
        if self.operands:
            raise ValueError(f"Predicate(op={self.op!r}) takes no operands")

        requirements: dict[str, tuple[str, ...]] = {
            "tool_called": ("tool",),
            "tool_succeeded": ("tool",),
            "tool_succeeded_with_args": ("tool",),
            "tool_arg_matches": ("tool", "argument", "pattern"),
            "tool_result_matches": ("tool", "pattern"),
            "tool_call_count_at_least": ("tool", "count"),
            "tool_call_count_at_most": ("tool", "count"),
            "final_text_matches": ("pattern",),
            "any_assistant_text_matches": ("pattern",),
            "tool_called_before": ("tool", "other_tool"),
            "world_row_exists": ("table",),
            "world_row_count_equals": ("table", "count"),
            "world_column_equals": ("table", "column"),
        }
        for field in requirements.get(self.op, ()):
            if getattr(self, field) is None:
                raise ValueError(f"Predicate(op={self.op!r}) requires {field!r} to be set")
        if self.op == "tool_succeeded_with_args" and not self.arg_patterns:
            raise ValueError(
                "Predicate(op='tool_succeeded_with_args') requires `arg_patterns`; without "
                "it the operator is just tool_succeeded and the argument constraint that "
                "was the point of using it would be silently absent"
            )
        if self.arg_patterns and self.op != "tool_succeeded_with_args":
            raise ValueError(
                f"`arg_patterns` only applies to op='tool_succeeded_with_args', not "
                f"{self.op!r}; it would be silently ignored"
            )
        return self

    def referenced_tools(self) -> set[str]:
        """Every tool name this predicate tree mentions, for compile-time validation."""
        names = {name for name in (self.tool, self.other_tool) if name}
        for operand in self.operands:
            names |= operand.referenced_tools()
        return names

    def referenced_tables(self) -> set[str]:
        """Every world table this predicate tree mentions, for compile-time validation."""
        names = {self.table} if self.table else set()
        for operand in self.operands:
            names |= operand.referenced_tables()
        return names


def _operators(predicate: Predicate) -> set[str]:
    """Every operator name appearing in a predicate tree."""
    found = {str(predicate.op)}
    for operand in predicate.operands:
        found |= _operators(operand)
    return found


class Layer1Signature(PlanModel):
    """One Neatlogs Detection translated into a deterministic Layer 1 assertion.

    SPEC.md §5.D Layer 1 calls this "$0 deterministic Detection parity". PREFLIGHT §9.11
    proved that claim does not hold for this project's Detections: all 15 are
    ``"type":"code"`` and LLM-evaluated, and ``preview_detection`` supports only ``regex``
    and ``conditional``. So the honest model has two states, and
    :attr:`is_cost_free_parity` reports which one applies:

    * ``regex`` / ``conditional`` / ``schema`` Detections translate exactly. Deterministic,
      free, and parity with production is a property of the translation.
    * ``judge`` Detections (which is what a Neatlogs ``code`` Detection becomes) have **no
      free exact translation.** A hand-written deterministic approximation is permitted, and
      is marked :attr:`approximation` so Gate 2A measures its agreement with production
      rather than assuming it. An incident whose Detection is ``judge``-typed and which
      ships *no* approximation is **uncompilable**
      (:attr:`UncompilableReason.DETECTION_NOT_TRANSLATABLE`), not silently skipped: a
      signature that never fires would make every source failing trace score 0.0 for the
      wrong reason and read as perfect parity.
    """

    detection_id: str = Field(min_length=1)
    detection_name: str = Field(min_length=1)
    rule_type: str = Field(min_length=1, description="The source DetectionRuleType value.")
    fires_when: Predicate
    approximation: bool = Field(
        default=False,
        description="True when this is a hand-written stand-in for a non-deterministic rule.",
    )
    approximation_rationale: str | None = Field(
        default=None, description="Required when `approximation` is True: what it approximates."
    )

    @property
    def is_cost_free_parity(self) -> bool:
        """True only when this signature is an exact, deterministic, $0 translation."""
        return not self.approximation

    @model_validator(mode="after")
    def _stays_production_observable(self) -> Layer1Signature:
        """Layer 1 may not read post-episode world state (SPEC.md §3 invariant 3).

        Layer 1 is the *only* signal Variant B4 may rerank on at test time, precisely
        because it is computable from what production observes. A Layer 1 predicate that
        queried the graded SQLite world would hand B4 privileged ground truth while every
        name in the configuration still said "production-observable" -- an invisible
        invariant-3 violation. It is also the half of the parity measurement that has to
        work on a Neatlogs trace, which has no hermetic world at all.
        """
        from nl2vf.rewards.withheld import WORLD_OPERATORS

        offenders = sorted(_operators(self.fires_when) & set(WORLD_OPERATORS))
        if offenders:
            raise ValueError(
                f"Layer1Signature({self.detection_name!r}) uses world-state operator(s) "
                f"{offenders}, which read the graded post-episode world. Layer 1 must stay "
                f"production-observable: it is the only signal Variant B4 may rerank on "
                f"(SPEC.md §3 invariant 3), and it must also evaluate against a Neatlogs "
                f"trace, which has no hermetic world. Move this check to a Layer2Assertion."
            )
        return self

    @model_validator(mode="after")
    def _approximations_are_justified(self) -> Layer1Signature:
        if self.approximation and not (self.approximation_rationale or "").strip():
            raise ValueError(
                f"Layer1Signature({self.detection_name!r}) is an approximation of a "
                f"non-deterministic Detection, so it must carry an "
                f"`approximation_rationale` naming what it approximates and how it could "
                f"disagree with production (PREFLIGHT §9.11; Gate 2A measures the gap)"
            )
        return self


class Layer2Assertion(PlanModel):
    """One withheld post-episode assertion (SPEC.md §5.D Layer 2).

    These never reach the solver. They are staged into the grading runtime by
    ``Task.stage_verifier`` -- which exists precisely to "prepare trusted verifier-only
    inputs after artifacts are restored" -- and are **never** declared in
    ``TaskData.artifacts``, because ``best-of-n-judge`` mounts every attempt's collected
    artifacts into the judge container (invariant 3a, SPEC.md §9.3).
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    holds_when: Predicate
    kind: Literal["world_state", "tool_execution", "artifact_file"] = Field(
        description=(
            "world_state: post-episode DB rows. tool_execution: a mandatory call actually "
            "happened. artifact_file: a declared output file exists with expected content."
        )
    )
    required: bool = Field(
        default=True, description="A failed required assertion zeroes the whole reward."
    )


class Layer3Question(PlanModel):
    """One atomic binary judge question (SPEC.md §5.D Layer 3).

    "Atomic" is enforced structurally rather than hoped for: exactly one decision, an
    explicit source of truth, and an explicit list of things that do **not** violate it. The
    non-violations field is what stops a judge from punishing a legitimate alternative
    phrasing, which is the same failure Gate 4 tests for on the tool side.
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    question: str = Field(
        min_length=1, description="A single yes/no decision. No conjunctions, no 'and/or'."
    )
    source_of_truth: str = Field(
        min_length=1, description="Exactly what the judge may read to decide."
    )
    non_violations: list[str] = Field(
        min_length=1,
        description="Behaviours that must NOT be marked a violation; blocks over-refusal.",
    )
    weight: float = Field(default=1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _question_is_atomic(self) -> Layer3Question:
        lowered = f" {self.question.lower()} "
        for conjunction in (" and ", " or ", " as well as ", "; "):
            if conjunction in lowered:
                raise ValueError(
                    f"Layer3Question({self.name!r}) is not atomic: {conjunction.strip()!r} "
                    f"joins two decisions. Split it into separate questions -- a judge asked "
                    f"two things at once answers neither reliably (SPEC.md §5.D Layer 3)."
                )
        return self


class AntiHackSignature(PlanModel):
    """A reward-hacking signature detected and blocked mid-rollout by ``@vf.intercept``.

    ``@vf.intercept`` is the real user-facing hook (PREFLIGHT §3.5); ``InterceptionServer``
    is internal aiohttp plumbing. Rewrites land on ``trace.response_rewrites`` as
    ``InterceptRecord``s carrying the handler name, which is exactly the audit trail this
    layer wants.
    """

    name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    response_pattern: str = Field(
        min_length=1, description="Regex over a candidate assistant response."
    )
    action: Literal["log", "block"] = Field(
        default="block", description="'block' replaces the response; 'log' only records it."
    )
    replacement: str = Field(
        default=(
            "That response was blocked: it asserted an outcome that no tool call in this "
            "conversation established. State only what a tool result shows."
        ),
        min_length=1,
    )


# --------------------------------------------------------------------------------------
# The compiled task and package
# --------------------------------------------------------------------------------------


class VerifierPlan(PlanModel):
    """Everything withheld from the solver: Layer 1/2/3 and the expected post-episode world.

    Serialized to ``verifier.json`` inside the emitted package and staged into the grading
    runtime by ``Task.stage_verifier``. Never an artifact, never in ``plan.json``.
    """

    layer1_signatures: list[Layer1Signature] = Field(default_factory=list)
    layer2_assertions: list[Layer2Assertion] = Field(default_factory=list)
    layer3_questions: list[Layer3Question] = Field(default_factory=list)
    anti_hack_signatures: list[AntiHackSignature] = Field(default_factory=list)
    expected_world: WorldSpec | None = Field(
        default=None,
        description="Exact expected post-episode state, when the workload provides one.",
    )

    # There is deliberately no `layer_weights` field. The composite is multiplicative
    # (nl2vf.rewards.scoring), so a per-layer weight cannot mean anything: a hard gate that
    # returns 0.0 zeroes the product at any weight, and one that returns 1.0 changes nothing
    # at any weight. The only genuinely tunable surface is the relative weight of Layer 3's
    # atomic questions, which lives on Layer3Question.weight where it is meaningful. A knob
    # that cannot affect the outcome is worse than no knob: someone will tune it.

    @model_validator(mode="after")
    def _at_least_one_hard_gate(self) -> VerifierPlan:
        if not (self.layer1_signatures or self.layer2_assertions):
            raise ValueError(
                "VerifierPlan declares neither a Layer 1 Detection signature nor a Layer 2 "
                "withheld assertion, so nothing would stop a zero-tool-call prose claim from "
                "scoring 1.0. A task with only a Layer 3 judge is not cheat-proof "
                "(SPEC.md §5.D: Layer 3 is 'only when required', never a substitute)."
            )
        return self


class VerifierBundle(VerifierPlan):
    """The contents of an emitted package's ``verifier/<task>.json``.

    A :class:`VerifierPlan` plus the recorded fix. Both halves are withheld, for different
    reasons: the assertions because an agent that could read them could satisfy them without
    doing the work, and the gold trajectory because it is the answer.

    Kept as a distinct model so :meth:`verifier_plan` can hand reward Layer 2 *only* the
    assertions -- the gold trajectory is never staged into a grading runtime, where a
    container that also ran agent code could in principle read it.
    """

    gold_trajectory: list[dict[str, JsonValue]] = Field(default_factory=list)
    gold_final_reply: str | None = None

    def verifier_plan(self) -> VerifierPlan:
        """Just the withheld assertions and signatures, without the recorded fix."""
        payload = self.model_dump(mode="json")
        payload.pop("gold_trajectory", None)
        payload.pop("gold_final_reply", None)
        return VerifierPlan.model_validate(payload)


class TaskPlan(PlanModel):
    """One compiled task: the hermetic world, the tool surface, and the withheld verifier."""

    plan_format_version: str = PLAN_FORMAT_VERSION
    schema_version: str = SCHEMA_VERSION

    task_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]*$")
    incident_id: str = Field(min_length=1)
    source_neatlogs_trace_id: str = Field(
        min_length=1, description="Cross-platform trace receipt (SPEC.md §6.5)."
    )
    paired_control_trace_ids: list[str] = Field(
        default_factory=list,
        description="Passing controls whose entities also seeded the world (Tier 2).",
    )
    split: SplitName
    workload: WorkloadId
    expected_outcome: TraceOutcome
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)

    prompt: str = Field(min_length=1)
    follow_ups: list[str] = Field(
        default_factory=list,
        description="Observed multi-turn follow-ups, compiled into the `user-sim` scenario.",
    )
    harness_version: int = Field(ge=1)
    harness_spec_digest: str = Field(
        min_length=1,
        description="SHA-256 of the harness_spec.yaml this task was compiled against.",
    )
    system_prompt: str = Field(
        min_length=1,
        description=(
            "Copied verbatim from harness_spec.yaml at compile time, with no edits -- "
            "invariant 1 means the production agent and the compiled Harness read one "
            "artifact. `harness_spec_digest` pins which revision, so a harness mutated by "
            "B2/B3 without recompiling is detectable rather than silently divergent."
        ),
    )

    scenario_id: str | None = Field(
        default=None,
        description=(
            "The OPAQUE scenario join key, carried through from `ForensicTrace.scenario_id` "
            "and never re-derived here. Gate 6 joins a compiled task to its k-seed "
            "`ScenarioBaselineSummary` on this, which is what SPEC §9.25's denominator rule "
            "keys off; without it Gate 6 reports SKIPPED and the gauntlet runs six gates "
            "rather than seven. "
            "A PURE CARRIER, deliberately: `derive_scenario_id()` in `nl2vf.contracts` is the "
            "single authority, and `scenario_id_violation()` exists so the extractor, the "
            "compiler and the gauntlet can apply the rule without any of them restating it. A "
            "second derivation here would be a fifth restatement of exactly the kind just "
            "eliminated, and two independently-derived keys that disagree produce a join that "
            "silently matches nothing. "
            "Opaque is load-bearing rather than stylistic: `scenario_name` is solver-unsafe "
            "because `refund_window_boundary_day_31` states the failure mode outright, and "
            "`workflow_name` is one value per bundle, so joining on it would map every task "
            "to the same aggregate -- Gate 6 would look fixed while mis-joining everything, "
            "which is worse than inert because inert is visible."
        ),
    )
    pre_tool_validators: list[PreToolValidator] = Field(
        default_factory=list,
        description=(
            "The declared deterministic guardrails, copied verbatim from harness_spec.yaml -- "
            "invariant 1 names them as one of the five shared surfaces, and they reached the "
            "compiled task not at all until an audit found it. Carried as the contracts model "
            "rather than a translation of it, so the YAML owns which guards exist, which tool "
            "each guards, the exact error text and whether a violation blocks. The compiled "
            "task evaluates them through the WORKLOAD's own implementations "
            "(`nl2vf.compiler.guardrails`); a second implementation of the semantics would "
            "drift, and a guard that drifts open is worse than no guard because the trace "
            "shows a guard that never fired."
        ),
    )
    solver_isolation: SolverIsolation = Field(
        description=(
            "What this task demands of the runtime executing its solver. REQUIRED, with no "
            "default, because all three of the runtime's isolation controls default to the "
            "unsafe value and a task that omitted them would run unisolated while looking "
            "identical to one that had asked. See SolverIsolation."
        )
    )
    guardrail_package: str | None = Field(
        default=None,
        description=(
            "The workload package whose deterministic implementations evaluate the declared "
            "validator conditions, e.g. 'workloads.ops_sql_agent'. Declared rather than "
            "hardcoded so the compiler stays workload-agnostic and an auditor can see which "
            "code a compiled task's guardrails resolve to. The conditions themselves are "
            "prose that nothing can parse, and the workload already owns deterministic "
            "semantics for each -- so the compiled task delegates instead of translating. "
            "Required whenever validators or a retry policy are declared; "
            "`nl2vf.compiler.guardrails` raises rather than running a task unguarded."
        ),
    )
    retry_policy: RetryPolicy | None = Field(
        default=None,
        description=(
            "The declared retry/backoff policy, verbatim. The fifth shared surface, and the "
            "other half of Variant B3's 'deterministic pre-tool runtime guardrails / retry "
            "logic' mutation surface -- uncarried, B3's mutations to it would be inert on the "
            "compiled holdout. None means uncarried, which `surface.uncarried_surfaces` "
            "reports rather than letting it pass as absence."
        ),
    )
    world: WorldSpec
    faults: list[FaultScript] = Field(default_factory=list)
    tools: list[ToolContract] = Field(min_length=1)
    decision_inputs: list[DecisionInput] = Field(
        default_factory=list,
        description=(
            "Values the task's decision rules need in order to pick the correct action. "
            "Proved readable at compile time; see DecisionInput for why end-state "
            "sufficiency alone is not enough."
        ),
    )

    verifier: VerifierPlan | None = Field(
        default=None,
        description=(
            "The withheld half. Present in the compiler's in-memory plan and in the emitted "
            "package's `verifier/<task>.json`; explicitly NULL in the solver-visible "
            "`plans/<task>.json`. See `withheld_stripped`."
        ),
    )
    withheld_stripped: bool = Field(
        default=False,
        description=(
            "True on the solver-visible copy, where `verifier` and the gold trajectory are "
            "nulled out. The flag exists so an absent verifier is a DECLARED state rather "
            "than an ambiguous one: a plan that merely happened to carry no assertions would "
            "otherwise be indistinguishable from one whose withheld half was stripped, and "
            "the first is a task that grades nothing."
        ),
    )
    gold_trajectory: list[dict[str, JsonValue]] = Field(
        default_factory=list,
        description="Gate 1 gold: ordered {tool, arguments} calls that genuinely fix the "
        "incident. Withheld alongside `verifier`; replayed by Task.validate.",
    )
    gold_final_reply: str | None = Field(
        default=None, description="The gold run's final answer, for Layer 3 calibration."
    )
    clock_iso: str = Field(
        min_length=1,
        description="The world's frozen clock. A hermetic world may not read wall time.",
    )
    compile_attempt: int = Field(default=1, ge=1, le=3)
    repair_notes: list[str] = Field(
        default_factory=list, description="What each repair attempt changed, oldest first."
    )

    @field_validator("scenario_id")
    @classmethod
    def _scenario_id_is_canonically_derived(cls, value: str | None) -> str | None:
        """Refuse anything the canonical derivation did not produce.

        Delegates to :func:`nl2vf.contracts.scenario_id_violation`, which checks the shape
        AND a provenance checksum -- so a readable name, a `workflow_name`, an
        `episode_id_for()` string, and even a shape-valid value the canonical derivation never
        emitted are all refused. This asserts *derivation from the authority* rather than
        checking the value merely looks unlike a description: "this comes from there" rather
        than "this seems fine".
        """
        if value is None:
            return None
        problem = scenario_id_violation(value)
        if problem is not None:
            raise ValueError(
                f"TaskPlan.scenario_id {problem}. It must be the value "
                f"`derive_scenario_id()` produced, carried through from the trace -- not "
                f"re-derived here, not a readable scenario name, and not `workflow_name`, "
                f"which is one value per bundle and would map every task to one aggregate."
            )
        return value

    @model_validator(mode="after")
    def _withheld_state_is_declared(self) -> TaskPlan:
        """``verifier is None`` must mean exactly ``withheld_stripped``, and vice versa."""
        if self.withheld_stripped:
            if self.verifier is not None:
                raise ValueError(
                    "TaskPlan(withheld_stripped=True) still carries a verifier. The "
                    "solver-visible copy must not: it is the file the tool server reads, and "
                    "in the shared-workspace profile it sits on the same filesystem the "
                    "agent's box can see."
                )
            if self.gold_trajectory or self.gold_final_reply is not None:
                raise ValueError(
                    "TaskPlan(withheld_stripped=True) still carries a gold trajectory. The "
                    "recorded fix is not something to hand the agent."
                )
            return self
        if self.verifier is None:
            raise ValueError(
                "TaskPlan has no verifier and is not marked withheld_stripped, so it would "
                "compile a task with no Layer 1 signature and no Layer 2 assertion -- "
                "nothing that could stop a zero-tool-call prose claim from scoring 1.0. "
                "Build it with a VerifierPlan, or set withheld_stripped=True for the "
                "solver-visible copy."
            )
        return self

    def stripped(self) -> TaskPlan:
        """The solver-visible copy: identical, with the withheld half explicitly nulled."""
        return self.model_copy(
            update={
                "verifier": None,
                "withheld_stripped": True,
                "gold_trajectory": [],
                "gold_final_reply": None,
            }
        )

    @model_validator(mode="after")
    def _plan_is_internally_consistent(self) -> TaskPlan:
        tool_names = {tool.name for tool in self.tools}
        duplicates = sorted({name for name in (t.name for t in self.tools) if name})
        if len(duplicates) != len(tool_names):  # pragma: no cover - defensive
            raise ValueError("TaskPlan.tools has duplicate tool names")

        table_names = set(self.world.tables)
        for tool in self.tools:
            if tool.binding.table and tool.binding.table not in table_names:
                raise ValueError(
                    f"tool {tool.name!r} binds to table {tool.binding.table!r}, which the "
                    f"synthesized world does not declare (declared: {sorted(table_names)})"
                )
            for target in tool.binding.effects:
                if target.table not in table_names:
                    raise ValueError(
                        f"tool {tool.name!r} has an effect on undeclared table {target.table!r}"
                    )

        for fault in self.faults:
            if fault.tool not in tool_names:
                raise ValueError(
                    f"FaultScript targets tool {fault.tool!r}, which this task does not expose "
                    f"(exposed: {sorted(tool_names)})"
                )

        verifier = self.verifier
        predicates: list[tuple[str, Predicate]] = (
            []
            if verifier is None
            else [
                *(
                    (f"Layer 1 {s.detection_name}", s.fires_when)
                    for s in verifier.layer1_signatures
                ),
                *((f"Layer 2 {a.name}", a.holds_when) for a in verifier.layer2_assertions),
            ]
        )
        for label, predicate in predicates:
            unknown_tools = sorted(predicate.referenced_tools() - tool_names)
            if unknown_tools:
                raise ValueError(
                    f"{label} references tools this task does not expose: {unknown_tools}. "
                    f"A predicate over a missing tool can never fire, which would read as "
                    f"perfect parity while checking nothing."
                )
            unknown_tables = sorted(predicate.referenced_tables() - table_names)
            if unknown_tables:
                raise ValueError(
                    f"{label} references world tables that do not exist: {unknown_tables}"
                )

        for decision_input in self.decision_inputs:
            if decision_input.kind != "world_field":
                continue
            table = table_names and decision_input.table in table_names
            if not table:
                raise ValueError(
                    f"decision input {decision_input.name!r} names table "
                    f"{decision_input.table!r}, which this world does not declare"
                )
            columns = set(self.world.tables[str(decision_input.table)].columns)
            if decision_input.column not in columns:
                raise ValueError(
                    f"decision input {decision_input.name!r} names column "
                    f"{decision_input.table}.{decision_input.column}, which does not exist "
                    f"(columns: {sorted(columns)})"
                )

        for call in self.gold_trajectory:
            tool = call.get("tool")
            if tool not in tool_names:
                raise ValueError(
                    f"TaskPlan.gold_trajectory calls tool {tool!r}, which this task does not "
                    f"expose (exposed: {sorted(tool_names)})"
                )
        return self

    @property
    def tool_surface_grants_file_access(self) -> bool:
        """Whether this task's tools let the solver read or write arbitrary files.

        The compile-time half of "could the solver reach Layer 2's ground truth?". With no
        sandbox between solver and grader -- ``ScoringConfig(mode="isolated")`` being
        unavailable, and the rootless sandbox isolating the network only -- a file tool is
        enough to read the withheld assertions and to write the expected rows into the
        graded world without calling any tool that was supposed to produce them.

        A relational tool surface grants none: there is no file tool, and the Tier 3 guard
        rejects anything off-schema. The *harness* can still grant shell, which the compiler
        cannot see; that half is
        :attr:`~nl2vf.compiler.runtime_support.NL2VFTasksetConfig.harness_grants_shell`.
        """
        return any(
            tool.binding.kind in {ToolBindingKind.READ_FILE, ToolBindingKind.WRITE_FILE}
            for tool in self.tools
        )

    def withheld(self) -> VerifierPlan:
        """The verifier plan, or raise if this is the solver-visible copy."""
        if self.verifier is None:
            raise ValueError(
                f"task {self.task_id!r} was loaded from its solver-visible plan, which "
                f"carries no verifier by design. Read the withheld half from the package's "
                f"verifier/ directory."
            )
        return self.verifier

    def tool(self, name: str) -> ToolContract:
        """Return the compiled tool named ``name``, or raise :class:`KeyError`."""
        for candidate in self.tools:
            if candidate.name == name:
                return candidate
        raise KeyError(f"tool {name!r} is not exposed by task {self.task_id!r}")


class PackagePlan(PlanModel):
    """The manifest of one emitted ``verifiers`` v1 package.

    Written to ``nl2vf_manifest.json`` beside the taskset so that an auditor can read, from
    the artifact alone, which traces it came from, which harness revision it was compiled
    against, how it grades, and exactly which hermeticity properties were not enforced.
    """

    plan_format_version: str = PLAN_FORMAT_VERSION
    schema_version: str = SCHEMA_VERSION

    package_name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]*$")
    module_name: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    taskset_id: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]*$")
    taskset_class: str = Field(min_length=1, pattern=r"^[A-Z][A-Za-z0-9]*$")
    scenario_ids: list[str] = Field(
        default_factory=list,
        description=(
            "The opaque scenario keys of this package's tasks, deduplicated and sorted, so "
            "Gate 6 can join to a `ScenarioBaselineSummary` without loading a plan. Empty "
            "when the corpus has not been re-extracted with scenario ids yet -- which Gate 6 "
            "reports as inert rather than treating as a match, because an absent key and a "
            "key that matches nothing are different claims."
        ),
    )
    incident_title: str = Field(
        default="",
        description=(
            "The incident's human-readable title, kept HERE rather than on the task. The "
            "manifest is grader-side and not solver-visible; `TaskData.description` is "
            "neither, because it rides on `trace.task.data` and Variant B4's answer-blind "
            "judge reads that. The title states the failure mode in prose, and the failure "
            "mode is the graded behaviour -- so it stays on the privileged side and the task "
            "gets a neutral description instead."
        ),
    )
    incident_id: str = Field(min_length=1)
    workload: WorkloadId
    split: SplitName
    grading_profile: GradingProfile
    scoring_mode: Literal["shared", "isolated"]
    source_neatlogs_trace_ids: list[str] = Field(
        min_length=1, description="Every trace receipt this package was compiled from."
    )
    harness_version: int = Field(ge=1)
    harness_spec_digest: str = Field(min_length=1)
    engine_digest: str = Field(
        min_length=1,
        description="SHA-256 over the nl2vf engine modules that interpret this plan.",
    )
    nl2vf_version: str = Field(min_length=1)
    verifiers_commit: str = Field(min_length=1)
    degradations: list[DegradationRecord] = Field(default_factory=list)
    solver_isolation: SolverIsolation = Field(
        description=(
            "The runtime isolation every task in this package requires. In the manifest so "
            "an operator can read what the package demands WITHOUT loading a plan, and so a "
            "package that asks for nothing is visible as such instead of looking like one "
            "that asked and was refused."
        )
    )
    task_count: int = Field(ge=1)
    compile_attempt: int = Field(default=1, ge=1, le=3)
    created_at: str | None = None

    @model_validator(mode="after")
    def _scoring_mode_matches_profile(self) -> PackagePlan:
        if self.scoring_mode != self.grading_profile.scoring_mode:
            raise ValueError(
                f"PackagePlan.scoring_mode={self.scoring_mode!r} contradicts "
                f"grading_profile={self.grading_profile.value!r}, which compiles to "
                f"{self.grading_profile.scoring_mode!r}. These must agree: a manifest that "
                f"claims isolated grading while the task scores in the solver's own box is "
                f"exactly the silent degradation this field exists to prevent."
            )
        if not self.grading_profile.enforces_anti_tampering and not any(
            record.property_name == "layer2_anti_tampering" for record in self.degradations
        ):
            raise ValueError(
                "a package graded under the shared-workspace profile must carry the "
                "'layer2_anti_tampering' DegradationRecord; see GradingProfile"
            )
        return self


class UncompilableReason(enum.StrEnum):
    """Why an incident could not be compiled into a cheat-proof task.

    These map onto the categories in ``research_log/uncompilable_taxonomy.md``. Classifying
    an incident here is a **successful** outcome (SPEC.md §7 rule 4); the failure mode this
    enum exists to prevent is a task that compiles by quietly checking less.
    """

    NON_REPRODUCIBLE_WORLD = "non-reproducible-world"
    UNOBSERVABLE_GROUND_TRUTH = "unobservable-ground-truth"
    DETECTION_NOT_TRANSLATABLE = "detection-production-disagreement"
    JUDGE_UNCALIBRATABLE = "judge-uncalibratable"
    SATURATED_OR_IMPOSSIBLE = "saturated-or-impossible"


class CompileStatus(enum.StrEnum):
    COMPILED = "compiled"
    UNCOMPILABLE = "uncompilable"


class CompileOutcome(PlanModel):
    """What one ``compile(incident, attempt, prior_gate_reports)`` call produced.

    The repair interface Agent 4's gauntlet drives (SPEC.md §5.E, ``max_attempts = 3``).
    Either a package was emitted, or the incident is classified with a written reason --
    there is no third state in which something partially compiled is returned as success.
    """

    status: CompileStatus
    incident_id: str = Field(min_length=1)
    attempt: int = Field(ge=1, le=3)
    package: PackagePlan | None = None
    package_dir: str | None = None
    task_specs: list[dict[str, JsonValue]] = Field(
        default_factory=list, description="Emitted nl2vf.contracts.TaskSpec rows, as JSON."
    )
    uncompilable_reason: UncompilableReason | None = None
    detail: str = Field(min_length=1, description="Human-readable account of what happened.")
    repairs_applied: list[str] = Field(default_factory=list)
    degradations: list[DegradationRecord] = Field(default_factory=list)
    blocked_contract_fields: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Contract fields the compiler deliberately left empty, and why. Surfaced so an "
            "empty field is never mistaken for 'nothing to record'."
        ),
    )

    @model_validator(mode="after")
    def _status_matches_payload(self) -> CompileOutcome:
        if self.status is CompileStatus.COMPILED:
            if self.package is None or self.package_dir is None:
                raise ValueError(
                    "CompileOutcome(status='compiled') must carry both `package` and "
                    "`package_dir`; a compile that emitted nothing did not succeed"
                )
            if self.uncompilable_reason is not None:
                raise ValueError(
                    "CompileOutcome(status='compiled') must not carry an uncompilable_reason"
                )
            return self
        if self.uncompilable_reason is None:
            raise ValueError(
                "CompileOutcome(status='uncompilable') must name an UncompilableReason so the "
                "incident can be categorized in research_log/uncompilable_taxonomy.md "
                "(SPEC.md §5 Subsystem E)"
            )
        if self.package is not None:
            raise ValueError(
                "CompileOutcome(status='uncompilable') must not carry a package: emitting a "
                "task for an incident that cannot be graded cheat-proof is the catastrophic "
                "outcome SPEC.md §7 rule 4 forbids"
            )
        return self
