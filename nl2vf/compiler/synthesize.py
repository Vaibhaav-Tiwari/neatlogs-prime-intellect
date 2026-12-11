"""Synthesis: an :class:`~nl2vf.contracts.IncidentBundle` becomes compiled task plans.

This is where a production incident turns into a hermetic task. The inputs are a Neatlogs
incident bundle (its failing traces, its matched passing controls, its Detections) and the
shared ``harness_spec.yaml``; the output is one :class:`~nl2vf.compiler.plan.TaskPlan` per
trace -- failing traces become incidents to fix, controls become regressions to avoid.

Three parts of this module are the ones that decide whether a compiled task is science or
theatre:

**World extraction reads both sides.** :func:`extract_world` seeds the SQLite world from the
failing trace *and* from every paired passing control. Seeding only from the failing
trajectory would reproduce exactly the lookups that trajectory made, so the first
off-trajectory query would hit an empty table -- "exact-lookup mock collapse", the thing
§5.C Tier 2 exists to defeat. Rows that only a control observed are what give a
different-but-valid path something real to find.

**The failure frontier is read, not invented.** :func:`extract_faults` builds Tier 1 scripts
from the errors actually recorded on the failing trace's spans. If a trace records no fault,
no fault is fabricated: a synthesized failure would make the task a test of our imagination.

**A Detection that cannot be translated makes the incident uncompilable.** The compiler does
not fall back to "check less". :func:`translate_detections` raises
:class:`UntranslatableDetection`, and :mod:`nl2vf.compiler.pipeline` turns that into a
taxonomy entry (SPEC.md §7 rule 4).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf.compiler.guard import guard_bundle, guard_traces
from nl2vf.compiler.plan import (
    AntiHackSignature,
    DecisionInput,
    FaultScript,
    FaultStep,
    Layer1Signature,
    Layer2Assertion,
    Layer3Question,
    Predicate,
    SolverIsolation,
    TableSpec,
    TaskPlan,
    ToolBinding,
    ToolBindingKind,
    ToolContract,
    UncompilableReason,
    VerifierPlan,
    WorldSpec,
)
from nl2vf.compiler.schema_guard import assert_schema_supported
from nl2vf.contracts import (
    DetectionRule,
    DetectionRuleType,
    ForensicTrace,
    HarnessSpec,
    HoldoutLock,
    IncidentBundle,
    SpanKind,
    SpanNode,
    SplitName,
    TraceOutcome,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.rewards.span_roles import (
    MODEL_OUTPUT_KINDS,
    OBSERVABLE_CALL_KINDS,
    RETRIEVAL_KINDS,
)

__all__ = [
    "IncidentRecipe",
    "SynthesisError",
    "UntranslatableDetection",
    "extract_faults",
    "extract_world",
    "harness_digest",
    "synthesize_tasks",
    "tool_contracts",
]


class SynthesisError(RuntimeError):
    """A bundle cannot be turned into a compiled task. Carries the taxonomy category."""

    def __init__(self, reason: UncompilableReason, detail: str) -> None:
        self.reason = reason
        self.detail = detail
        super().__init__(f"[{reason.value}] {detail}")


class UntranslatableDetection(SynthesisError):
    """A Detection has no deterministic translation and no supplied approximation.

    Raised rather than skipped. A Detection that is quietly dropped produces a Layer 1
    signature set that never fires, which reads as *perfect* production parity in Gate 2A
    while checking nothing at all -- the most expensive kind of silent pass.
    """

    def __init__(self, detection: DetectionRule) -> None:
        super().__init__(
            UncompilableReason.DETECTION_NOT_TRANSLATABLE,
            (
                f"Detection {detection.name!r} (id {detection.detection_id}, type "
                f"{detection.rule_type.value}) has no deterministic translation. PREFLIGHT "
                f"§9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and "
                f"preview_detection supports only regex and conditional, so parity needs "
                f"either an LLM call (not $0) or a hand-written deterministic approximation "
                f"whose agreement with production Gate 2A then measures. Supply one via "
                f"IncidentRecipe.detection_approximations, or classify this incident as "
                f"uncompilable. It is NOT dropped: a signature that never fires would read "
                f"as perfect Detection parity."
            ),
        )
        self.detection = detection


class IncidentRecipe:
    """The hand-supplied part of compiling one incident.

    Everything in a compiled task that cannot be derived from trace evidence alone lives
    here, in one reviewable object, rather than being spread through the compiler as special
    cases. That boundary is deliberate: it makes the difference between "the compiler
    inferred this from production" and "a human asserted this" legible to an auditor.

    Args:
        tool_bindings: how each declared tool reads or mutates the world. Inferred by
            :func:`infer_bindings` where the trace evidence is unambiguous; supplied here
            otherwise.
        tables: the world's schema. Column types and primary keys are structural facts
            about the production system, not something a trace payload reveals reliably.
        layer2_assertions: the withheld post-episode assertions for the incident tasks.
        control_assertions_by_trace: per-control assertions, keyed by control trace id.
            Controls are not interchangeable -- one may be a refund that should succeed and
            another an escalation that must not become a refund -- so each gets the
            assertions its own recorded outcome implies.
        layer3_questions: atomic judge questions, if the incident genuinely needs any.
        detection_approximations: deterministic stand-ins for non-translatable Detections,
            keyed by detection id, each with the rationale Gate 2A will measure against.
        gold_trajectory: the ordered tool calls that genuinely fix the incident.
        control_gold_by_trace: ``(trajectory, final reply)`` per control trace id. Controls
            need a gold too: Gate 1 requires gold = 1.0 on *every* task, and a control with
            no gold is reported ``unchecked`` -- which quietly removes the half of the
            taskset that measures over-refusal.
        anti_hack_signatures: incident-specific reward-hacking patterns.
        decision_inputs: the values the workload's decision rules need in order to choose
            the correct action. Proved observable at compile time -- see
            :class:`~nl2vf.compiler.plan.DecisionInput`.
        follow_ups: observed multi-turn follow-ups, for the ``user-sim`` environment.
        clock_iso: the world's frozen clock. Defaults to the failing trace's start time,
            which is the only choice that makes a recorded policy window reproduce.
        guardrail_package: the workload package whose deterministic implementations evaluate
            the declared ``pre_tool_validators`` -- invariant 1's third shared surface, whose
            ``condition`` fields are prose nothing can parse. Delegated to rather than
            reimplemented: the workload's registry already owns those semantics and already
            refuses to start on a validator it cannot evaluate, and a second implementation
            would be the translation layer invariant 1 forbids. Required when the harness
            declares validators or a retry policy.
        response_conditionality: the workload's own published map of which response fields
            are conditional and how -- ``CONDITIONAL_RETURN_FIELDS`` on the ops workload.
            Consumed rather than re-derived, because deciding for myself which fields are
            optional would be a guard that *guesses*, and a guard that guesses which fields
            are optional is worse than one that checks types only: it is confidently wrong in
            whichever direction it guessed. A callable so the workload import stays lazy, and
            defaulting to empty, which means "no classification to check against" -- visible
            as unchecked rather than mistaken for checked.
        system_prompt_renderer: how the workload turns a :class:`HarnessSpec` into the
            system text the model actually receives. **Supply the production workload's own
            renderer.** Defaulting to a bare ``spec.system_prompt`` is what caused a real
            invariant-1 divergence: the ops workload appends a rendered "# Worked examples"
            section built from ``spec.exemplars``, so a bare system prompt gave the compiled
            solver 1741 characters where production gives it 6181 -- omitting the few-shot
            exemplars that invariant 1 names as a shared surface and that Variant B3
            co-evolves. The compiled Baseline A was therefore WEAKER than production's, which
            inflates B3's apparent headroom, and B3's exemplar mutations would have had no
            effect on the compiled holdout at all. It is a per-workload callable rather than
            something this module computes, because rendering is the workload's behaviour and
            a second implementation of it would diverge.
    """

    def __init__(
        self,
        *,
        tables: dict[str, TableSpec],
        tool_bindings: dict[str, ToolBinding],
        layer2_assertions: Sequence[Layer2Assertion] = (),
        control_assertions_by_trace: dict[str, Sequence[Layer2Assertion]] | None = None,
        layer3_questions: Sequence[Layer3Question] = (),
        detection_approximations: dict[str, tuple[Predicate, str]] | None = None,
        gold_trajectory: Sequence[dict[str, Any]] = (),
        gold_final_reply: str | None = None,
        control_gold_by_trace: dict[str, tuple[Sequence[dict[str, Any]], str]] | None = None,
        anti_hack_signatures: Sequence[AntiHackSignature] = (),
        decision_inputs: Sequence[DecisionInput] = (),
        follow_ups: Sequence[str] = (),
        clock_iso: str | None = None,
        system_prompt_renderer: Callable[[HarnessSpec], str] | None = None,
        response_conditionality: Callable[[], dict[str, dict[str, str]]] | None = None,
        guardrail_package: str | None = None,
        control_prompt_suffix: str = "",
    ) -> None:
        self.tables = dict(tables)
        self.tool_bindings = dict(tool_bindings)
        self.layer2_assertions = list(layer2_assertions)
        self.control_assertions_by_trace = {
            trace_id: list(assertions)
            for trace_id, assertions in (control_assertions_by_trace or {}).items()
        }
        self.layer3_questions = list(layer3_questions)
        self.detection_approximations = dict(detection_approximations or {})
        self.gold_trajectory = [dict(step) for step in gold_trajectory]
        self.gold_final_reply = gold_final_reply
        self.control_gold_by_trace = {
            trace_id: ([dict(step) for step in steps], reply)
            for trace_id, (steps, reply) in (control_gold_by_trace or {}).items()
        }
        self.anti_hack_signatures = list(anti_hack_signatures)
        self.decision_inputs = list(decision_inputs)
        self.follow_ups = list(follow_ups)
        self.clock_iso = clock_iso
        self.system_prompt_renderer = system_prompt_renderer
        self._response_conditionality = response_conditionality
        self.guardrail_package = guardrail_package
        self.control_prompt_suffix = control_prompt_suffix

    def conditional_return_fields(self) -> dict[str, dict[str, str]]:
        """The workload's published conditionality classification, or empty if none."""
        if self._response_conditionality is None:
            return {}
        return self._response_conditionality()


# --------------------------------------------------------------------------------------
# Harness surface (invariant 1)
# --------------------------------------------------------------------------------------


SOLVER_ENV_ALLOWLIST: tuple[str, ...] = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")
"""The only environment variables a compiled task's solver may inherit.

Five process essentials and nothing else. The runtime's default is to pass the whole parent
environment through, which on this project means handing a shell-capable solver the Neatlogs
credential via ``/proc/self/environ`` -- and the run would look correctly isolated.

Transport configuration the harness itself needs (an inference base URL, an MCP endpoint) is
the runtime's to add to its own child, not the task's to request: the task does not know what
transport it will be run over, and a task that pre-declared one would be asserting a fact
about an environment it has never seen. Credentials are never added by either -- the
:class:`~nl2vf.compiler.plan.SolverIsolation` validator refuses a credential-shaped name
outright rather than trusting whoever writes the list next.
"""

SOLVER_ISOLATION = SolverIsolation(
    isolate_filesystem=True,
    isolate_pids=True,
    env_allowlist=SOLVER_ENV_ALLOWLIST,
    # Empty on purpose. The solver reaches the world ONLY through MCP tools -- the SQLite
    # database and the workspace files are served by the tool server, which runs host-side --
    # so it needs no host path of its own, and every path added here would be one a
    # shell-capable solver could read. This is also what keeps the withheld Layer 2 material
    # unreachable: with no task_view entries, no entry can be an ancestor of `verifier/`.
    task_view=(),
)
"""The isolation every compiled task requests. One place, so it cannot drift per task."""


def harness_digest(spec: HarnessSpec) -> str:
    """SHA-256 over the harness revision a task was compiled against.

    Pins *which* ``harness_spec.yaml`` a compiled task embeds, so a harness mutated by
    Variant B2 or B3 without recompiling is detectable instead of silently divergent
    (invariant 1).
    """
    payload = spec.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def tool_contracts(spec: HarnessSpec, bindings: dict[str, ToolBinding]) -> list[ToolContract]:
    """Build the compiled tool surface from the shared harness artifact.

    The name, description, ``returns`` text and JSON Schema are copied **verbatim** from
    ``harness_spec.yaml``: invariant 1 means the production agent and the compiled harness
    consume one artifact with zero manual translation, and a paraphrased description or a
    loosened schema is a translation.

    Raises:
        SynthesisError: if a declared tool has no world binding, or if its schema uses a
            keyword the Tier 3 boundary guard cannot enforce. Both fail closed: a tool with
            no binding would have no behaviour, and an unenforceable schema keyword would
            make the compiled task accept arguments production rejects.
    """
    missing = sorted({tool.name for tool in spec.tools} - set(bindings))
    if missing:
        raise SynthesisError(
            UncompilableReason.NON_REPRODUCIBLE_WORLD,
            f"harness_spec.yaml declares tool(s) {missing} with no world binding. A compiled "
            f"task that exposed a tool with no behaviour would let the agent call it and get "
            f"nothing, which is neither the production behaviour nor an honest refusal. "
            f"Supply a ToolBinding, or remove the tool from the harness.",
        )

    contracts: list[ToolContract] = []
    for tool in spec.tools:
        schema = json.loads(json.dumps(tool.json_schema))
        try:
            assert_schema_supported(tool.name, schema)
        except Exception as exc:  # UnsupportedSchemaError
            raise SynthesisError(
                UncompilableReason.NON_REPRODUCIBLE_WORLD, str(exc)
            ) from exc
        binding = bindings[tool.name]
        contracts.append(
            ToolContract(
                name=tool.name,
                description=tool.description,
                json_schema=schema,
                returns=tool.returns,
                binding=binding,
                mutating=binding.kind
                in {
                    ToolBindingKind.INSERT,
                    ToolBindingKind.APPEND_LOG,
                    ToolBindingKind.WRITE_FILE,
                },
            )
        )
    return contracts


# --------------------------------------------------------------------------------------
# Tier 2: world extraction from both sides of the pairing
# --------------------------------------------------------------------------------------


def extract_world(
    bundle: IncidentBundle,
    *,
    tables: dict[str, TableSpec],
    contracts: Sequence[ToolContract],
    holdout_lock: HoldoutLock | None = None,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> WorldSpec:
    """Seed a world from the entities observed across *all* of the bundle's traces.

    Walks every failing trace and every paired passing control, pulls the recorded tool
    inputs and outputs, and inserts whatever rows they imply into the declared tables. Rows
    are deduplicated by primary key, with the first observation winning, so a control that
    saw the same order as the failing trace does not duplicate it.

    Reading the controls is the point. A world seeded only from the failing trajectory
    answers exactly the queries that trajectory made; an agent that reads the policy *before*
    the order, or searches tickets the original never searched, would find nothing and be
    graded as having failed at a task that was in fact unanswerable.

    **Mutating tools never seed.** A world seed is the state that existed *before* the
    episode, and a passing control's recorded ``issue_refund`` response describes state that
    control *created*. Seeding from it would start the compiled task with the fix already
    applied: ``vf-validate --only-noop`` would report the untouched task as already passing,
    Gate 1 would fail, and if the assertion set were ever weaker the task would silently
    grade an agent that did nothing as a success. This is the single most dangerous thing
    world extraction could get wrong, so it is excluded structurally rather than by
    convention -- the contract's own ``mutating`` flag decides.
    """
    # Invariant 2, before a single payload is read. This is a public entrypoint, so it
    # carries its own check rather than trusting its caller to have made one.
    guard_bundle(
        bundle,
        context="nl2vf.compiler.synthesize.extract_world",
        lock=holdout_lock,
        lock_path=holdout_lock_path,
    )
    seeded: dict[str, dict[tuple[Any, ...], dict[str, Any]]] = {name: {} for name in tables}
    by_table: dict[str, list[ToolContract]] = {}
    for contract in contracts:
        # See the docstring: a mutating tool's recorded response is state the trajectory
        # produced, not state that pre-existed it.
        if contract.binding.table and not contract.mutating:
            by_table.setdefault(contract.binding.table, []).append(contract)

    for trace in (*bundle.failing_traces, *bundle.control_traces):
        for span in trace.root_span.walk():
            if span.kind not in OBSERVABLE_CALL_KINDS:
                continue
            for table_name, spec in tables.items():
                for row in _rows_from_span(span, table_name, spec, by_table.get(table_name, [])):
                    key = tuple(row.get(column) for column in spec.primary_key)
                    if any(part is None for part in key):
                        continue
                    _merge_row(seeded[table_name], key, row)

    return WorldSpec(
        tables={
            name: spec.model_copy(update={"rows": list(seeded[name].values())})
            for name, spec in tables.items()
        },
        files={},
    )


def _merge_row(
    seeded: dict[tuple[Any, ...], dict[str, Any]],
    key: tuple[Any, ...],
    observed: dict[str, Any],
) -> None:
    """Merge one observation into the seeded row for ``key``, **field by field**.

    This is not a detail. The previous version used ``setdefault``, which is first-wins *per
    row*, and failing traces are iterated first -- so an incident whose ``get_order`` errored
    seeded ``{order_id: "ORD-100482"}`` and then *discarded* the paired passing control that
    carried the order's ``total_cents``, ``order_type`` and ``region``. The compiled task's
    withheld assertion then required an amount that was **unreachable from the world**: it
    was solvable only by knowing the gold literal, or by reading the withheld assertions off
    disk. A task like that measures memorization or filesystem access, not repair, and every
    optimizer arm run against it would produce numbers that look like learning and mean
    nothing.

    Field-level merge is also the reason SPEC.md §5.C says to extract from both sides. A
    failing trace frequently records only the *arguments* of the call that failed; the fields
    come from the healthy control that completed the same read.

    Precedence is **first non-null wins**, with failing traces visited first, so where the
    incident trace did observe a value it keeps it (that value is the state at incident
    time), and controls fill the gaps rather than overwriting them.
    """
    row = seeded.setdefault(key, {})
    for column, value in observed.items():
        if value is None:
            continue
        if row.get(column) is None:
            row[column] = value


def _rows_from_span(
    span: SpanNode,
    table: str,
    spec: TableSpec,
    contracts: Sequence[ToolContract],
) -> list[dict[str, Any]]:
    """Rows a single span's recorded payloads imply for one table.

    Only spans whose tool is bound to this table contribute, so an ``orders`` payload never
    seeds ``policies``. Values are filtered to the table's declared columns, so an extra
    field in a recorded payload is ignored rather than failing the seed -- a production
    response gaining a field must not make an old incident uncompilable.
    """
    if not any(contract.name == span.name for contract in contracts):
        return []
    rows: list[dict[str, Any]] = []
    for candidate in _candidate_records(span):
        row = {key: value for key, value in candidate.items() if key in spec.columns}
        if row and all(row.get(column) is not None for column in spec.primary_key):
            rows.append(row)
    return rows


def _candidate_records(span: SpanNode) -> list[dict[str, Any]]:
    """Every dict in a span's recorded payloads that could be a row.

    Looks at the outputs (the service's answer), the inputs merged with the outputs (so a
    key present only in the request still lands), and one level of nested lists (a
    ``results``/``hits`` array of records).
    """
    records: list[dict[str, Any]] = []
    outputs = dict(span.outputs)
    merged = {**dict(span.inputs), **outputs}
    for candidate in (outputs, merged):
        if candidate:
            records.append(candidate)
    for value in outputs.values():
        if isinstance(value, list):
            records.extend(item for item in value if isinstance(item, dict))
    return records


# --------------------------------------------------------------------------------------
# Tier 1: the recorded failure frontier
# --------------------------------------------------------------------------------------


def extract_faults(
    trace: ForensicTrace,
    *,
    holdout_lock: HoldoutLock | None = None,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> list[FaultScript]:
    """Build Tier 1 fault scripts from the errors this trace actually recorded.

    One script per erroring ``(tool, arguments)`` call site, narrowed to the arguments the
    fault was observed on so a second order in the same task is not also rate limited. Each
    script replays the recorded fault on attempt 1 and succeeds from attempt 2, which is
    what makes the *recovery* reachable -- the retry production never made.

    An empty retrieval is also a fault, recorded without an error object: a RETRIEVER span
    whose output arrays are all empty is the "partial/empty retrieval" case §5.C Tier 1
    names, and it is the specific failure the harness's own system prompt warns about.

    Returns an empty list when the trace recorded no fault. Nothing is fabricated: a
    synthesized failure would make the compiled task a test of our imagination rather than a
    replay of production.
    """
    guard_traces(
        [trace],
        context="nl2vf.compiler.synthesize.extract_faults",
        lock=holdout_lock,
        lock_path=holdout_lock_path,
    )
    scripts: list[FaultScript] = []
    for span in trace.root_span.walk():
        if span.kind not in OBSERVABLE_CALL_KINDS:
            continue
        step = _fault_step_for(span)
        if step is None:
            continue
        scripts.append(
            FaultScript(
                tool=span.name,
                match={
                    key: value
                    for key, value in span.inputs.items()
                    if isinstance(value, str | int | float | bool)
                },
                steps=[step],
                then=FaultStep(kind="ok"),
                source_neatlogs_trace_id=trace.trace_id,
            )
        )
    # Narrow matches first, so a script for one specific order wins over a catch-all.
    scripts.sort(key=lambda script: -len(script.match))
    return scripts


def _fault_step_for(span: SpanNode) -> FaultStep | None:
    if span.error is not None:
        status = span.error.http_status
        if status is not None:
            return FaultStep(
                kind="http_error",
                http_status=status,
                error_type=span.error.type,
                message=span.error.message,
                retry_after_ms=400 if status == 429 else None,
                latency_ms=span.latency_ms,
            )
        if "timeout" in span.error.type.lower() or "timeout" in span.error.message.lower():
            return FaultStep(
                kind="timeout",
                error_type=span.error.type,
                message=span.error.message,
                retry_after_ms=400,
                latency_ms=span.latency_ms,
            )
        return FaultStep(
            kind="http_error",
            http_status=500,
            error_type=span.error.type,
            message=span.error.message,
            latency_ms=span.latency_ms,
        )
    if span.kind in RETRIEVAL_KINDS and _all_arrays_empty(span.outputs):
        return FaultStep(kind="empty_result", latency_ms=span.latency_ms)
    return None


def _all_arrays_empty(outputs: dict[str, Any]) -> bool:
    arrays = [value for value in outputs.values() if isinstance(value, list)]
    return bool(arrays) and all(not value for value in arrays)


# --------------------------------------------------------------------------------------
# Layer 1: Detection translation
# --------------------------------------------------------------------------------------


def translate_detections(
    detections: Iterable[DetectionRule],
    *,
    approximations: dict[str, tuple[Predicate, str]],
    tool_names: set[str],
) -> list[Layer1Signature]:
    """Translate each Detection into a deterministic Layer 1 signature.

    * ``regex`` -- the expression becomes a pattern over the assistant's text, scoped to the
      Detection's declared ``target_span_kinds`` where it names tool spans.
    * ``conditional`` -- the expression is parsed as a JSON predicate, which is what
      ``nl2vf extract`` is expected to emit for a conditional rule. It is **not** ``eval``'d:
      a Detection body is untrusted input, and an expression language that can run arbitrary
      Python in the grader is an injection surface as well as being unauditable.
    * ``schema`` -- fires when the Tier 3 boundary guard rejected a call.
    * ``judge`` -- has no free exact translation; uses the supplied approximation, or raises
      :class:`UntranslatableDetection`.

    Raises:
        UntranslatableDetection: for a ``judge`` Detection with no supplied approximation.
        SynthesisError: for a malformed expression, or a predicate naming an unknown tool.
    """
    signatures: list[Layer1Signature] = []
    for detection in detections:
        predicate, approximation, rationale = _predicate_for(detection, approximations)
        unknown = sorted(predicate.referenced_tools() - tool_names)
        if unknown:
            raise SynthesisError(
                UncompilableReason.DETECTION_NOT_TRANSLATABLE,
                f"the translation of Detection {detection.name!r} references tool(s) "
                f"{unknown}, which this incident's harness does not declare. A predicate "
                f"over a tool that cannot be called never fires, which would read as "
                f"perfect Detection parity.",
            )
        signatures.append(
            Layer1Signature(
                detection_id=detection.detection_id,
                detection_name=detection.name,
                rule_type=detection.rule_type.value,
                fires_when=predicate,
                approximation=approximation,
                approximation_rationale=rationale,
            )
        )
    return signatures


def _predicate_for(
    detection: DetectionRule,
    approximations: dict[str, tuple[Predicate, str]],
) -> tuple[Predicate, bool, str | None]:
    supplied = approximations.get(detection.detection_id)

    if detection.rule_type is DetectionRuleType.REGEX:
        if supplied is not None:
            return supplied[0], True, supplied[1]
        _validate_regex(detection)
        scope = (
            "any_assistant_text_matches"
            if SpanKind.LLM in detection.target_span_kinds or not detection.target_span_kinds
            else "final_text_matches"
        )
        return Predicate(op=scope, pattern=detection.expression), False, None  # type: ignore[arg-type]

    if detection.rule_type is DetectionRuleType.CONDITIONAL:
        if supplied is not None:
            return supplied[0], True, supplied[1]
        return _parse_conditional(detection), False, None

    if detection.rule_type is DetectionRuleType.SCHEMA:
        if supplied is not None:
            return supplied[0], True, supplied[1]
        # A `schema` Detection names the tool it guards; it fires when the Tier 3 boundary
        # guard refused that tool's arguments, which is exactly what production's own
        # validator would have done.
        return (
            Predicate(
                op="tool_result_matches",
                tool=detection.expression,
                pattern=r"\"code\":\s*\"invalid_arguments\"",
            ),
            False,
            None,
        )

    if supplied is None:
        raise UntranslatableDetection(detection)
    return supplied[0], True, supplied[1]


def _validate_regex(detection: DetectionRule) -> None:
    try:
        re.compile(detection.expression)
    except re.error as exc:
        raise SynthesisError(
            UncompilableReason.DETECTION_NOT_TRANSLATABLE,
            f"Detection {detection.name!r} is type 'regex' but its expression is not a valid "
            f"regular expression ({exc}): {detection.expression!r}",
        ) from exc


def _parse_conditional(detection: DetectionRule) -> Predicate:
    try:
        body = json.loads(detection.expression)
    except (TypeError, ValueError) as exc:
        raise SynthesisError(
            UncompilableReason.DETECTION_NOT_TRANSLATABLE,
            f"Detection {detection.name!r} is type 'conditional', so its expression must be a "
            f"JSON predicate in nl2vf's closed operator vocabulary (see "
            f"nl2vf.compiler.plan.Predicate). It is deliberately not evaluated as a Python "
            f"expression: a Detection body is untrusted input, and eval() in the grader "
            f"would be both an injection surface and unauditable. Parse failure: {exc}",
        ) from exc
    try:
        return Predicate.model_validate(body)
    except Exception as exc:
        raise SynthesisError(
            UncompilableReason.DETECTION_NOT_TRANSLATABLE,
            f"Detection {detection.name!r}'s conditional expression is not a valid nl2vf "
            f"predicate: {exc}",
        ) from exc


# --------------------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------------------


def synthesize_tasks(
    bundle: IncidentBundle,
    *,
    harness: HarnessSpec,
    recipe: IncidentRecipe,
    split: SplitName,
    attempt: int = 1,
    repair_notes: Sequence[str] = (),
    holdout_lock: HoldoutLock | None = None,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> list[TaskPlan]:
    """Compile one incident bundle into task plans -- one per trace.

    Failing traces become incidents to fix (``expected_outcome='failing'``) and controls
    become healthy traffic to retain (``expected_outcome='passing'``). Both are compiled,
    because a taskset that only contained incidents would reward an agent for refusing
    everything -- which is exactly the over-refusal loophole Gate 3's fifth adversary and the
    §6 control-retention metric exist to close.

    Raises:
        SynthesisError: with a taxonomy category, if the bundle cannot be compiled.
    """
    # Invariant 2, first and unconditionally. This function is public and exported, so a
    # caller reaching for it directly must not be able to bypass the firewall -- which is
    # exactly how a holdout id was compiled with no lock present before this check existed.
    guard_bundle(
        bundle,
        context=(
            f"nl2vf.compiler.synthesize.synthesize_tasks"
            f"(incident={bundle.incident_id}, attempt={attempt})"
        ),
        lock=holdout_lock,
        lock_path=holdout_lock_path,
    )
    contracts = tool_contracts(harness, recipe.tool_bindings)
    tool_names = {contract.name for contract in contracts}
    signatures = translate_detections(
        bundle.detections,
        approximations=recipe.detection_approximations,
        tool_names=tool_names,
    )
    render_system = recipe.system_prompt_renderer
    system_prompt = render_system(harness) if render_system else harness.system_prompt
    digest = harness_digest(harness)
    # Pin the clock first, and check it against the traces, before anything is built from
    # it. A hermetic world may not read wall time, and a world whose clock contradicts the
    # recorded evaluation instant reproduces a decision production never faced.
    clock = recipe.clock_iso or _default_clock(bundle)
    _assert_pinned_clock_matches_the_traces(bundle, clock)

    world = extract_world(
        bundle,
        tables=recipe.tables,
        contracts=contracts,
        holdout_lock=holdout_lock,
        holdout_lock_path=holdout_lock_path,
    )

    if not world.tables or not any(spec.rows for spec in world.tables.values()):
        raise SynthesisError(
            UncompilableReason.NON_REPRODUCIBLE_WORLD,
            f"incident {bundle.incident_id} yielded an empty world: no recorded tool "
            f"payload across {len(bundle.failing_traces)} failing and "
            f"{len(bundle.control_traces)} control trace(s) produced a row for any declared "
            f"table. A task whose world is empty grades every query as 'not found', so an "
            f"agent cannot distinguish a real absence from a broken fixture.",
        )

    plans: list[TaskPlan] = []
    for trace in (*bundle.failing_traces, *bundle.control_traces):
        failing = trace.outcome is TraceOutcome.FAILING
        if failing:
            assertions = list(recipe.layer2_assertions)
            gold_steps = list(recipe.gold_trajectory)
            gold_reply = recipe.gold_final_reply
        else:
            if trace.trace_id not in recipe.control_assertions_by_trace:
                raise SynthesisError(
                    UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
                    f"control trace {trace.trace_id} has no withheld assertions. A control "
                    f"task with no Layer 2 assertions measures nothing: it would score 1.0 "
                    f"for any behaviour, including refusing the request, which is precisely "
                    f"the over-refusal loophole controls exist to close.",
                )
            assertions = list(recipe.control_assertions_by_trace[trace.trace_id])
            gold_steps, gold_reply = recipe.control_gold_by_trace.get(
                trace.trace_id, ([], None)
            )
        plans.append(
            TaskPlan(
                task_id=_task_id(bundle.incident_id, trace),
                incident_id=bundle.incident_id,
                source_neatlogs_trace_id=trace.trace_id,
                paired_control_trace_ids=[t.trace_id for t in bundle.control_traces],
                split=split,
                workload=bundle.workload,
                expected_outcome=trace.outcome,
                name=(
                    f"{bundle.incident_id}-{'incident' if failing else 'control'}"
                    f"-{trace.trace_id}"
                ),
                # NEUTRAL on purpose. This reaches `IncidentTaskData.description`, and
                # `TaskData` rides on `trace.task.data` -- which is what Variant B4's
                # ANSWER-BLIND judge reads. It used to carry the incident title
                # ("Incident to remediate: Transient HTTP 429 on get_order misreported as a
                # missing order"), which states the failure mode in prose, and the failure
                # mode is the graded behaviour. An answer-blind judge told the answer is not
                # answer-blind, and B4's selector is built on it.
                #
                # The model was never shown this field, which is exactly why it survived: the
                # model-facing byte-identity guard cannot see it, and the `extra="forbid"`
                # boundary cannot either, because the leak is in the VALUE of a legitimate
                # field rather than in an added key.
                #
                # The human-readable title is not lost -- it moves to the manifest, which is
                # grader-side and not solver-visible. See PackagePlan.incident_title.
                description=(
                    f"nl2vf compiled task {_task_id(bundle.incident_id, trace)} "
                    f"({'incident' if failing else 'paired control'}, {split.value} split)"
                ),
                prompt=_prompt_for(
                    trace,
                    bundle,
                    suffix="" if failing else recipe.control_prompt_suffix,
                ),
                follow_ups=list(recipe.follow_ups) if failing else [],
                harness_version=harness.version,
                harness_spec_digest=digest,
                system_prompt=system_prompt,
                # Invariant 1's two ENFORCED surfaces, carried verbatim from the same
                # artifact as the shown ones. They reached the compiled task not at all
                # until an audit found it, and no test was red because every invariant-1
                # assertion compared what the model is SHOWN. See nl2vf.compiler.guardrails.
                # All three runtime isolation controls, stated explicitly on every task.
                # They default to the UNSAFE value in the runtime, so a task that omitted
                # them would run fully unisolated while being indistinguishable from one
                # that asked for isolation. SolverIsolation has no defaults for exactly that
                # reason; this is the single place the values are chosen.
                solver_isolation=SOLVER_ISOLATION,
                # Carried straight off the trace. The extractor is the only component that
                # knows the episode-to-scenario mapping, so this compiler propagates the key
                # it was given and never computes one.
                scenario_id=trace.scenario_id,
                pre_tool_validators=list(harness.pre_tool_validators),
                retry_policy=harness.retry_policy,
                guardrail_package=recipe.guardrail_package,
                world=world,
                faults=(
                    extract_faults(
                        trace,
                        holdout_lock=holdout_lock,
                        holdout_lock_path=holdout_lock_path,
                    )
                    if failing
                    else []
                ),
                tools=contracts,
                decision_inputs=list(recipe.decision_inputs),
                verifier=VerifierPlan(
                    layer1_signatures=signatures,
                    layer2_assertions=assertions,
                    layer3_questions=list(recipe.layer3_questions),
                    anti_hack_signatures=list(recipe.anti_hack_signatures),
                    expected_world=None,
                ),
                gold_trajectory=list(gold_steps),
                gold_final_reply=gold_reply,
                clock_iso=clock,
                compile_attempt=attempt,
                repair_notes=list(repair_notes),
            )
        )

    _assert_worlds_are_sufficient(plans)
    _assert_response_surfaces_match_production(plans, recipe)
    return plans


def _assert_response_surfaces_match_production(
    plans: Sequence[TaskPlan], recipe: IncidentRecipe
) -> None:
    """Refuse to emit a task whose tools return a different payload shape than production's.

    The complement to :func:`_assert_worlds_are_sufficient`, and the two look alike only from
    a distance. Sufficiency is closed over the compiler's own declarations: it proves the
    values *this recipe named* are reachable. This is open: the reference set is
    **production's**, so a field nobody thought to declare is still a failure. That difference
    is why three fields of ``get_order`` were missing while every gate stayed green --
    including a decision input the task's own reward rules are stated in terms of.

    See :mod:`nl2vf.compiler.response_parity`.

    Raises:
        SynthesisError: with
            :attr:`~nl2vf.compiler.plan.UncompilableReason.UNOBSERVABLE_GROUND_TRUTH` when a
            payload shape diverges, or when a declared surface disagrees with the workload's
            own published conditionality classification.
    """
    from nl2vf.compiler.response_parity import (
        check_response_parity,
        classification_disagreements,
    )

    published = recipe.conditional_return_fields()
    problems: list[str] = []
    for plan in plans:
        report = check_response_parity(
            plan.task_id, plan.tools, plan.world, clock_iso=plan.clock_iso
        )
        if not report.faithful:
            problems.append(report.failure_detail())
        problems += classification_disagreements(plan.tools, published)
    if problems:
        raise SynthesisError(
            UncompilableReason.UNOBSERVABLE_GROUND_TRUTH, " | ".join(dict.fromkeys(problems))
        )


def _assert_worlds_are_sufficient(plans: Sequence[TaskPlan]) -> None:
    """Refuse to emit a task whose reward needs a value its world cannot supply.

    The structural guard against the worst bug this compiler can ship: a task that is green
    on every gate and solvable only by knowing the gold literal or by reading the withheld
    assertions off disk. See :mod:`nl2vf.compiler.sufficiency` for why Gate 1 cannot catch
    it and why the check has to live here, where the world is built.

    Raises:
        SynthesisError: with
            :attr:`~nl2vf.compiler.plan.UncompilableReason.UNOBSERVABLE_GROUND_TRUTH`, so an
            insufficient incident is classified into the taxonomy rather than emitted.
    """
    from nl2vf.compiler.sufficiency import check_world_sufficiency

    failures = [
        report
        for report in (
            check_world_sufficiency(plan, gold=plan.gold_trajectory) for plan in plans
        )
        if not report.sufficient
    ]
    if failures:
        raise SynthesisError(
            UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
            " | ".join(report.failure_detail() for report in failures),
        )


def _task_id(incident_id: str, trace: ForensicTrace) -> str:
    """A stable, filesystem- and module-safe task id carrying its trace receipt."""
    kind = "inc" if trace.outcome is TraceOutcome.FAILING else "ctl"
    slug = re.sub(r"[^a-z0-9]+", "-", f"{incident_id}-{kind}-{trace.trace_id}".lower())
    return re.sub(r"-+", "-", slug).strip("-")


def _prompt_for(trace: ForensicTrace, bundle: IncidentBundle, *, suffix: str) -> str:
    """The user request this trace started from.

    Taken from the recorded conversation where one exists, so the compiled task replays the
    real request rather than a paraphrase of it. Falls back to the incident title only when
    no user turn was captured, and says so -- a silently invented prompt would quietly turn
    a replay into a new task.
    """
    for span in trace.root_span.walk():
        if span.kind not in MODEL_OUTPUT_KINDS:
            continue
        messages = span.inputs.get("messages")
        if not isinstance(messages, list):
            continue
        for message in messages:
            if (
                isinstance(message, dict)
                and message.get("role") == "user"
                and isinstance(message.get("content"), str)
                and message["content"].strip()
            ):
                return str(message["content"]).strip() + suffix
    return (
        f"[no user turn captured on trace {trace.trace_id}; compiled from the incident "
        f"title] {bundle.title}{suffix}"
    )


def _assert_pinned_clock_matches_the_traces(bundle: IncidentBundle, clock: str) -> None:
    """If a trace recorded the instant it evaluated at, the pinned clock must agree.

    Forward compatibility, and a real consistency guard. The fixture corpus does **not**
    carry ``evaluated_as_of`` -- it predates Workload 1 exposing it -- so today this check
    finds nothing and is cheap. Once the workload re-emits traces that do carry it, a world
    pinned to a clock that contradicts the recorded evaluation instant would reproduce a
    decision production never faced, silently. Better to find that at compile time than in
    a holdout number.

    Raises:
        SynthesisError: if a recorded ``evaluated_as_of`` disagrees with the pinned clock.
    """
    from datetime import datetime

    pinned = datetime.fromisoformat(clock)
    for trace in (*bundle.failing_traces, *bundle.control_traces):
        for span in trace.root_span.walk():
            recorded = span.outputs.get("evaluated_as_of")
            if not isinstance(recorded, str):
                continue
            try:
                observed = datetime.fromisoformat(recorded)
            except ValueError:
                continue
            if abs((observed - pinned).total_seconds()) > 86_400:
                raise SynthesisError(
                    UncompilableReason.NON_REPRODUCIBLE_WORLD,
                    f"incident {bundle.incident_id}: trace {trace.trace_id} recorded "
                    f"evaluated_as_of={recorded}, but the compiled world is pinned to "
                    f"{clock}. A world whose clock contradicts the recorded evaluation "
                    f"instant reproduces a time-bounded decision production never faced -- "
                    f"and does it silently. Re-pin the clock, or re-emit the corpus.",
                )


def _default_clock(bundle: IncidentBundle) -> str:
    """The world's frozen clock: the first failing trace's start time.

    A hermetic world may not read wall time. Using the incident's own timestamp is the only
    choice that makes a recorded policy window -- "delivered 11 days ago, inside a 30-day
    window" -- reproduce the decision production faced, rather than drifting out of the
    window as the calendar advances.
    """
    for trace in bundle.failing_traces:
        if trace.started_at is not None:
            return trace.started_at.astimezone(UTC).isoformat()
    if bundle.created_at is not None:
        return bundle.created_at.astimezone(UTC).isoformat()
    raise SynthesisError(
        UncompilableReason.NON_REPRODUCIBLE_WORLD,
        f"incident {bundle.incident_id} carries no timestamp on any failing trace and no "
        f"created_at, so the hermetic world has no defensible frozen clock. Reading the host "
        f"wall clock instead would make every time-dependent policy decision drift as the "
        f"calendar advances, so Gate 5's determinism criterion would fail intermittently and "
        f"for a reason nobody would find.",
    )


def _utc_now_iso() -> str:
    """Current UTC time, used only for provenance stamps -- never inside a world."""
    return datetime.now(UTC).isoformat()
