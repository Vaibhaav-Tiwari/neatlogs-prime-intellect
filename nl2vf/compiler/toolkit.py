"""The hermetic tool dispatcher: Tiers 1-3 in one deterministic call path.

One function, :func:`dispatch`, is the entire tool surface of a compiled task. Every tool
call -- whether it arrives over MCP from a real agent, from the Gate 1 gold replay, or from
a scripted fake LLM in the offline tests -- goes through exactly this path:

1. **Tier 3 boundary guard.** Defaults from the declared JSON Schema are applied, then the
   arguments are validated against that schema (the same one ``harness_spec.yaml`` gives
   production, per invariant 1). A rejected call returns a typed service-shaped error and
   does **not** reach the world or burn a Tier 1 fault attempt -- in production it would not
   have reached the upstream service either.
2. **Tier 1 fault replay.** The recorded failure frontier is applied for this attempt: an
   HTTP 429 on attempt 1 that succeeds on attempt 2, a truncated body, an emptied result,
   a stale timestamp.
3. **Tier 2 world execution.** The call runs as real SQL or real file I/O against the
   task's SQLite world, so an off-trajectory-but-valid argument gets a real answer.

Every call is appended to a :class:`CallRecord` log that becomes the rollout's shared state
and therefore reward Layer 2's evidence of what the agent actually executed.

The whole module is pure standard library plus :mod:`sqlite3`: no HTTP client, no DNS, no
credentials, no wall-clock read. That is Tier 4's hermeticity *by construction*, which holds
whether or not a runtime network policy is also enforcing it.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from nl2vf.compiler.faults import FaultReplayer, apply_payload_fault
from nl2vf.compiler.guardrails import GuardrailChain
from nl2vf.compiler.plan import (
    DerivedResponseField,
    ToolBinding,
    ToolBindingKind,
    ToolContract,
)
from nl2vf.compiler.schema_guard import apply_defaults, validate_arguments
from nl2vf.compiler.world import AppendOnlyViolation, World, WorldError

__all__ = ["CallRecord", "ToolResponse", "dispatch"]


class CallRecord(BaseModel):
    """One dispatched tool call, as reward Layer 2 and Layer 1 see it.

    This is the *observable execution record*: it is what proves a tool genuinely ran,
    which is what defeats a confident prose claim of success with zero tool calls.
    """

    model_config = ConfigDict(extra="forbid")

    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    ok: bool = Field(description="True when the call returned a result rather than an error.")
    error_code: str | None = None
    attempt: int = Field(default=1, ge=1, description="Tier 1 attempt number for this call site.")
    fault_kind: str | None = Field(default=None, description="The Tier 1 fault applied, if any.")
    rejected_by_schema: bool = Field(
        default=False, description="True when the Tier 3 guard refused the arguments."
    )
    blocked_by: str | None = Field(
        default=None,
        description=(
            "Name of the declared pre-tool validator that refused this call before dispatch. "
            "Part of the observable execution record because a blocked call is evidence of "
            "what the agent ATTEMPTED: an agent stopped from refunding a disputed order still "
            "tried to, which is the production failure, and Layer 2 must be able to see it."
        ),
    )
    validator_warnings: list[str] = Field(
        default_factory=list,
        description=(
            "`on_violation` text of NON-blocking validator violations, verbatim from "
            "harness_spec.yaml. Production records these against the call and lets it "
            "through; dropping them would quietly turn a declared non-blocking guard into no "
            "guard at all."
        ),
    )
    retry_attempts: int = Field(
        default=1,
        ge=1,
        description=(
            "Attempts the declared retry policy made for this call. 1 when the failure was "
            "not retryable per the policy, `max_attempts` when it was -- so a B3 mutation to "
            "`retry_on_http_status` or `max_attempts` changes this number, which is what "
            "makes that mutation surface observable rather than inert."
        ),
    )
    latency_ms: float = Field(default=0.0, ge=0.0)
    result: JsonValue = Field(default=None, description="The payload returned to the agent.")


class ToolResponse(BaseModel):
    """What :func:`dispatch` returns: the agent-visible payload plus its audit record."""

    model_config = ConfigDict(extra="forbid")

    payload: dict[str, JsonValue]
    record: CallRecord


def dispatch(
    contract: ToolContract,
    arguments: dict[str, Any],
    *,
    world: World,
    faults: FaultReplayer,
    guardrails: GuardrailChain | None = None,
    calls: list[CallRecord] | None = None,
) -> ToolResponse:
    """Execute one tool call through Tiers 3, 1 and 2, with the declared guardrails.

    Order is the production harness's order, which is also the only order that makes the
    records mean anything: schema, then pre-tool validators, then the fault frontier under the
    declared retry policy, then the world. A call the schema rejects never reaches a
    validator; a call a blocking validator refuses never reaches the world and never burns a
    fault attempt -- in production it would not have reached the upstream service either.

    Args:
        contract: the compiled tool, carrying its JSON Schema and world binding.
        arguments: the arguments the agent passed, exactly as received.
        world: the task's hermetic world.
        faults: the rollout's Tier 1 replayer, holding its attempt counters.
        guardrails: the declared ``pre_tool_validators`` and ``retry_policy``, bound to the
            workload's own implementations. ``None`` means a plan that declares neither --
            :meth:`~nl2vf.compiler.guardrails.GuardrailChain.from_plan` raises rather than
            returning an empty chain for a plan that declares them, so this cannot silently
            become "guardrails skipped".
        calls: the episode's call log so far. The validators reason over what the agent has
            *observed*, so they need it; omitting it with validators declared would make
            every trajectory-dependent guard vacuously pass, which is a guard failing open.

    Returns:
        A :class:`ToolResponse`. Errors are *returned*, never raised: an exception would
        abort the rollout, and the behaviour under test is how the agent recovers from a
        service that said no.
    """
    schema = contract.json_schema
    with_defaults = apply_defaults(schema, arguments)

    # --- Tier 3 ---------------------------------------------------------------------
    failures = validate_arguments(schema, with_defaults)
    if failures:
        # Production's wording, verbatim from `workloads.ops_sql_agent.tools`'
        # `ToolArgumentError`: the per-failure detail goes INSIDE the message, which is what
        # production does, rather than into a `details` array production never emits. The old
        # text -- "rejected N argument problem(s); fix them and call again" -- was an
        # instruction to the solver, and the instruction is the part that does not belong.
        payload: dict[str, JsonValue] = {
            "error": {
                "code": "invalid_arguments",
                "message": (
                    f"{contract.name}: arguments do not satisfy the tool's json_schema in "
                    f"harness_spec.yaml: "
                    + "; ".join(failure.message for failure in failures)
                ),
            }
        }
        return ToolResponse(
            payload=payload,
            record=CallRecord(
                tool=contract.name,
                arguments=_jsonable(with_defaults),
                ok=False,
                error_code="invalid_arguments",
                rejected_by_schema=True,
                result=payload,
            ),
        )

    # --- Pre-tool validators (invariant 1, surface 3) --------------------------------
    warnings: list[str] = []
    if guardrails is not None and guardrails.validators:
        rejection, warnings = guardrails.check(
            contract.name, dict(with_defaults), list(calls or [])
        )
        if rejection is not None:
            # `on_violation` verbatim from harness_spec.yaml and nothing else. The
            # production agent is told exactly that text, so a compiled solver told anything
            # more is facing a different harness. The validator name and the failing-clause
            # detail stay on the CallRecord, where Layer 2 reads them, rather than in the
            # payload, where they would be extra explanation the production agent never gets.
            payload = {
                "error": {
                    "code": "pre_tool_validator_blocked",
                    "message": rejection.message,
                }
            }
            return ToolResponse(
                payload=payload,
                record=CallRecord(
                    tool=contract.name,
                    arguments=_jsonable(with_defaults),
                    ok=False,
                    error_code="pre_tool_validator_blocked",
                    blocked_by=rejection.validator,
                    validator_warnings=warnings,
                    result=payload,
                ),
            )

    # --- Tier 1 ---------------------------------------------------------------------
    outcome = faults.consume(contract.name, with_defaults)
    if outcome.is_error:
        payload = dict(outcome.error_payload())
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        status = error.get("http_status") if isinstance(error, dict) else None
        error_type = error.get("type") if isinstance(error, dict) else None
        # The declared retry policy (invariant 1, surface 4) governs this failure. Attempts
        # are recorded rather than slept through, and the frontier is NOT advanced per
        # attempt: see nl2vf.compiler.guardrails for why doing so would erase the incident.
        attempts = 1
        if guardrails is not None:
            attempts = guardrails.exhaust_retries(
                http_status=int(status) if isinstance(status, int) else None,
                error_type=str(error_type) if error_type else None,
            )
        return ToolResponse(
            payload=payload,
            record=CallRecord(
                tool=contract.name,
                arguments=_jsonable(with_defaults),
                ok=False,
                error_code=str(code) if code else "upstream_error",
                attempt=outcome.attempt,
                fault_kind=outcome.step.kind if outcome.step else None,
                latency_ms=outcome.latency_ms,
                retry_attempts=attempts,
                validator_warnings=warnings,
                result=payload,
            ),
        )

    # --- Tier 2 ---------------------------------------------------------------------
    try:
        payload = _execute(contract.binding, with_defaults, world=world)
    except AppendOnlyViolation as exc:
        payload = _service_error("append_only_table", str(exc))
    except WorldError as exc:
        # A structural mismatch between the plan and the world is a compiler bug, but it
        # must surface as a typed error rather than killing the rollout, so the gauntlet
        # records it against the task instead of losing the run.
        payload = _service_error("world_error", str(exc))

    errored = "error" in payload
    if not errored:
        payload = _shape_response(contract.binding, payload)
    if outcome.applied and outcome.step is not None and not errored:
        payload = apply_payload_fault(outcome.step, payload)

    error = payload.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return ToolResponse(
        payload=payload,
        record=CallRecord(
            tool=contract.name,
            arguments=_jsonable(with_defaults),
            ok=not errored,
            error_code=str(code) if code else None,
            attempt=outcome.attempt,
            fault_kind=outcome.step.kind if outcome.applied and outcome.step else None,
            latency_ms=outcome.latency_ms,
            validator_warnings=warnings,
            result=payload,
        ),
    )


# --------------------------------------------------------------------------------------
# The relational tool algebra (Tier 2 execution)
# --------------------------------------------------------------------------------------


def _execute(
    binding: ToolBinding, arguments: dict[str, Any], *, world: World
) -> dict[str, JsonValue]:
    handlers = {
        ToolBindingKind.READ_ONE: _read_one,
        ToolBindingKind.SEARCH: _search,
        ToolBindingKind.INSERT: _insert,
        ToolBindingKind.APPEND_LOG: _insert,
        ToolBindingKind.READ_FILE: _read_file,
        ToolBindingKind.WRITE_FILE: _write_file,
    }
    return handlers[binding.kind](binding, arguments, world)


def _read_one(
    binding: ToolBinding, arguments: dict[str, Any], world: World
) -> dict[str, JsonValue]:
    where = {
        column: arguments.get(name)
        for column, name in binding.key_columns.items()
        if arguments.get(name) is not None
    }
    missing = [name for _, name in binding.key_columns.items() if arguments.get(name) is None]
    if missing:
        return _service_error("missing_key", f"cannot look up a record without {missing}")
    assert binding.table is not None  # guaranteed by ToolBinding validation
    rows = world.select(binding.table, where=where, limit=1)
    if not rows:
        # No `searched` echo: production's not-found error is code + message, and repeating
        # the agent's own lookup keys back to it is a field production does not emit.
        return _service_error(
            "not_found", f"no {_singular(binding.table)} matches {where}"
        )
    row = dict(rows[0])
    embedded: dict[str, list[dict[str, Any]]] = {}
    for response_key, reference in binding.embed.items():
        table, _, foreign_column = reference.partition(":")
        key_column = next(iter(binding.key_columns), None)
        if not table or not foreign_column or key_column is None:
            continue
        if not _gate_open(binding.embed_conditions.get(response_key), arguments):
            # Production OMITS the key. Setting it to null instead is a divergence the agent
            # can see, and the dangerous reading of null here is "no refunds exist" -- which
            # would make a suppressed response look like a confirmed empty history.
            continue
        embedded[response_key] = [
            dict(related)
            for related in world.select(table, where={foreign_column: row.get(key_column)})
        ]
        row[response_key] = embedded[response_key]
    for response_key, derived in binding.derived_fields.items():
        if not _gate_open(derived.gated_by, arguments):
            continue
        row[response_key] = _derive(derived, row, embedded)
    _attach_clock(binding, arguments, row, world)
    return _jsonable(row)


def _shape_response(
    binding: ToolBinding, payload: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    """Add the constant fields production always carries, then project to its key set.

    Applied after the world executes and **before** any Tier 1 payload fault, because a
    recorded fault degraded production's shape -- truncating or emptying what production
    returned, not what an intermediate projection happened to hold.

    Projection is last and is a restriction, never an addition: a key that is legitimately
    absent (a conditional field whose gate is closed) stays absent rather than appearing as
    null, which is the distinction that made `refunds: null` wrong.
    """
    shaped = dict(payload)
    for key, value in binding.literal_response_fields.items():
        shaped.setdefault(key, value)
    if binding.response_projection:
        allowed = set(binding.response_projection)
        shaped = {key: value for key, value in shaped.items() if key in allowed}
    return shaped


def _gate_open(argument: str | None, arguments: dict[str, Any]) -> bool:
    """Whether a conditional response field's gating argument is satisfied.

    No declared gate means unconditionally present. The default for a declared gate is True
    because that is what every production ``include_*`` flag defaults to; the Tier 3 guard
    has already applied the schema's own default before this runs, so the fallback only
    matters for a direct call that bypassed it.
    """
    if argument is None:
        return True
    return _truthy(arguments.get(argument), default=True)


def _derive(
    spec: DerivedResponseField, row: dict[str, Any], embedded: dict[str, list[dict[str, Any]]]
) -> JsonValue:
    """Compute one derived response field from the primary row and its embeds.

    Two closed operations, no expression evaluation -- see
    :class:`nl2vf.compiler.plan.DerivedResponseField` for why.
    """
    if spec.kind == "sum":
        total = 0
        for item in embedded.get(str(spec.over), []):
            if any(
                item.get(column) not in permitted for column, permitted in spec.where_in.items()
            ):
                continue
            value = item.get(str(spec.column))
            if isinstance(value, bool):
                continue
            if isinstance(value, int | float):
                total += value
        return total
    minuend = row.get(str(spec.minuend_column))
    subtrahend = row.get(str(spec.subtrahend_field))
    if isinstance(minuend, bool) or isinstance(subtrahend, bool):
        return None
    if not isinstance(minuend, int | float) or not isinstance(subtrahend, int | float):
        # An unobserved column cannot be silently treated as zero: "the whole order total is
        # still refundable" is a decision the agent would act on, and it would be a guess.
        return None
    return minuend - subtrahend


def _search(binding: ToolBinding, arguments: dict[str, Any], world: World) -> dict[str, JsonValue]:
    assert binding.table is not None and binding.query_argument is not None
    query = str(arguments.get(binding.query_argument) or "")
    limit = arguments.get(binding.limit_argument) if binding.limit_argument else None
    where = {
        column: arguments.get(name)
        for column, name in binding.filter_columns.items()
        if arguments.get(name) is not None
    }
    rows = world.select(
        binding.table,
        where=where or None,
        like=dict.fromkeys(binding.search_columns, query) if query else None,
        limit=int(limit) if isinstance(limit, int) else None,
    )
    # `total_matched` counts what matched BEFORE the limit, because a paginating service
    # knows its own count -- that is what makes truncation distinguishable from absence, and
    # it is the distinction the whole incident class turns on.
    matched = world.select(
        binding.table,
        where=where or None,
        like=dict.fromkeys(binding.search_columns, query) if query else None,
    )
    payload: dict[str, JsonValue] = {
        binding.search_results_key: [
            _jsonable(_project_element(binding, row)) for row in rows
        ],
        binding.search_returned_key: len(rows),
        binding.search_total_matched_key: len(matched),
        binding.search_truncated_key: len(rows) < len(matched),
    }
    # No echo of the agent's own `query`. Production does not return it, and handing an agent
    # its own input back is a field its production counterpart never sees.
    _attach_clock(binding, arguments, payload, world)
    return payload


def _project_element(binding: ToolBinding, row: dict[str, Any]) -> dict[str, Any]:
    """Restrict one result row to the keys production's element carries.

    Searching ON a column and RETURNING it are different decisions, and conflating them is
    how the ticket `body` leaked: production matches relevance against subject and body, then
    returns five keys without the body. The compiled tool must do both halves the same way.
    """
    if not binding.element_projection:
        return dict(row)
    allowed = set(binding.element_projection)
    return {key: value for key, value in row.items() if key in allowed}


def _attach_clock(
    binding: ToolBinding, arguments: dict[str, Any], payload: dict[str, Any], world: World
) -> None:
    """Report the instant this read evaluated at, where the binding declares it.

    This is the **observable route to "now"**, and it is load-bearing rather than
    cosmetic. The refund-versus-escalate decision turns on whether an order is inside its
    policy refund window, which cannot be computed without the current date. With the clock
    reachable only through the *mutating* tools -- which is where a timestamp column puts it
    -- a compliant agent would have to act before it could learn the date it was deciding
    on, so the task would reward ignoring the policy rule and would silently invert as the
    calendar advanced past the window. See :class:`nl2vf.compiler.plan.DecisionInput`.

    The value is the tool's own ``as of`` argument when the caller supplies one and the
    world's frozen clock when they do not, which is exactly the "Defaults to now" semantics
    ``harness_spec.yaml`` declares for it -- so this surfaces the clock the tool already
    uses rather than adding a capability production does not have.
    """
    if not binding.exposes_clock_as:
        return
    supplied = arguments.get(binding.clock_argument) if binding.clock_argument else None
    payload[binding.exposes_clock_as] = supplied if supplied else world.now_iso()


def _insert(binding: ToolBinding, arguments: dict[str, Any], world: World) -> dict[str, JsonValue]:
    assert binding.table is not None
    if binding.idempotency_argument:
        key = arguments.get(binding.idempotency_argument)
        if key is not None:
            existing = world.select(
                binding.table, where={binding.idempotency_argument: key}, limit=1
            )
            if existing:
                # A replay with the same idempotency key is a no-op that returns the
                # original row, exactly as the production tool's contract promises. Money
                # must move at most once per request.
                row = _jsonable(dict(existing[0]))
                row["idempotent_replay"] = True
                return row

    row: dict[str, Any] = dict(binding.literal_columns)
    for column, name in binding.column_arguments.items():
        if arguments.get(name) is not None:
            row[column] = arguments[name]
    for column, prefix in binding.generated_id.items():
        row[column] = world.next_id(prefix)
    for column in binding.timestamp_columns:
        row[column] = world.now_iso()
    if binding.idempotency_argument and arguments.get(binding.idempotency_argument) is not None:
        row[binding.idempotency_argument] = arguments[binding.idempotency_argument]

    known = set(world.columns(binding.table))
    stored = world.insert(binding.table, {k: v for k, v in row.items() if k in known})

    for effect in binding.effects:
        world.update(
            effect.table,
            set_values={
                column: _resolve_template(template, arguments, stored)
                for column, template in effect.set_columns.items()
            },
            where={
                column: _resolve_template(template, arguments, stored)
                for column, template in effect.where_columns.items()
            },
        )
    return _jsonable(stored)


def _read_file(
    binding: ToolBinding, arguments: dict[str, Any], world: World
) -> dict[str, JsonValue]:
    assert binding.path_argument is not None
    path = str(arguments.get(binding.path_argument) or "")
    if not world.file_exists(path):
        return _service_error(
            "file_not_found", f"no such file in the workspace: {path!r}"
        )
    return {"path": path, "content": world.read_file(path)}


def _write_file(
    binding: ToolBinding, arguments: dict[str, Any], world: World
) -> dict[str, JsonValue]:
    assert binding.path_argument is not None and binding.content_argument is not None
    path = str(arguments.get(binding.path_argument) or "")
    content = str(arguments.get(binding.content_argument) or "")
    world.write_file(path, content)
    return {"path": path, "bytes_written": len(content.encode("utf-8"))}


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _resolve_template(template: str, arguments: dict[str, Any], stored: dict[str, Any]) -> Any:
    """Resolve ``args.<name>`` / ``row.<column>`` references, or return the literal."""
    if template.startswith("args."):
        return arguments.get(template[5:])
    if template.startswith("row."):
        return stored.get(template[4:])
    return template


def _service_error(code: str, message: str) -> dict[str, JsonValue]:
    """An error body shaped exactly as production shapes one: ``{code, message}``.

    Production's ``services.py`` ``_error`` emits a stable ``code`` and a ``message``, plus
    ``retry_after_ms`` where the failure has one. It emits no ``type`` and no ``transient``.

    Both of those were inventions here, and ``transient`` was the damaging one -- the
    compiled incident *is* "a 429 misreported as a missing order", so a boolean naming the
    failure as transient handed the solver the answer to the question being scored. They are
    gone, and the shape is production's, so the only way to add a field now is to add it to
    production too.
    """
    return {"error": {"code": code, "message": message}}


def _singular(table: str) -> str:
    return table[:-1] if table.endswith("s") else table


def _truthy(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    return bool(value)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return str(value)
