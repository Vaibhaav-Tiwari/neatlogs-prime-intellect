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
from nl2vf.compiler.plan import ToolBinding, ToolBindingKind, ToolContract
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
) -> ToolResponse:
    """Execute one tool call through Tiers 3, 1 and 2, in that order.

    Args:
        contract: the compiled tool, carrying its JSON Schema and world binding.
        arguments: the arguments the agent passed, exactly as received.
        world: the task's hermetic world.
        faults: the rollout's Tier 1 replayer, holding its attempt counters.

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
        payload: dict[str, JsonValue] = {
            "error": {
                "type": "ValidationError",
                "code": "invalid_arguments",
                "message": (
                    f"{contract.name} rejected {len(failures)} argument problem(s); fix them "
                    f"and call again"
                ),
                "details": [failure.as_payload() for failure in failures],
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

    # --- Tier 1 ---------------------------------------------------------------------
    outcome = faults.consume(contract.name, with_defaults)
    if outcome.is_error:
        payload = dict(outcome.error_payload())
        error = payload.get("error")
        code = error.get("code") if isinstance(error, dict) else None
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
                result=payload,
            ),
        )

    # --- Tier 2 ---------------------------------------------------------------------
    try:
        payload = _execute(contract.binding, with_defaults, world=world)
    except AppendOnlyViolation as exc:
        payload = _typed_error("AppendOnlyError", "append_only_table", str(exc))
    except WorldError as exc:
        # A structural mismatch between the plan and the world is a compiler bug, but it
        # must surface as a typed error rather than killing the rollout, so the gauntlet
        # records it against the task instead of losing the run.
        payload = _typed_error("UpstreamStateError", "world_error", str(exc))

    errored = "error" in payload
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
        return _typed_error(
            "ValidationError",
            "missing_key",
            f"cannot look up a record without {missing}",
        )
    assert binding.table is not None  # guaranteed by ToolBinding validation
    rows = world.select(binding.table, where=where, limit=1)
    if not rows:
        return _typed_error(
            "NotFoundError",
            "not_found",
            f"no {_singular(binding.table)} matches {where}",
            extra={"searched": _jsonable(where)},
        )
    row = dict(rows[0])
    for response_key, reference in binding.embed.items():
        table, _, foreign_column = reference.partition(":")
        key_column = next(iter(binding.key_columns), None)
        if not table or not foreign_column or key_column is None:
            continue
        if _truthy(arguments.get(f"include_{response_key}"), default=True):
            row[response_key] = world.select(table, where={foreign_column: row.get(key_column)})
        else:
            row[response_key] = None
    _attach_clock(binding, arguments, row, world)
    return _jsonable(row)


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
    payload: dict[str, JsonValue] = {
        "results": [_jsonable(row) for row in rows],
        "count": len(rows),
        "query": query,
    }
    _attach_clock(binding, arguments, payload, world)
    if not rows and binding.empty_result_is_not_absence:
        # The harness's own system prompt forbids reading [] as a confirmed negative, so
        # the world says so in the payload rather than leaving it to the model's judgement.
        payload["result_is_empty"] = True
        payload["result_is_empty_note"] = (
            "no records matched this query; this is not evidence that no such record exists. "
            "Widen the query or say explicitly that the search returned nothing."
        )
    return payload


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
        return _typed_error(
            "NotFoundError", "file_not_found", f"no such file in the workspace: {path!r}"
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


def _typed_error(
    error_type: str,
    code: str,
    message: str,
    *,
    extra: dict[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    body: dict[str, JsonValue] = {
        "type": error_type,
        "code": code,
        "message": message,
        "transient": False,
    }
    if extra:
        body.update(extra)
    return {"error": body}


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
