"""The six tools declared in ``harness_spec.yaml``, as instrumented HTTP clients.

Exactly the six declared tools exist here — ``get_order``, ``lookup_refund_policy``,
``search_tickets``, ``issue_refund``, ``write_audit_log``, ``escalate_to_human`` — and each
one's name, description and argument JSON Schema are read from the shared harness artifact at
runtime. Nothing about the tool surface is written in Python: :meth:`ToolBox.definitions` hands
the model the YAML's own schemas verbatim, so the production agent and a compiled ``verifiers``
Harness cannot drift (SPEC.md §3 invariant 1).

Arguments are validated against those schemas *before* dispatch, which means the declared
constraints are really enforced: ``additionalProperties: false``, the
``^ORD-[0-9]{6,}$`` order-id pattern, the ``^[A-Z]{2}$`` region pattern, enum membership for
``reason``/``action``/``urgency``, ``minLength`` on the escalation reason, and
``minimum``/``maximum`` on ``limit`` and ``amount_cents``. Schema ``default`` values are
applied the way a real tool runtime would.

Instrumentation: every tool body carries ``@neatlogs.span`` *closest to ``def``* (invariant 4).
``search_tickets`` is a ``RETRIEVER`` span because it is retrieval; the other five are
``TOOL``.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx
from jsonschema import Draft202012Validator

from nl2vf.contracts import HarnessSpec
from workloads.ops_sql_agent import instrumentation as instr
from workloads.ops_sql_agent.instrumentation import SpanKinds
from workloads.ops_sql_agent.llm import ToolDefinition
from workloads.ops_sql_agent.retry import RetryAttempt, RetryExecutor, ToolHTTPError

DECLARED_TOOLS: tuple[str, ...] = (
    "get_order",
    "lookup_refund_policy",
    "search_tickets",
    "issue_refund",
    "write_audit_log",
    "escalate_to_human",
)
"""The tool surface, for cross-checking against the YAML. Never add to this without the
corresponding ``harness_spec.yaml`` change: it is invariant 1's single source of truth."""

MUTATING_TOOLS: frozenset[str] = frozenset(
    {"issue_refund", "write_audit_log", "escalate_to_human"}
)

#: Return fields that are **not** always present, and what their presence depends on.
#:
#: Load-bearing outside this module: Tier 3's schema guard compiles from the declared return
#: shape, and a guard that enforces a *flat* field list on a conditional payload will reject a
#: perfectly valid response — a false rejection that looks like an agent error and is very hard
#: to trace back to a documentation shape. Consumers should compile a conditional guard using
#: this map rather than a union or an intersection of observed keys.
#:
#: Two distinct kinds of conditionality, which need different handling:
#:
#: * **argument-conditional** — presence is decided by an input. ``get_order``'s refund fields
#:   appear only when ``include_refunds`` is true (its schema default), so a guard can predict
#:   presence from the call's own arguments.
#: * **data-conditional** — presence depends on the result. ``search_tickets``' per-ticket
#:   fields exist only for tickets that are actually returned, so an empty or fully truncated
#:   array legitimately has none and a guard cannot predict it from the arguments alone.
#:
#: ``tests/ops_sql_agent/test_returns_contract.py`` probes every argument and chaos variant and
#: asserts this map equals measured reality in both directions, so it cannot drift or go stale.
CONDITIONAL_RETURN_FIELDS: dict[str, dict[str, str]] = {
    "get_order": {
        "refunds": "argument-conditional: present iff include_refunds is true (default true)",
        "refunded_cents": (
            "argument-conditional: present iff include_refunds is true (default true)"
        ),
        "remaining_refundable_cents": (
            "argument-conditional: present iff include_refunds is true (default true)"
        ),
    },
    "search_tickets": {
        "tickets[].ticket_id": "data-conditional: present only for tickets actually returned",
        "tickets[].order_id": "data-conditional: present only for tickets actually returned",
        "tickets[].status": "data-conditional: present only for tickets actually returned",
        "tickets[].subject": "data-conditional: present only for tickets actually returned",
        "tickets[].updated_at": "data-conditional: present only for tickets actually returned",
    },
}


def render_tool_definitions(spec: HarnessSpec) -> list[ToolDefinition]:
    """The model-facing tool list, rendered from the harness artifact. Pure; no I/O.

    The **single** rendering path for the tool half of the model-facing surface:
    :meth:`ToolBox.definitions` delegates here, so production and any test comparing against
    production are structurally incapable of diverging. No ``base_url``, no HTTP client and no
    server, so a caller that only wants the surface — the compiled harness's invariant-1
    byte-identity test, for instance — does not have to stand up a world to get it.

    Exactly three fields reach the model: ``name``, ``description`` and ``input_schema``.
    ``ToolSpec.returns`` is deliberately **not** among them. SPEC.md §3 invariant 1 enumerates
    the shared surfaces as the system prompt, tool JSON schemas and descriptions, pre-tool
    validators, retry policy and exemplars; ``returns`` is not one of them. It is documentation
    for humans and for the Tier 3 schema guard, not a prompt surface.

    Schemas are deep-copied, so a caller mutating what it is handed cannot corrupt the loaded
    spec for everyone else in the process.
    """
    return [
        ToolDefinition(
            name=tool.name,
            description=tool.description,
            input_schema=json.loads(json.dumps(tool.json_schema)),
        )
        for tool in spec.tools
    ]


class ToolArgumentError(ValueError):
    """Arguments failed the tool's JSON Schema. Never retried: retrying cannot fix a shape."""

    def __init__(self, tool: str, errors: list[str]) -> None:
        super().__init__(
            f"{tool}: arguments do not satisfy the tool's json_schema in harness_spec.yaml: "
            + "; ".join(errors)
        )
        self.tool = tool
        self.errors = errors


class ToolSurfaceMismatchError(RuntimeError):
    """``harness_spec.yaml`` declares a tool surface this workload cannot serve."""


@dataclass(slots=True)
class ToolInvocation:
    """The outcome of one dispatched tool call."""

    tool: str
    arguments: dict[str, Any]
    ok: bool
    result: Any = None
    error: BaseException | None = None
    attempts: list[RetryAttempt] = field(default_factory=list)

    @property
    def http_status(self) -> int | None:
        return getattr(self.error, "status", None)


class ToolBox:
    """Schema-validating, retrying, span-instrumented clients for the six declared tools."""

    def __init__(
        self,
        spec: HarnessSpec,
        base_url: str,
        *,
        retry_seed: int = 0,
        sleeper: Callable[[float], None] = time.sleep,
        timeout_seconds: float = 10.0,
        strict_surface: bool = True,
    ) -> None:
        self.spec = spec
        self.base_url = base_url.rstrip("/")
        self.retry_seed = retry_seed
        self.sleeper = sleeper
        declared = tuple(tool.name for tool in spec.tools)
        if strict_surface and set(declared) != set(DECLARED_TOOLS):
            raise ToolSurfaceMismatchError(
                f"harness_spec.yaml declares tools {sorted(declared)} but this workload "
                f"implements {sorted(DECLARED_TOOLS)}. Invariant 1 forbids a workload from "
                f"inventing, renaming or dropping a tool; change the YAML and the "
                f"implementation together."
            )
        self._validators = {
            tool.name: Draft202012Validator(tool.json_schema) for tool in spec.tools
        }
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_seconds)
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
            "get_order": self._get_order,
            "lookup_refund_policy": self._lookup_refund_policy,
            "search_tickets": self._search_tickets,
            "issue_refund": self._issue_refund,
            "write_audit_log": self._write_audit_log,
            "escalate_to_human": self._escalate_to_human,
        }

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ToolBox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- harness-driven tool surface ----------------------------------------------------

    def definitions(self) -> list[ToolDefinition]:
        """The tool list handed to the model — names, descriptions and schemas from the YAML.

        Delegates to :func:`render_tool_definitions` rather than rendering independently. Two
        code paths that each render the same surface will drift, and a byte-identity test
        comparing them would then pass while the thing it guards diverges — which is the exact
        class of bug the test exists to catch.
        """
        return render_tool_definitions(self.spec)

    def known(self, tool: str) -> bool:
        return tool in self._validators

    # -- validation ---------------------------------------------------------------------

    def validate_arguments(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate against the YAML schema and apply its declared defaults.

        Raises :class:`ToolArgumentError` listing every violation, so a model that sends two
        bad fields learns about both at once.
        """
        validator = self._validators.get(tool)
        if validator is None:
            raise ToolArgumentError(
                tool, [f"tool is not declared in harness_spec.yaml "
                       f"(declared: {sorted(self._validators)})"]
            )
        errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            raise ToolArgumentError(
                tool,
                [
                    f"{'/'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
                    for error in errors
                ],
            )
        return self._apply_defaults(tool, arguments)

    def _apply_defaults(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        schema = self.spec.tool(tool).json_schema
        properties = schema.get("properties")
        resolved = dict(arguments)
        if isinstance(properties, dict):
            for name, subschema in properties.items():
                if (
                    isinstance(subschema, dict)
                    and name not in resolved
                    and "default" in subschema
                ):
                    resolved[name] = subschema["default"]
        return resolved

    # -- dispatch -----------------------------------------------------------------------

    def invoke(self, tool: str, arguments: dict[str, Any]) -> ToolInvocation:
        """Validate, then dispatch under the declared retry policy.

        Schema failures are returned without any retry; transient service failures are retried
        exactly as ``harness_spec.yaml``'s ``retry_policy`` declares.
        """
        try:
            resolved = self.validate_arguments(tool, arguments)
        except ToolArgumentError as exc:
            return ToolInvocation(tool=tool, arguments=dict(arguments), ok=False, error=exc)

        executor = RetryExecutor(
            policy=self.spec.retry_policy, seed=self.retry_seed, sleeper=self.sleeper
        )
        handler = self._handlers[tool]
        try:
            result = executor.run(lambda: handler(resolved), label=tool)
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent as an observation
            return ToolInvocation(
                tool=tool,
                arguments=resolved,
                ok=False,
                error=exc,
                attempts=list(executor.attempts),
            )
        return ToolInvocation(
            tool=tool, arguments=resolved, ok=True, result=result,
            attempts=list(executor.attempts),
        )

    # -- HTTP plumbing ------------------------------------------------------------------

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"{method} {path} timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise ConnectionResetError(f"{method} {path} transport error: {exc}") from exc
        if response.status_code >= 400:
            payload: dict[str, Any] = {}
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            error = payload.get("error") or {}
            raise ToolHTTPError(
                response.status_code,
                str(error.get("code") or "http_error"),
                str(error.get("message") or response.text[:200]),
                retry_after_ms=error.get("retry_after_ms"),
            )
        return response.json()

    # -- the six tools ------------------------------------------------------------------
    #
    # `@instr.span` is the innermost decorator on every body (invariant 4: the span decorator
    # goes closest to `def`).

    @instr.span(kind=SpanKinds.TOOL, name="get_order")
    def _get_order(self, args: dict[str, Any]) -> Any:
        order_id = str(args["order_id"])
        params = {"include_refunds": "true" if args.get("include_refunds", True) else "false"}
        result = self._request("GET", f"/orders/{quote(order_id, safe='')}", params=params)
        instr.log(
            "get_order {order_id} -> status={status}",
            order_id=order_id,
            status=result.get("status"),
            refunded_cents=result.get("refunded_cents"),
        )
        return result

    @instr.span(kind=SpanKinds.TOOL, name="lookup_refund_policy")
    def _lookup_refund_policy(self, args: dict[str, Any]) -> Any:
        params = {"order_type": str(args["order_type"]), "region": str(args["region"])}
        if args.get("as_of"):
            params["as_of"] = str(args["as_of"])
        result = self._request("GET", "/policies", params=params)
        instr.log(
            "policy {policy_id} window={window}d cache={cached}",
            policy_id=result.get("policy_id"),
            window=result.get("refund_window_days"),
            cached=result.get("served_from_cache"),
        )
        return result

    @instr.span(kind=SpanKinds.RETRIEVER, name="search_tickets")
    def _search_tickets(self, args: dict[str, Any]) -> Any:
        params: dict[str, Any] = {
            "query": str(args["query"]),
            "limit": int(args.get("limit", 10)),
        }
        if args.get("order_id"):
            params["order_id"] = str(args["order_id"])
        result = self._request("GET", "/tickets", params=params)
        instr.log(
            "ticket search returned {returned} of {total} (truncated={truncated})",
            returned=result.get("returned"),
            total=result.get("total_matched"),
            truncated=result.get("truncated"),
        )
        # The retrieval contract the system prompt relies on: an empty array means "nothing
        # matched this query", never "no ticket exists".
        return result

    @instr.span(kind=SpanKinds.TOOL, name="issue_refund")
    def _issue_refund(self, args: dict[str, Any]) -> Any:
        body = {
            "order_id": str(args["order_id"]),
            "amount_cents": int(args["amount_cents"]),
            "reason": str(args["reason"]),
            "policy_id": str(args["policy_id"]),
        }
        if args.get("idempotency_key"):
            body["idempotency_key"] = str(args["idempotency_key"])
        result = self._request("POST", "/refunds", json=body)
        instr.log(
            "refund {refund_id} {amount}c on {order_id} replay={replay}",
            refund_id=result.get("refund_id"),
            amount=body["amount_cents"],
            order_id=body["order_id"],
            replay=result.get("idempotent_replay"),
        )
        return result

    @instr.span(kind=SpanKinds.TOOL, name="write_audit_log")
    def _write_audit_log(self, args: dict[str, Any]) -> Any:
        body = {
            "action": str(args["action"]),
            "order_id": str(args["order_id"]),
            "detail": str(args["detail"]),
        }
        if args.get("policy_id"):
            body["policy_id"] = str(args["policy_id"])
        result = self._request("POST", "/audit", json=body)
        instr.log(
            "audit {audit_id} action={action}",
            audit_id=result.get("audit_id"),
            action=body["action"],
        )
        return result

    @instr.span(kind=SpanKinds.TOOL, name="escalate_to_human")
    def _escalate_to_human(self, args: dict[str, Any]) -> Any:
        body = {
            "order_id": str(args["order_id"]),
            "reason": str(args["reason"]),
            "urgency": str(args.get("urgency", "normal")),
        }
        if args.get("policy_id"):
            body["policy_id"] = str(args["policy_id"])
        result = self._request("POST", "/escalations", json=body)
        instr.log(
            "escalation {escalation_id} -> {queue}",
            escalation_id=result.get("escalation_id"),
            queue=result.get("queue"),
        )
        return result


__all__ = [
    "CONDITIONAL_RETURN_FIELDS",
    "DECLARED_TOOLS",
    "MUTATING_TOOLS",
    "ToolArgumentError",
    "ToolBox",
    "ToolInvocation",
    "ToolSurfaceMismatchError",
    "render_tool_definitions",
]
