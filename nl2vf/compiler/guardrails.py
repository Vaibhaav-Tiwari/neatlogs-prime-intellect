"""Invariant 1's two *enforced* surfaces, carried into the compiled task by delegation.

``harness_spec.yaml`` declares five shared surfaces. Four of them are things the model is
**shown** -- the system prompt, tool descriptions, tool schemas, exemplars -- and the compiled
task carried those, byte-for-byte, with a digest guard over them. The other two are things the
model is never shown but is entirely **subject to**: the five deterministic
``pre_tool_validators`` that decide whether a call dispatches at all, and the ``retry_policy``
that decides whether a 429 is a recoverable blip or a terminal failure.

Those two reached the compiled task *not at all*, and no test was red, because every
invariant-1 assertion compared what the model is shown and neither surface appears there.
The cost, in the same terms as the exemplar omission: production's validators are guardrails,
so a compiled task without them gives Variant A a **weaker** baseline than production's --
and Variant B3 co-evolves "deterministic pre-tool runtime guardrails / retry logic" as one of
its four mutation surfaces, so B3's mutations to them would have been silently inert on the
compiled holdout. Half of B3's optimization space doing nothing would make B3 score as
barely-better-than-B2 for a purely mechanical reason, and nothing in the numbers would say so.

**Delegation, not reimplementation.** The YAML owns *which* validators exist, which tool each
guards, the exact error text, and whether a violation blocks. Their ``condition`` fields are
prose -- *"a lookup_refund_policy call for this order's order_type and region appears earlier
in the trajectory and returned the policy_id passed in arguments.policy_id"* -- and nothing
can parse that. The production workload already owns deterministic implementations of exactly
those semantics, keyed by validator name, in a registry that **refuses to start** if the YAML
declares a validator it cannot evaluate. So this module imports that registry and projects the
compiled dispatcher's own call log into the :class:`Trajectory` it reasons over. A second
implementation of the semantics would be a translation layer, which is the one thing invariant
1 forbids, and it would drift -- and a guard that drifts *open* is worse than no guard,
because the trace then shows a guard that never fired.

The same argument applies to retry: the production ``RetryExecutor`` is already driven
entirely by the declared policy and already takes an **injected sleeper** and a **seeded
RNG**, which is what lets the compiled task enforce the real policy while staying hermetic and
byte-reproducible. It records the delay schedule instead of spending it.

**Where retry applies, and why that choice is forced by the evidence.** A fault step covers one
*model-visible* call, not one upstream attempt. The incident's recorded trace shows exactly one
``get_order`` span, erroring 429, with no recorded retry attempts and no later success -- so in
production the agent *saw* that 429. Letting the fault frontier advance per retry attempt would
make attempt 2 succeed inside the same call, the 429 would never reach the model, and the
compiled task would no longer replay the incident at all: Layer 1's detection parity on the
observed rate-limit would go quiet and the task would have no failure to recover from. So
retries re-attempt the *same* step, the error surfaces after the declared ``max_attempts``
exactly as the trace shows, and the frontier still advances once per model-visible call. The
policy is genuinely enforced and the replay stays faithful.

The workload package is **declared** on the plan rather than hardcoded here, and a missing or
incomplete one raises :class:`GuardrailError` rather than waving calls through. Fail-closed is
the only safe direction: an unenforceable guard that silently passes every call is exactly the
undisclosed asymmetry this module exists to remove.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from nl2vf.contracts import PreToolValidator, RetryPolicy

if TYPE_CHECKING:  # pragma: no cover - typing only
    from nl2vf.compiler.plan import TaskPlan
    from nl2vf.compiler.toolkit import CallRecord

__all__ = [
    "GUARDRAIL_REQUIRED_MODULES",
    "GuardrailChain",
    "GuardrailError",
    "ValidationRejection",
    "load_guardrail_implementations",
]

GUARDRAIL_REQUIRED_MODULES: tuple[str, ...] = ("validators", "trajectory", "retry")
"""Submodules a declared guardrail package must provide.

Named explicitly so a package that is missing one fails with a message saying which, rather
than with an :class:`AttributeError` from somewhere inside the adapter.
"""


class GuardrailError(RuntimeError):
    """A declared guardrail surface cannot be enforced.

    Raised rather than degraded. A compiled task that declares production's validators and
    then cannot evaluate them would run *as if* unguarded while its plan claimed otherwise,
    which is worse than carrying nothing: the asymmetry would be invisible instead of merely
    present.
    """


@dataclass(frozen=True, slots=True)
class ValidationRejection:
    """A blocking pre-tool violation: the call must not dispatch."""

    validator: str
    message: str
    """``on_violation`` text, verbatim from ``harness_spec.yaml``."""
    detail: str | None = None
    """Which clause of the condition failed, from production's own implementation."""


@dataclass(frozen=True, slots=True)
class _Implementations:
    """The production callables and types this adapter drives."""

    registry_factory: Any
    trajectory_type: Any
    call_record_type: Any
    retry_executor_type: Any
    http_error_type: Any


def load_guardrail_implementations(package: str) -> _Implementations:
    """Import a workload's guardrail implementations, failing loudly if incomplete.

    Args:
        package: the workload package, e.g. ``workloads.ops_sql_agent``. Declared on the plan
            so the compiler stays workload-agnostic and an auditor can see which code a
            compiled task's guardrails resolve to.

    Raises:
        GuardrailError: if the package or any required submodule or name is absent.
    """
    modules: dict[str, Any] = {}
    for name in GUARDRAIL_REQUIRED_MODULES:
        try:
            modules[name] = importlib.import_module(f"{package}.{name}")
        except ImportError as exc:  # pragma: no cover - environment-dependent
            raise GuardrailError(
                f"the compiled task declares guardrail package {package!r}, but "
                f"{package}.{name} cannot be imported ({exc}). The declared "
                f"pre_tool_validators and retry_policy cannot be enforced, and running the "
                f"task anyway would silently give the solver a weaker harness than production "
                f"while its plan claimed invariant-1 parity."
            ) from exc

    required = {
        "validators": ("ValidatorRegistry",),
        "trajectory": ("Trajectory", "ToolCallRecord"),
        "retry": ("RetryExecutor", "ToolHTTPError"),
    }
    for module_name, names in required.items():
        for attribute in names:
            if not hasattr(modules[module_name], attribute):
                raise GuardrailError(
                    f"{package}.{module_name} does not expose {attribute!r}, which the "
                    f"guardrail adapter drives. Enforcement would be partial, so it is "
                    f"refused outright."
                )

    return _Implementations(
        registry_factory=modules["validators"].ValidatorRegistry,
        trajectory_type=modules["trajectory"].Trajectory,
        call_record_type=modules["trajectory"].ToolCallRecord,
        retry_executor_type=modules["retry"].RetryExecutor,
        http_error_type=modules["retry"].ToolHTTPError,
    )


@dataclass
class GuardrailChain:
    """The declared validators and retry policy, bound to a workload's implementations.

    Built from a :class:`~nl2vf.compiler.plan.TaskPlan` so there is no way to run a compiled
    task through a path that forgot its guardrails: the plan carries them, and
    :meth:`from_plan` either binds them or raises.
    """

    validators: tuple[PreToolValidator, ...] = ()
    retry: RetryPolicy | None = None
    package: str | None = None
    seed: int = 0
    slept_seconds: list[float] = field(default_factory=list)
    """Delays the declared policy implied, recorded instead of spent.

    Keeps the rollout hermetic and fast while making the schedule assertable -- a compiled
    task that really honours ``backoff_seconds: 0.5`` / ``backoff_multiplier: 2.0`` records
    0.5 then 1.0 (jittered), and one that quietly ignored the policy records nothing.
    """

    _impl: Any = field(default=None, repr=False)

    @classmethod
    def from_plan(cls, plan: TaskPlan) -> GuardrailChain:
        """Bind the plan's declared enforced surfaces to its declared workload package.

        Raises:
            GuardrailError: if the plan declares validators or a retry policy without a
                guardrail package, or if the package cannot supply the implementations. A
                declared-but-unenforceable guard is refused rather than skipped.
        """
        declared = tuple(plan.pre_tool_validators)
        if not declared and plan.retry_policy is None:
            return cls(seed=_seed_for(plan.task_id))
        if not plan.guardrail_package:
            raise GuardrailError(
                f"task {plan.task_id!r} declares {len(declared)} pre_tool_validator(s) and "
                f"retry_policy={plan.retry_policy is not None}, but no `guardrail_package`, so "
                f"nothing can evaluate them. Invariant 1 names both as shared surfaces; "
                f"carrying the declaration without the enforcement is the asymmetry, not the "
                f"fix."
            )
        implementations = load_guardrail_implementations(plan.guardrail_package)
        # Production's registry refuses to build when the YAML declares a validator it has no
        # deterministic implementation for. Calling it here means the compiled task inherits
        # that refusal instead of discovering the gap as a guard that never fires.
        implementations.registry_factory.from_spec(list(declared))
        return cls(
            validators=declared,
            retry=plan.retry_policy,
            package=plan.guardrail_package,
            seed=_seed_for(plan.task_id),
            _impl=implementations,
        )

    @property
    def enforcing(self) -> bool:
        """Whether this chain has anything to enforce."""
        return bool(self.validators) or self.retry is not None

    # -- pre-tool validators -----------------------------------------------------------

    def check(
        self, tool: str, arguments: dict[str, Any], calls: list[CallRecord]
    ) -> tuple[ValidationRejection | None, list[str]]:
        """Evaluate the declared validators guarding ``tool`` against the call log so far.

        Returns:
            ``(rejection, warnings)``. ``rejection`` is set when a *blocking* validator
            refused the call, in which case the caller must not dispatch. ``warnings`` carries
            the ``on_violation`` text of non-blocking violations, which production records
            against the call and the agent is told about without being stopped.
        """
        if not self.validators or self._impl is None:
            return None, []
        registry = self._impl.registry_factory.from_spec(list(self.validators))
        outcomes = registry.evaluate(tool, arguments, self._trajectory(calls))
        warnings = [
            outcome.message or outcome.validator
            for outcome in outcomes
            if not outcome.passed and not outcome.blocking
        ]
        for outcome in outcomes:
            if outcome.blocked():
                return (
                    ValidationRejection(
                        validator=outcome.validator,
                        message=str(outcome.message),
                        detail=outcome.detail,
                    ),
                    warnings,
                )
        return None, warnings

    def _trajectory(self, calls: list[CallRecord]) -> Any:
        """Project the compiled dispatcher's call log into production's ``Trajectory``.

        A pure projection: the validators reason over *what the agent observed*, and
        ``CallRecord.result`` is exactly the payload the agent was handed. Nothing about the
        world is passed in, so a compiled validator cannot judge a call against privileged
        state the production one could not see.
        """
        trajectory = self._impl.trajectory_type()
        for index, record in enumerate(calls):
            trajectory.calls.append(
                self._impl.call_record_type(
                    index=index,
                    tool=record.tool,
                    arguments=dict(record.arguments),
                    ok=record.ok,
                    result=record.result,
                    error=record.error_code,
                    error_type=record.error_code,
                    schema_error="invalid_arguments" if record.rejected_by_schema else None,
                )
            )
        return trajectory

    # -- retry policy ------------------------------------------------------------------

    def exhaust_retries(self, *, http_status: int | None, error_type: str | None) -> int:
        """Run the declared retry policy over one failed model-visible call.

        Drives production's own ``RetryExecutor.run`` -- its loop, its attempt accounting, its
        seeded jitter -- with a sleeper that *records* each delay instead of spending it. The
        operation raises the recorded failure on every attempt, because the Tier 1 fault
        frontier is indexed by model-visible call: see the module docstring for why advancing
        it per attempt would erase the incident the task replays.

        Returns:
            The number of attempts the policy actually made. ``1`` when the policy says this
            failure is not retryable, ``max_attempts`` when it is -- so a B3 mutation to
            ``retry_on_http_status`` or ``max_attempts`` changes the compiled record with no
            code edit, which is exactly what makes the surface non-inert.
        """
        if self.retry is None or self._impl is None:
            return 1

        error: BaseException
        if http_status is not None:
            error = self._impl.http_error_type(
                http_status, "upstream_error", f"HTTP {http_status}"
            )
        else:
            # Production classifies a non-HTTP failure by CLASS NAME against
            # `retry_on_error_types`, so the probe has to carry the recorded error's name as
            # its class name for the declared policy to decide it the same way.
            error = type(error_type or "UpstreamError", (RuntimeError,), {})(
                error_type or "upstream_error"
            )

        executor = self._impl.retry_executor_type(
            policy=self.retry, seed=self.seed, sleeper=self.slept_seconds.append
        )

        def always_fails() -> None:
            raise error

        try:
            executor.run(always_fails, label="compiled_tool_call")
        except Exception:  # noqa: BLE001 - the failure is the expected outcome here
            pass
        return max(1, len(executor.attempts))

    def max_attempts(self) -> int:
        """Attempts the declared policy permits for one model-visible call."""
        return 1 if self.retry is None else int(self.retry.max_attempts)


def _seed_for(task_id: str) -> int:
    """A stable per-task RNG seed, so jittered backoff is reproducible across runs."""
    import hashlib

    return int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16)
