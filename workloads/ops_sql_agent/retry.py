"""Retry/backoff executor driven entirely by ``harness_spec.yaml``'s ``retry_policy``.

Nothing about retry behaviour is written in Python: ``max_attempts``, ``backoff_seconds``,
``backoff_multiplier``, ``jitter``, ``retry_on_http_status`` and ``retry_on_error_types`` all
come from the :class:`~nl2vf.contracts.RetryPolicy` carried in the shared harness artifact
(SPEC.md §3 invariant 1). A harness mutation that changes the policy changes production
behaviour here with no code edit, which is the whole point of the single-artifact rule.

Two deliberate design choices:

* **Injected sleeper.** ``sleeper`` defaults to :func:`time.sleep` but tests pass a recorder,
  so the suite asserts the exact delay sequence the policy implies without spending wall-clock
  time, and never has to weaken the policy to stay fast.
* **Seeded jitter.** When ``jitter`` is on, the multiplier is drawn from a
  :class:`random.Random` seeded per episode, so an episode stays byte-reproducible while
  still exercising a jittered schedule.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TypeVar

from nl2vf.contracts import RetryPolicy

T = TypeVar("T")


class TransientServiceError(RuntimeError):
    """A transient downstream failure.

    Named to match the ``TransientServiceError`` entry in the declared
    ``retry_policy.retry_on_error_types``; the executor matches on class name, so the
    declaration in the YAML is what makes this retryable.
    """


class ToolHTTPError(RuntimeError):
    """A non-2xx response from a simulated REST service, carrying its status code."""

    def __init__(self, status: int, code: str, message: str, *, retry_after_ms: int | None = None):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status = status
        self.code = code
        self.detail = message
        self.retry_after_ms = retry_after_ms


@dataclass(slots=True)
class RetryAttempt:
    """One recorded attempt, used by the manifest and by the retry tests."""

    attempt: int
    outcome: str
    status: int | None = None
    error_type: str | None = None
    slept_seconds: float | None = None


@dataclass(slots=True)
class RetryExecutor:
    """Executes a callable under the declared retry policy."""

    policy: RetryPolicy
    seed: int = 0
    sleeper: Callable[[float], None] = time.sleep
    attempts: list[RetryAttempt] = field(default_factory=list)
    _rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # -- policy predicates --------------------------------------------------------------

    def is_retryable(self, exc: BaseException) -> bool:
        """Decide retryability strictly from the declared policy."""
        if isinstance(exc, ToolHTTPError):
            return exc.status in self.policy.retry_on_http_status
        declared = set(self.policy.retry_on_error_types)
        return any(klass.__name__ in declared for klass in type(exc).__mro__)

    def delay_for(self, attempt: int) -> float:
        """Nominal delay *before* ``attempt`` (1-indexed); attempt 1 never waits.

        ``backoff_seconds * backoff_multiplier ** (attempt - 2)``, i.e. 0.5s then 1.0s for the
        declared ``0.5`` / ``x2.0`` policy with ``max_attempts: 3``.
        """
        if attempt <= 1:
            return 0.0
        return self.policy.backoff_seconds * (self.policy.backoff_multiplier ** (attempt - 2))

    def _jittered(self, delay: float) -> float:
        """Apply jitter when declared: a uniform draw in ``[0.5 x delay, delay]``.

        Bounded below by half the nominal delay so a jittered schedule still respects the
        declared backoff shape rather than collapsing toward zero.
        """
        if not self.policy.jitter or delay <= 0.0:
            return delay
        return delay * (0.5 + 0.5 * self._rng.random())

    # -- execution ----------------------------------------------------------------------

    def run(self, operation: Callable[[], T], *, label: str = "operation") -> T:
        """Run ``operation``, retrying per the declared policy. Re-raises the final error."""
        self.attempts.clear()
        last_exc: BaseException | None = None
        for attempt in range(1, self.policy.max_attempts + 1):
            if attempt > 1:
                slept = self._jittered(self.delay_for(attempt))
                self.sleeper(slept)
                self.attempts[-1].slept_seconds = slept
            try:
                result = operation()
            except Exception as exc:  # noqa: BLE001 - classified by the declared policy
                last_exc = exc
                self.attempts.append(
                    RetryAttempt(
                        attempt=attempt,
                        outcome="retryable_error" if self.is_retryable(exc) else "fatal_error",
                        status=getattr(exc, "status", None),
                        error_type=type(exc).__name__,
                    )
                )
                if not self.is_retryable(exc):
                    raise
                if attempt == self.policy.max_attempts:
                    raise
                continue
            self.attempts.append(RetryAttempt(attempt=attempt, outcome="ok"))
            return result
        # Unreachable: the loop either returns or raises.
        raise AssertionError(f"retry loop for {label} exited without a result") from last_exc

    def slept_sequence(self) -> list[float]:
        """The delays actually slept, in order."""
        return [a.slept_seconds for a in self.attempts if a.slept_seconds is not None]


__all__ = [
    "RetryAttempt",
    "RetryExecutor",
    "ToolHTTPError",
    "TransientServiceError",
]
