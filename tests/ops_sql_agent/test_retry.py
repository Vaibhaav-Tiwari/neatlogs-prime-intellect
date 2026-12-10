"""The declared ``retry_policy``, asserted against the YAML rather than against constants.

The policy in ``harness_spec.yaml`` is ``max_attempts: 3``, ``backoff_seconds: 0.5``,
``backoff_multiplier: 2.0``, ``jitter: true``, retrying 429/500/502/503/504 plus
``TimeoutError``/``TransientServiceError``/``ConnectionResetError``. These tests check the
attempt count, the backoff schedule, the jitter envelope, and — just as importantly — the
things that must *not* be retried.

Nothing here sleeps: the executor takes an injected sleeper, so the exact delay sequence is
observable without the suite paying for it. The policy is asserted at full declared depth.
"""

from __future__ import annotations

import pytest

from nl2vf.contracts import RetryPolicy
from workloads.ops_sql_agent.retry import (
    RetryExecutor,
    ToolHTTPError,
    TransientServiceError,
)


@pytest.fixture
def executor(harness_spec, no_sleep):
    return RetryExecutor(policy=harness_spec.retry_policy, seed=99, sleeper=no_sleep)


def test_success_on_the_first_attempt_never_sleeps(executor, no_sleep) -> None:
    assert executor.run(lambda: "ok") == "ok"
    assert no_sleep.recorded == []
    assert [a.outcome for a in executor.attempts] == ["ok"]


def test_retries_to_the_declared_max_attempts(executor, harness_spec) -> None:
    calls: list[int] = []

    def always_429():
        calls.append(1)
        raise ToolHTTPError(429, "rate_limited", "slow down")

    with pytest.raises(ToolHTTPError):
        executor.run(always_429)
    assert len(calls) == harness_spec.retry_policy.max_attempts == 3


def test_succeeds_on_the_last_permitted_attempt(executor) -> None:
    """A fault that clears on attempt 3 must be absorbed, not dropped one attempt early."""
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise ToolHTTPError(503, "unavailable", "upstream down")
        return "recovered"

    assert executor.run(flaky) == "recovered"
    assert state["n"] == 3


def test_backoff_schedule_matches_the_declared_geometry(harness_spec, no_sleep) -> None:
    """Nominal delays are 0.5s then 1.0s for 0.5 x 2.0 with max_attempts 3."""
    policy = harness_spec.retry_policy.model_copy(update={"jitter": False})
    executor = RetryExecutor(policy=policy, seed=1, sleeper=no_sleep)
    with pytest.raises(ToolHTTPError):
        executor.run(lambda: (_ for _ in ()).throw(ToolHTTPError(500, "e", "m")))
    assert no_sleep.recorded == [0.5, 1.0]
    assert executor.delay_for(1) == 0.0
    assert executor.delay_for(2) == 0.5
    assert executor.delay_for(3) == 1.0


def test_jitter_stays_inside_half_to_full_of_the_nominal_delay(harness_spec, no_sleep) -> None:
    executor = RetryExecutor(policy=harness_spec.retry_policy, seed=5, sleeper=no_sleep)
    with pytest.raises(ToolHTTPError):
        executor.run(lambda: (_ for _ in ()).throw(ToolHTTPError(502, "e", "m")))
    assert len(no_sleep.recorded) == 2
    assert 0.25 <= no_sleep.recorded[0] <= 0.5
    assert 0.5 <= no_sleep.recorded[1] <= 1.0


def test_jitter_is_seeded_and_therefore_reproducible(harness_spec) -> None:
    """Jitter must not break byte-reproducibility of an episode."""

    def run_once(seed: int) -> list[float]:
        slept: list[float] = []
        executor = RetryExecutor(
            policy=harness_spec.retry_policy, seed=seed, sleeper=slept.append
        )
        with pytest.raises(ToolHTTPError):
            executor.run(lambda: (_ for _ in ()).throw(ToolHTTPError(504, "e", "m")))
        return slept

    assert run_once(11) == run_once(11)
    assert run_once(11) != run_once(12), "a different seed should jitter differently"


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_every_declared_retryable_status_is_retried(executor, status: int) -> None:
    calls: list[int] = []

    def fail_once():
        calls.append(1)
        if len(calls) == 1:
            raise ToolHTTPError(status, "transient", "retry me")
        return "ok"

    assert executor.run(fail_once) == "ok"
    assert len(calls) == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422])
def test_undeclared_statuses_are_not_retried(executor, status: int, no_sleep) -> None:
    """A 404 or a 409 is settled information; retrying it would be wrong, not merely wasteful."""
    calls: list[int] = []

    def fail():
        calls.append(1)
        raise ToolHTTPError(status, "client_error", "no")

    with pytest.raises(ToolHTTPError):
        executor.run(fail)
    assert len(calls) == 1
    assert no_sleep.recorded == []


@pytest.mark.parametrize(
    "error",
    [TimeoutError("slow"), TransientServiceError("flaky"), ConnectionResetError("reset")],
)
def test_declared_error_types_are_retried(executor, error: Exception) -> None:
    calls: list[int] = []

    def fail_once():
        calls.append(1)
        if len(calls) == 1:
            raise error
        return "ok"

    assert executor.run(fail_once) == "ok"
    assert len(calls) == 2


def test_undeclared_error_types_are_not_retried(executor) -> None:
    calls: list[int] = []

    def fail():
        calls.append(1)
        raise ValueError("a bug, not a blip")

    with pytest.raises(ValueError):
        executor.run(fail)
    assert len(calls) == 1


def test_retryability_is_decided_by_the_policy_not_by_the_class(harness_spec) -> None:
    """Remove 429 from the declared list and a 429 stops being retryable."""
    policy = RetryPolicy(
        max_attempts=3,
        backoff_seconds=0.0,
        backoff_multiplier=1.0,
        jitter=False,
        retry_on_http_status=[500],
        retry_on_error_types=[],
    )
    executor = RetryExecutor(policy=policy, sleeper=lambda _: None)
    assert executor.is_retryable(ToolHTTPError(500, "e", "m")) is True
    assert executor.is_retryable(ToolHTTPError(429, "e", "m")) is False
    assert executor.is_retryable(TimeoutError()) is False


def test_subclasses_of_a_declared_error_type_are_retried(executor) -> None:
    """Matching walks the MRO, so a project-specific subclass stays retryable."""

    class FlakyGateway(TransientServiceError):
        pass

    assert executor.is_retryable(FlakyGateway("boom")) is True


def test_attempt_records_capture_the_whole_sequence(executor) -> None:
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] == 1:
            raise ToolHTTPError(429, "rate_limited", "slow down")
        return "ok"

    executor.run(flaky)
    assert [a.outcome for a in executor.attempts] == ["retryable_error", "ok"]
    assert executor.attempts[0].status == 429
    assert executor.attempts[0].error_type == "ToolHTTPError"
    assert executor.attempts[0].slept_seconds is not None
    assert len(executor.slept_sequence()) == 1


def test_max_attempts_of_one_means_no_retry_at_all() -> None:
    policy = RetryPolicy(
        max_attempts=1,
        backoff_seconds=0.5,
        backoff_multiplier=2.0,
        jitter=False,
        retry_on_http_status=[429],
        retry_on_error_types=[],
    )
    calls: list[int] = []
    executor = RetryExecutor(policy=policy, sleeper=lambda _: None)
    with pytest.raises(ToolHTTPError):
        executor.run(
            lambda: (calls.append(1), (_ for _ in ()).throw(ToolHTTPError(429, "e", "m")))[1]
        )
    assert len(calls) == 1
