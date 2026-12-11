"""Rollout backend over Workload 1: the real production agent loop, driven by a candidate spec.

This is the backend that runs end to end today, and it is the strongest available answer to
invariant 1, because it is not a simulation of the production path -- it *is* the production
path. ``workloads.ops_sql_agent`` loads ``harness_spec.yaml`` at runtime and renders all five
inference-time surfaces from it: the system prompt verbatim, exemplars into the system message,
tool schemas and descriptions to the model, the declared ``pre_tool_validators`` through a
registry that **refuses to start** on a validator it cannot evaluate, and the declared
``retry_policy`` through the retry executor. Hand it a candidate harness and it answers with
real pass/fail against Agent 1's deterministic ground-truth oracle.

Three agents, by :class:`AgentKind`:

* ``COMPETENT`` and ``CARELESS`` are Agent 1's deterministic reference agents. They decide
  from conversation state rather than replaying a script, so they *respond* to a harness
  mutation -- a raised retry budget really does change what the careless agent does about a
  transient 429. Zero inference, zero network, byte-reproducible, and therefore the backend an
  auditor can re-run from a clean clone. They are also the only honest way to iterate an
  evolutionary loop under a $2 ceiling.
* ``LIVE`` is ``claude-haiku-4-5-20251001`` through ``$ANTHROPIC_BASE_URL`` (SPEC.md §9.17).
  Costs real money, so it requires an explicit :class:`~nl2vf.optimize.budget.Budget`.

**What the reference agents are and are not.** They are a *fixed adversary* defined by another
agent against ground truth defined by that same agent, which is what makes them a usable
optimization target: this subsystem cannot move the goalposts. They are **not** the baseline
the §6 matrix reports -- that is Variant A on a live model, where the measured split was
roughly 7 ``incident`` + 5 ``chaos_survived`` + 12 ``control_pass``. An improvement measured
against ``CARELESS`` is evidence that a harness mutation fixes a named, reproducible failure
mode; it is not a holdout result, and :mod:`nl2vf.optimize.metrics` labels it accordingly.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import enum
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from nl2vf.contracts import (
    HarnessSpec,
    PreToolValidator,
    RewardLayer,
    TokenUsage,
    WorkloadId,
)
from nl2vf.optimize.admission import AdmittedInputs, OptimizationTask
from nl2vf.optimize.backends.base import (
    BackendCapabilities,
    ObservableSignals,
    Rollout,
    RolloutBatch,
    TrajectoryView,
)
from nl2vf.optimize.budget import Budget, estimate_message_cost
from nl2vf.optimize.surfaces import B3_SURFACES

__all__ = [
    "AgentKind",
    "DEFAULT_CORPUS_SEEDS",
    "Workload1Backend",
    "corpus_tasks",
    "observe_workload1_harness",
    "supported_validator_names",
]

DEFAULT_CORPUS_SEEDS: tuple[int, ...] = (1, 2, 3, 4, 5)
"""The five seeds of the committed corpus: 24 scenarios x 5 seeds = 120 episodes."""


def _no_sleep(_seconds: float) -> None:
    """Skip the declared retry backoff. See :attr:`Workload1Backend.sleep_backoff`."""


class AgentKind(enum.StrEnum):
    """Which agent drives the episodes."""

    COMPETENT = "competent"
    """Agent 1's reference agent that follows the declared prompt correctly. Free, deterministic.

    Useful as a *ceiling* check rather than an optimization target: it already passes every
    chaos scenario, so against it every chaos task is ``chaos_survived`` and there is no
    optimization signal at all (``ScenarioBaselineSummary.saturation_candidate``).
    """

    CARELESS = "careless"
    """Agent 1's reference agent with realistic blind spots. Free, deterministic, and fails.

    Its blind spots are each a failure a real agent exhibits: it does not retry once the
    declared budget is spent, trusts a ``served_from_cache`` policy read, treats a retrieval
    array as complete, sizes refunds from whatever evidence it has, ignores
    ``requires_human_above_cents``, and omits the optional ``idempotency_key``. Four of the
    five mutation surfaces can address one of those directly, which is what makes it a real
    optimization target rather than a strawman.
    """

    LIVE = "live"
    """``claude-haiku-4-5-20251001`` via ``$ANTHROPIC_BASE_URL``. Bills; needs a Budget."""

    @property
    def deterministic(self) -> bool:
        return self is not AgentKind.LIVE


def supported_validator_names(candidates: Sequence[str]) -> frozenset[str]:
    """Which of ``candidates`` Workload 1 can actually evaluate, probed through its own API.

    ``ValidatorRegistry.from_spec`` raises ``UnimplementedValidatorError`` for a declared
    validator with no deterministic implementation, so capability is probed one name at a
    time rather than by reading the module's private implementation table -- which would
    silently go stale the moment that table moved.

    This is the hard constraint on Variant B3's guardrail surface: B3 **cannot invent a
    validator name**, because the production agent refuses to start on one. Its guardrail
    mutations are confined to the names below.
    """
    from workloads.ops_sql_agent.validators import UnimplementedValidatorError, ValidatorRegistry

    supported: set[str] = set()
    for name in candidates:
        probe = PreToolValidator(
            name=name,
            tool="*",
            condition="capability probe",
            on_violation="capability probe",
        )
        try:
            ValidatorRegistry.from_spec([probe])
        except UnimplementedValidatorError:
            continue
        supported.add(name)
    return frozenset(supported)


def observe_workload1_harness(spec: HarnessSpec) -> dict[str, Any]:
    """What Workload 1 derives from a harness spec. The input to the reachability probe.

    Five entries, one per invariant-1 surface, each obtained from the *same* code path an
    episode uses -- never a reconstruction:

    * ``model_surface`` is ``workloads.ops_sql_agent.agent.render_model_surface``, the single
      model-facing rendering path, which covers the system prompt, the exemplars (production
      folds them into the system message) and the tool definitions.
    * ``validator_chain`` is the bound :class:`ValidatorRegistry`'s own per-tool ordering, so
      a retargeted, reordered, re-texted or un-blocked validator shows up here.
    * ``retry_plan`` is the retry executor's declared attempt schedule, including the per-
      attempt backoff it computes, so a changed multiplier is visible and not just a changed
      attempt count.

    The two non-model surfaces are listed separately and deliberately: they are invisible to
    any comparison of what the model is *shown*, and they are exactly the two that once
    reached the compiled task not at all with every presence test green.
    """
    from workloads.ops_sql_agent.agent import render_model_surface
    from workloads.ops_sql_agent.retry import RetryExecutor
    from workloads.ops_sql_agent.validators import ValidatorRegistry

    registry = ValidatorRegistry.from_spec(spec.pre_tool_validators)
    chain = {
        tool.name: [
            {
                "name": declared.name,
                "blocking": declared.blocking,
                "on_violation": declared.on_violation,
                "condition": declared.condition,
            }
            for declared in registry.for_tool(tool.name)
        ]
        for tool in spec.tools
    }

    executor = RetryExecutor(spec.retry_policy)
    policy = spec.retry_policy
    retry_plan = {
        "max_attempts": policy.max_attempts,
        "retry_on_http_status": sorted(policy.retry_on_http_status),
        "retry_on_error_types": sorted(policy.retry_on_error_types),
        "jitter": policy.jitter,
        # Sleep schedule as the executor itself computes it, rather than re-deriving the
        # formula here: a changed backoff multiplier has to change this list.
        "backoff_schedule": [
            round(float(executor.delay_for(attempt)), 6)
            for attempt in range(1, policy.max_attempts + 1)
        ],
    }

    return {
        "model_surface": render_model_surface(spec),
        "validator_chain": chain,
        "retry_plan": retry_plan,
    }


def corpus_tasks(
    *,
    seeds: Sequence[int] = DEFAULT_CORPUS_SEEDS,
    scenario_names: Sequence[str] | None = None,
) -> tuple[OptimizationTask, ...]:
    """Build the Workload 1 task list: every scenario crossed with every seed.

    ``chaos`` comes from the scenario's declared role, so the Incident Fix Rate denominator
    (chaos scenarios) and the Control Retention denominator (their matched controls) are
    derived from Agent 1's catalogue rather than restated here. A task id is
    ``ops_sql_agent:<scenario>:seed<N>`` -- the workload's own stable episode id, which keeps
    the holdout lock, the episode manifest and these tasks speaking one vocabulary.
    """
    from workloads.ops_sql_agent.episode import episode_id_for
    from workloads.ops_sql_agent.scenarios import SCENARIOS, Role, get_scenario

    scenarios = (
        [get_scenario(name) for name in scenario_names]
        if scenario_names is not None
        else list(SCENARIOS)
    )
    return tuple(
        OptimizationTask(
            task_id=episode_id_for(scenario.name, seed),
            chaos=scenario.role is Role.CHAOS,
            scenario_id=scenario.name,
            seed=seed,
            workload=WorkloadId.OPS_SQL_AGENT,
            # Carried from the catalogue, never derived here: the scenario catalogue owns the
            # name-to-identity mapping, and nothing under nl2vf/ may compute a second key.
            opaque_scenario_id=scenario.opaque_scenario_id,
        )
        for scenario in scenarios
        for seed in seeds
    )


def _signals_from_trajectory(trajectory: Any, max_attempts: int) -> ObservableSignals:
    """Project Workload 1's ``Trajectory`` onto production-observable signals only.

    Everything read here is something the runtime records while the agent works: the schema
    verdict, the validator outcomes, the retry attempts, the error class, whether a final
    message was produced. Tool result *payloads* are read only to the extent of ``call.ok``,
    never for their contents -- a result can carry the answer.
    """
    calls = list(trajectory.calls)
    violated = list(trajectory.violated_validators())
    transient = sum(
        1
        for call in calls
        if call.dispatched
        and not call.ok
        and (isinstance(call.http_status, int) and call.http_status >= 429)
    )
    exhausted = sum(
        1 for call in calls if not call.ok and len(call.retry_attempts) >= max(1, max_attempts)
    )
    return ObservableSignals(
        tool_calls=len(calls),
        dispatched_calls=sum(1 for call in calls if call.dispatched),
        schema_rejections=sum(1 for call in calls if call.schema_error is not None),
        blocking_validator_refusals=sum(1 for call in calls if call.blocked_by is not None),
        validator_violations=len(violated),
        violated_validator_names=tuple(dict.fromkeys(violated)),
        tool_errors=sum(1 for call in calls if call.dispatched and not call.ok),
        transient_errors=transient,
        retried_attempts=int(trajectory.retry_count()),
        retry_budget_exhausted=exhausted,
        produced_final_answer=bool(trajectory.final_response),
        stop_reason=trajectory.stop_reason,
        model_calls=int(trajectory.llm_calls),
        detection_signatures_fired=(),
        # No Neatlogs Detection translation is wired in here. SPEC.md §9.6: every Detection in
        # this project is `type: "code"` and LLM-evaluated, so free deterministic parity does
        # not hold for them, and inventing a signature would report a Detection production
        # does not have. The signals above are Layer-1-shaped (schema + declared guards), which
        # is what SPEC.md §3 invariant 3 permits; they are not Detection parity, and saying so
        # is cheaper than a plausible number.
        detection_parity_available=False,
    )


def _trajectory_view(trajectory: Any) -> TrajectoryView:
    """Render the answer-blind trajectory the B4 judge may read.

    Built from the workload's own ``as_manifest_payload()``, which carries each call's tool,
    arguments, dispatch verdict, error class and violations -- and **no tool result payloads**.
    That omission is what makes the view answer-blind, so it is asserted in
    ``tests/test_optimize_invariant3.py`` rather than relied upon.
    """
    payload = trajectory.as_manifest_payload()
    return TrajectoryView(
        steps=tuple(payload.get("calls", ())),
        final_response=payload.get("final_response"),
        stop_reason=payload.get("stop_reason"),
        user_turns=int(payload.get("user_turns_delivered", 0) or 0),
    )


@dataclass(slots=True)
class Workload1Backend:
    """Evaluate candidate harnesses by running Workload 1 episodes.

    Args:
        agent: which agent drives the episodes. Defaults to the careless reference agent --
            the free, deterministic, genuinely failing target.
        model: model id for :attr:`AgentKind.LIVE`. Ignored otherwise.
        max_steps: agent-loop step cap per episode.
        seeds: default seeds for :func:`corpus_tasks`-style helpers.
    """

    agent: AgentKind = AgentKind.CARELESS
    model: str = "claude-haiku-4-5-20251001"
    max_steps: int | None = None
    max_tokens: int = 2048
    sleep_backoff: bool | None = None
    """Whether to actually sleep the declared retry backoff. ``None`` = only when billing.

    Default ``False`` for the deterministic reference agents, and the reason is a defect this
    flag exists to fix. The retry executor sleeps ``backoff_seconds * multiplier ** n``, so a
    Variant B3 mutation that *raises* ``max_attempts`` adds real wall-clock sleep -- and the
    §5.F.3 acceptance rule's latency clause then rejects the mutation **for the thing it
    changed**, in a unit that is pure test overhead rather than production cost. Measured: on
    a 4-task subset, the retry fix took mean latency 1047ms -> 2052ms (1.96x) and was rejected
    despite fixing 2 of 2 chaos tasks with both controls retained. On the 24-task corpus the
    same mutation passed, because the sleeps were diluted across 22 fault-free tasks -- so the
    verdict depended on the task mix, which is worse than either answer.

    With no-op sleep the measured latency is compute, which is what the clause is about. The
    sleep is behaviour-neutral: the world clock is seeded rather than wall-clock, and no
    observable signal reads ``RetryAttempt.slept_seconds``.
    ``tests/optimize/test_backends.py`` asserts pass/fail is identical either way.
    """
    _validator_names: frozenset[str] | None = field(default=None, init=False, repr=False)

    @property
    def capabilities(self) -> BackendCapabilities:
        if self._validator_names is None:
            # Probe against the names the committed artifact declares, which is the only set a
            # B3 mutation can legitimately draw from.
            from nl2vf.harness import load_harness_spec

            try:
                declared = [v.name for v in load_harness_spec().pre_tool_validators]
            except (FileNotFoundError, OSError):  # pragma: no cover - repo always has one
                declared = []
            self._validator_names = supported_validator_names(declared)
        return BackendCapabilities(
            name=f"workload1/ops_sql_agent[{self.agent.value}]",
            surfaces=B3_SURFACES,
            validator_names=self._validator_names,
            deterministic=self.agent.deterministic,
            estimated_usd_per_rollout=0.0 if self.agent.deterministic else 0.02,
            requires_network=not self.agent.deterministic,
        )

    def observe_harness(self, spec: HarnessSpec) -> dict[str, Any]:
        return observe_workload1_harness(spec)

    def _llm_factory(self) -> Callable[[Any, int], Any]:
        from workloads.ops_sql_agent.llm import AnthropicLLMClient
        from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory

        if self.agent is AgentKind.COMPETENT:
            return competent_factory
        if self.agent is AgentKind.CARELESS:
            return careless_factory

        client = AnthropicLLMClient(model=self.model, max_tokens=self.max_tokens)

        def live_factory(scenario: Any, seed: int) -> Any:
            return client

        return live_factory

    def run(
        self,
        spec: HarnessSpec,
        inputs: AdmittedInputs,
        *,
        trials: int = 1,
        candidate_id: str = "baseline",
        budget: Budget | None = None,
    ) -> RolloutBatch:
        """Run every admitted task ``trials`` times against ``spec``.

        ``spec`` is passed to :class:`EpisodeRunner` directly rather than written to disk
        first, so candidate evaluation never touches the committed artifact: only the accepted
        winner is written back, through
        :func:`nl2vf.optimize.writeback.write_back`.

        Raises:
            nl2vf.optimize.budget.BudgetExceeded: before the first provider call, when the
                agent bills and no budget permits it.
            ValueError: if a task carries no ``scenario_id``/``seed``, which this backend
                needs to materialize an episode.
        """
        from workloads.ops_sql_agent.episode import EpisodeRunner
        from workloads.ops_sql_agent.scenarios import get_scenario

        if trials < 1:
            raise ValueError(f"trials must be >= 1, got {trials}")

        live = self.agent is AgentKind.LIVE
        if live:
            if budget is None:
                raise ValueError(
                    "AgentKind.LIVE bills real money; pass an explicit Budget(ceiling_usd=...) "
                    "so the run stops before the ceiling rather than after it. The "
                    "deterministic reference agents need no budget."
                )
            budget.require_paid(
                f"{len(inputs) * trials} live episode(s) of "
                f"workload1/ops_sql_agent on {self.model}"
            )

        sleep_backoff = (
            self.sleep_backoff if self.sleep_backoff is not None else not self.agent.deterministic
        )
        runner_kwargs: dict[str, Any] = {
            "llm_factory": self._llm_factory(),
            "spec": spec,
            "session": None,
            "verify_delivery": False,
            "require_observable_clock": False,
            "manifest_path": None,
        }
        if not sleep_backoff:
            runner_kwargs["sleeper"] = _no_sleep
        if self.max_steps is not None:
            runner_kwargs["max_steps"] = self.max_steps
        runner = EpisodeRunner(**runner_kwargs)

        rollouts: list[Rollout] = []
        batch_cost = 0.0
        batch_latency = 0.0

        for task in inputs.tasks:
            if task.scenario_id is None or task.seed is None:
                raise ValueError(
                    f"task {task.task_id!r} carries no scenario_id/seed, so Workload 1 cannot "
                    f"materialize an episode for it. Build tasks with corpus_tasks()."
                )
            scenario = get_scenario(task.scenario_id)
            for trial in range(trials):
                token: int | None = None
                if live and budget is not None:
                    # Reserved per episode, before the first provider call of that episode, so
                    # the run stops at a task boundary with a clean partial result rather than
                    # mid-conversation.
                    estimate = estimate_message_cost(
                        self.model,
                        prompt_chars=len(spec.system_prompt) + 4_000,
                        max_output_tokens=self.max_tokens,
                        calls=max(1, self.max_steps or 12),
                    )
                    token = budget.reserve(estimate)

                started = time.perf_counter()
                error: str | None = None
                try:
                    result = runner.run(scenario, task.seed)
                except Exception as exc:  # noqa: BLE001 - recorded as a failed rollout
                    elapsed_ms = (time.perf_counter() - started) * 1000.0
                    error = f"{type(exc).__name__}: {exc}"
                    if token is not None and budget is not None:
                        budget.settle(token, 0.0)
                    rollouts.append(
                        Rollout(
                            task=task,
                            trial_index=trial,
                            passed=False,
                            reward=0.0,
                            observable=ObservableSignals(),
                            trajectory=TrajectoryView(),
                            harness_version=spec.version,
                            candidate_id=candidate_id,
                            latency_ms=elapsed_ms,
                            error=error,
                        )
                    )
                    batch_latency += elapsed_ms
                    continue

                elapsed_ms = (time.perf_counter() - started) * 1000.0
                batch_latency += elapsed_ms

                usage: TokenUsage | None = None
                cost = 0.0
                if token is not None and budget is not None:
                    # The workload's trajectory records call counts, not provider usage, so the
                    # reservation is settled at its own estimate rather than at a number this
                    # backend cannot observe. Over-reserving is the safe direction.
                    settled = budget.reserved.get(token, 0.0)
                    budget.settle(token, settled)
                    cost = settled
                elif budget is not None:
                    budget.record_free()
                batch_cost += cost

                signals = _signals_from_trajectory(
                    result.trajectory, spec.retry_policy.max_attempts
                )
                rollouts.append(
                    Rollout(
                        task=task,
                        trial_index=trial,
                        passed=bool(result.passed),
                        reward=1.0 if result.passed else 0.0,
                        observable=signals,
                        trajectory=_trajectory_view(result.trajectory),
                        harness_version=spec.version,
                        candidate_id=candidate_id,
                        # Workload 1's ground-truth checker is a post-episode state assertion:
                        # exactly reward Layer 2's job (SPEC.md §5 Subsystem D). Recorded under
                        # that layer so nothing downstream can mistake it for an observable.
                        layer_scores={RewardLayer.ISOLATED_STATE_ASSERTIONS: (
                            1.0 if result.passed else 0.0
                        )},
                        cost_usd=cost,
                        latency_ms=elapsed_ms,
                        tokens=usage,
                    )
                )

        return RolloutBatch(
            candidate_id=candidate_id,
            harness_version=spec.version,
            rollouts=tuple(rollouts),
            cost_usd=batch_cost,
            latency_ms_total=batch_latency,
        )
