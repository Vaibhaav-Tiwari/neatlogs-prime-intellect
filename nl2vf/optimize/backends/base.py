"""What a rollout is, and the line between what Variant B4 may see and what it may not.

Two things live here, and they are in the same module on purpose.

**A rollout** (:class:`Rollout`) is one execution of one candidate harness on one task. It
carries both the graded verdict (``passed``, ``reward`` -- derived from ground truth) and the
production-observable record (:class:`ObservableSignals`, :class:`TrajectoryView`).

**The projection** (:func:`observable_view`) is the only sanctioned way to turn a rollout into
something Variant B4's selector may read. SPEC.md §3 invariant 3 restricts test-time reranking
on the unseen holdout to production-observable signals -- Layer 1 runtime Detection/schema
checks plus an answer-blind judge reading candidate trajectories -- and forbids it from ever
touching Layer 2's withheld assertions.

The enforcement is a type, not a rule. :class:`CandidateView` is a frozen dataclass with no
field derived from ground truth: no ``passed``, no ``reward``, no expected state, no tool
*results*. A selector that wanted the oracle would have to change its own signature, which is
a visible act in review, rather than reading a field that happened to be in scope. The two
leak paths this project found the hard way are both of the "field that happened to be in
scope" kind:

1. ``best-of-n-judge`` mounts every attempt's **collected artifacts** into the judge
   container, so anything declared in ``TaskData.artifacts`` is visible to the judge -- stage
   withheld material with ``Task.stage_verifier`` instead (SPEC.md §9.3 clause 3a).
2. ``ScoreConfig`` defaults to ``task_weight=0.0, judge_weight=1.0``, which makes the judge
   the entire reward and zeroes Layer 1 -- the arm named "Layer 1 plus an answer-blind judge"
   silently becomes "judge only" (clause 3b).

And the trap that is not a leak path but a selector bug with the same consequence:
``best-of-n``'s own ``best`` metric is the **argmax of the full reward**, Layer 2 included.
That is the oracle reference ceiling (:attr:`~nl2vf.contracts.VariantId.ORACLE_CEILING`), and
using it to pick B4's winner would be oracle selection wearing the name of a built-in metric.
:func:`observable_view` cannot express it, because no field of :class:`CandidateView` carries
a reward.

Isolated grading is unavailable in this sandbox (SPEC.md §9.16 Q3), so Layer 2 is protected
**by placement** rather than by a sandbox boundary. That makes this projection the load-bearing
control rather than a convenience.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from pydantic import JsonValue

from nl2vf.contracts import RewardLayer, TokenUsage, TraceClass
from nl2vf.optimize.admission import AdmittedInputs, OptimizationTask
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.surfaces import Surface

__all__ = [
    "BackendCapabilities",
    "CandidateView",
    "ObservableSignals",
    "Rollout",
    "RolloutBackend",
    "RolloutBatch",
    "TrajectoryView",
    "observable_view",
]


@dataclass(frozen=True, slots=True)
class ObservableSignals:
    """Layer-1-shaped signals a production runtime sees without any ground truth.

    Every field is something the runtime itself records while the agent works: whether the
    arguments passed the tool's own JSON Schema, whether a declared ``pre_tool_validator``
    refused the call, whether the declared retry budget was exhausted, whether the agent
    produced a final answer at all. SPEC.md §3 invariant 3 permits exactly this class of
    signal at B4 selection time.

    None of it consults expected state, a ground-truth oracle, ``private_tests.py``, or the
    *contents* of a tool result. The last exclusion is the subtle one: a tool result can
    contain the answer (an order's true total, say), so results are counted and classified
    here but never carried.

    :attr:`detection_signatures_fired` is the hook for genuine Neatlogs Detection parity.
    It is empty and :attr:`detection_parity_available` is ``False`` unless a backend was given
    a Layer 1 translation from Subsystem D. That default is deliberate: SPEC.md §9.6 records
    that all 15 Detections in this project are ``type: "code"`` and LLM-evaluated, so free
    deterministic parity does **not** hold for them, and a backend that invented a signature
    would be reporting a Detection that production does not have.
    """

    tool_calls: int = 0
    dispatched_calls: int = 0
    schema_rejections: int = 0
    """Calls refused by the tool's declared JSON Schema before dispatch (Tier 3 boundary)."""

    blocking_validator_refusals: int = 0
    """Calls refused before dispatch by a declared *blocking* ``pre_tool_validator``."""

    validator_violations: int = 0
    """Declared validators that reported a violation, blocking or not."""

    violated_validator_names: tuple[str, ...] = ()
    tool_errors: int = 0
    """Dispatched calls that came back as an error."""

    transient_errors: int = 0
    """Dispatched calls that failed with a retryable status (429/5xx) or a declared error type."""

    retried_attempts: int = 0
    """Attempts beyond the first, across the episode, under the declared retry policy."""

    retry_budget_exhausted: int = 0
    """Calls that used the whole declared retry budget and still failed."""

    produced_final_answer: bool = False
    stop_reason: str | None = None
    model_calls: int = 0
    detection_signatures_fired: tuple[str, ...] = ()
    detection_parity_available: bool = False

    @property
    def clean(self) -> bool:
        """No observable defect **attributable to the agent**.

        Nothing rejected by a schema, nothing refused by a declared guard, no guard violated,
        and a reply was produced. The cheapest production-observable discriminator, and the
        first thing B4's selector ranks on. It is not a verdict -- an agent can satisfy every
        guard and still leave the world wrong, which is exactly why Layer 2 exists and why B4
        is expected to fall short of the oracle ceiling.

        **``retry_budget_exhausted`` is deliberately excluded**, and the reason is measured.
        Agent 1's *competent* reference agent -- the one that passes every scenario -- records
        ``retry_budget_exhausted = 1`` on both transient-fault scenarios: it retried to the
        declared limit, handled the failure correctly, and passed. So budget exhaustion is
        evidence about the **world**, not about the agent, and counting it as a defect would
        conflate "a fault was injected" with "the agent mishandled it".

        Worse, as a *ranking* signal it points the wrong way: a candidate that gave up after
        one attempt records zero exhaustions and fails, while one that retried to the limit
        records one and may pass. Penalising it would rank the quitter above the recoverer.
        It is kept as a reported signal and excluded from both :attr:`clean` and the
        selector's ordering.
        """
        return (
            self.schema_rejections == 0
            and self.blocking_validator_refusals == 0
            and self.validator_violations == 0
            and self.produced_final_answer
        )

    def as_payload(self) -> dict[str, JsonValue]:
        """JSON-serializable form. Safe to log: carries nothing privileged by construction."""
        return {
            "tool_calls": self.tool_calls,
            "dispatched_calls": self.dispatched_calls,
            "schema_rejections": self.schema_rejections,
            "blocking_validator_refusals": self.blocking_validator_refusals,
            "validator_violations": self.validator_violations,
            "violated_validator_names": list(self.violated_validator_names),
            "tool_errors": self.tool_errors,
            "transient_errors": self.transient_errors,
            "retried_attempts": self.retried_attempts,
            "retry_budget_exhausted": self.retry_budget_exhausted,
            "produced_final_answer": self.produced_final_answer,
            "stop_reason": self.stop_reason,
            "model_calls": self.model_calls,
            "detection_signatures_fired": list(self.detection_signatures_fired),
            "detection_parity_available": self.detection_parity_available,
        }


@dataclass(frozen=True, slots=True)
class TrajectoryView:
    """An answer-blind rendering of what the agent did.

    What the §3.3 "answer-blind judge reading candidate trajectories and policy rules" is
    allowed to read: the ordered tool calls with their *arguments*, whether each was
    dispatched / blocked / schema-rejected, the error class where there was one, and the
    agent's final message to the user.

    **Tool result payloads are excluded**, and that is the point. A result can contain the
    answer the judge is not allowed to know -- the order's true total, the policy's real
    window, the post-episode row -- so including results would make an "answer-blind" judge
    sighted while every name in the code still said blind.
    """

    steps: tuple[dict[str, JsonValue], ...] = ()
    final_response: str | None = None
    stop_reason: str | None = None
    user_turns: int = 0

    def as_payload(self) -> dict[str, JsonValue]:
        return {
            "steps": [dict(step) for step in self.steps],
            "final_response": self.final_response,
            "stop_reason": self.stop_reason,
            "user_turns": self.user_turns,
        }


@dataclass(frozen=True, slots=True)
class Rollout:
    """One execution of one candidate harness on one task.

    Carries both the graded verdict and the observable record. Never hand a ``Rollout`` to a
    B4 selector -- project it with :func:`observable_view` first.
    """

    task: OptimizationTask
    trial_index: int
    passed: bool
    """PRIVILEGED. Derived from ground truth / reward Layer 2. Never reaches a B4 selector."""

    reward: float
    """PRIVILEGED. The composite reward, Layer 2 included. Never reaches a B4 selector."""

    observable: ObservableSignals
    trajectory: TrajectoryView
    harness_version: int
    candidate_id: str = "baseline"
    """Which candidate harness produced this rollout; ``"baseline"`` for the parent."""

    layer_scores: dict[RewardLayer, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    tokens: TokenUsage | None = None
    error: str | None = None
    """Set when the rollout itself failed to execute, as distinct from the agent failing."""

    @property
    def trace_class(self) -> TraceClass:
        """The 2x2 class of this rollout, through the contract's sanctioned constructor."""
        return self.task.classify(passed=self.passed)

    def with_candidate(self, candidate_id: str) -> Rollout:
        return replace(self, candidate_id=candidate_id)


@dataclass(frozen=True, slots=True)
class CandidateView:
    """Everything Variant B4's selector may read about one candidate. Nothing else.

    Deliberately *not* a subset-by-convention of :class:`Rollout`: it is a separate type with
    no reward, no pass flag, no expected state and no tool results, so a selector cannot read
    privileged ground truth by accident. Widening it is a reviewable change to this file, and
    ``tests/test_optimize_invariant3.py`` asserts the field set against a frozen allowlist --
    a new field that correlates with the answer fails that test rather than shipping.
    """

    task_id: str
    candidate_id: str
    trial_index: int
    observable: ObservableSignals
    trajectory: TrajectoryView
    latency_ms: float = 0.0
    cost_usd: float = 0.0


def observable_view(rollout: Rollout) -> CandidateView:
    """Project a rollout down to what invariant 3 permits a B4 selector to see.

    The one sanctioned narrowing. ``passed``, ``reward`` and ``layer_scores`` are dropped
    here and nowhere else, so there is a single line of code to audit.
    """
    return CandidateView(
        task_id=rollout.task.task_id,
        candidate_id=rollout.candidate_id,
        trial_index=rollout.trial_index,
        observable=rollout.observable,
        trajectory=rollout.trajectory,
        latency_ms=rollout.latency_ms,
        cost_usd=rollout.cost_usd,
    )


@dataclass(frozen=True, slots=True)
class RolloutBatch:
    """The rollouts a backend produced for one candidate, plus what they cost."""

    candidate_id: str
    harness_version: int
    rollouts: tuple[Rollout, ...]
    cost_usd: float = 0.0
    latency_ms_total: float = 0.0

    def __len__(self) -> int:
        return len(self.rollouts)

    def for_task(self, task_id: str) -> tuple[Rollout, ...]:
        return tuple(r for r in self.rollouts if r.task.task_id == task_id)


@dataclass(frozen=True, slots=True)
class BackendCapabilities:
    """What a backend can actually evaluate, declared rather than assumed.

    :attr:`validator_names` is the one that bites. Workload 1 binds each declared
    ``pre_tool_validator`` to a deterministic implementation by name and **refuses to start**
    if the harness declares one it cannot evaluate
    (``UnimplementedValidatorError``: "a declared guard that cannot be evaluated would fail
    open and the trace would show a guard that never fired"). So Variant B3 cannot invent
    validator names: its guardrail mutations are confined to retargeting, reordering,
    re-texting, toggling ``blocking`` and removing the names the backend implements. That is a
    real, measured limit on B3's search space, and B3 reports it rather than discovering it as
    a crash mid-run.
    """

    name: str
    surfaces: tuple[Surface, ...]
    """Surfaces this backend claims to read. Claims are checked by the reachability probe."""

    validator_names: frozenset[str] | None = None
    """Validator names the backend can evaluate; ``None`` means unconstrained."""

    deterministic: bool = False
    """True when identical inputs produce identical rollouts with no inference and no network."""

    estimated_usd_per_rollout: float = 0.0
    requires_network: bool = False


@runtime_checkable
class RolloutBackend(Protocol):
    """How a candidate harness is evaluated. The seam between optimizers and execution.

    Optimizers are written entirely against this protocol, so the same B2/B3/B4 code runs
    against the deterministic reference agents (auditable, free) and against a compiled
    ``verifiers`` taskset under ``vf-run`` (the §6 evaluation path) without branching.
    """

    @property
    def capabilities(self) -> BackendCapabilities: ...

    def observe_harness(self, spec: object) -> object:
        """What this backend derives from a harness spec, for the reachability probe.

        Must be *derived* -- the rendered prompt, the tool definitions as the model receives
        them, the bound validator chain, the retry plan -- and never the spec echoed back.
        See :func:`nl2vf.optimize.surfaces.probe_reachability`'s negative control.
        """
        ...

    def run(
        self,
        spec: object,
        inputs: AdmittedInputs,
        *,
        trials: int = 1,
        candidate_id: str = "baseline",
        budget: Budget | None = None,
    ) -> RolloutBatch:
        """Evaluate ``spec`` on ``inputs``, ``trials`` times per task."""
        ...


def summarize_signals(rollouts: Sequence[Rollout]) -> dict[str, float]:
    """Mean observable signals across rollouts. Used in reports and the research log."""
    if not rollouts:
        return {}
    count = float(len(rollouts))
    return {
        "mean_tool_calls": sum(r.observable.tool_calls for r in rollouts) / count,
        "mean_schema_rejections": sum(r.observable.schema_rejections for r in rollouts) / count,
        "mean_validator_violations": (
            sum(r.observable.validator_violations for r in rollouts) / count
        ),
        "mean_retried_attempts": sum(r.observable.retried_attempts for r in rollouts) / count,
        "observably_clean_rate": sum(1 for r in rollouts if r.observable.clean) / count,
    }
