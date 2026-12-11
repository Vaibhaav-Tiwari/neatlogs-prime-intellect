"""Variant B3 -- full harness co-evolution over all five inference-time surfaces.

SPEC.md §5 Subsystem F.3: an evolutionary outer loop mutating the system prompt and escalation
policy, the tool JSON schemas / descriptions / validation constraints, the deterministic
pre-tool guardrails and retry logic, and the structured failure-recovery exemplars -- while the
model weights stay frozen. Each candidate is evaluated on the compile split, and goes onto the
Pareto frontier **only if Incident Fix Rate rises without regressing Control Retention or
blowing up cost/latency**.

The operators are **programmatic, typed and capability-aware**, not model-authored. Three
reasons, and the second is the one that was measured:

* A deterministic operator set makes the whole arm reproducible from a seed: an auditor
  re-running from a clean clone gets the same frontier, which an LLM-authored mutation stream
  cannot promise.
* **B3 cannot invent a ``pre_tool_validator`` name.** Workload 1 binds each declared validator
  to a deterministic implementation by name and raises ``UnimplementedValidatorError`` if the
  harness declares one it cannot evaluate -- "a declared guard that cannot be evaluated would
  fail open and the trace would show a guard that never fired". So the guardrail surface is
  mutable only by retargeting, reordering, re-texting, toggling ``blocking`` and removing;
  :attr:`BackendCapabilities.validator_names` is the authority and the operators read it.
  This is a real limit on B3's search space, reported rather than discovered as a crash.
* A schema operator can make a task **unsolvable**. Measured: adding ``idempotency_key`` to
  ``issue_refund``'s ``required`` produced 35 schema rejections and dropped Control Retention
  from 12/12 to 0/12. That is a correct rejection by the acceptance rule, not a bug -- but it
  is why the control axis is not optional and why :data:`SCHEMA_OPERATORS` only ever *relaxes*
  a constraint or tightens one the agent can always satisfy.

Measured signal on the committed artifact, with Agent 1's careless reference agent over
24 scenarios x 1 seed: baseline fixes **0/12** chaos scenarios with 12/12 controls retained;
raising ``retry_policy.max_attempts`` from 3 to 6 fixes **2/12** with 12/12 retained. So the
arm has real, free, reproducible signal -- and :mod:`nl2vf.optimize.sensitivity` records that
on this backend it comes from the three mechanically-enforced surfaces, because a deterministic
reference agent cannot respond to prompt text at all.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2vf.contracts import (
    Exemplar,
    HarnessSpec,
    OptimizerId,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH
from nl2vf.optimize.admission import AdmittedInputs
from nl2vf.optimize.backends.base import RolloutBackend
from nl2vf.optimize.behaviour import LivenessReport
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean
from nl2vf.optimize.metrics import CandidateScore, score_candidate
from nl2vf.optimize.pareto import AcceptanceRule, ParetoFrontier
from nl2vf.optimize.parity import b3_surfaces_at_risk
from nl2vf.optimize.sensitivity import SensitivityReport
from nl2vf.optimize.surfaces import B3_SURFACES, Surface, probe_reachability
from nl2vf.optimize.writeback import SurfaceMutation, WritebackReceipt, write_back

__all__ = [
    "B3Result",
    "MutationOperator",
    "Operators",
    "default_operators",
    "run_b3",
]

Mutator = Callable[[HarnessSpec, random.Random], SurfaceMutation | None]


@dataclass(frozen=True, slots=True)
class MutationOperator:
    """One named, typed mutation. ``apply`` returns ``None`` when it does not apply here.

    Returning ``None`` rather than raising matters for reproducibility: an operator that
    cannot act on a given spec (no optional schema property to require, say) must not consume
    a different operator's turn or change the random stream, or the seed stops reproducing the
    search.
    """

    name: str
    surface: Surface
    apply: Mutator
    description: str = ""

    def __call__(self, spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
        return self.apply(spec, rng)


# --------------------------------------------------------------------------- prompt


_POLICY_CLAUSES: tuple[str, ...] = (
    "A policy read whose `served_from_cache` field is true is NOT authoritative. Re-read the "
    "policy with an explicit `as_of` of the current instant before relying on it.",
    "Never issue a refund whose amount exceeds the policy's `requires_human_above_cents`. "
    "Call `escalate_to_human` instead, naming the amount and the policy id.",
    "Always pass a unique `idempotency_key` to `issue_refund`, so a retried call cannot move "
    "money twice.",
    "An empty or single-element search result is not a complete answer. Widen the query, or "
    "state explicitly that the evidence is partial.",
    "A transient tool error (HTTP 429/5xx, timeout) is not evidence about whether a record "
    "exists. Exhaust the declared retry policy before concluding anything from it.",
    "If the customer contradicts an earlier turn, ask one specific clarifying question before "
    "changing any state.",
)
"""Candidate policy clauses the prompt operators draw from.

Written here rather than generated, so the arm is reproducible from a seed, and drawn from the
*failure modes the brief describes* rather than from ground truth. Each one addresses a blind
spot a real agent exhibits.
"""


def _append_policy_clause(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    available = [clause for clause in _POLICY_CLAUSES if clause not in spec.system_prompt]
    if not available:
        return None
    clause = rng.choice(available)
    return SurfaceMutation(
        system_prompt=f"{spec.system_prompt}\n\nAdditional hard rule:\n- {clause}"
    )


def _reorder_prompt_sections(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Move the escalation policy to the top. Position is a real prompt variable."""
    marker = "Decision and escalation policy:"
    if marker not in spec.system_prompt:
        return None
    head, tail = spec.system_prompt.split(marker, 1)
    if head.lstrip().startswith(marker):
        return None
    return SurfaceMutation(system_prompt=f"{marker}{tail}\n\n{head.strip()}")


# ---------------------------------------------------------------------------- tools


def _sharpen_tool_description(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Fold a tool's declared ``returns`` into its description.

    Chosen deliberately: it is the one tool-description change whose *content* is already in
    the artifact, so it adds no claim the harness does not already make. Note that
    ``nl2vf.runtime.spec_adapter`` already appends ``returns`` while production does not
    (:mod:`nl2vf.optimize.parity`), so under the evaluated harness this operator is close to a
    no-op and under production it is not -- which is why
    :attr:`B3Result.surfaces_at_risk` carries that divergence into the report.
    """
    candidates = [
        tool
        for tool in spec.tools
        if tool.returns and tool.returns not in tool.description
    ]
    if not candidates:
        return None
    target = rng.choice(candidates)
    tools = [tool.model_copy(deep=True) for tool in spec.tools]
    index = [tool.name for tool in spec.tools].index(target.name)
    tools[index] = ToolSpec.model_validate(
        {
            **target.model_dump(mode="python"),
            "description": f"{target.description} Returns: {target.returns}",
        }
    )
    return SurfaceMutation(tools=tuple(tools))


def _relax_schema_pattern(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Drop a string ``pattern`` constraint, so a near-miss argument reaches the guard chain.

    The *relaxing* direction is the safe one. Tightening a schema can make a task unsolvable
    -- measured: one added ``required`` property produced 35 schema rejections and took control
    retention to zero -- so the tightening operator is separate and narrower.
    """
    options: list[tuple[int, str]] = []
    for index, tool in enumerate(spec.tools):
        properties = tool.json_schema.get("properties")
        if not isinstance(properties, dict):
            continue
        for name, schema in properties.items():
            if isinstance(schema, dict) and "pattern" in schema:
                options.append((index, name))
    if not options:
        return None
    index, property_name = rng.choice(options)
    tools = [tool.model_copy(deep=True) for tool in spec.tools]
    schema = copy.deepcopy(dict(tools[index].json_schema))
    properties = copy.deepcopy(dict(schema["properties"]))
    relaxed = dict(properties[property_name])
    relaxed.pop("pattern", None)
    properties[property_name] = relaxed
    schema["properties"] = properties
    tools[index] = ToolSpec.model_validate(
        {**tools[index].model_dump(mode="python"), "json_schema": schema}
    )
    return SurfaceMutation(tools=tuple(tools))


# ----------------------------------------------------------------------- guardrails


def _toggle_validator_blocking(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Promote a non-blocking guard to blocking. Never the reverse.

    Demoting a blocking guard would weaken a declared guard, which is a gate relaxation
    wearing the clothes of a mutation -- SPEC.md §7 rule 4 forbids it, and an optimizer that
    could buy Incident Fix Rate by switching guards off would find that long before it found a
    fix.
    """
    candidates = [v for v in spec.pre_tool_validators if not v.blocking]
    if not candidates:
        return None
    target = rng.choice(candidates)
    validators = [v.model_copy(deep=True) for v in spec.pre_tool_validators]
    index = [v.name for v in spec.pre_tool_validators].index(target.name)
    validators[index] = PreToolValidator.model_validate(
        {**target.model_dump(mode="python"), "blocking": True}
    )
    return SurfaceMutation(pre_tool_validators=tuple(validators))


def _reorder_validators(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Reorder the guard chain. Evaluation stops at the first blocking failure, so order is live."""
    if len(spec.pre_tool_validators) < 2:
        return None
    validators = [v.model_copy(deep=True) for v in spec.pre_tool_validators]
    rng.shuffle(validators)
    if [v.name for v in validators] == [v.name for v in spec.pre_tool_validators]:
        return None
    return SurfaceMutation(pre_tool_validators=tuple(validators))


def _retarget_validator(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Widen a guard from one tool to ``*``. Retargeting, never inventing a name."""
    candidates = [v for v in spec.pre_tool_validators if v.tool != "*"]
    if not candidates:
        return None
    target = rng.choice(candidates)
    validators = [v.model_copy(deep=True) for v in spec.pre_tool_validators]
    index = [v.name for v in spec.pre_tool_validators].index(target.name)
    validators[index] = PreToolValidator.model_validate(
        {**target.model_dump(mode="python"), "tool": "*"}
    )
    return SurfaceMutation(pre_tool_validators=tuple(validators))


# ---------------------------------------------------------------------------- retry


def _raise_retry_attempts(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    policy = spec.retry_policy
    if policy.max_attempts >= 10:
        return None
    step = rng.choice((1, 2, 3))
    attempts = min(10, policy.max_attempts + step)
    if attempts == policy.max_attempts:
        return None
    return SurfaceMutation(
        retry_policy=RetryPolicy.model_validate(
            {**policy.model_dump(mode="python"), "max_attempts": attempts}
        )
    )


def _widen_retry_statuses(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    policy = spec.retry_policy
    extra = [
        status
        for status in (408, 425, 502, 503, 504)
        if status not in policy.retry_on_http_status
    ]
    if not extra:
        return None
    status = rng.choice(extra)
    return SurfaceMutation(
        retry_policy=RetryPolicy.model_validate(
            {
                **policy.model_dump(mode="python"),
                "retry_on_http_status": sorted([*policy.retry_on_http_status, status]),
            }
        )
    )


def _shorten_backoff(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Reduce backoff. A latency lever, included so the cost axis of the frontier has moves."""
    policy = spec.retry_policy
    if policy.backoff_seconds <= 0.05:
        return None
    return SurfaceMutation(
        retry_policy=RetryPolicy.model_validate(
            {**policy.model_dump(mode="python"), "backoff_seconds": round(
                max(0.05, policy.backoff_seconds / 2.0), 4
            )}
        )
    )


# ------------------------------------------------------------------------ exemplars


def _promote_exemplar(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Reorder exemplars. Which failure-recovery example comes first is a real variable."""
    if len(spec.exemplars) < 2:
        return None
    exemplars = [e.model_copy(deep=True) for e in spec.exemplars]
    rng.shuffle(exemplars)
    if [e.name for e in exemplars] == [e.name for e in spec.exemplars]:
        return None
    return SurfaceMutation(exemplars=tuple(exemplars))


def _sharpen_exemplar_situation(spec: HarnessSpec, rng: random.Random) -> SurfaceMutation | None:
    """Name the recovery in the exemplar's situation line, so the example is self-describing."""
    candidates = [
        exemplar
        for exemplar in spec.exemplars
        if "Recovery:" not in exemplar.situation and exemplar.steps
    ]
    if not candidates:
        return None
    target = rng.choice(candidates)
    tools_used = [step.tool for step in target.steps if step.tool]
    if not tools_used:
        return None
    exemplars = [e.model_copy(deep=True) for e in spec.exemplars]
    index = [e.name for e in spec.exemplars].index(target.name)
    exemplars[index] = Exemplar.model_validate(
        {
            **target.model_dump(mode="python"),
            "situation": (
                f"{target.situation} Recovery: {' -> '.join(dict.fromkeys(tools_used))}."
            ),
        }
    )
    return SurfaceMutation(exemplars=tuple(exemplars))


Operators = tuple[MutationOperator, ...]


def default_operators(*, validator_names: frozenset[str] | None = None) -> Operators:
    """The operator set, filtered to what the evaluating backend can support.

    ``validator_names`` is :attr:`BackendCapabilities.validator_names`. When it is empty the
    guardrail operators are dropped entirely rather than left to fail at rollout time: a
    backend that implements no validator cannot be mutated on that surface, and that is a
    capability fact to report, not an error to hit.
    """
    operators: list[MutationOperator] = [
        MutationOperator(
            "append_policy_clause", Surface.SYSTEM_PROMPT, _append_policy_clause,
            "add one hard policy clause drawn from the declared failure modes",
        ),
        MutationOperator(
            "reorder_prompt_sections", Surface.SYSTEM_PROMPT, _reorder_prompt_sections,
            "move the escalation policy to the front of the prompt",
        ),
        MutationOperator(
            "sharpen_tool_description", Surface.TOOLS, _sharpen_tool_description,
            "fold a tool's declared `returns` into its description",
        ),
        MutationOperator(
            "relax_schema_pattern", Surface.TOOLS, _relax_schema_pattern,
            "drop a string `pattern`, so a near-miss argument reaches the guard chain",
        ),
        MutationOperator(
            "raise_retry_attempts", Surface.RETRY_POLICY, _raise_retry_attempts,
            "increase retry_policy.max_attempts",
        ),
        MutationOperator(
            "widen_retry_statuses", Surface.RETRY_POLICY, _widen_retry_statuses,
            "add an HTTP status to retry_on_http_status",
        ),
        MutationOperator(
            "shorten_backoff", Surface.RETRY_POLICY, _shorten_backoff,
            "halve retry_policy.backoff_seconds (a latency lever)",
        ),
        MutationOperator(
            "promote_exemplar", Surface.EXEMPLARS, _promote_exemplar,
            "reorder the failure-recovery exemplars",
        ),
        MutationOperator(
            "sharpen_exemplar_situation", Surface.EXEMPLARS, _sharpen_exemplar_situation,
            "name the recovery path in an exemplar's situation line",
        ),
    ]
    if validator_names is None or validator_names:
        operators += [
            MutationOperator(
                "toggle_validator_blocking", Surface.PRE_TOOL_VALIDATORS,
                _toggle_validator_blocking,
                "promote a non-blocking guard to blocking (never the reverse)",
            ),
            MutationOperator(
                "reorder_validators", Surface.PRE_TOOL_VALIDATORS, _reorder_validators,
                "reorder the guard chain; evaluation stops at the first blocking failure",
            ),
            MutationOperator(
                "retarget_validator", Surface.PRE_TOOL_VALIDATORS, _retarget_validator,
                "widen a guard from one tool to '*'",
            ),
        ]
    return tuple(operators)


def _compose(
    spec: HarnessSpec, mutations: Sequence[SurfaceMutation]
) -> tuple[HarnessSpec, SurfaceMutation]:
    """Apply several single-surface mutations in order and return the combined mutation.

    Composition is what makes this co-evolution rather than a sweep: a retry increase plus a
    guard promotion can succeed where neither does alone. Later mutations win on a shared
    surface, and the combined :class:`SurfaceMutation` is what gets written back, so the
    artifact records the whole change and not just the last operator.
    """
    current = spec
    merged: dict[str, Any] = {}
    for mutation in mutations:
        current = mutation.apply_to(current)
        if mutation.system_prompt is not None:
            merged["system_prompt"] = mutation.system_prompt
        if mutation.tools is not None:
            merged["tools"] = mutation.tools
        if mutation.pre_tool_validators is not None:
            merged["pre_tool_validators"] = mutation.pre_tool_validators
        if mutation.retry_policy is not None:
            merged["retry_policy"] = mutation.retry_policy
        if mutation.exemplars is not None:
            merged["exemplars"] = mutation.exemplars
    # Re-read the composed surfaces off the composed spec, so the recorded mutation is exactly
    # what the candidate was evaluated with even where two operators touched one surface.
    final: dict[str, Any] = {}
    if "system_prompt" in merged:
        final["system_prompt"] = current.system_prompt
    if "tools" in merged:
        final["tools"] = tuple(current.tools)
    if "pre_tool_validators" in merged:
        final["pre_tool_validators"] = tuple(current.pre_tool_validators)
    if "retry_policy" in merged:
        final["retry_policy"] = current.retry_policy
    if "exemplars" in merged:
        final["exemplars"] = tuple(current.exemplars)
    return current, SurfaceMutation(**final)


@dataclass(slots=True)
class B3Result:
    """What one Variant B3 run produced."""

    baseline: CandidateScore
    frontier: ParetoFrontier
    winner: CandidateScore | None
    mutation: SurfaceMutation | None
    receipt: WritebackReceipt | None
    generations: int = 0
    candidates_evaluated: int = 0
    operators_used: tuple[str, ...] = ()
    rule_description: str = ""
    reachability: dict[str, object] = field(default_factory=dict)
    sensitivity: dict[str, object] = field(default_factory=dict)
    label_boundary_verified: bool = False
    """Whether Subsystem E's boundary actually ran over B3's candidate surfaces.

    ``False`` is the live state until ``nl2vf.validation.label_boundary`` lands, not a
    violation. Carried so a B3 number cannot be read as boundary-verified.
    """

    liveness: dict[str, object] = field(default_factory=dict)
    """The behavioural probe: which surfaces a perturbation was *observed* to move."""

    surfaces_proven_live: tuple[Surface, ...] = ()
    """Surfaces whose perturbation produced its forced consequence in a real rollout."""

    surfaces_claimed_but_unproven: tuple[Surface, ...] = ()
    """Surfaces B3 nominally co-evolves that could not be shown to move.

    SPEC.md §5.F.3 claims B3 co-evolves four surfaces. This is the honest subset it could not
    demonstrate, and it is reported rather than omitted: a surface that cannot be shown to
    move is not being optimized, however faithfully it is rendered.
    """

    surfaces_at_risk: tuple[Surface, ...] = ()
    """Surfaces whose effect differs between production and the evaluated harness.

    A win on one of these may not transfer; see :mod:`nl2vf.optimize.parity`.
    """

    @property
    def fix_rate_delta(self) -> float:
        if self.winner is None:
            return 0.0
        return self.winner.incident_fix_rate - self.baseline.incident_fix_rate

    def summary(self) -> str:
        if self.winner is None:
            return (
                f"B3 found no accepted candidate in {self.generations} generation(s) "
                f"({self.candidates_evaluated} evaluated, "
                f"{len(self.frontier.rejected)} rejected by the acceptance rule)"
            )
        return (
            f"B3 winner (v{self.winner.harness_version}, surfaces "
            f"{[s.value for s in (self.mutation.surfaces if self.mutation else ())]}): "
            f"fix {self.baseline.incident_fix_rate:.3f} -> "
            f"{self.winner.incident_fix_rate:.3f} ({self.fix_rate_delta:+.3f}), control "
            f"{self.baseline.control_retention:.3f} -> {self.winner.control_retention:.3f}; "
            f"frontier={len(self.frontier)}, evaluated={self.candidates_evaluated}"
        )


def run_b3(
    spec: HarnessSpec,
    inputs: AdmittedInputs,
    backend: RolloutBackend,
    *,
    generations: int = 4,
    population: int = 4,
    mutations_per_candidate: int = 2,
    trials: int = 1,
    seed: int = 0,
    rule: AcceptanceRule | None = None,
    operators: Operators | None = None,
    budget: Budget | None = None,
    out_spec: Path | str | None = DEFAULT_HARNESS_SPEC_PATH,
    sensitivity: SensitivityReport | None = None,
    liveness: LivenessReport | None = None,
    check_label_boundary: bool = True,
) -> B3Result:
    """Run the co-evolution loop and write the frontier's winner back into the artifact.

    Each generation mutates the **current best accepted** harness, so improvements compound;
    a generation that accepts nothing leaves the parent in place rather than drifting onto an
    equal-scoring sibling.

    Args:
        spec: the parent harness.
        inputs: admitted compile-split tasks.
        backend: evaluates candidates.
        generations: outer-loop iterations.
        population: candidates per generation.
        mutations_per_candidate: how many operators to compose per candidate.
        trials: rollouts per task.
        seed: makes the whole search reproducible.
        rule: acceptance rule. Defaults to the strict §5.F.3 rule.
        operators: operator set. Defaults to :func:`default_operators` filtered by the
            backend's declared validator capability.
        budget: spend ceiling. A :class:`~nl2vf.optimize.budget.BudgetExceeded` propagates
            rather than being caught: the owner asked to be told *before* the ceiling, and a
            partial frontier is a usable result.
        out_spec: where to write the winner; ``None`` measures without writing.
        sensitivity: sensitivity probe, carried into the report. B3 is not refused for an
            insensitive surface -- it has five and needs only one -- but
            :meth:`SensitivityReport.require_any` is applied, so a backend where *none* of
            them can move the metric fails loudly.

    Raises:
        nl2vf.optimize.surfaces.SurfaceUnreachableError: if no B3 surface reaches the
            evaluated harness.
        nl2vf.optimize.sensitivity.SurfaceInsensitiveError: if no B3 surface can move an
            outcome on this backend.
    """
    reachability = probe_reachability(
        spec, backend.observe_harness, consumer=backend.capabilities.name, surfaces=B3_SURFACES
    )
    # Reachability is NECESSARY AND NOT SUFFICIENT. An audit built a consumer that rendered
    # all five surfaces faithfully and enforced none of them: it scored REACHED on every one
    # and passed `require()`. So the operator pool is gated on BEHAVIOUR -- a perturbation
    # with an observed consequence -- and reachability is kept only as the cheaper first
    # filter and for the report.
    reachable = [surface for surface in B3_SURFACES if reachability[surface].ok]
    if not reachable:
        reachability.require(B3_SURFACES)
    if liveness is not None:
        liveness.require_any(B3_SURFACES, arm="B3")
        live = [surface for surface in reachable if liveness[surface].ok]
        unproven = tuple(surface for surface in B3_SURFACES if surface not in live)
    else:
        # No behavioural evidence was supplied, so NOTHING is proven live. The pool falls back
        # to reachable surfaces and every one of them is reported as claimed-but-unproven --
        # the arm still runs, and its report says exactly what it could not show.
        live = list(reachable)
        unproven = tuple(B3_SURFACES)
    if sensitivity is not None:
        sensitivity.require_any(B3_SURFACES, arm="B3")

    active_rule = rule or AcceptanceRule()
    pool = operators or default_operators(
        validator_names=backend.capabilities.validator_names
    )
    pool = tuple(operator for operator in pool if operator.surface in set(live))
    if not pool:
        raise ValueError(
            f"no mutation operator targets a surface shown to move on "
            f"{backend.capabilities.name!r}; surfaces proven live were "
            f"{[s.value for s in live]}, and a surface that cannot be shown to move is not "
            f"being optimized however faithfully it is rendered"
        )

    rng = random.Random(seed)
    baseline_batch = backend.run(
        spec, inputs, trials=trials, candidate_id="A-baseline", budget=budget
    )
    baseline = score_candidate(baseline_batch, baseline_agent=backend.capabilities.name)

    frontier = ParetoFrontier()
    parent_spec = spec
    parent_score = baseline
    best: tuple[CandidateScore, SurfaceMutation] | None = None
    evaluated = 0
    used: list[str] = []
    boundary_verified = False

    for generation in range(1, max(1, generations) + 1):
        generation_best: tuple[CandidateScore, HarnessSpec] | None = None
        for index in range(max(1, population)):
            chosen = [
                pool[rng.randrange(len(pool))]
                for _ in range(max(1, mutations_per_candidate))
            ]
            proposals: list[SurfaceMutation] = []
            applied: list[str] = []
            for operator in chosen:
                mutation = operator(parent_spec, rng)
                if mutation is None:
                    # The operator did not apply to this spec. Recorded as not-used rather
                    # than as used: `operators_used` should say which operators produced a
                    # mutation, not which were drawn, or the report overstates the search.
                    continue
                proposals.append(mutation)
                applied.append(operator.name)
            if not proposals:
                continue
            candidate_spec, combined = _compose(parent_spec, proposals)
            if not combined.surfaces:
                continue
            # B3's four co-evolved surfaces are model-visible by definition. The operators are
            # programmatic and draw from hand-written clauses, so a label can only arrive here
            # via a future operator that reads the corpus -- which is exactly the change that
            # would not announce itself.
            # `provenance` is excluded, and ONLY `provenance`. It is not an inference-time
            # surface -- production's `render_model_surface()` omits it, so nothing in it
            # reaches the agent under test -- and it carries this run's own mutation
            # `rationale`, which describes the change rather than anything the model sees.
            #
            # Everything else is still handed over whole, deliberately. The tempting move is
            # to scan `render_model_surface(candidate_spec)` instead, which is "exactly what
            # the model sees" and sounds stricter -- but it renders an exemplar's reply as
            # `Final reply: ...`, so the `final_response` KEY disappears and the guard goes
            # green over unchanged prompt text. That would convert a true positive into a
            # silent pass, which is the opposite of narrowing.
            boundary_verified = assert_surface_clean(
                OptimizerSurface.B3_HARNESS_SURFACES,
                candidate_spec.model_copy(update={"provenance": None}).model_dump(mode="json"),
                check=check_label_boundary,
                context=f"run_b3 candidate {generation}/{index}",
            )
            candidate_id = f"B3-g{generation}c{index}"
            batch = backend.run(
                candidate_spec,
                inputs,
                trials=trials,
                candidate_id=candidate_id,
                budget=budget,
            )
            evaluated += 1
            used.extend(applied)
            score = score_candidate(batch, baseline_agent=backend.capabilities.name)
            verdict = frontier.consider(parent_score, score, active_rule)
            if verdict.accepted and (
                generation_best is None
                or score.joint_reliability > generation_best[0].joint_reliability
            ):
                generation_best = (score, candidate_spec)

        if generation_best is None:
            continue
        score, candidate_spec = generation_best
        # Compound onto the accepted candidate, and re-derive the mutation against the
        # ORIGINAL parent so the single writeback carries the whole accumulated change.
        parent_spec = candidate_spec
        parent_score = score
        best = (score, _mutation_between(spec, candidate_spec))

    receipt: WritebackReceipt | None = None
    if best is not None and out_spec is not None:
        winner_score, winner_mutation = best
        receipt = write_back(
            spec,
            winner_mutation,
            mutated_by=OptimizerId.B3_HARNESS_COEVO,
            path=out_spec,
            notes=(
                f"B3 co-evolution, {generations} generation(s), {evaluated} candidate(s); "
                f"fix {baseline.incident_fix_rate:.3f} -> {winner_score.incident_fix_rate:.3f}"
            ),
            rationale=active_rule.describe(),
            allowed_surfaces=B3_SURFACES,
            arm="B3",
        )

    return B3Result(
        baseline=baseline,
        frontier=frontier,
        winner=best[0] if best else None,
        mutation=best[1] if best else None,
        receipt=receipt,
        generations=generations,
        candidates_evaluated=evaluated,
        operators_used=tuple(dict.fromkeys(used)),
        rule_description=active_rule.describe(),
        reachability=reachability.as_payload(),
        sensitivity=sensitivity.as_payload() if sensitivity else {},
        surfaces_at_risk=b3_surfaces_at_risk(spec),
        label_boundary_verified=boundary_verified,
        liveness=liveness.as_payload() if liveness else {},
        surfaces_proven_live=tuple(
            surface for surface in B3_SURFACES if surface not in unproven
        ),
        surfaces_claimed_but_unproven=unproven,
    )


def _mutation_between(parent: HarnessSpec, child: HarnessSpec) -> SurfaceMutation:
    """The mutation that turns ``parent`` into ``child``, on the inference-time surfaces only.

    Derived by comparison rather than accumulated by bookkeeping, so a compounded chain of
    generations produces exactly one writeback whose recorded surfaces are provably the ones
    that differ.
    """
    from nl2vf.optimize.writeback import surfaces_changed

    changed = set(surfaces_changed(parent, child))
    return SurfaceMutation(
        system_prompt=child.system_prompt if Surface.SYSTEM_PROMPT in changed else None,
        tools=tuple(child.tools) if Surface.TOOLS in changed else None,
        pre_tool_validators=(
            tuple(child.pre_tool_validators) if Surface.PRE_TOOL_VALIDATORS in changed else None
        ),
        retry_policy=child.retry_policy if Surface.RETRY_POLICY in changed else None,
        exemplars=tuple(child.exemplars) if Surface.EXEMPLARS in changed else None,
    )
