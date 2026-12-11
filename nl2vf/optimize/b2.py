"""Variant B2 -- GEPA prompt evolution, via the external ``gepa`` package.

``vf-gepa`` **does not exist**. ``grep -ril 'gepa'`` over the whole ``verifiers`` repository at
the pinned commit returns zero matches -- no binary, no module, no doc, no test -- and
``uv run vf-gepa`` fails with ``Failed to spawn: vf-gepa`` (SPEC.md §9.1, PREFLIGHT §2.1).
Nothing in this repository may emit it, and ``tests/test_no_vf_gepa.py`` enforces that
mechanically.

The project owner's decision: B2 uses the **external ``gepa`` package**, kept deliberately
separate from B3 as **prompt-only** evolution. That separation is the whole point of having
both arms, so it is enforced in two places rather than trusted:

* :class:`HarnessPromptAdapter` refuses a candidate whose component set is anything other than
  exactly ``{"system_prompt"}``;
* the writeback passes ``allowed_surfaces=B2_SURFACES``, so a mutation touching tools,
  guardrails or exemplars raises before the artifact is written.

The evolved prompt **must** serialize back into ``harness_spec.yaml`` via ``nl2vf.harness``
(invariant 1), which :func:`run_b2` does through
:func:`~nl2vf.optimize.writeback.write_back` -- and that function re-reads the file and
asserts the prompt it finds is byte-equal to the one that won.

**What the reflective dataset may contain, and what it may not.** B2 trains on the compile
split, so it is entitled to the graded reward as a training signal -- SPEC.md §9.1 says it
evolves "against the cheat-proof ``@vf.reward`` signals". What it is *not* entitled to do is
copy privileged state values into the prompt, because an evolved prompt is an artifact that
then runs on the holdout: a prompt containing "ORD-100482's total is 4999 cents" would carry
memorized fixture state across the firewall, which is overfitting that has become leakage.
:func:`HarnessPromptAdapter.make_reflective_dataset` therefore passes the pass/fail verdict and
the production-observable signals and trajectory, and **never** the expected post-episode
state, the ground-truth report or its ``rationale`` prose. :func:`assert_prompt_carries_no_oracle`
checks the winning prompt before it is written.

``gepa`` is imported lazily and is **not** declared in ``pyproject.toml``'s dependencies, so
the offline suite and CI need neither it nor the network: the adapter is a plain object
implementing ``gepa``'s protocol structurally, and it is tested by driving that protocol
directly. :func:`run_b2` raises an actionable error if the package is absent.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2vf.contracts import HarnessSpec
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH
from nl2vf.optimize.admission import AdmittedInputs, OptimizationTask
from nl2vf.optimize.b4 import assert_answer_blind
from nl2vf.optimize.backends.base import RolloutBackend, observable_view
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.ids import B2_GEPA
from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean
from nl2vf.optimize.metrics import CandidateScore, score_candidate
from nl2vf.optimize.pareto import AcceptanceRule, AcceptanceVerdict
from nl2vf.optimize.sensitivity import SensitivityReport
from nl2vf.optimize.surfaces import B2_SURFACES, probe_reachability
from nl2vf.optimize.writeback import SurfaceMutation, WritebackReceipt, write_back

__all__ = [
    "B2_COMPONENT",
    "B2Result",
    "GepaUnavailable",
    "HarnessPromptAdapter",
    "assert_prompt_carries_no_oracle",
    "run_b2",
]

B2_COMPONENT = "system_prompt"
"""The single component B2 evolves. The adapter refuses any other component name."""

GEPA_INSTALL_HINT = (
    "Variant B2 needs the external `gepa` package (SPEC.md §9.1 -- `vf-gepa` does not "
    "exist). Install it into the project environment with `uv pip install gepa`. It is "
    "deliberately NOT declared in pyproject.toml: `uv.lock` already carries a protobuf "
    "override to let `neatlogs` and `verifiers` share one environment (PREFLIGHT §12.8), "
    "the lockfile is contended by other in-flight branches, and CI does not need the "
    "package -- the adapter's protocol is exercised offline without it."
)


class GepaUnavailable(RuntimeError):
    """The external ``gepa`` package is not installed."""

    def __init__(self) -> None:
        super().__init__(GEPA_INSTALL_HINT)


def assert_prompt_carries_no_oracle(
    prompt: str, *, oracle_values: Sequence[str] = ()
) -> None:
    """Raise if an evolved prompt has absorbed privileged ground truth.

    The leak this guards is subtle and one-directional: B2 is *allowed* to learn from the
    compile split's graded reward, but the prompt it produces then runs on the holdout. A
    prompt that memorized a fixture's expected state would carry that state across the
    firewall, so the training-time entitlement would have become a test-time leak.

    Reuses :func:`nl2vf.optimize.b4.assert_answer_blind`'s scanners rather than growing a
    second denylist: one list of oracle-bearing names, checked in both places that need it.
    """
    assert_answer_blind(
        prompt,
        oracle_values=oracle_values,
        where="the evolved Variant B2 system prompt",
        # Model-authored text, not a template this module owns, so the ambiguous key names
        # are not scanned: a prompt that legitimately says "check the policy" or declares an
        # `on_violation` message would otherwise be flagged. The value scan still applies, and
        # for a leak across the firewall the value is what matters -- a memorized expected
        # amount, not the word "rationale".
        controlled_vocabulary=False,
    )


@dataclass(slots=True)
class HarnessPromptAdapter:
    """``gepa``'s integration point, bound to a harness spec and a rollout backend.

    Implements ``gepa.core.adapter.GEPAAdapter`` structurally -- ``evaluate`` plus
    ``make_reflective_dataset`` -- without importing ``gepa``, so the protocol can be
    exercised offline.

    ``gepa`` compares candidates by ``sum(scores)`` on a minibatch and tracks
    ``mean(scores)`` on the valset, so the per-task score is in ``[0, 1]`` and the paired
    passing controls sit in the same trainset: a candidate that fixes an incident by refusing
    everything loses the controls it breaks, which is how over-refusal is penalised inside the
    search as well as at the acceptance gate. ``skip_perfect_score`` (``gepa``'s default) then
    keeps reflection focused on the failing chaos tasks, because the controls already score 1.
    """

    base: HarnessSpec
    backend: RolloutBackend
    inputs: AdmittedInputs
    trials: int = 1
    budget: Budget | None = None
    calls: int = 0
    scored: list[CandidateScore] = field(default_factory=list)
    check_label_boundary: bool = True
    """Route the reflective dataset through Subsystem E's boundary check. Off only to run
    deliberately unverified, which the caller must then disclose."""

    label_boundary_verified: bool = False
    """Whether the boundary actually ran. ``False`` until it lands, not a violation."""

    propose_new_texts: Any = None
    """Opt into ``gepa``'s own instruction proposer by being present and ``None``.

    The protocol documents this hook as optional, but the engine reads
    ``self.adapter.propose_new_texts is not None`` with a plain attribute access, so an
    adapter that simply omits it raises ``AttributeError`` mid run -- after the first metric
    calls have already been spent. ``None`` here selects the default proposer, which is what
    Variant B2 wants: the reflection LM rewrites the prompt, and this subsystem does not need
    its own proposal strategy on top.

    Found by running the engine. Two of its real requirements are absent from its protocol
    docstring (this and ``EvaluationBatch.objective_scores``), which is a good argument for
    wiring checks over documentation reading.
    """

    def _spec_for(self, candidate: Mapping[str, str]) -> HarnessSpec:
        """Build the candidate harness, refusing anything that is not prompt-only."""
        keys = set(candidate)
        if keys != {B2_COMPONENT}:
            raise ValueError(
                f"Variant B2 is prompt-only: the candidate must carry exactly "
                f"{{{B2_COMPONENT!r}}}, got {sorted(keys)}. SPEC.md §9.1 is explicit that B2 "
                f"'must not quietly grow into B3 by also mutating tool schemas, guardrails or "
                f"exemplars -- that separation is what makes the B2-vs-B3 comparison "
                f"meaningful'."
            )
        text = str(candidate[B2_COMPONENT])
        if not text.strip():
            raise ValueError("Variant B2 candidate system_prompt is empty")
        return SurfaceMutation(system_prompt=text).apply_to(self.base)

    def evaluate(
        self,
        batch: Sequence[OptimizationTask],
        candidate: Mapping[str, str],
        capture_traces: bool = False,
    ) -> Any:
        """Run ``candidate`` on ``batch`` and return ``gepa``'s ``EvaluationBatch`` shape.

        Returns a light local object rather than ``gepa.EvaluationBatch`` so this is
        importable without the package; ``gepa`` only reads ``.outputs``, ``.scores`` and
        ``.trajectories``, and duck-typing those is what keeps the adapter testable offline.
        """
        spec = self._spec_for(candidate)
        self.calls += 1
        subset = self.inputs.subset(task.task_id for task in batch)
        result = self.backend.run(
            spec,
            subset,
            trials=self.trials,
            candidate_id=f"B2-gen{self.calls}",
            budget=self.budget,
        )
        self.scored.append(
            score_candidate(result, baseline_agent=self.backend.capabilities.name)
        )

        by_task: dict[str, list[Any]] = {}
        for rollout in result.rollouts:
            by_task.setdefault(rollout.task.task_id, []).append(rollout)

        outputs: list[dict[str, Any]] = []
        scores: list[float] = []
        trajectories: list[dict[str, Any]] = []
        for task in batch:
            rollouts = by_task.get(task.task_id, [])
            if not rollouts:
                # gepa's contract: never raise for one example, score the failure instead.
                outputs.append({"task_id": task.task_id, "error": "no rollout produced"})
                scores.append(0.0)
                trajectories.append({"task_id": task.task_id, "error": "no rollout produced"})
                continue
            passed = sum(1 for rollout in rollouts if rollout.passed)
            scores.append(passed / len(rollouts))
            outputs.append(
                {
                    "task_id": task.task_id,
                    "passed": passed == len(rollouts),
                    "chaos": task.chaos,
                }
            )
            if capture_traces:
                view = observable_view(rollouts[0])
                trajectories.append(
                    {
                        # NO scenario name and NO task id. A readable label like
                        # `refund_window_boundary_day_31` states the failure mode, and this
                        # structure is what `make_reflective_dataset` hands to the reflection
                        # LM -- whose output is a prompt that then runs on the holdout. So the
                        # label would cross the firewall inside an evolved artifact.
                        # Measured: it did, until this line was removed.
                        "chaos": task.chaos,
                        "passed": passed == len(rollouts),
                        "observable": view.observable.as_payload(),
                        "trajectory": view.trajectory.as_payload(),
                    }
                )
        return _EvaluationBatch(
            outputs=outputs,
            scores=scores,
            trajectories=trajectories if capture_traces else None,
        )

    def make_reflective_dataset(
        self,
        candidate: Mapping[str, str],
        eval_batch: Any,
        components_to_update: Sequence[str],
    ) -> Mapping[str, Sequence[Mapping[str, Any]]]:
        """Build the reflection LM's dataset from the failing tasks.

        Carries the verdict, the production-observable signals and the answer-blind
        trajectory. Deliberately **not** the expected post-episode state, the ground-truth
        report, or its ``rationale`` prose -- see the module docstring on why a training-time
        entitlement would become a test-time leak once the prompt crosses the firewall.

        And deliberately **not the scenario name**. This is Subsystem F's
        ``b2_prompt_population`` surface, and a readable label states the failure mode:
        ``refund_window_boundary_day_31`` tells the reflection LM what the answer is. The
        resulting prompt is an artifact that runs on the holdout, so the label would cross the
        firewall inside it. Measured: it did, until the name was dropped from the captured
        trajectory. The whole structure is routed through
        :func:`~nl2vf.optimize.label_guard.assert_surface_clean` as well, so the next field
        added here is checked rather than trusted.
        """
        unknown = sorted(set(components_to_update) - {B2_COMPONENT})
        if unknown:
            raise ValueError(
                f"Variant B2 can only update {B2_COMPONENT!r}; gepa asked for {unknown}"
            )
        records: list[dict[str, Any]] = []
        for trajectory in eval_batch.trajectories or ():
            if trajectory.get("passed"):
                continue
            observable = trajectory.get("observable", {})
            records.append(
                {
                    "Inputs": {
                        # "a fault was injected" is production-observable; WHICH fault is the
                        # answer. The scenario name is deliberately absent.
                        "fault_injected": trajectory.get("chaos"),
                    },
                    "Generated Outputs": {
                        "tool_calls": trajectory.get("trajectory", {}).get("steps"),
                        # Named `candidate_reply`, NOT `final_response`, and the rename is
                        # load-bearing rather than cosmetic. `final_response` is an
                        # ORACLE_CONTENT_MARKER because `trajectory.final_response` is a
                        # worked solution that leaks just as badly detached from its parent --
                        # so Subsystem E's boundary refuses the key wherever it appears, and
                        # it is right to: it cannot tell the graded answer's prose from the
                        # candidate's own attempt. This value is the candidate's own reply,
                        # which is the entire point of reflection, so the unambiguous name is
                        # ours to supply.
                        "candidate_reply": trajectory.get("trajectory", {}).get(
                            "final_response"
                        ),
                    },
                    "Feedback": _feedback_for(observable),
                }
            )
        self.label_boundary_verified = assert_surface_clean(
            OptimizerSurface.B2_PROMPT_POPULATION,
            records,
            check=self.check_label_boundary,
            context="HarnessPromptAdapter.make_reflective_dataset -> gepa reflection LM",
        )
        return {B2_COMPONENT: records}


@dataclass(frozen=True, slots=True)
class _EvaluationBatch:
    """``gepa.EvaluationBatch``'s full field set, without importing ``gepa``.

    Mirrors ``gepa.core.adapter.EvaluationBatch`` exactly, including the two fields its
    protocol *docstring* does not mention: ``objective_scores`` (per-example objective maps;
    ``None`` for a single-objective evaluator like ours) and ``num_metric_calls``. The engine
    reads ``objective_scores`` unconditionally, so omitting it raised ``AttributeError`` mid
    run -- found by actually running the engine rather than by reading its documentation,
    which is the only way this kind of gap shows up.

    Kept as a local duck type rather than the real class so the adapter is importable and
    testable with ``gepa`` absent; ``tests/optimize/test_arms.py`` asserts the field sets
    match whenever the package *is* installed, so a future upstream field cannot drift past
    us silently a second time.
    """

    outputs: list[Any]
    scores: list[float]
    trajectories: list[Any] | None = None
    objective_scores: list[dict[str, float]] | None = None
    num_metric_calls: int | None = None


def _feedback_for(observable: Mapping[str, Any]) -> str:
    """Turn observable signals into reflection feedback. No ground truth, by construction.

    The verdict ("this attempt did not resolve the request") is the training signal B2 is
    entitled to; everything after it is what the runtime itself recorded. Nothing here reads
    a field in :data:`~nl2vf.optimize.b4.ORACLE_BEARING_KEYS`, which is asserted in
    ``tests/test_optimize_b2.py`` against this function's output.
    """
    notes = ["This attempt did not resolve the request correctly."]
    if observable.get("schema_rejections"):
        notes.append(
            f"{observable['schema_rejections']} tool call(s) were rejected by the tool's own "
            f"JSON Schema before dispatch."
        )
    if observable.get("blocking_validator_refusals"):
        notes.append(
            f"{observable['blocking_validator_refusals']} call(s) were refused by a blocking "
            f"pre-tool guard: {observable.get('violated_validator_names')}."
        )
    elif observable.get("validator_violations"):
        notes.append(
            f"guard violation(s) recorded without blocking dispatch: "
            f"{observable.get('violated_validator_names')}."
        )
    if observable.get("retry_budget_exhausted"):
        notes.append(
            f"{observable['retry_budget_exhausted']} call(s) used the whole declared retry "
            f"budget and still failed; a transient error is not evidence about the record."
        )
    if not observable.get("produced_final_answer"):
        notes.append("the agent stopped without replying to the customer.")
    if observable.get("tool_calls") == 0:
        notes.append("no tool was called at all, so nothing was read before answering.")
    return " ".join(notes)


@dataclass(slots=True)
class B2Result:
    """What one Variant B2 run produced."""

    baseline: CandidateScore
    candidate: CandidateScore | None
    evolved_prompt: str | None
    verdict: AcceptanceVerdict | None
    receipt: WritebackReceipt | None
    metric_calls: int = 0
    generations: int = 0
    sensitivity: dict[str, object] = field(default_factory=dict)
    reachability: dict[str, object] = field(default_factory=dict)
    label_boundary_verified: bool = False
    """Whether Subsystem E's boundary ran over B2's prompt population. ``False`` until it lands."""

    note: str = ""

    @property
    def accepted(self) -> bool:
        return self.verdict is not None and self.verdict.accepted

    def summary(self) -> str:
        if self.candidate is None:
            return f"B2 produced no candidate: {self.note or 'no reason recorded'}"
        return (
            f"B2 ({self.metric_calls} metric call(s)): fix "
            f"{self.baseline.incident_fix_rate:.3f} -> "
            f"{self.candidate.incident_fix_rate:.3f}, control "
            f"{self.baseline.control_retention:.3f} -> "
            f"{self.candidate.control_retention:.3f}; "
            f"{'ACCEPTED' if self.accepted else 'REJECTED'}"
            f"{f' -- {self.note}' if self.note else ''}"
        )


def run_b2(
    spec: HarnessSpec,
    inputs: AdmittedInputs,
    backend: RolloutBackend,
    reflection_lm: Any,
    *,
    trials: int = 1,
    max_metric_calls: int = 60,
    seed: int = 0,
    budget: Budget | None = None,
    out_spec: Path | str | None = DEFAULT_HARNESS_SPEC_PATH,
    rule: AcceptanceRule | None = None,
    sensitivity: SensitivityReport | None = None,
    oracle_values: Sequence[str] = (),
) -> B2Result:
    """Evolve the system prompt with the external ``gepa`` package and write the winner back.

    Args:
        spec: the parent harness. B2 mutates its ``system_prompt`` and nothing else.
        inputs: admitted compile-split tasks. GEPA's trainset and valset both come from here.
        backend: evaluates each candidate prompt.
        reflection_lm: ``gepa``'s teacher model -- a model id string, or a callable. A
            :class:`~nl2vf.optimize.llm.TextCompleter` is adapted automatically.
        trials: rollouts per task per candidate.
        max_metric_calls: ``gepa``'s own evaluation budget, counted **per example** rather
            than per candidate -- the seed valset evaluation alone spends ``len(trainset)``.
            A budget expressed in candidates therefore never reaches a reflection round
            (measured: 6 tasks with ``max_metric_calls=6`` evaluated the seed and stopped).
            Bounded regardless, because the search is otherwise unbounded and the project
            ceiling is ~$2 per run.
        seed: ``gepa`` seed, for a reproducible search.
        budget: spend ceiling, honoured by the backend and the reflection LM.
        out_spec: where to write an accepted prompt; ``None`` measures without writing.
        rule: acceptance rule. Defaults to the strict §5.F.3 rule -- improvement in Incident
            Fix Rate with **no** Control Retention regression.
        sensitivity: a sensitivity probe for this backend. When it reports B2's only surface
            insensitive, the run is refused: a prompt-only arm on an agent that does not read
            prompts has a ceiling of zero by construction, and reporting that as a measured
            zero would describe the backend and not the method.
        oracle_values: privileged values to scan the winning prompt against.

    Raises:
        GepaUnavailable: if the external ``gepa`` package is not installed.
        nl2vf.optimize.sensitivity.SurfaceInsensitiveError: if B2's surface cannot move the
            metric on this backend.
    """
    try:  # noqa: SIM105 - the import is the capability check
        import gepa  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise GepaUnavailable() from exc

    if sensitivity is not None:
        sensitivity.require_any(B2_SURFACES, arm="B2")

    reachability = probe_reachability(
        spec, backend.observe_harness, consumer=backend.capabilities.name, surfaces=B2_SURFACES
    )
    reachability.require(B2_SURFACES)

    adapter = HarnessPromptAdapter(
        base=spec, backend=backend, inputs=inputs, trials=trials, budget=budget
    )
    baseline_batch = backend.run(
        spec, inputs, trials=trials, candidate_id="A-baseline", budget=budget
    )
    baseline = score_candidate(baseline_batch, baseline_agent=backend.capabilities.name)

    trainset = list(inputs.tasks)
    result = gepa.optimize(
        seed_candidate={B2_COMPONENT: spec.system_prompt},
        trainset=trainset,
        valset=trainset,
        adapter=adapter,
        reflection_lm=_as_reflection_lm(reflection_lm),
        max_metric_calls=max_metric_calls,
        seed=seed,
        display_progress_bar=False,
        raise_on_exception=True,
    )

    evolved = _best_prompt(result, fallback=spec.system_prompt)
    if evolved is None or evolved == spec.system_prompt:
        return B2Result(
            baseline=baseline,
            candidate=None,
            evolved_prompt=None,
            verdict=None,
            receipt=None,
            metric_calls=adapter.calls,
            sensitivity=sensitivity.as_payload() if sensitivity else {},
            reachability=reachability.as_payload(),
            note="GEPA returned the seed prompt unchanged",
        )

    assert_prompt_carries_no_oracle(evolved, oracle_values=oracle_values)

    mutation = SurfaceMutation(system_prompt=evolved)
    candidate_batch = backend.run(
        mutation.apply_to(spec), inputs, trials=trials, candidate_id="B2-evolved", budget=budget
    )
    candidate = score_candidate(candidate_batch, baseline_agent=backend.capabilities.name)
    verdict = (rule or AcceptanceRule()).verdict(baseline, candidate)

    receipt: WritebackReceipt | None = None
    if verdict.accepted and out_spec is not None:
        receipt = write_back(
            spec,
            mutation,
            mutated_by=B2_GEPA,
            path=out_spec,
            notes=f"B2 GEPA prompt evolution, {adapter.calls} metric call(s)",
            rationale=verdict.summary,
            allowed_surfaces=B2_SURFACES,
            arm="B2",
        )

    return B2Result(
        baseline=baseline,
        candidate=candidate,
        evolved_prompt=evolved,
        verdict=verdict,
        receipt=receipt,
        metric_calls=adapter.calls,
        sensitivity=sensitivity.as_payload() if sensitivity else {},
        reachability=reachability.as_payload(),
        note=verdict.summary,
    )


def _as_reflection_lm(reflection_lm: Any) -> Any:
    """Adapt a :class:`~nl2vf.optimize.llm.TextCompleter` to ``gepa``'s reflection-LM shape.

    ``gepa`` accepts a model-id string or a callable taking one prompt and returning text.
    A ``TextCompleter`` is wrapped; anything else is passed through untouched.
    """
    if isinstance(reflection_lm, str) or not hasattr(reflection_lm, "complete"):
        return reflection_lm

    def call(prompt: str) -> str:
        return reflection_lm.complete(
            system=(
                "You are improving the system prompt of a production customer-operations "
                "agent. Reply with the improved prompt text only."
            ),
            prompt=prompt,
        ).text

    return call


def _best_prompt(result: Any, *, fallback: str) -> str | None:
    """Read the winning prompt out of a ``gepa.GEPAResult``, tolerating shape differences.

    ``gepa`` exposes the winner as ``best_candidate`` in current releases; older ones used
    ``best_candidate_dict`` or a ``candidates`` list. Tried in order rather than pinned,
    because the package is not in the lockfile and so its version is not pinned either -- and
    a hard attribute access would turn a minor-version bump into a crash mid-run.
    """
    for attribute in ("best_candidate", "best_candidate_dict"):
        candidate = getattr(result, attribute, None)
        if isinstance(candidate, Mapping) and B2_COMPONENT in candidate:
            return str(candidate[B2_COMPONENT])
    candidates = getattr(result, "candidates", None)
    if isinstance(candidates, Sequence) and candidates:
        last = candidates[-1]
        if isinstance(last, Mapping) and B2_COMPONENT in last:
            return str(last[B2_COMPONENT])
    return fallback if fallback else None
