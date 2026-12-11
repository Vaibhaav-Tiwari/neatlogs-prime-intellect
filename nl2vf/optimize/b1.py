"""Variant B1 -- Manual Incident Brief Baseline (SPEC.md §5 Subsystem F.1).

Give a coding agent *only* the Neatlogs incident brief, with zero access to the compiled
verifier, and let it patch ``harness_spec.yaml``. This is the hard baseline the whole §6
matrix is measured against: if an evolutionary loop with access to a cheat-proof reward
signal cannot beat a competent engineer reading the incident, the compiled verifier has not
earned its keep.

Three properties make the arm honest, and all three are enforced rather than intended:

**It sees the brief and nothing else.** The entire model input is
:meth:`IncidentBrief.render`, which holds no compiled taskset, reward definition, gold
trajectory, expected state or private test. ``tests/test_optimize_b1.py`` asserts that on the
*sent prompt* captured by :class:`~nl2vf.optimize.llm.ScriptedCompleter`, because "it could not
have seen the verifier" is a property of the request.

**Its patch is validated, not applied on trust.** A model-proposed patch arrives as JSON and
is validated through ``nl2vf.contracts`` before anything is written, so a malformed or
schema-violating proposal is a recorded rejection rather than a corrupt artifact. It is also
checked against the backend's declared capabilities -- B1 cannot invent a
``pre_tool_validator`` name, for the same mechanical reason B3 cannot: the production agent
refuses to start on a declared guard it has no implementation for.

**Its brief's provenance travels with its number.** For this project's own workflow there is
no Neatlogs investigation to read, so the brief is our own construction; the result carries
:attr:`B1Result.provenance_disclosure` and
:attr:`B1Result.implies_neatlogs_parity` so no report can round that up. See
:mod:`nl2vf.optimize.brief`.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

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
from nl2vf.optimize.brief import IncidentBrief
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.llm import DEFAULT_MAX_TOKENS, TextCompleter
from nl2vf.optimize.metrics import CandidateScore, score_candidate
from nl2vf.optimize.surfaces import B3_SURFACES, Surface, probe_reachability
from nl2vf.optimize.writeback import SurfaceMutation, WritebackReceipt, write_back

__all__ = [
    "B1_SYSTEM_PROMPT",
    "B1Result",
    "PatchRejected",
    "parse_patch",
    "run_b1",
]

B1_SYSTEM_PROMPT = """\
You are a senior engineer on call. You have been handed one incident brief about a production
agent that is mishandling customer refund requests, together with the agent's complete
inference-time harness.

Your job is to patch the harness so the incident stops happening, without breaking the healthy
traffic the agent handles correctly today. You cannot see the test suite, the grading logic or
the expected end state for any case -- only the brief and the harness. Reason from the brief.

You may change exactly five things, and nothing else:

1. `system_prompt` -- the agent's instructions, decision policy and escalation policy.
2. `tools` -- each tool's `description`, and its `json_schema` (including `required`).
3. `pre_tool_validators` -- deterministic guards evaluated before a tool call is dispatched.
4. `retry_policy` -- attempts and backoff for transient tool failures.
5. `exemplars` -- worked failure-recovery examples.

Two hard constraints on validators and schemas, because violating either breaks the agent
rather than improving it:

- You may NOT invent a new validator `name`. Only the names already present are implemented;
  a declared validator with no implementation stops the agent from starting at all. You may
  retarget, reorder, re-word `on_violation`, toggle `blocking`, or remove them.
- A `json_schema` `required` property that the agent cannot know how to fill will cause every
  call to that tool to be rejected before dispatch. Only require what is always available.

Reply with a single JSON object and no other text. Include only the keys you are changing:

{
  "why": "<two or three sentences: what the root cause is and why this patch addresses it>",
  "system_prompt": "<full replacement text>",
  "tools": [ <full replacement list, same shape as the YAML's tools> ],
  "pre_tool_validators": [ <full replacement list> ],
  "retry_policy": { <full replacement object> },
  "exemplars": [ <full replacement list> ]
}

Every list you include is a FULL REPLACEMENT, not a delta: include the entries you are keeping
unchanged as well as the ones you are changing. Prefer the smallest change that addresses the
brief; a patch that rewrites everything is impossible to attribute.
"""


class PatchRejected(RuntimeError):
    """A model-proposed patch was not applied, with the reason it was not.

    Deliberately an exception with a readable reason rather than a silent fallback to the
    baseline. A B1 run that "produced no improvement" because its patch failed to parse is a
    different finding from one whose patch was applied and did not help, and collapsing the two
    would make the baseline look stronger or weaker than it is depending on which way the
    parse failed.
    """

    def __init__(self, reason: str, *, raw: str | None = None) -> None:
        self.reason = reason
        self.raw = raw
        super().__init__(reason)


def _strip_fence(text: str) -> str:
    """Remove a ```json fence if the model wrapped its object in one."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
    if body.rstrip().endswith("```"):
        body = body.rstrip()[: -len("```")]
    return body.strip()


def parse_patch(
    raw: str,
    *,
    allowed_validator_names: frozenset[str] | None = None,
) -> tuple[SurfaceMutation, str]:
    """Parse a model-proposed patch into a validated mutation plus its rationale.

    Args:
        raw: the model's reply.
        allowed_validator_names: validator names the evaluating backend can actually
            implement. When given, a patch naming anything else is rejected -- the production
            agent would refuse to start, so applying it would turn a proposal into a crash.

    Returns:
        ``(mutation, rationale)``.

    Raises:
        PatchRejected: if the reply is not a JSON object, names an unknown key, fails contract
            validation, proposes an unimplementable validator, or changes nothing.
    """
    try:
        payload = json.loads(_strip_fence(raw))
    except json.JSONDecodeError as exc:
        raise PatchRejected(f"reply is not valid JSON: {exc}", raw=raw) from exc
    if not isinstance(payload, dict):
        raise PatchRejected(
            f"reply is valid JSON but not an object (got {type(payload).__name__})", raw=raw
        )

    known = {
        # `why`, not `rationale`. `GroundTruth.rationale` is the single most dangerous field
        # in this project -- the graded answer explained in prose -- and `rationale` is on
        # nl2vf.optimize.b4.ORACLE_BEARING_KEYS for that reason. Using the same word for the
        # model's own explanation would make every key-name leak scan over a B1 prompt a
        # false positive, and a scanner that cries wolf is a scanner nobody keeps.
        "why",
        "system_prompt",
        "tools",
        "pre_tool_validators",
        "retry_policy",
        "exemplars",
    }
    unknown = sorted(set(payload) - known)
    if unknown:
        raise PatchRejected(
            f"patch names key(s) outside the five mutable surfaces: {unknown}. Allowed: "
            f"{sorted(known - {'why'})}",
            raw=raw,
        )

    rationale = str(payload.get("why") or "").strip()

    try:
        tools = (
            tuple(ToolSpec.model_validate(item) for item in payload["tools"])
            if "tools" in payload
            else None
        )
        validators = (
            tuple(PreToolValidator.model_validate(item) for item in payload["pre_tool_validators"])
            if "pre_tool_validators" in payload
            else None
        )
        retry = (
            RetryPolicy.model_validate(payload["retry_policy"])
            if "retry_policy" in payload
            else None
        )
        exemplars = (
            tuple(Exemplar.model_validate(item) for item in payload["exemplars"])
            if "exemplars" in payload
            else None
        )
    except (ValidationError, TypeError) as exc:
        raise PatchRejected(f"patch failed contract validation: {exc}", raw=raw) from exc

    if validators is not None and allowed_validator_names is not None:
        invented = sorted({v.name for v in validators} - allowed_validator_names)
        if invented:
            raise PatchRejected(
                f"patch declares pre_tool_validator name(s) with no deterministic "
                f"implementation: {invented}. The production agent refuses to start on a "
                f"declared guard it cannot evaluate, because a guard that fails open is worse "
                f"than no guard. Implementable names: {sorted(allowed_validator_names)}",
                raw=raw,
            )

    prompt = payload.get("system_prompt")
    if prompt is not None and not (isinstance(prompt, str) and prompt.strip()):
        raise PatchRejected("patch's system_prompt is empty or not a string", raw=raw)

    mutation = SurfaceMutation(
        system_prompt=prompt,
        tools=tools,
        pre_tool_validators=validators,
        retry_policy=retry,
        exemplars=exemplars,
    )
    if mutation.is_empty:
        raise PatchRejected(
            "patch changes none of the five surfaces; a brief that produced no patch is a "
            "finding, but it is not a candidate",
            raw=raw,
        )
    return mutation, rationale


@dataclass(slots=True)
class B1Result:
    """What one Variant B1 run produced."""

    brief: IncidentBrief
    baseline: CandidateScore
    candidate: CandidateScore | None
    mutation: SurfaceMutation | None
    rationale: str
    receipt: WritebackReceipt | None
    rejections: list[str] = field(default_factory=list)
    prompt_chars: int = 0
    cost_usd: float = 0.0
    reachability: dict[str, object] = field(default_factory=dict)
    """The surface-reachability probe for the evaluating backend, carried into the report.

    B1 may patch any surface, so nothing is *required* -- but a patch to a surface the
    evaluated harness does not read scores as "this did not help" rather than "this was never
    applied", and those are different findings.
    """

    @property
    def surfaces(self) -> tuple[Surface, ...]:
        return self.mutation.surfaces if self.mutation is not None else ()

    @property
    def implies_neatlogs_parity(self) -> bool:
        return self.brief.implies_neatlogs_parity

    @property
    def provenance_disclosure(self) -> str:
        return self.brief.provenance_disclosure()

    @property
    def fix_rate_delta(self) -> float:
        if self.candidate is None:
            return 0.0
        return self.candidate.incident_fix_rate - self.baseline.incident_fix_rate

    @property
    def control_delta(self) -> float:
        if self.candidate is None:
            return 0.0
        return self.candidate.control_retention - self.baseline.control_retention

    def summary(self) -> str:
        if self.candidate is None:
            return (
                f"B1 produced no applied patch ({len(self.rejections)} rejection(s)): "
                f"{'; '.join(self.rejections) or 'no reason recorded'}"
            )
        return (
            f"B1 patched {[s.value for s in self.surfaces]}: "
            f"fix {self.baseline.incident_fix_rate:.3f} -> "
            f"{self.candidate.incident_fix_rate:.3f} ({self.fix_rate_delta:+.3f}), "
            f"control {self.baseline.control_retention:.3f} -> "
            f"{self.candidate.control_retention:.3f} ({self.control_delta:+.3f})"
        )


def run_b1(
    brief: IncidentBrief,
    spec: HarnessSpec,
    inputs: AdmittedInputs,
    backend: RolloutBackend,
    completer: TextCompleter,
    *,
    trials: int = 1,
    attempts: int = 2,
    budget: Budget | None = None,
    out_spec: Path | str | None = DEFAULT_HARNESS_SPEC_PATH,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    baseline_batch: object | None = None,
) -> B1Result:
    """Run Variant B1: brief in, patched harness out, measured both before and after.

    ``inputs`` must be an :class:`~nl2vf.optimize.admission.AdmittedInputs`, which is the proof
    that the holdout firewall ran over these ids first (SPEC.md §3 invariant 2). B1 does not
    read the tasks' contents at all -- it never sees a trace -- but it is *measured* on them,
    and a measurement on a holdout task would burn the holdout just as thoroughly as training
    on it.

    Args:
        brief: B1's only input about the failure.
        spec: the parent harness.
        inputs: admitted compile-split tasks to measure on.
        backend: how candidates are evaluated.
        completer: the coding agent.
        trials: rollouts per task.
        attempts: how many times to ask, re-prompting with the rejection reason. Bounded, so a
            model that cannot produce a valid patch is a recorded finding rather than a loop.
        budget: spend ceiling, passed to the backend and honoured by a real completer.
        out_spec: where to write the accepted patch. ``None`` measures without writing, which
            is what the test suite does; the default is the shared artifact, because an
            improvement that does not round-trip through it does not exist.
        max_tokens: output cap per model call.
        baseline_batch: an already-computed Variant A batch over the same ``inputs``, reused
            instead of re-running it. The caller usually has one, because a
            production-observable brief is built from exactly that run -- and on the live
            backend a redundant baseline is 24 episodes of real inference, which at ~12 model
            calls each is most of the project's per-run ceiling spent measuring the same thing
            twice.

    Returns:
        A :class:`B1Result`, including the baseline score even when every patch was rejected.
    """
    reachability = probe_reachability(
        spec, backend.observe_harness, consumer=backend.capabilities.name, surfaces=B3_SURFACES
    )
    # B1 may touch any of the five surfaces, so nothing is *required* here -- but an
    # unreachable surface means a patch to it would score as "no help" rather than "not
    # applied", so the report carries the probe.
    batch = (
        baseline_batch
        if baseline_batch is not None
        else backend.run(spec, inputs, trials=trials, candidate_id="A-baseline", budget=budget)
    )
    baseline = score_candidate(batch, baseline_agent=backend.capabilities.name)

    prompt = brief.render(spec)
    rejections: list[str] = []
    mutation: SurfaceMutation | None = None
    rationale = ""
    cost = 0.0

    for attempt in range(1, max(1, attempts) + 1):
        ask = prompt if attempt == 1 else (
            f"{prompt}\n\n## Your previous reply was rejected\n\n"
            f"{rejections[-1]}\n\nReply again with a single corrected JSON object."
        )
        completion = completer.complete(system=B1_SYSTEM_PROMPT, prompt=ask, max_tokens=max_tokens)
        if completion.usage is not None and budget is not None:
            cost = budget.spent_usd
        try:
            mutation, rationale = parse_patch(
                completion.text,
                allowed_validator_names=backend.capabilities.validator_names,
            )
        except PatchRejected as exc:
            rejections.append(exc.reason)
            mutation = None
            continue
        break

    if mutation is None:
        return B1Result(
            brief=brief,
            baseline=baseline,
            candidate=None,
            mutation=None,
            rationale="",
            receipt=None,
            rejections=rejections,
            prompt_chars=len(prompt),
            cost_usd=cost,
            reachability=reachability.as_payload(),
        )

    patched = mutation.apply_to(spec)
    candidate_batch = backend.run(
        patched, inputs, trials=trials, candidate_id="B1-patch", budget=budget
    )
    candidate = score_candidate(candidate_batch, baseline_agent=backend.capabilities.name)

    receipt: WritebackReceipt | None = None
    if out_spec is not None:
        receipt = write_back(
            spec,
            mutation,
            mutated_by=OptimizerId.B1_BRIEF_PATCH,
            path=out_spec,
            notes=(
                f"B1 brief patch from {brief.incident_id} "
                f"({brief.provenance.value}); fix "
                f"{baseline.incident_fix_rate:.3f} -> {candidate.incident_fix_rate:.3f}, "
                f"control {baseline.control_retention:.3f} -> {candidate.control_retention:.3f}"
            ),
            rationale=rationale or None,
            allowed_surfaces=B3_SURFACES,
            arm="B1",
        )

    return B1Result(
        brief=brief,
        baseline=baseline,
        candidate=candidate,
        mutation=mutation,
        rationale=rationale,
        receipt=receipt,
        rejections=rejections,
        prompt_chars=len(prompt),
        cost_usd=cost,
        reachability=reachability.as_payload(),
    )
