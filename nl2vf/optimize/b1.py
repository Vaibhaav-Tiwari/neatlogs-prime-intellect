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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean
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
  "retry_policy": { <full replacement object> },
  "tools": { "<tool name>": { "<field>": <new value> } },
  "pre_tool_validators": { "<validator name>": { "<field>": <new value> } },
  "exemplars": { "<exemplar name>": { "<field>": <new value> } }
}

For `tools`, `pre_tool_validators` and `exemplars`, give a MAPPING keyed by the entry's `name`,
containing only the fields you are changing. Do not re-emit entries you are leaving alone, and
do not re-emit the fields of an entry you are not changing. Keep the reply small: the harness
is thousands of lines, and a reply that restates it will be cut off before it finishes and
rejected.

To DELETE an entry, map its name to null. To ADD a validator you must use a name that already
exists somewhere in the harness, for the reason above.

Prefer the smallest change that addresses the brief; a patch that rewrites everything is
impossible to attribute.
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


def _apply_entry_patches(
    existing: Sequence[Any], patches: Mapping[str, Any], *, model: type, surface: str
) -> tuple[Any, ...]:
    """Apply name-keyed field patches to a list of named harness entries.

    The compact patch form, and the reason it exists is measured. The first version of this
    prompt asked for full list replacements; against ``claude-haiku-4-5-20251001`` on the real
    harness the reply ran past ``max_tokens`` and came back truncated mid-string, so every
    live Variant B1 attempt was rejected as invalid JSON while every scripted test passed. A
    harness with six tool schemas and two multi-step exemplars simply does not fit in a reply
    budget alongside a one-line change.

    Mapping a name to ``None`` deletes the entry. Unknown names are rejected rather than
    appended: an entry the patch names but the harness does not have is far more likely to be
    a hallucinated name than a deliberate addition, and adding one silently is how a validator
    with no implementation reaches the production agent.

    Raises:
        PatchRejected: on an unknown name, a non-object patch, or a field the model rejects.
    """
    by_name = {entry.name: entry for entry in existing}
    unknown = sorted(set(patches) - set(by_name))
    if unknown:
        raise PatchRejected(
            f"patch for {surface} names entr(ies) {unknown} that the harness does not declare "
            f"(declared: {sorted(by_name)}). An unrecognized name is rejected rather than "
            f"added, because a name the harness has never had is more likely a mistake than a "
            f"deliberate addition."
        )
    result: list[Any] = []
    for entry in existing:
        if entry.name not in patches:
            result.append(entry)
            continue
        patch = patches[entry.name]
        if patch is None:
            continue  # deletion
        if not isinstance(patch, Mapping):
            raise PatchRejected(
                f"patch for {surface}[{entry.name!r}] must be an object of fields to change "
                f"(or null to delete), got {type(patch).__name__}"
            )
        try:
            result.append(model.model_validate({**entry.model_dump(mode="python"), **patch}))
        except (ValidationError, TypeError) as exc:
            raise PatchRejected(
                f"patch for {surface}[{entry.name!r}] failed contract validation: {exc}"
            ) from exc
    return tuple(result)


def parse_patch(
    raw: str,
    *,
    allowed_validator_names: frozenset[str] | None = None,
    spec: HarnessSpec | None = None,
) -> tuple[SurfaceMutation, str]:
    """Parse a model-proposed patch into a validated mutation plus its rationale.

    Accepts two shapes per list surface, because a model writing a one-line change should not
    have to restate the whole harness to do it:

    * a **mapping** keyed by entry ``name``, holding only the fields to change (``null`` to
      delete the entry) -- the compact form the prompt asks for, which needs ``spec``;
    * a **full list** of complete entries -- still accepted, for a patch that genuinely
      rewrites a surface.

    Args:
        raw: the model's reply.
        allowed_validator_names: validator names the evaluating backend can actually
            implement. When given, a patch naming anything else is rejected -- the production
            agent would refuse to start, so applying it would turn a proposal into a crash.
        spec: the parent harness, required to resolve the compact mapping form against the
            entries it patches.

    Returns:
        ``(mutation, rationale)``.

    Raises:
        PatchRejected: if the reply is not a JSON object, names an unknown key or entry, fails
            contract validation, proposes an unimplementable validator, or changes nothing.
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

    def entries(key: str, model: type, current: Sequence[Any] | None) -> tuple[Any, ...] | None:
        if key not in payload:
            return None
        value = payload[key]
        if isinstance(value, Mapping):
            if current is None:
                raise PatchRejected(
                    f"patch for {key} uses the compact name-keyed form, which needs the parent "
                    f"harness to resolve against; pass spec= to parse_patch()",
                    raw=raw,
                )
            return _apply_entry_patches(current, value, model=model, surface=key)
        if isinstance(value, list):
            try:
                return tuple(model.model_validate(item) for item in value)
            except (ValidationError, TypeError) as exc:
                raise PatchRejected(
                    f"patch for {key} failed contract validation: {exc}", raw=raw
                ) from exc
        raise PatchRejected(
            f"patch for {key} must be a name-keyed object or a full list, got "
            f"{type(value).__name__}",
            raw=raw,
        )

    tools = entries("tools", ToolSpec, spec.tools if spec else None)
    validators = entries(
        "pre_tool_validators", PreToolValidator, spec.pre_tool_validators if spec else None
    )
    exemplars = entries("exemplars", Exemplar, spec.exemplars if spec else None)
    try:
        retry = (
            RetryPolicy.model_validate(payload["retry_policy"])
            if "retry_policy" in payload
            else None
        )
    except (ValidationError, TypeError) as exc:
        raise PatchRejected(
            f"patch for retry_policy failed contract validation: {exc}", raw=raw
        ) from exc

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
    label_boundary_verified: bool = False
    """Whether Subsystem E's boundary actually ran over B1's brief surface.

    ``False`` means not verified, which is the live state until
    ``nl2vf.validation.label_boundary`` lands -- not that a violation was found. Carried on the
    result so a B1 number cannot be read as boundary-verified when nothing checked it.
    """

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
    check_label_boundary: bool = True,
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
    # The whole model input for Variant B1, checked as one surface rather than per-part: the
    # brief and the harness are each individually fine and the concatenation is what reaches
    # the coding agent.
    boundary_verified = assert_surface_clean(
        OptimizerSurface.B1_BRIEF,
        prompt,
        check=check_label_boundary,
        context=f"run_b1 rendered prompt for {brief.incident_id}",
    )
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
                spec=spec,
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
            label_boundary_verified=boundary_verified,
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
        label_boundary_verified=boundary_verified,
    )
