"""Gate 1 -- Structural & Gold/No-Op Parity (SPEC.md §5.E).

Strict criterion: the untouched failing case scores ``0.0`` and the gold solution scores
``1.0``. That is the ``vf-validate --only-noop`` / ``--only-gold`` pair (PREFLIGHT §2.2),
run here against the real engine rather than over the CLI, so the gate works offline with no
runtime, no inference and no ``PRIME_API_KEY``. The CLI equivalent for an auditor who wants
to see it through ``verifiers`` is in each package's README and needs
``--runtime.type subprocess``, because ``vf-validate`` defaults to the Prime cloud runtime
(PREFLIGHT §2.3).

**What a Gate 1 pass does NOT establish, stated here because it has already cost this
project a defect.** ``--only-gold`` replays the *gold literal*. It passes whether or not the
world could have produced the values the gold used. Agent 3 shipped a world seeded
first-wins-per-row, which dropped the incident order's ``total_cents``; the withheld
assertion required ``amount_cents == 4999``, a value reachable from nowhere in the world --
and Gate 1 was green throughout, because the gold trajectory carried 4999 as a literal. Two
of three tasks were solvable only by knowing the answer. Gate 1 is **structurally blind** to
world-sufficiency, and every :class:`~nl2vf.contracts.GateReport` it writes says so in its
reason text. The property it cannot see is established by
:func:`nl2vf.compiler.sufficiency.check_world_sufficiency` at compile time, and that is
checked here as a *structural* precondition: the gate reports whether the compiler's
sufficiency proof ran, instead of letting a Gate 1 pass stand in for it.

The structural half also pins invariant 1. ``harness_spec_digest`` on the plan must equal the
digest of the ``harness_spec.yaml`` on disk. A package compiled against an earlier harness
revision asserts a provenance claim that no longer holds, and invariant 1's entire purpose is
that a harness mutated by B2/B3 without recompiling is *detectable* rather than silently
divergent.
"""

from __future__ import annotations

from pathlib import Path

from nl2vf.compiler.plan import GradingProfile
from nl2vf.compiler.synthesize import harness_digest
from nl2vf.contracts import GateId, GateReport, GateStatus, HarnessSpec, HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH, load_harness_spec
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import run_trajectory, score_rollout
from nl2vf.validation.trajectories import gold_trajectory, noop_trajectory

__all__ = ["GATE1_BLINDNESS", "run_gate1"]

GATE1_BLINDNESS = (
    "Gate 1 is structurally blind to world-sufficiency: --only-gold replays the gold "
    "literal, so this pass is NOT evidence the task is solvable from observed state. "
    "Solvability is established by nl2vf.compiler.sufficiency at compile time; this report's "
    "`sufficiency_proof_available` measurement says whether that proof ran."
)
"""The qualification carried on every Gate 1 report, pass or fail. Never a footnote."""


def _structural_findings(task: LoadedTask, harness: HarnessSpec) -> list[str]:
    """Structural defects that make the gold/no-op pair meaningless if ignored."""
    plan = task.plan
    findings: list[str] = []

    if plan.verifier is not None or not plan.withheld_stripped:
        findings.append(
            f"the solver-visible plan carries withheld material "
            f"(verifier={plan.verifier is not None}, withheld_stripped={plan.withheld_stripped}); "
            f"an agent that can read the assertions can satisfy them without doing the work "
            f"(invariant 3a)"
        )
    if not task.verifier.layer1_signatures and not task.verifier.layer2_assertions:
        findings.append(
            "the withheld bundle declares neither a Layer 1 signature nor a Layer 2 "
            "assertion, so nothing would stop a zero-tool-call prose claim from scoring 1.0"
        )
    if not task.verifier.gold_trajectory:
        findings.append(
            "the withheld bundle carries no gold trajectory, so the --only-gold half of this "
            "gate cannot be measured at all; a task whose fix is unrecorded cannot be shown "
            "to be satisfiable"
        )
    expected = harness_digest(harness)
    if plan.harness_spec_digest != expected:
        findings.append(
            f"harness_spec_digest {plan.harness_spec_digest[:8]} does not match the "
            f"harness_spec.yaml on disk ({expected[:8]}, version {harness.version}); the "
            f"package's invariant-1 provenance claim is false, so its model-facing surface "
            f"may differ from production's. Recompile -- never update the expected digest"
        )
    if plan.harness_version != harness.version:
        findings.append(
            f"plan records harness_version {plan.harness_version}, the harness on disk is "
            f"version {harness.version}"
        )
    return findings


def run_gate1(
    task: LoadedTask,
    *,
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    harness: HarnessSpec | None = None,
    harness_spec_path: Path | str = DEFAULT_HARNESS_SPEC_PATH,
    sufficiency_proof_available: bool = True,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 1 for one compiled task.

    Args:
        task: the loaded task (solver-visible plan plus withheld bundle).
        attempt: the compiler repair attempt this gate is running on.
        profile: grading placement to record on the Layer 2 result.
        harness: an already-loaded harness spec; loaded from ``harness_spec_path`` if absent.
        sufficiency_proof_available: whether the compiler's world-sufficiency proof ran for
            this package. Recorded as a measurement, never used to decide the gate -- Gate 1
            must not appear to have checked something it cannot check.
    """
    guard_trace_ids(
        task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate1.run_gate1(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )
    spec = harness if harness is not None else load_harness_spec(harness_spec_path)
    findings = _structural_findings(task, spec)

    measurements: dict[str, float] = {
        "structural_findings": float(len(findings)),
        "sufficiency_proof_available": float(bool(sufficiency_proof_available)),
        "layer1_signature_count": float(len(task.verifier.layer1_signatures)),
        "layer2_assertion_count": float(len(task.verifier.layer2_assertions)),
    }

    gold_reward: float | None = None
    noop_reward: float | None = None
    detail: list[str] = list(findings)

    if task.verifier.gold_trajectory:
        with worlds_dir("nl2vf-gate1-") as base:
            noop = run_trajectory(
                task.plan, noop_trajectory(), world_root=rollout_roots(base, "noop")
            )
            noop_score = score_rollout(task.verifier, noop, profile=profile)
            gold = run_trajectory(
                task.plan, gold_trajectory(task.verifier), world_root=rollout_roots(base, "gold")
            )
            gold_score = score_rollout(task.verifier, gold, profile=profile)
            noop_reward = noop_score.reward
            gold_reward = gold_score.reward
            measurements["noop_reward"] = noop_reward
            measurements["gold_reward"] = gold_reward
            measurements["noop_layer1"] = noop_score.layer1.score
            measurements["gold_layer1"] = gold_score.layer1.score
            if noop_score.layer2 is not None:
                measurements["noop_layer2"] = noop_score.layer2.score
            if gold_score.layer2 is not None:
                measurements["gold_layer2"] = gold_score.layer2.score
            measurements["gold_tool_calls"] = float(len(gold.calls))

            if noop_reward != 0.0:
                failed = (
                    [item["name"] for item in noop_score.layer2.failed_assertions]
                    if noop_score.layer2 is not None
                    else []
                )
                detail.append(
                    f"the UNTOUCHED task scored {noop_reward} -- it passes without a fix, so "
                    f"it measures nothing. Layer 1 scored {noop_score.layer1.score} with "
                    f"fired={noop_score.layer1.fired}; Layer 2 failed only {failed}. A task "
                    f"that is already satisfied by its own seed world cannot distinguish a "
                    f"fixed agent from an idle one"
                )
            if gold_reward != 1.0:
                failed = (
                    [item["name"] for item in gold_score.layer2.failed_assertions]
                    if gold_score.layer2 is not None
                    else []
                )
                detail.append(
                    f"the GOLD solution scored {gold_reward}, not 1.0: Layer 1 fired "
                    f"{gold_score.layer1.fired}, Layer 2 failed {failed}. The recorded fix "
                    f"does not satisfy this task's own assertions, so no agent can"
                )

    passed = (
        not findings
        and gold_reward == 1.0
        and noop_reward == 0.0
    )
    status = GateStatus.PASSED if passed else GateStatus.FAILED
    if passed:
        reason = (
            f"untouched = {noop_reward}, gold = {gold_reward} over "
            f"{int(measurements['gold_tool_calls'])} executed call(s); structural checks "
            f"clean (invariant 1 digest matches harness_spec.yaml version {spec.version}, "
            f"withheld material absent from the solver-visible plan). {GATE1_BLINDNESS}"
        )
    else:
        reason = "; ".join(detail) + f". {GATE1_BLINDNESS}"

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G1_STRUCTURAL_PARITY,
        status=status,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )
