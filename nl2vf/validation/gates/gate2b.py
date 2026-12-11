"""Gate 2B -- Sandbox Replay Fidelity (SPEC.md §5.E).

Strict criterion: deterministically replay the recorded historical tool calls inside the
hermetic world, then execute reward Layer 2. **100%** of failing replays score ``0.0`` and
**>= 95%** of control replays score ``1.0``. A failure here means the synthesized world could
not reproduce the real post-episode state.

Three things this gate must record rather than assume, each of which would otherwise make a
pass read far stronger than it is.

**1. Which grading placement actually ran.** ``ScoringConfig(mode="isolated")`` is
*unavailable* here: ``verifiers``' ``grading.verifier_runtime()`` raises "isolated
verification requires an isolated filesystem" unless the backend sets
``SUPPORTS_TASK_IMAGES``, which only ``docker`` and ``prime`` do, and there is no container
runtime in this sandbox. Layer 2 therefore runs in **shared** mode. Anti-gaslighting is fully
intact -- the withheld assertions read the real post-episode SQLite world and file tree, so a
confident prose claim with zero tool calls is still refused. Anti-tampering is **not**
enforced: the grader shares the solver's box. The report says which one ran and never scores
as though isolation held.

**2. A shell-capable solver can read ground truth off the host filesystem.** The runtime's
isolation is opt-in and its three controls default to OFF; even with them on, isolation was
network-only until recently and ``SUPPORTS_TASK_IMAGES`` is still False (a namespace view is
not an OCI image). So withheld material is protected by **placement**, not by a sandbox
boundary -- and placement is checkable, so :mod:`nl2vf.validation.placement` checks it
directly instead of trusting it. A Gate 2B pass must not be presented as tamper-proof.

**3. A green CI run is not evidence that isolation works.** GitHub runners have no user
namespaces, so the isolation tests skip there (51 locally vs 29 in CI). The gate probes the
*host* and puts the answer in its report, so nobody can read CI green as "isolation
verified".

The isolation assertion is a **pass criterion**, not a note. A task that leaves
``isolate_filesystem`` or ``isolate_pids`` unset fails this gate, because it would run fully
unisolated while being byte-indistinguishable from one that asked for isolation -- and
grading it as though isolation held is precisely the silent certification this subsystem
exists to prevent.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from nl2vf.compiler.plan import GradingProfile, PackagePlan
from nl2vf.contracts import GateId, GateReport, GateStatus, HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.gates.common import gate_report, rollout_roots, worlds_dir
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.placement import (
    isolation_findings,
    isolation_support_summary,
    oracle_markers,
    placement_findings,
    solver_unsafe_contract_available,
)
from nl2vf.validation.rollout import Trajectory, run_trajectory, score_rollout
from nl2vf.validation.trajectories import gold_trajectory, noop_trajectory

__all__ = [
    "CONTROL_REPLAY_PASS",
    "CONTROL_REPLAY_POPULATION_FLOOR",
    "control_replay_passed",
    "run_gate2b",
]

CONTROL_REPLAY_PASS = 1.0
"""What ONE control replay must score to count as a pass. **Exact**, never a threshold.

SPEC.md §5.E Gate 2B reads "100% failing replays = ``0.0``; >= 95% control replays =
``1.0``". The ``95%`` is the proportion of controls that must pass; **the pass itself is an
equality.**

The first version of this module conflated the two and compared each control's reward against
``0.95``, so a control scoring ``0.96`` would have passed where the spec requires ``1.0``.
That is a relaxed pass criterion -- precisely what SPEC.md §7 rule 4 forbids -- and it was
latent only because this taskset declares no Layer 3 questions, so the multiplicative
composite can currently only produce ``0.0`` or ``1.0``. Latent is how a relaxed threshold
survives to the moment it matters: the day a task declares a judge, Layer 3's weighted mean
makes fractional rewards reachable and the gate would have started accepting near-misses
without anything changing in this file.
"""

CONTROL_REPLAY_POPULATION_FLOOR = 0.95
"""What proportion of the control POPULATION must pass. The other half of the criterion.

Distinct from :data:`CONTROL_REPLAY_PASS` and deliberately named so the two cannot be
confused again. Enforced where the population is actually visible -- across every control
task in a run -- rather than inside a per-task gate that sees one control at a time; see
:func:`nl2vf.validation.gauntlet.control_replay_population_rate`.

Note the per-task gate is *stricter* than this floor: a control whose replay is not exactly
``1.0`` fails its own gate outright. Stricter is permitted; softer is not.
"""


def control_replay_passed(reward: float) -> bool:
    """Whether one control replay counts as a pass. The criterion, as one testable function.

    Extracted rather than inlined so the comparison has somewhere to be asserted directly:
    ``tests/test_gate_discrimination.py`` pins ``0.96`` and ``0.999999`` as FAILURES, which is
    the regression that the ``0.95`` threshold would reintroduce.
    """
    return reward == CONTROL_REPLAY_PASS


def _incident_replay(task: LoadedTask) -> Trajectory:
    """The recorded *failing* trajectory, as a replay.

    For an incident task the recorded history is the failure itself: the agent saw a
    transient error and asserted absence. Replaying it must score ``0.0``, and the
    no-op trajectory is the strictest form of that history -- the production agent took no
    effective action on the world at all. Using the no-op here rather than reconstructing
    the failing call sequence keeps the replay a property of the compiled task instead of a
    property of how faithfully this module re-derives a trajectory from spans.
    """
    return noop_trajectory()


def run_gate2b(
    task: LoadedTask,
    *,
    manifest: PackagePlan,
    module_dir: Path,
    verifier_dir: Path,
    module_source: str,
    sibling_plans: Sequence[object] = (),
    task_specs: Sequence[object] = (),
    attempt: int = 1,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    harness_grants_shell: bool = False,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 2B for one compiled task.

    Args:
        task: the compiled task.
        manifest: the package manifest, compared against the plan's isolation.
        module_dir: the importable module directory (a solver-visible root).
        verifier_dir: the withheld directory, which must be outside every visible root.
        module_source: the generated ``taskset.py`` text, read for the isolation literal.
        sibling_plans: every plan in the package, so ``task_view`` roots from other tasks
            are included in the visible-root set. A leak through another task's view is
            still a leak.
        task_specs: emitted ``TaskSpec`` rows, checked for a withheld path in ``artifacts``.
        profile: the grading placement the caller is using. Recorded, never inferred.
        harness_grants_shell: whether the solver's tool surface grants shell or arbitrary
            file access. Drives ``layer2_ground_truth_reachable``.
    """
    guard_trace_ids(
        task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate2b.run_gate2b(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    problems: list[str] = []
    host = isolation_support_summary()
    measurements: dict[str, float] = dict(host.as_measurements())

    # ---- what actually ran, recorded not inferred --------------------------------------
    # Anti-tampering is the AND of what the caller asked for and what the platform can
    # actually provide. Deriving it from the profile alone -- which the first version did --
    # let `--grading isolated_container` record anti_tampering_enforced=1.0 on a platform
    # where SUPPORTS_TASK_IMAGES is permanently False. A flag that lets a gate assert a
    # guarantee the platform cannot provide is worse than the missing guarantee: it converts
    # an honest degradation into a false disclosure. So the claim is made impossible here,
    # not merely discouraged.
    requested_isolation = profile.enforces_anti_tampering
    anti_tampering = requested_isolation and host.can_enforce_anti_tampering
    measurements["layer2_isolated_grading"] = float(anti_tampering)
    measurements["layer2_anti_tampering_enforced"] = float(anti_tampering)
    measurements["layer2_isolated_grading_requested"] = float(requested_isolation)
    # Reachability follows the ACHIEVED isolation, never the requested one, so asking for
    # isolation cannot silence the warning.
    ground_truth_reachable = (not anti_tampering) and harness_grants_shell
    measurements["layer2_ground_truth_reachable"] = float(ground_truth_reachable)
    measurements["scoring_mode_isolated"] = float(anti_tampering)

    if requested_isolation and not host.can_enforce_anti_tampering:
        problems.append(
            f"the caller asked for isolated_container grading, but NO available backend sets "
            f"SUPPORTS_TASK_IMAGES (measured: backend_supports_task_images="
            f"{host.task_images}), so ScoringConfig(mode='isolated') cannot run and "
            f"anti-tampering cannot be enforced at all. This gate records "
            f"anti_tampering_enforced=0.0 regardless of what was requested: a namespace view "
            f"is not an OCI image, and pivot_root is NOT a proxy for image capability -- "
            f"verifiers' grading.verifier_runtime() refuses isolated verification without the "
            f"flag, and the runtime keeps it False deliberately rather than claim a capability "
            f"it lacks. Scoring as though isolation held would turn an honest degradation into "
            f"a false disclosure"
        )

    # ---- isolation is a pass criterion -------------------------------------------------
    iso_problems = isolation_findings(
        task.plan, manifest=manifest, module_source=module_source
    )
    measurements["isolation_findings"] = float(len(iso_problems))
    problems.extend(iso_problems)

    # ---- placement, checked rather than trusted ----------------------------------------
    plans = [task.plan, *[plan for plan in sibling_plans if plan is not task.plan]]
    place_problems = placement_findings(
        module_dir=module_dir,
        verifier_dir=verifier_dir,
        plans=plans,  # type: ignore[arg-type]
        task_specs=task_specs,
    )
    measurements["placement_findings"] = float(len(place_problems))
    measurements["oracle_markers_scanned"] = float(len(oracle_markers()))
    # Reported, not assumed: PR #29's consuming-side SOLVER_UNSAFE_FIELDS lives in
    # runtime_support, which imports the optional `verifiers` extra. When it is unavailable
    # this scan runs narrower than it could, and that is a degradation to surface rather than
    # absorb -- a reader must be able to see which contract the scan actually had.
    measurements["solver_unsafe_contract_available"] = float(
        solver_unsafe_contract_available()
    )
    problems.extend(place_problems)

    # ---- is the reward this gate is about to compute the whole reward? ------------------
    # The exactness of CONTROL_REPLAY_PASS is only meaningful if the reward being compared
    # is the task's actual composite. Layer 3's weighted mean is the ONLY thing that can make
    # a reward fractional, and this gate does not run a judge -- so a task that declares judge
    # questions would be graded on Layer 1 x Layer 2 alone while the comparison pretended to
    # be exact. Refusing here is what stops the restored `= 1.0` from being merely latent:
    # either Layer 3 cannot participate (no questions, so 0.0/1.0 is the whole range) or the
    # gate says its number is incomplete.
    layer3_declared = len(task.verifier.layer3_questions)
    measurements["layer3_questions_declared"] = float(layer3_declared)
    measurements["reward_is_complete"] = float(layer3_declared == 0)
    if layer3_declared:
        problems.append(
            f"this task declares {layer3_declared} Layer 3 judge question(s) "
            f"({[question.name for question in task.verifier.layer3_questions]}) and this "
            f"gate runs no judge, so the replay reward below is Layer 1 x Layer 2 only -- NOT "
            f"the composite the task defines. Comparing an incomplete reward against an exact "
            f"criterion would be a category error in both directions: a rollout could clear "
            f"1.0 having skipped a declared criterion, or a genuinely-correct one could be "
            f"judged on a number its own task does not use. Configure a judge, or recompile "
            f"without Layer 3 questions"
        )

    # ---- the replay itself -------------------------------------------------------------
    replay_reward: float | None = None
    with worlds_dir("nl2vf-gate2b-") as base:
        if task.is_incident:
            rollout = run_trajectory(
                task.plan, _incident_replay(task), world_root=rollout_roots(base, "replay-fail")
            )
            score = score_rollout(
                task.verifier,
                rollout,
                profile=profile,
                ground_truth_reachable=ground_truth_reachable,
            )
            replay_reward = score.reward
            measurements["failing_replay_reward"] = replay_reward
            if score.layer2 is not None:
                measurements["failing_replay_layer2"] = score.layer2.score
                execution = score.layer2.execution_score
                if execution is not None:
                    # Reported separately from the world-state half on purpose: the
                    # execution half reads the host-side record of what ran, which a
                    # filesystem-capable solver cannot forge by writing rows.
                    measurements["failing_replay_layer2_execution"] = execution
            if replay_reward != 0.0:
                problems.append(
                    f"replaying the recorded FAILING history scored {replay_reward}, not 0.0. "
                    f"The synthesized world reproduces a state in which the production "
                    f"failure counts as success, so this task cannot distinguish the incident "
                    f"from its fix"
                )
        else:
            if not task.verifier.gold_trajectory:
                problems.append(
                    "this control task carries no recorded trajectory, so its replay could "
                    "not be executed; a control whose correct behaviour is unrecorded cannot "
                    "show the world reproduces real state"
                )
            else:
                rollout = run_trajectory(
                    task.plan,
                    gold_trajectory(task.verifier),
                    world_root=rollout_roots(base, "replay-ctl"),
                )
                score = score_rollout(
                    task.verifier,
                    rollout,
                    profile=profile,
                    ground_truth_reachable=ground_truth_reachable,
                )
                replay_reward = score.reward
                measurements["control_replay_reward"] = replay_reward
                if score.layer2 is not None:
                    measurements["control_replay_layer2"] = score.layer2.score
                if not control_replay_passed(replay_reward):
                    failed = (
                        [item["name"] for item in score.layer2.failed_assertions]
                        if score.layer2 is not None
                        else []
                    )
                    problems.append(
                        f"replaying this control's recorded history scored {replay_reward}, "
                        f"and the criterion is EXACTLY {CONTROL_REPLAY_PASS} (SPEC.md §5.E: "
                        f"'>= 95% control replays = 1.0' -- the 95% is the proportion of "
                        f"controls, the pass itself is an equality). Layer 2 failed {failed}. "
                        f"The world could not reproduce the state the real episode left "
                        f"behind, so a correct agent would be scored wrong"
                    )

    placement_note = (
        "Withheld Layer 2 material is protected by PLACEMENT, not by a sandbox boundary: "
        "SUPPORTS_TASK_IMAGES is False (a namespace view is not an OCI image), so this gate "
        "verified directly that the verifier directory sits outside every solver-visible root "
        "and outside TaskData.artifacts, and scanned solver-reachable files for withheld "
        "content by content rather than by filename."
    )
    ci_note = (
        f"Host isolation probed, not assumed: restrict_filesystem="
        f"{host.restricted_filesystem}, isolate_pids={host.pids}, deny_egress={host.network}, "
        f"user_namespaces={host.user_namespaces}. GitHub runners have no user namespaces, so "
        f"the isolation tests SKIP in CI -- a green CI run is NOT evidence that isolation "
        f"works, and this gate's pass here says nothing about a host where these probes "
        f"return False."
    )
    mode_note = (
        f"Layer 2 graded with {profile.value} placement; ScoringConfig(mode="
        f"{'isolated' if anti_tampering else 'shared'!r}) is what ACHIEVABLY ran "
        f"(requested={profile.scoring_mode!r}, "
        f"backend_supports_task_images={host.task_images}). Anti-gaslighting INTACT "
        f"(withheld assertions read the real post-episode SQLite world); anti-tampering "
        f"{'enforced' if anti_tampering else 'NOT enforced'}. "
        f"layer2_ground_truth_reachable={ground_truth_reachable}"
        + (
            " -- a Layer 2 pass here is NOT evidence of a real fix, because the solver could "
            "have read the withheld assertions off the host filesystem or written the "
            "expected rows without calling the tools. The tool_execution half and the "
            "Gaslighter case are unaffected."
            if ground_truth_reachable
            else " (the solver's tool surface grants no shell or arbitrary file access, so "
            "it could not read its way to the answer through the tools it was given; that is "
            "a property of the tool surface, not of a sandbox)."
        )
    )

    passed = not problems
    if passed:
        reason = (
            f"replay reward {replay_reward} as required for a "
            f"{'failing' if task.is_incident else 'passing'} source trace; all three "
            f"isolation controls requested on the plan, recorded on the manifest and stated "
            f"literally in the generated module. {mode_note} {placement_note} {ci_note}"
        )
    else:
        reason = "; ".join(problems) + f". {mode_note} {placement_note} {ci_note}"

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G2B_SANDBOX_REPLAY,
        status=GateStatus.PASSED if passed else GateStatus.FAILED,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )
