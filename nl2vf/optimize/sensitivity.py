"""Sensitivity: whether the *agent* under evaluation can respond to a surface at all.

:mod:`nl2vf.optimize.surfaces` answers "does the mutation reach the evaluated harness?".
That is necessary and it is not sufficient. A mutation can reach the harness perfectly and
still be unable to change any outcome, because the agent being evaluated does not read that
kind of information.

This is not hypothetical; it is measured, and it is the sharpest thing an auditor can attack
in this subsystem. Against Agent 1's deterministic reference agents, on the committed
``harness_spec.yaml`` and the 24-scenario corpus:

===========================  ============  ============  ==========================================
Surface                      Reachable     Sensitive     Measured effect on the careless agent
===========================  ============  ============  ==========================================
``retry_policy``             yes           **yes**       ``max_attempts`` 3 -> 6 fixed 2/12 chaos
                                                         scenarios, 12/12 controls retained
``tool_schemas...``          yes           **partly**    requiring ``issue_refund.idempotency_key``
                                                         produced 35 schema rejections and dropped
                                                         control retention to 0/12; changing a tool
                                                         *description* changed nothing
``pre_tool_validators``      yes           **partly**    ``blocking`` and targeting are enforced
                                                         mechanically; ``condition`` prose is not
``system_prompt``            yes           **no**        appending four hard policy rules changed
                                                         0 of 24 episodes
``exemplars``                yes           **no**        text only
===========================  ============  ============  ==========================================

The reason is structural: a reference agent is a Python program that decides from conversation
*state*, so it obeys anything the runtime enforces (schemas, guards, retries) and ignores
anything that is only *written* (prompts, descriptions, exemplars).

**The consequence for the §6 matrix is decisive.** Variant B2 mutates the system prompt and
nothing else (SPEC.md §9.1). On a deterministic reference agent, B2 is therefore structurally
incapable of improving anything -- its ceiling is zero by construction, not by measurement. A
report of "B3 beat B2" from that backend would be an artifact of the backend, not a finding
about harness co-evolution. :meth:`SensitivityReport.require` refuses to let B2 run there, and
:func:`comparison_is_meaningful` refuses to let a B2-vs-B3 comparison be published from it.

For a stochastic agent (a live model) a single differing rollout is not evidence either way,
so the probe reports :attr:`Sensitivity.INCONCLUSIVE` rather than spending the budget to
chase significance it cannot reach at this sample size. That is also why the honest home for
the B2-vs-B3 comparison is the live backend, and why this module says so instead of letting a
free, convenient, meaningless number stand in for it.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import enum
import json
from collections.abc import Sequence
from dataclasses import dataclass

from nl2vf.contracts import HarnessSpec
from nl2vf.optimize.admission import AdmittedInputs
from nl2vf.optimize.backends.base import Rollout, RolloutBackend
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.surfaces import B3_SURFACES, Surface, canary_mutation, canary_variants

__all__ = [
    "Sensitivity",
    "SensitivityReport",
    "SurfaceInsensitiveError",
    "SurfaceSensitivity",
    "comparison_is_meaningful",
    "probe_sensitivity",
]

DEFAULT_PROBE_TASKS = 8
"""Tasks used per surface probe. Small on purpose: the probe is a precondition, not a result."""


class Sensitivity(enum.StrEnum):
    """Whether a canary mutation to a surface changed any *outcome*."""

    SENSITIVE = "sensitive"
    """At least one rollout differed. Optimizing this surface can change the metric."""

    INSENSITIVE = "insensitive"
    """Every rollout was identical. Optimizing this surface cannot change the metric here."""

    INCONCLUSIVE = "inconclusive"
    """Undecidable: a stochastic agent, or no material to mutate."""


class SurfaceInsensitiveError(RuntimeError):
    """Raised when an arm's only mutation surface cannot change any outcome on this backend."""

    def __init__(self, backend: str, arm: str, results: Sequence[SurfaceSensitivity]) -> None:
        self.backend = backend
        self.arm = arm
        self.results = tuple(results)
        detail = "; ".join(f"{r.surface.value}={r.sensitivity.value} ({r.detail})" for r in results)
        super().__init__(
            f"Variant {arm} cannot be measured on backend {backend!r}: {detail}. The mutation "
            f"reaches the harness, but the agent under evaluation does not respond to it, so "
            f"this arm's ceiling here is zero by construction rather than by measurement -- "
            f"and a cross-arm comparison drawn from it would report a property of the backend "
            f"as a property of the method. Run this arm against an agent that reads the "
            f"surface (AgentKind.LIVE for prompt-shaped surfaces), or report the arm as "
            f"not-measured and say why."
        )


@dataclass(frozen=True, slots=True)
class SurfaceSensitivity:
    """One surface's sensitivity result for one backend."""

    surface: Surface
    sensitivity: Sensitivity
    canary: str
    detail: str
    rollouts_changed: int = 0
    rollouts_compared: int = 0

    @property
    def ok(self) -> bool:
        return self.sensitivity is Sensitivity.SENSITIVE


@dataclass(frozen=True, slots=True)
class SensitivityReport:
    """Every probed surface's sensitivity on one backend."""

    backend: str
    deterministic: bool
    results: tuple[SurfaceSensitivity, ...]

    def __getitem__(self, surface: Surface) -> SurfaceSensitivity:
        for result in self.results:
            if result.surface is surface:
                return result
        raise KeyError(f"surface {surface.value!r} was not probed")

    @property
    def sensitive(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.ok)

    @property
    def insensitive(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.sensitivity is Sensitivity.INSENSITIVE)

    def require_any(self, surfaces: Sequence[Surface], *, arm: str) -> None:
        """Raise unless **at least one** of ``surfaces`` can change an outcome here.

        "Any" rather than "all" on purpose. Variant B3 owns five surfaces and is a real
        experiment if even one of them moves the metric; Variant B2 owns one, so for B2 "any"
        and "all" coincide and this is the check that stops a structurally-zero B2 from being
        reported as a measured zero.

        Raises:
            SurfaceInsensitiveError: when every named surface is insensitive. An
                ``INCONCLUSIVE`` surface does not trigger it -- undecidable is not disproved.
        """
        probed = [self[surface] for surface in surfaces]
        if any(result.sensitivity is not Sensitivity.INSENSITIVE for result in probed):
            return
        raise SurfaceInsensitiveError(self.backend, arm, probed)

    def as_payload(self) -> dict[str, object]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "backend": self.backend,
            "deterministic": self.deterministic,
            "surfaces": {
                r.surface.value: {
                    "sensitivity": r.sensitivity.value,
                    "canary": r.canary,
                    "detail": r.detail,
                    "rollouts_changed": r.rollouts_changed,
                    "rollouts_compared": r.rollouts_compared,
                }
                for r in self.results
            },
        }


def _fingerprint(rollout: Rollout) -> tuple[str, str]:
    """``(task_id, outcome digest)``. Excludes wall-clock latency, which is never stable."""
    outcome = json.dumps(
        {
            "trial_index": rollout.trial_index,
            "passed": rollout.passed,
            "observable": rollout.observable.as_payload(),
            "trajectory": rollout.trajectory.as_payload(),
            "error": rollout.error,
        },
        sort_keys=True,
        default=repr,
    )
    return rollout.task.task_id, outcome


def probe_sensitivity(
    backend: RolloutBackend,
    spec: HarnessSpec,
    inputs: AdmittedInputs,
    *,
    surfaces: Sequence[Surface] = B3_SURFACES,
    max_tasks: int = DEFAULT_PROBE_TASKS,
    budget: Budget | None = None,
) -> SensitivityReport:
    """Probe which of ``surfaces`` can change an outcome on ``backend``.

    Runs the baseline once and each surface's canary once, over at most ``max_tasks`` of the
    admitted tasks (chaos tasks preferred, since a control that already passes has less room
    to move), and compares rollout fingerprints.

    For a **non-deterministic** backend nothing is run at all: a stochastic agent's rollout
    diff is not evidence of sensitivity, and burning budget to produce an unsound answer is
    worse than declining. Every surface comes back ``INCONCLUSIVE`` with that reason.

    Args:
        backend: the backend to probe.
        spec: baseline harness. Never mutated.
        inputs: admitted tasks. A subset is used.
        surfaces: which surfaces to probe.
        max_tasks: cap on tasks per probe run.
        budget: passed through to the backend.

    Returns:
        A :class:`SensitivityReport`. Raises nothing for an insensitive surface -- the caller
        decides what it requires, via :meth:`SensitivityReport.require_any`.
    """
    capabilities = backend.capabilities
    if not capabilities.deterministic:
        return SensitivityReport(
            backend=capabilities.name,
            deterministic=False,
            results=tuple(
                SurfaceSensitivity(
                    surface=surface,
                    sensitivity=Sensitivity.INCONCLUSIVE,
                    canary="not run",
                    detail=(
                        "backend is stochastic: a single differing rollout is not evidence of "
                        "sensitivity, and establishing it properly would cost more inference "
                        "than the probe is worth. Sensitivity is asserted structurally instead "
                        "-- a model reads its system prompt, tool descriptions and exemplars by "
                        "definition, which is why the prompt-shaped arms belong here"
                    ),
                )
                for surface in surfaces
            ),
        )

    chaos_first = [task for task in inputs.tasks if task.chaos] + [
        task for task in inputs.tasks if task.is_control
    ]
    probe_inputs = inputs.subset(task.task_id for task in chaos_first[:max_tasks])

    baseline = dict(
        _fingerprint(rollout)
        for rollout in backend.run(
            spec, probe_inputs, trials=1, candidate_id="sensitivity-baseline", budget=budget
        ).rollouts
    )

    results: list[SurfaceSensitivity] = []
    for surface in surfaces:
        variants = canary_variants(spec, surface)
        if not variants:
            results.append(
                SurfaceSensitivity(
                    surface=surface,
                    sensitivity=Sensitivity.INCONCLUSIVE,
                    canary="none applied",
                    detail=canary_mutation(spec, surface)[1],
                )
            )
            continue

        changed = 0
        compared = 0
        moved: list[str] = []
        for index, (mutated, description) in enumerate(variants):
            after = backend.run(
                mutated,
                probe_inputs,
                trials=1,
                candidate_id=f"sensitivity-{surface.value}-{index}",
                budget=budget,
            ).rollouts
            differing = sum(
                1
                for rollout in after
                if baseline.get(_fingerprint(rollout)[0]) != _fingerprint(rollout)[1]
            )
            compared += len(after)
            changed += differing
            if differing:
                moved.append(f"{description} ({differing}/{len(after)})")

        verdict = Sensitivity.SENSITIVE if changed else Sensitivity.INSENSITIVE
        detail = (
            "variant(s) that moved an outcome: " + "; ".join(moved)
            if moved
            else (
                f"every rollout was byte-identical under all {len(variants)} canary "
                f"variant(s): this agent does not act on this surface, so optimizing it "
                f"cannot move the metric on this backend"
            )
        )
        results.append(
            SurfaceSensitivity(
                surface=surface,
                sensitivity=verdict,
                canary="; ".join(description for _, description in variants),
                detail=detail,
                rollouts_changed=changed,
                rollouts_compared=compared,
            )
        )

    return SensitivityReport(
        backend=capabilities.name, deterministic=True, results=tuple(results)
    )


def comparison_is_meaningful(
    report: SensitivityReport, arms: dict[str, Sequence[Surface]]
) -> tuple[bool, str]:
    """Whether a cross-arm comparison can be published from this backend.

    A comparison between two arms is meaningful only when **both** have at least one surface
    that can move the metric. If one arm's whole surface is insensitive, the comparison
    measures the backend rather than the arms, and its most quotable sentence -- "B3
    outperformed B2" -- would be true of the backend and false of the method.

    Args:
        report: the sensitivity probe.
        arms: arm name -> that arm's surfaces, e.g. ``{"B2": B2_SURFACES, "B3": B3_SURFACES}``.

    Returns:
        ``(ok, reason)``. ``reason`` is written to be quotable in a report either way.
    """
    dead = [
        arm
        for arm, surfaces in arms.items()
        if all(report[surface].sensitivity is Sensitivity.INSENSITIVE for surface in surfaces)
    ]
    if dead:
        return False, (
            f"not comparable on {report.backend}: arm(s) {sorted(dead)} have no surface that "
            f"can change an outcome on this backend, so their ceiling is zero by construction. "
            f"Any ranking against them would report a property of the backend as a property of "
            f"the method."
        )
    return True, (
        f"comparable on {report.backend}: every arm has at least one surface measured "
        f"sensitive ({[s.value for s in report.sensitive]})."
    )
