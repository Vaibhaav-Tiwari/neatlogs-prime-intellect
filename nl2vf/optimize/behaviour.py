"""Behavioural proof that a mutation surface is live: a consequence, not a rendering.

:mod:`nl2vf.optimize.surfaces` asks "does the consumer's *derived surface* change under a
canary?". An audit showed that question is **not sufficient**, and showed it the only way
worth showing anything: by building a consumer that renders all five surfaces faithfully and
enforces none of them. It scored ``REACHED`` on all five and passed ``require()``.

That is not a bug in the probe so much as a limit on what the probe can see. Reachability is a
pure function of the spec, and no pure function of the spec can distinguish *rendering* a
retry policy from *obeying* one. For the ``vf-run`` consumer specifically, ``retry_policy`` is
a verbatim echo and the parity comparison covers only what the model is shown -- so validators
and retry, which are the historical divergence that silently neutered Variant B3 once already,
were not demonstrably live there at all.

So this module asks a different question: **perturb the surface, then look for a consequence
in a rollout.** Three verdicts, and the third is the honest one that reachability could not
express:

* :attr:`Liveness.MOVES` -- the canary produced the *specific* observable consequence it was
  designed to force, attributable to that surface.
* :attr:`Liveness.INERT` -- the canary ran and nothing moved. The surface is not being
  optimized here, whatever the rendering says.
* :attr:`Liveness.UNPROVEN` -- no model-independent consequence exists for this surface, so
  no backend can settle it mechanically.

The canaries are chosen so their consequences are **forced by the runtime rather than by the
agent's judgement**, which is what lets this work on a stochastic backend where a plain
outcome diff is noise:

===========================  ==========================================================
Surface                      Forced consequence
===========================  ==========================================================
``tool_schemas...``          a required property the agent cannot supply -> every call to
                             that tool is schema-rejected before dispatch
``pre_tool_validators``      a blocking guard retargeted to ``*`` -> the first call is
                             refused before dispatch
``retry_policy``             ``max_attempts = 1`` -> an injected transient fault can no
                             longer be retried, so recorded retries drop to zero
``system_prompt``            **none.** Text only influences a model's judgement.
``exemplars``                **none.** Same.
===========================  ==========================================================

The last two rows are the point. ``system_prompt`` and ``exemplars`` are genuinely
:attr:`Liveness.UNPROVEN` by this method, and saying so is better than a ``REACHED`` that a
null consumer can earn. Variant B3 restricts its operator pool to surfaces that ``MOVES`` and
reports the rest as claimed-but-unproven, because a surface that cannot be shown to move is
not being optimized -- and B3's whole claim is that it co-evolves four of them.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import copy
import enum
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from nl2vf.contracts import HarnessSpec, PreToolValidator, RetryPolicy, ToolSpec
from nl2vf.optimize.admission import AdmittedInputs
from nl2vf.optimize.backends.base import RolloutBackend
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.surfaces import B3_SURFACES, Surface

__all__ = [
    "FORCED_CANARIES",
    "ForcedCanary",
    "Liveness",
    "LivenessReport",
    "SurfaceLiveness",
    "SurfaceNotLiveError",
    "forced_signal_names",
    "probe_behaviour",
]

CANARY_PROPERTY = "nl2vf_unsatisfiable_canary"
"""A required schema property no agent can supply, so the rejection is forced not chosen."""


class Liveness(enum.StrEnum):
    """Whether perturbing a surface produced a consequence a rollout can show."""

    MOVES = "moves"
    """The forced consequence appeared. This surface is live in this consumer."""

    INERT = "inert"
    """The canary ran and the consequence did not appear. Not live, whatever is rendered."""

    UNPROVEN = "unproven"
    """No model-independent consequence exists, so no backend can settle it mechanically."""


@dataclass(frozen=True, slots=True)
class SurfaceLiveness:
    """One surface's behavioural verdict, with the signal that decided it."""

    surface: Surface
    liveness: Liveness
    signal: str
    """The specific observable the canary was designed to force, named."""

    detail: str
    baseline_value: int | None = None
    canary_value: int | None = None

    @property
    def ok(self) -> bool:
        return self.liveness is Liveness.MOVES


class SurfaceNotLiveError(RuntimeError):
    """Raised when an arm requires a surface no rollout can show it moving."""

    def __init__(self, backend: str, arm: str, results: Sequence[SurfaceLiveness]) -> None:
        self.backend = backend
        self.results = tuple(results)
        detail = "; ".join(
            f"{r.surface.value}={r.liveness.value} ({r.signal}: {r.detail})" for r in results
        )
        super().__init__(
            f"Variant {arm} cannot be shown to co-evolve {len(results)} surface(s) on backend "
            f"{backend!r}: {detail}. A surface whose perturbation produces no observable "
            f"consequence is not being optimized, however faithfully it is rendered -- an "
            f"audit built a consumer that rendered all five and enforced none, and the "
            f"rendering-based probe passed it on every one. Restrict the arm to the surfaces "
            f"that move, and report the rest as claimed-but-unproven."
        )


# --------------------------------------------------------------------------- the canaries


def _tighten_schema(spec: HarnessSpec) -> HarnessSpec | None:
    """Add an unsatisfiable required property to the first tool. Forces schema rejection."""
    if not spec.tools:
        return None
    tools = [tool.model_copy(deep=True) for tool in spec.tools]
    first = tools[0]
    schema = copy.deepcopy(dict(first.json_schema))
    properties = dict(schema.get("properties") or {})
    properties[CANARY_PROPERTY] = {"type": "string", "minLength": 4096}
    schema["properties"] = properties
    schema["required"] = sorted({*(schema.get("required") or []), CANARY_PROPERTY})
    tools[0] = ToolSpec.model_validate({**first.model_dump(mode="python"), "json_schema": schema})
    return HarnessSpec.model_validate(
        {**spec.model_dump(mode="python"), "tools": [t.model_dump(mode="python") for t in tools]}
    )


def _universal_blocking_guard(spec: HarnessSpec) -> HarnessSpec | None:
    """Retarget a blocking guard to every tool. Forces a pre-dispatch refusal.

    Retargets rather than inventing: a declared validator with no deterministic
    implementation stops the production agent from starting, so an invented name would probe
    error handling instead of the surface.
    """
    blocking = [v for v in spec.pre_tool_validators if v.blocking]
    if not blocking:
        return None
    validators = [v.model_copy(deep=True) for v in spec.pre_tool_validators]
    index = [v.name for v in spec.pre_tool_validators].index(blocking[0].name)
    validators[index] = PreToolValidator.model_validate(
        {**blocking[0].model_dump(mode="python"), "tool": "*"}
    )
    return HarnessSpec.model_validate(
        {
            **spec.model_dump(mode="python"),
            "pre_tool_validators": [v.model_dump(mode="python") for v in validators],
        }
    )


def _no_retries(spec: HarnessSpec) -> HarnessSpec | None:
    """Drop the retry budget to one attempt. Forces recorded retries to zero."""
    if spec.retry_policy.max_attempts <= 1:
        return None
    return HarnessSpec.model_validate(
        {
            **spec.model_dump(mode="python"),
            "retry_policy": RetryPolicy.model_validate(
                {**spec.retry_policy.model_dump(mode="python"), "max_attempts": 1}
            ).model_dump(mode="python"),
        }
    )


@dataclass(frozen=True, slots=True)
class ForcedCanary:
    """A perturbation plus the observable it is designed to force, and in which direction."""

    mutate: Callable[[HarnessSpec], HarnessSpec | None]
    signal: str
    """Name of the :class:`ObservableSignals` field the consequence appears in."""

    direction: str
    """``"rises"`` or ``"falls"``: which way the signal must move for the surface to be live."""

    why: str


FORCED_CANARIES: dict[Surface, ForcedCanary] = {
    Surface.TOOLS: ForcedCanary(
        mutate=_tighten_schema,
        signal="schema_rejections",
        direction="rises",
        why="a required property with minLength 4096 cannot be supplied, so the Tier 3 "
        "boundary guard must reject every call to that tool before dispatch",
    ),
    Surface.PRE_TOOL_VALIDATORS: ForcedCanary(
        mutate=_universal_blocking_guard,
        signal="dispatched_calls",
        direction="falls",
        why="a blocking guard retargeted to '*' refuses calls BEFORE dispatch, so the number "
        "of calls that reach a service must fall. Note the signal is dispatch and not "
        "`blocking_validator_refusals`: measured, that one moved 17 -> 6, i.e. decisively but "
        "in the OPPOSITE direction, because an agent blocked on its first call goes on to "
        "make fewer calls and therefore collects fewer refusals in total. A canary whose "
        "direction depends on how the agent reacts is not a forced consequence",
    ),
    Surface.RETRY_POLICY: ForcedCanary(
        mutate=_no_retries,
        signal="retried_attempts",
        direction="falls",
        why="with one attempt allowed, an injected transient fault can no longer be retried, "
        "so the recorded retry count must drop",
    ),
}
"""The surfaces with a model-independent forced consequence. Three of five, and that is the finding.

``system_prompt`` and ``exemplars`` are absent because text only influences a model's
judgement: there is no perturbation of either whose consequence the runtime forces. They are
therefore :attr:`Liveness.UNPROVEN` by this method on every backend, which is a more honest
verdict than a ``REACHED`` a null consumer can earn.
"""


@dataclass(frozen=True, slots=True)
class LivenessReport:
    """Every surface's behavioural verdict on one backend."""

    backend: str
    results: tuple[SurfaceLiveness, ...]

    def __getitem__(self, surface: Surface) -> SurfaceLiveness:
        for result in self.results:
            if result.surface is surface:
                return result
        raise KeyError(f"surface {surface.value!r} was not probed")

    @property
    def moves(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.liveness is Liveness.MOVES)

    @property
    def inert(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.liveness is Liveness.INERT)

    @property
    def unproven(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.liveness is Liveness.UNPROVEN)

    def require_any(self, surfaces: Sequence[Surface], *, arm: str) -> None:
        """Raise unless at least one of ``surfaces`` was shown to move.

        Raises:
            SurfaceNotLiveError: when every named surface is ``INERT`` or ``UNPROVEN``.
        """
        probed = [self[surface] for surface in surfaces]
        if any(result.ok for result in probed):
            return
        raise SurfaceNotLiveError(self.backend, arm, probed)

    def as_payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "moves": [s.value for s in self.moves],
            "inert": [s.value for s in self.inert],
            "unproven": [s.value for s in self.unproven],
            "surfaces": {
                r.surface.value: {
                    "liveness": r.liveness.value,
                    "signal": r.signal,
                    "detail": r.detail,
                    "baseline": r.baseline_value,
                    "canary": r.canary_value,
                }
                for r in self.results
            },
        }


def _total(rollouts: Sequence[object], field: str) -> int:
    return sum(int(getattr(r.observable, field)) for r in rollouts)  # type: ignore[attr-defined]


def probe_behaviour(
    backend: RolloutBackend,
    spec: HarnessSpec,
    inputs: AdmittedInputs,
    *,
    surfaces: Sequence[Surface] = B3_SURFACES,
    max_tasks: int = 6,
    budget: Budget | None = None,
) -> LivenessReport:
    """Perturb each surface and require the specific consequence it forces.

    Unlike :func:`nl2vf.optimize.sensitivity.probe_sensitivity`, this works on a
    **stochastic** backend, because it does not ask "did any rollout differ" -- which is noise
    under sampling -- but "did the one observable this perturbation forces move in the one
    direction it must". A schema that cannot be satisfied is rejected whatever the model says.

    Args:
        backend: the backend to probe.
        spec: baseline harness. Never mutated.
        inputs: admitted tasks; a chaos-first subset is used.
        surfaces: which surfaces to probe.
        max_tasks: cap on tasks per probe run.
        budget: passed through to the backend.

    Returns:
        A :class:`LivenessReport`. Nothing is raised for an inert surface -- the caller
        decides what it requires, via :meth:`LivenessReport.require_any`.
    """
    chaos_first = [task for task in inputs.tasks if task.chaos] + [
        task for task in inputs.tasks if task.is_control
    ]
    probe_inputs = inputs.subset(task.task_id for task in chaos_first[:max_tasks])
    baseline = backend.run(
        spec, probe_inputs, trials=1, candidate_id="liveness-baseline", budget=budget
    ).rollouts

    results: list[SurfaceLiveness] = []
    for surface in surfaces:
        canary = FORCED_CANARIES.get(surface)
        if canary is None:
            results.append(
                SurfaceLiveness(
                    surface=surface,
                    liveness=Liveness.UNPROVEN,
                    signal="(none)",
                    detail=(
                        "no model-independent consequence exists for this surface: text only "
                        "influences a model's judgement, so no backend can settle it "
                        "mechanically. Reported unproven rather than reachable, because a "
                        "consumer that renders it and enforces nothing earns 'reachable'"
                    ),
                )
            )
            continue

        mutated = canary.mutate(spec)
        if mutated is None:
            results.append(
                SurfaceLiveness(
                    surface=surface,
                    liveness=Liveness.UNPROVEN,
                    signal=canary.signal,
                    detail="the spec offers no material for this canary",
                )
            )
            continue

        after = backend.run(
            mutated,
            probe_inputs,
            trials=1,
            candidate_id=f"liveness-{surface.value}",
            budget=budget,
        ).rollouts
        before_value = _total(baseline, canary.signal)
        after_value = _total(after, canary.signal)
        moved = (
            after_value > before_value
            if canary.direction == "rises"
            else after_value < before_value
        )
        results.append(
            SurfaceLiveness(
                surface=surface,
                liveness=Liveness.MOVES if moved else Liveness.INERT,
                signal=canary.signal,
                detail=(
                    f"{canary.signal} {before_value} -> {after_value} "
                    f"({'as forced' if moved else 'did NOT move as forced'}); {canary.why}"
                ),
                baseline_value=before_value,
                canary_value=after_value,
            )
        )

    return LivenessReport(backend=backend.capabilities.name, results=tuple(results))


def forced_signal_names() -> frozenset[str]:
    """Every :class:`ObservableSignals` field a forced canary asserts on.

    Exposed so a test can check each one still exists on the signal type: a canary asserting
    on a renamed field would silently never move and read as ``INERT`` -- a surface reported
    dead because the probe broke, which is the inverse of the bug this module exists to fix.
    """
    return frozenset(canary.signal for canary in FORCED_CANARIES.values())
