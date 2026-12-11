"""The inference-time mutation surfaces, and a probe that proves a mutation is not inert.

SPEC.md §3 invariant 1 names five surfaces that ``harness_spec.yaml`` owns and that both the
production agent and the evaluated ``verifiers`` ``Harness`` must consume from it. Variant B3
co-evolves all of them; Variant B2 is restricted to the first.

The reason this module exists rather than a tuple of strings: **this project has already found
four places where the compiled harness and production disagreed** -- an appended ``Returns:``,
missing exemplars, missing validators and retry policy, and tool-payload guidance -- and each
one was invisible. A mutation to a surface the evaluated harness never reads does not fail. It
scores the same as the unmutated harness, and the arm that owns that surface quietly measures
nothing. Half of B3's optimization space was inert exactly this way until an audit found it,
with no test red anywhere (``tests/test_invariant1_enforced.py``, Subsystem C).

So no optimizer in this package takes a surface on trust. :func:`probe_reachability` applies a
**canary mutation** to each surface and asserts that what the evaluating consumer derives from
the spec actually changes. :meth:`ReachabilityReport.require` turns an inert surface into an
exception before any rollout is spent, and :class:`SurfaceUnreachableError` says which surface
and against which consumer.

The probe carries its own validity check. A consumer that simply echoed the spec back would
report every surface reachable, including surfaces it does not implement -- so every probe
also runs a **negative control**: bumping ``HarnessSpec.version`` and stamping provenance must
*not* change the derived surface, because neither is an inference-time input. A consumer that
responds to the negative control is echoing rather than deriving, and every one of its
positive results is reported :attr:`Reachability.INCONCLUSIVE` instead of believed.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import enum
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from nl2vf.contracts import (
    Exemplar,
    HarnessProvenance,
    HarnessSpec,
    OptimizerId,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)

__all__ = [
    "B2_SURFACES",
    "B3_SURFACES",
    "CANARY_MARKER",
    "HarnessObserver",
    "Reachability",
    "ReachabilityReport",
    "Surface",
    "SurfaceReachability",
    "SurfaceUnreachableError",
    "canary_mutation",
    "canary_variants",
    "probe_reachability",
]

CANARY_MARKER = "NL2VF_SURFACE_CANARY_7f3c"
"""Sentinel text a canary mutation injects. Distinctive so a grep can find a leaked one."""


class Surface(enum.StrEnum):
    """The five inference-time surfaces of SPEC.md §3 invariant 1.

    §5 Subsystem F.3 describes B3 as mutating "all 4 inference-time surfaces" because it
    groups the deterministic pre-tool guardrails and the retry logic into one bullet. They are
    two independent fields of :class:`~nl2vf.contracts.HarnessSpec` with two independent
    failure modes, so they are two members here; :data:`B3_SURFACES` is still exactly §5.F.3's
    list.
    """

    SYSTEM_PROMPT = "system_prompt"
    TOOLS = "tool_schemas_and_descriptions"
    PRE_TOOL_VALIDATORS = "pre_tool_validators"
    RETRY_POLICY = "retry_policy"
    EXEMPLARS = "exemplars"

    @property
    def shown_to_the_model(self) -> bool:
        """Whether the model sees this surface at all.

        The two that return ``False`` -- validators and retry policy -- are the two that
        reached the compiled task not at all while every presence check stayed green, because
        a comparison of what the model is *shown* cannot fail on a field it never reads.
        """
        return self in (Surface.SYSTEM_PROMPT, Surface.TOOLS, Surface.EXEMPLARS)


B3_SURFACES: tuple[Surface, ...] = (
    Surface.SYSTEM_PROMPT,
    Surface.TOOLS,
    Surface.PRE_TOOL_VALIDATORS,
    Surface.RETRY_POLICY,
    Surface.EXEMPLARS,
)
"""Variant B3's full co-evolution surface (SPEC.md §5 Subsystem F.3)."""

B2_SURFACES: tuple[Surface, ...] = (Surface.SYSTEM_PROMPT,)
"""Variant B2's surface: the system prompt and nothing else.

SPEC.md §9.1 is explicit that B2 "must not quietly grow into B3 by also mutating tool schemas,
guardrails or exemplars" -- the B2-vs-B3 comparison is only meaningful while the two differ in
surface rather than in luck.
"""


class Reachability(enum.StrEnum):
    """Whether a canary mutation to a surface changed what a consumer derives."""

    REACHED = "reached"
    """The consumer's derived surface changed. A mutation here can be measured."""

    UNREACHABLE = "unreachable"
    """The consumer ignored the mutation. Optimizing this surface measures nothing."""

    INCONCLUSIVE = "inconclusive"
    """The probe could not decide: no material to mutate, or the consumer failed its control."""


class SurfaceUnreachableError(RuntimeError):
    """Raised when an optimizer requires a surface its evaluating consumer does not read."""

    def __init__(self, consumer: str, results: Sequence[SurfaceReachability]) -> None:
        self.consumer = consumer
        self.results = tuple(results)
        detail = "; ".join(
            f"{r.surface.value}={r.reachability.value} ({r.detail})" for r in results
        )
        super().__init__(
            f"consumer {consumer!r} does not read {len(results)} required mutation surface(s): "
            f"{detail}. An optimizer arm whose mutations never reach the evaluated harness "
            f"measures nothing -- it scores identically to the unmutated baseline and the "
            f"result looks like 'this surface does not help' rather than 'this surface was "
            f"never applied' (SPEC.md §3 invariant 1). Fix the consumer, or drop the surface "
            f"from the arm and say so in the report."
        )


HarnessObserver = Callable[[HarnessSpec], object]
"""What a consumer derives from a harness spec: the thing a mutation must be able to change.

Must be **derived**, not echoed -- see the module docstring's negative control. The return
value only needs to be deterministic and comparable after
:func:`json.dumps`-style canonicalization; backends return a dict of their rendered system
message, tool definitions, validator chain and retry plan.
"""


@dataclass(frozen=True, slots=True)
class SurfaceReachability:
    """One surface's probe result against one consumer."""

    surface: Surface
    reachability: Reachability
    canary: str
    """Human-readable description of the mutation that was applied."""

    detail: str
    """Why the probe concluded what it concluded."""

    @property
    def ok(self) -> bool:
        return self.reachability is Reachability.REACHED


@dataclass(frozen=True, slots=True)
class ReachabilityReport:
    """Every surface's probe result against one consumer, plus the negative control."""

    consumer: str
    results: tuple[SurfaceReachability, ...]
    control_passed: bool
    """False when the consumer responded to a non-inference-time change (version/provenance)."""

    control_detail: str

    def __getitem__(self, surface: Surface) -> SurfaceReachability:
        for result in self.results:
            if result.surface is surface:
                return result
        raise KeyError(f"surface {surface.value!r} was not probed")

    @property
    def reached(self) -> tuple[Surface, ...]:
        return tuple(r.surface for r in self.results if r.reachability is Reachability.REACHED)

    @property
    def not_reached(self) -> tuple[Surface, ...]:
        """Surfaces that are unreachable *or* inconclusive -- anything not proven live."""
        return tuple(r.surface for r in self.results if r.reachability is not Reachability.REACHED)

    def require(self, surfaces: Iterable[Surface]) -> None:
        """Raise unless every surface in ``surfaces`` was proven reachable.

        Call this in an optimizer entrypoint, before spending a single rollout.

        Raises:
            SurfaceUnreachableError: naming each surface that is not live.
        """
        wanted = list(dict.fromkeys(surfaces))
        failures = [self[surface] for surface in wanted if not self[surface].ok]
        if failures:
            raise SurfaceUnreachableError(self.consumer, failures)

    def as_payload(self) -> dict[str, object]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "consumer": self.consumer,
            "control_passed": self.control_passed,
            "control_detail": self.control_detail,
            "surfaces": {
                r.surface.value: {
                    "reachability": r.reachability.value,
                    "canary": r.canary,
                    "detail": r.detail,
                }
                for r in self.results
            },
        }


def _canonical(value: object) -> str:
    """Stable text for comparing two derived surfaces."""
    try:
        return json.dumps(value, sort_keys=True, default=repr)
    except (TypeError, ValueError):  # pragma: no cover - default=repr makes this very unlikely
        return repr(value)


def canary_variants(spec: HarnessSpec, surface: Surface) -> list[tuple[HarnessSpec, str]]:
    """Every detectable canary for ``surface``, as ``(mutated spec, description)`` pairs.

    Returns an empty list when the spec offers nothing to mutate -- a spec with no exemplars
    cannot prove whether a consumer reads exemplars, and claiming either answer from it would
    be a guess.

    Most surfaces have one variant. :attr:`Surface.TOOLS` has **two**, because SPEC.md §5.F.3
    folds two mechanisms into one surface -- "tool JSON schemas, descriptions, and parameter
    validation constraints" -- and they are read by different things. A description is read by
    the model and nothing else; a schema is enforced mechanically by the Tier 3 boundary
    guard. On a deterministic agent the first is inert and the second is decisive (measured:
    adding a required property produced 35 schema rejections), so a single-variant probe
    would report the whole surface dead and be wrong by half.

    No variant invents a new ``pre_tool_validator`` name. A declared validator with no
    deterministic implementation is refused by the production agent outright
    (``workloads.ops_sql_agent.validators.UnimplementedValidatorError``), so such a canary
    would probe the consumer's error handling rather than the surface.
    """
    payload = spec.model_dump(mode="python")
    variants: list[tuple[HarnessSpec, str]] = []

    if surface is Surface.SYSTEM_PROMPT:
        variants.append(
            (
                HarnessSpec.model_validate(
                    {**payload, "system_prompt": f"{spec.system_prompt}\n\n{CANARY_MARKER}"}
                ),
                "appended a sentinel line to system_prompt",
            )
        )
        return variants

    if surface is Surface.TOOLS:
        if not spec.tools:
            return []
        first = spec.tools[0]

        described = [tool.model_copy(deep=True) for tool in spec.tools]
        described[0] = ToolSpec.model_validate(
            {
                **first.model_dump(mode="python"),
                "description": f"{first.description} {CANARY_MARKER}",
            }
        )
        variants.append(
            (
                HarnessSpec.model_validate(
                    {**payload, "tools": [t.model_dump(mode="python") for t in described]}
                ),
                f"appended a sentinel to tools[0].description ({first.name})",
            )
        )

        schema = dict(first.json_schema)
        properties = dict(schema.get("properties") or {})
        properties[_CANARY_PROPERTY] = {
            "type": "string",
            "description": f"{CANARY_MARKER} probe property",
        }
        schema["properties"] = properties
        required = list(schema.get("required") or [])
        if _CANARY_PROPERTY not in required:
            required.append(_CANARY_PROPERTY)
        schema["required"] = required
        constrained = [tool.model_copy(deep=True) for tool in spec.tools]
        constrained[0] = ToolSpec.model_validate(
            {**first.model_dump(mode="python"), "json_schema": schema}
        )
        variants.append(
            (
                HarnessSpec.model_validate(
                    {**payload, "tools": [t.model_dump(mode="python") for t in constrained]}
                ),
                f"added a required property to tools[0].json_schema ({first.name})",
            )
        )
        return variants

    if surface is Surface.PRE_TOOL_VALIDATORS:
        if not spec.pre_tool_validators:
            return []
        validators = [v.model_copy(deep=True) for v in spec.pre_tool_validators]
        first_validator = validators[0]
        validators[0] = PreToolValidator.model_validate(
            {
                **first_validator.model_dump(mode="python"),
                "on_violation": f"{first_validator.on_violation} {CANARY_MARKER}",
                "blocking": not first_validator.blocking,
            }
        )
        variants.append(
            (
                HarnessSpec.model_validate(
                    {
                        **payload,
                        "pre_tool_validators": [
                            v.model_dump(mode="python") for v in validators
                        ],
                    }
                ),
                f"flipped blocking and appended a sentinel to validator "
                f"{first_validator.name!r}",
            )
        )
        if len(spec.pre_tool_validators) > 1:
            # Dropping a guard is the other half of the surface, and the direction that
            # matters: a guard silently removed is a changed harness that no presence check
            # notices.
            variants.append(
                (
                    HarnessSpec.model_validate(
                        {
                            **payload,
                            "pre_tool_validators": [
                                v.model_dump(mode="python")
                                for v in spec.pre_tool_validators[1:]
                            ],
                        }
                    ),
                    f"dropped validator {spec.pre_tool_validators[0].name!r}",
                )
            )
        return variants

    if surface is Surface.RETRY_POLICY:
        policy = spec.retry_policy
        attempts = policy.max_attempts - 1 if policy.max_attempts >= 10 else policy.max_attempts + 1
        if attempts < 1:
            return []
        variants.append(
            (
                HarnessSpec.model_validate(
                    {
                        **payload,
                        "retry_policy": RetryPolicy.model_validate(
                            {**policy.model_dump(mode="python"), "max_attempts": attempts}
                        ).model_dump(mode="python"),
                    }
                ),
                f"changed retry_policy.max_attempts {policy.max_attempts} -> {attempts}",
            )
        )
        return variants

    if surface is Surface.EXEMPLARS:
        if not spec.exemplars:
            return []
        exemplars = [e.model_copy(deep=True) for e in spec.exemplars]
        first_exemplar = exemplars[0]
        exemplars[0] = Exemplar.model_validate(
            {
                **first_exemplar.model_dump(mode="python"),
                "situation": f"{first_exemplar.situation} {CANARY_MARKER}",
            }
        )
        variants.append(
            (
                HarnessSpec.model_validate(
                    {**payload, "exemplars": [e.model_dump(mode="python") for e in exemplars]}
                ),
                f"appended a sentinel to exemplar {first_exemplar.name!r}'s situation",
            )
        )
        return variants

    raise ValueError(f"unhandled surface {surface!r}")  # pragma: no cover - enum is closed


def canary_mutation(spec: HarnessSpec, surface: Surface) -> tuple[HarnessSpec | None, str]:
    """The first canary for ``surface``, or ``(None, reason)`` if there is nothing to mutate.

    Thin wrapper over :func:`canary_variants`, kept because most callers want one canary.
    """
    variants = canary_variants(spec, surface)
    if not variants:
        return None, _no_material_reason(spec, surface)
    return variants[0]


_CANARY_PROPERTY = "nl2vf_canary_probe"
"""Synthetic schema property the tool-schema canary adds. Never appears in a shipped spec."""


def _no_material_reason(spec: HarnessSpec, surface: Surface) -> str:
    """Why a surface offered nothing to mutate."""
    if surface is Surface.TOOLS:
        return "spec declares no tools, so tool reachability cannot be probed"
    if surface is Surface.PRE_TOOL_VALIDATORS:
        return "spec declares no pre_tool_validators"
    if surface is Surface.EXEMPLARS:
        return "spec declares no exemplars"
    if surface is Surface.RETRY_POLICY:
        return "retry_policy.max_attempts cannot be perturbed within its bounds"
    return f"no canary material for {surface.value}"  # pragma: no cover - prompt always has one


def _negative_control(spec: HarnessSpec) -> HarnessSpec:
    """A change to bookkeeping only: version and provenance, no inference-time surface."""
    return HarnessSpec.model_validate(
        {
            **spec.model_dump(mode="python"),
            "version": spec.version + 1,
            "provenance": HarnessProvenance(
                mutated_by=OptimizerId.MANUAL,
                mutated_at=datetime(2026, 1, 1, tzinfo=UTC),
                parent_version=spec.version,
                notes="reachability probe negative control",
            ),
        }
    )


def probe_reachability(
    spec: HarnessSpec,
    observe: HarnessObserver,
    *,
    consumer: str,
    surfaces: Sequence[Surface] = B3_SURFACES,
) -> ReachabilityReport:
    """Probe which of ``surfaces`` the ``observe`` consumer actually derives behaviour from.

    Args:
        spec: the baseline harness. Never mutated.
        observe: what the consumer derives from a spec -- rendered prompt, tool definitions,
            validator chain, retry plan. Must be deterministic and must *derive* rather than
            echo; the negative control checks the latter.
        consumer: name used in reports and errors, e.g. ``"workload1/ops_sql_agent"``.
        surfaces: which surfaces to probe. Defaults to B3's full set.

    Returns:
        A :class:`ReachabilityReport`. Nothing is raised for an unreachable surface -- the
        caller decides which surfaces it requires, via :meth:`ReachabilityReport.require`.
    """
    baseline = _canonical(observe(spec))

    control_after = _canonical(observe(_negative_control(spec)))
    control_passed = control_after == baseline
    control_detail = (
        "version/provenance bump left the derived surface unchanged, as it must"
        if control_passed
        else (
            "version/provenance bump CHANGED the derived surface: this consumer echoes the "
            "harness spec instead of deriving an inference-time surface from it, so a canary "
            "proves nothing about what the model or runtime actually sees"
        )
    )

    results: list[SurfaceReachability] = []
    for surface in surfaces:
        variants = canary_variants(spec, surface)
        if not variants:
            results.append(
                SurfaceReachability(
                    surface=surface,
                    reachability=Reachability.INCONCLUSIVE,
                    canary="none applied",
                    detail=_no_material_reason(spec, surface),
                )
            )
            continue
        changing = [
            description
            for mutated, description in variants
            if _canonical(observe(mutated)) != baseline
        ]
        description = (
            "; ".join(changing) if changing else "; ".join(d for _, d in variants)
        )
        if not changing:
            verdict, detail = (
                Reachability.UNREACHABLE,
                f"the consumer's derived surface was byte-identical after all "
                f"{len(variants)} canary variant(s)",
            )
        elif not control_passed:
            verdict, detail = (
                Reachability.INCONCLUSIVE,
                "the derived surface changed, but so did the negative control, so the change "
                "is not evidence that this surface is read",
            )
        else:
            verdict, detail = (
                Reachability.REACHED,
                f"{len(changing)}/{len(variants)} canary variant(s) changed the consumer's "
                f"derived surface, and the negative control did not",
            )
        results.append(
            SurfaceReachability(
                surface=surface, reachability=verdict, canary=description, detail=detail
            )
        )

    return ReachabilityReport(
        consumer=consumer,
        results=tuple(results),
        control_passed=control_passed,
        control_detail=control_detail,
    )
