"""Cross-consumer parity: the same artifact, rendered two different ways.

``harness_spec.yaml`` now has **two** code paths that turn it into a model-facing surface:

* ``workloads.ops_sql_agent.agent.render_model_surface`` -- the production agent. Variant A
  *is* this rendering.
* ``nl2vf.runtime.spec_adapter`` (``system_prompt`` / ``openai_tools`` /
  ``exemplar_messages``) -- the container-free evaluated harness ``nl2vf-harness``
  (PREFLIGHT §12.5).

Invariant 1 requires both to consume the same artifact "so zero manual translation or
sim-to-real harness drift occurs between optimization and holdout evaluation". Reading the
same file is necessary; rendering it the same way is the part that actually prevents drift,
and this project has already found **four** places where the two disagreed -- a ``Returns:``
append, missing exemplars, missing validators and retry, and tool-payload guidance -- each of
which silently changed what a baseline could do.

So the two renderings are compared here, mechanically, and every difference has to be
**declared** in :data:`KNOWN_DIVERGENCES` with its consequence. ``tests/test_optimize_parity.py``
fails on an *undeclared* difference (a new drift) **and** on a *stale* declaration (one that
has been fixed, so the entry should go). The second half matters as much as the first: a
divergence list nobody prunes becomes a list nobody reads. This is the same idiom Subsystem C
uses for its known gaps.

Measured on the committed artifact, 2026-12-11, at main ``83d2e4b``:

* **Exemplar placement.** Production folds exemplars into the system message (6181 chars);
  the runtime delivers the prompt byte-verbatim (1741 chars) and the exemplars as four
  separate messages. 72% of what production calls "the system prompt" is exemplar text the
  evaluated harness puts somewhere else.
* **``Returns:`` appended to tool descriptions, in 6 of 6 tools.** Production shows the
  declared ``description`` verbatim; the runtime appends the declared ``returns`` text to it.
  This is the *same class* as the project's first recorded divergence, re-introduced in the
  opposite direction: the evaluated harness now documents return shapes production never
  mentions.

Both are reported to the project owner for routing rather than edited here --
``workloads/`` is protected and ``nl2vf/runtime/`` is another agent's subsystem. What this
module owns is making sure Subsystem F cannot *profit* from either one unnoticed:
:func:`b3_surfaces_at_risk` names the mutation surfaces whose effect differs between the two
consumers, which is exactly the set where a B3 "improvement" might exist only in the evaluated
harness and not transfer.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from nl2vf.contracts import HarnessSpec
from nl2vf.optimize.surfaces import Surface

__all__ = [
    "ConsumerSurface",
    "Divergence",
    "KNOWN_DIVERGENCES",
    "b3_surfaces_at_risk",
    "compare_consumers",
    "runtime_surface",
    "stale_divergences",
    "undeclared_divergences",
    "workload1_surface",
]


@dataclass(frozen=True, slots=True)
class ConsumerSurface:
    """One consumer's rendering of the harness, reduced to what the model receives."""

    consumer: str
    system_message: str
    """The full text delivered in the system role, however that consumer composes it."""

    tool_descriptions: dict[str, str]
    tool_schemas: dict[str, Any]
    exemplar_delivery: str
    """``"system_message"`` or ``"separate_messages"`` -- where the exemplars are put."""

    extra_messages: int = 0


@dataclass(frozen=True, slots=True)
class Divergence:
    """One declared difference between the two renderings."""

    key: str
    """Stable id, used to match an observation against a declaration."""

    summary: str
    consequence: str
    """What it means for Subsystem F specifically. Not "it is inconsistent" -- what breaks."""

    affects: tuple[Surface, ...] = ()
    owner: str = "project owner (routing)"


KNOWN_DIVERGENCES: tuple[Divergence, ...] = (
    Divergence(
        key="exemplar_placement",
        summary=(
            "production (workloads.ops_sql_agent.agent.render_system_prompt) folds exemplars "
            "into the system message; nl2vf.runtime.spec_adapter keeps the system prompt "
            "byte-verbatim and delivers exemplars as separate few-shot messages"
        ),
        consequence=(
            "a Variant B3 exemplar mutation is delivered to the model in two different "
            "positions depending on which harness evaluates it. Few-shot examples in the "
            "system message and few-shot examples as prior turns are not interchangeable, so "
            "an exemplar change measured under one consumer does not predict the other. B3 "
            "must report which consumer produced its exemplar result."
        ),
        affects=(Surface.EXEMPLARS, Surface.SYSTEM_PROMPT),
    ),
    Divergence(
        key="tool_returns_appended",
        summary=(
            "nl2vf.runtime.spec_adapter.openai_tools appends ToolSpec.returns to each tool's "
            "description (6 of 6 tools); production shows the declared description verbatim "
            "and never mentions returns"
        ),
        consequence=(
            "the evaluated harness documents return shapes production does not. A Variant B3 "
            "mutation of ToolSpec.returns is therefore INVISIBLE in production and VISIBLE in "
            "the evaluated harness, so B3 could score an improvement that exists only in the "
            "evaluation. This is the same class as the project's first recorded divergence "
            "(a `Returns:` append), re-introduced in the opposite direction."
        ),
        affects=(Surface.TOOLS,),
    ),
)
"""Every difference between the two renderings that is currently known and accepted.

Accepted means "recorded and reported", not "fine". Each entry names what it costs.
"""


def workload1_surface(spec: HarnessSpec) -> ConsumerSurface:
    """Render the harness the way the production agent does."""
    from workloads.ops_sql_agent.agent import render_model_surface

    rendered = render_model_surface(spec)
    return ConsumerSurface(
        consumer="workloads.ops_sql_agent (production, Variant A)",
        system_message=rendered["system"],
        tool_descriptions={tool["name"]: tool["description"] for tool in rendered["tools"]},
        tool_schemas={tool["name"]: tool["input_schema"] for tool in rendered["tools"]},
        exemplar_delivery="system_message",
        extra_messages=0,
    )


def runtime_surface(spec: HarnessSpec) -> ConsumerSurface:
    """Render the harness the way the container-free evaluated harness does.

    Imports :mod:`nl2vf.runtime.spec_adapter`, which depends on nothing beyond the standard
    library and ``nl2vf.contracts`` -- in particular not on the optional ``verifiers`` extra
    -- so this comparison runs in CI's default sync.
    """
    from nl2vf.runtime.spec_adapter import exemplar_messages, openai_tools, system_prompt

    tools = openai_tools(spec)
    return ConsumerSurface(
        consumer="nl2vf.runtime.spec_adapter (nl2vf-harness, evaluated)",
        system_message=system_prompt(spec),
        tool_descriptions={
            tool["function"]["name"]: tool["function"]["description"] for tool in tools
        },
        tool_schemas={
            tool["function"]["name"]: tool["function"]["parameters"] for tool in tools
        },
        exemplar_delivery="separate_messages",
        extra_messages=len(exemplar_messages(spec)),
    )


def compare_consumers(spec: HarnessSpec) -> tuple[str, ...]:
    """Return the keys of every difference observed between the two renderings.

    Keys match :attr:`Divergence.key`, so an observation can be checked against a
    declaration. Only differences are reported; an agreeing field yields nothing.
    """
    production = workload1_surface(spec)
    evaluated = runtime_surface(spec)
    observed: list[str] = []

    if production.exemplar_delivery != evaluated.exemplar_delivery:
        observed.append("exemplar_placement")
    elif production.system_message != evaluated.system_message:
        # Same placement but different text is a different, and worse, finding: it means the
        # prompt itself was altered rather than the exemplars being moved.
        observed.append("system_message_text")

    if production.tool_descriptions != evaluated.tool_descriptions:
        appended = all(
            evaluated.tool_descriptions.get(name, "").startswith(description)
            for name, description in production.tool_descriptions.items()
        )
        observed.append("tool_returns_appended" if appended else "tool_descriptions_differ")

    if production.tool_schemas != evaluated.tool_schemas:
        observed.append("tool_schemas_differ")

    if set(production.tool_descriptions) != set(evaluated.tool_descriptions):
        observed.append("tool_set_differs")

    return tuple(observed)


def undeclared_divergences(spec: HarnessSpec) -> tuple[str, ...]:
    """Observed differences with no entry in :data:`KNOWN_DIVERGENCES`. New drift."""
    declared = {divergence.key for divergence in KNOWN_DIVERGENCES}
    return tuple(key for key in compare_consumers(spec) if key not in declared)


def stale_divergences(spec: HarnessSpec) -> tuple[str, ...]:
    """Declared differences that are no longer observed. Fixed; the entry should be deleted.

    Checked as strictly as the undeclared direction. A list of known problems that nobody
    prunes stops being read, and then the next real entry is invisible in the noise.
    """
    observed = set(compare_consumers(spec))
    return tuple(
        divergence.key for divergence in KNOWN_DIVERGENCES if divergence.key not in observed
    )


def b3_surfaces_at_risk(spec: HarnessSpec) -> tuple[Surface, ...]:
    """Mutation surfaces whose *effect* differs between production and the evaluated harness.

    A B3 improvement on one of these may exist only in the evaluation. Carried into B3's
    report so the claim is scoped to the consumer that produced it rather than stated as a
    property of the harness.
    """
    observed = set(compare_consumers(spec))
    at_risk: set[Surface] = set()
    for divergence in KNOWN_DIVERGENCES:
        if divergence.key in observed:
            at_risk.update(divergence.affects)
    return tuple(sorted(at_risk, key=lambda surface: surface.value))
