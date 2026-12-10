"""The model-facing surface of a compiled task, and what "identical to production" means.

SPEC.md §3 invariant 1 requires the production agent and the compiled ``Harness`` to consume
one ``harness_spec.yaml`` with zero manual translation. This module is that requirement
expressed as a single function, :func:`model_facing_surface`, so the claim can be *compared*
against what the production workload renders rather than argued about in a docstring.

It exists because the argument-in-a-docstring version failed. ``_tool_description`` used to
append ``"\\n\\nReturns: {returns}"`` to the model-facing description, justified by the claim
that "the production agent sees it" -- which was false: production's model-facing tool
definition is ``{name, description, input_schema}`` with the description copied verbatim from
the YAML, and ``returns`` never reaches the model. Once the ``returns`` declarations became
factual the appended text would have grown ``lookup_refund_policy``'s description from 326 to
732 characters, telling the compiled Variant A about fields production's Variant A is never
told about -- and §6 measures Variant A *on the compiled holdout*.

**Two surfaces, and the difference is not a detail.**

* The **declared** surface -- what this module returns -- is ``{system, [{name, description,
  input_schema}]}`` taken straight from the compiled plan, whose values are copied verbatim
  from ``harness_spec.yaml``. This **is** byte-identical to what the production workload
  renders, and that is the property the invariant-1 test asserts.
* The **advertised** surface is what an MCP client is shown. Its schema is derived from a
  Python signature (``verifiers`` gives no way to hand MCP a literal JSON Schema), so it
  gains a ``title`` per property and loses ``additionalProperties: false``. It is therefore
  **not** byte-identical, and saying it were would repeat exactly the kind of false claim
  this module was written to remove. That delta is bounded separately and semantically, by
  :func:`nl2vf.compiler.runtime_support.unexpected_schema_divergence`, which refuses to emit
  a package whose advertised types, patterns, enums, bounds or required list differ from the
  declared ones. The enforced argument boundary is the declared schema either way, because
  the Tier 3 guard validates against it.

``returns`` is deliberately absent from the surface. It is documentation for humans and the
source of truth for the Tier 3 schema guard -- not a prompt surface. :func:`surface_digest`
makes that checkable: editing ``returns`` must not move the digest, while editing a
description, a schema or the system prompt must.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from nl2vf.compiler.plan import TaskPlan, ToolContract
    from nl2vf.contracts import HarnessSpec

__all__ = [
    "harness_model_facing_surface",
    "model_facing_surface",
    "surface_digest",
    "tool_description",
]


def tool_description(contract: ToolContract) -> str:
    """The description the solver sees: ``harness_spec.yaml``'s text, verbatim.

    **Never append to this.** ``returns`` in particular is not a production prompt surface
    -- see the module docstring for what appending it cost. If a future change wants to tell
    the solver more, it has to change ``harness_spec.yaml`` so production and the compiled
    harness move together; the production agent defines Variant A, and the compiled harness
    matches it rather than the other way round.
    """
    return contract.description


def model_facing_surface(plan: TaskPlan) -> dict[str, Any]:
    """Everything a compiled task puts in front of the model, and nothing else.

    Shaped to match what the production workload renders -- ``{"system": ..., "tools":
    [{"name", "description", "input_schema"}, ...]}`` -- so the two can be compared directly
    rather than inspected by eye.

    Tool order follows the plan, which follows ``harness_spec.yaml``'s declaration order, so
    a reordering of the YAML is a real difference and shows up as one.
    """
    return {
        "system": plan.system_prompt,
        "tools": [
            {
                "name": contract.name,
                "description": tool_description(contract),
                # The DECLARED schema: verbatim from the YAML, which is what production
                # sends. Not the MCP-advertised derivation -- see the module docstring.
                "input_schema": json.loads(json.dumps(contract.json_schema)),
            }
            for contract in plan.tools
        ],
    }


def harness_model_facing_surface(
    spec: HarnessSpec, *, render_system: Callable[[HarnessSpec], str] | None = None
) -> dict[str, Any]:
    """The same surface, computed straight from a :class:`HarnessSpec`.

    Lets the invariant-1 comparison run without compiling a package first, and makes the
    sensitivity property testable by mutating a spec: edit ``returns`` and the digest must
    not move; edit a description, a schema, an exemplar or the system prompt and it must.

    ``render_system`` must be **the production workload's own renderer**. The default is a
    bare ``spec.system_prompt``, which is deliberately *not* what any real workload sends --
    the ops workload appends a rendered "# Worked examples" section from ``spec.exemplars``
    -- so a caller comparing against production has to pass the real one. Leaving the
    default in place is how the exemplar omission went unnoticed.
    """
    return {
        "system": render_system(spec) if render_system else spec.system_prompt,
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": json.loads(json.dumps(tool.json_schema)),
            }
            for tool in spec.tools
        ],
    }


def surface_digest(surface: dict[str, Any]) -> str:
    """A stable SHA-256 over a model-facing surface.

    Canonical JSON with sorted keys, so the digest depends on the *content* and not on dict
    ordering -- while tool order, which the model does see, is preserved because ``tools`` is
    a list.
    """
    return hashlib.sha256(
        json.dumps(surface, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()
