"""Typed loader/serializer for ``harness_spec.yaml`` (SPEC.md §3 invariant 1).

``harness_spec.yaml`` is the *single* harness artifact: the production agent logged to
Neatlogs and the ``verifiers`` ``Harness`` both consume it, so an optimizer mutation
(B2 ``vf-gepa``, B3 harness co-evolution) is applied by writing this one file back. That
only works if serialization is faithful and boring, so this module guarantees:

* **Byte-stable round-trip.** ``dumps(load(text)) == text`` for any text this module wrote.
  Keys are emitted in contract declaration order (never alphabetically re-sorted), lines are
  never wrapped, and multi-line strings -- prompts, exemplar bodies -- use literal block
  scalars (``|``) so a human reviewing an evolved prompt sees a readable diff rather than one
  enormous escaped line.
* **Provenance on every mutation.** :func:`mutate_harness_spec` and :func:`bump_version`
  bump ``version`` and stamp ``provenance`` with which optimizer changed it, when, and the
  parent version, so any harness revision can be traced back through the evolution chain.

Owner: Agent 0 (foundation). Consumed by Agents 1 (workloads), 3 (compiler), 5 (optimizers)
and 6 (bench variant worker).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from nl2vf.contracts import (
    Exemplar,
    HarnessProvenance,
    HarnessSpec,
    OptimizerId,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)

DEFAULT_HARNESS_SPEC_PATH = Path("harness_spec.yaml")
"""Repo-root-relative default location of the shared harness artifact."""

_YAML_HEADER = (
    "# nl2vf shared harness artifact -- SPEC.md §3 invariant 1.\n"
    "#\n"
    "# The production agent and the compiled `verifiers` Harness both load THIS file. Edit it\n"
    "# through `nl2vf.harness` (load_harness_spec / mutate_harness_spec / dump_harness_spec) so\n"
    "# the version bump and provenance stamp stay attached to every change; hand edits are fine\n"
    "# but must keep the schema in `nl2vf.contracts.HarnessSpec` satisfied.\n"
)

__all__ = [
    "DEFAULT_HARNESS_SPEC_PATH",
    "bump_version",
    "dump_harness_spec",
    "dumps_harness_spec",
    "load_harness_spec",
    "loads_harness_spec",
    "mutate_harness_spec",
]


class _StableDumper(yaml.SafeDumper):
    """YAML dumper tuned for stable, reviewable harness diffs."""

    def ignore_aliases(self, data: object) -> bool:
        # Never emit `&id001` anchors: two identical exemplars must serialize independently.
        return True


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    """Emit multi-line strings as literal blocks; quote strings YAML would retype on load.

    Two stability hazards are handled here:

    * Prompts and exemplar bodies contain newlines, and the default emitter would turn them
      into one escaped line. ``style="|"`` keeps them human-diffable.
    * A plain scalar like ``1.0`` or ``true`` or ``012`` loads back as a float/bool/int, which
      the ``str``-typed contract field then rejects (pydantic does not coerce float to str).
      Such values are single-quoted so they survive the round-trip as strings.
    """
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    # implicit=(True, False): the tag this scalar would resolve to if emitted plain.
    resolved = dumper.resolve(yaml.ScalarNode, data, (True, False))
    if resolved != "tag:yaml.org,2002:str":
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="'")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_StableDumper.add_representer(str, _represent_str)


def loads_harness_spec(text: str) -> HarnessSpec:
    """Parse and validate a harness spec from YAML text."""
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(
            f"harness spec must be a YAML mapping, got {type(raw).__name__}; "
            f"see harness_spec.yaml for the expected shape"
        )
    return HarnessSpec.model_validate(raw)


def load_harness_spec(path: Path | str = DEFAULT_HARNESS_SPEC_PATH) -> HarnessSpec:
    """Load and validate ``harness_spec.yaml``.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        pydantic.ValidationError: if the file violates the :class:`HarnessSpec` contract.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(
            f"harness spec not found at {target}. Every workload, compiled task and optimizer "
            f"reads this single file (SPEC.md §3 invariant 1)."
        )
    return loads_harness_spec(target.read_text(encoding="utf-8"))


def dumps_harness_spec(spec: HarnessSpec, *, header: bool = True) -> str:
    """Serialize ``spec`` to canonical YAML text.

    The output is byte-stable: feeding it back through :func:`loads_harness_spec` and
    re-dumping reproduces it exactly.
    """
    payload: dict[str, Any] = spec.model_dump(mode="json")
    body = yaml.dump(
        payload,
        Dumper=_StableDumper,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=1_000_000,
        indent=2,
    )
    return (_YAML_HEADER + body) if header else body


def dump_harness_spec(
    spec: HarnessSpec, path: Path | str = DEFAULT_HARNESS_SPEC_PATH, *, header: bool = True
) -> Path:
    """Write ``spec`` to ``path`` in canonical YAML form and return the path written."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps_harness_spec(spec, header=header), encoding="utf-8")
    return target


def bump_version(
    spec: HarnessSpec,
    *,
    mutated_by: OptimizerId,
    notes: str | None = None,
    rationale: str | None = None,
    mutated_at: datetime | None = None,
) -> HarnessSpec:
    """Return a copy of ``spec`` with ``version + 1`` and a fresh provenance stamp.

    Use this when an optimizer has already assembled the mutated surfaces itself; use
    :func:`mutate_harness_spec` to apply the mutations and bump in one call.
    """
    updated = spec.model_copy(deep=True)
    next_version = spec.version + 1
    provenance = HarnessProvenance(
        mutated_by=mutated_by,
        mutated_at=mutated_at if mutated_at is not None else datetime.now(UTC),
        parent_version=spec.version,
        notes=notes,
        rationale=rationale,
    )
    # Re-validate through the model so a mutation can never produce an invalid harness.
    return HarnessSpec.model_validate(
        {**updated.model_dump(mode="python"), "version": next_version, "provenance": provenance}
    )


def mutate_harness_spec(
    spec: HarnessSpec,
    *,
    mutated_by: OptimizerId,
    system_prompt: str | None = None,
    tools: Sequence[ToolSpec] | None = None,
    pre_tool_validators: Sequence[PreToolValidator] | None = None,
    retry_policy: RetryPolicy | None = None,
    exemplars: Sequence[Exemplar] | None = None,
    notes: str | None = None,
    rationale: str | None = None,
    mutated_at: datetime | None = None,
) -> HarnessSpec:
    """Apply mutations to the four inference-time surfaces, bump the version, stamp provenance.

    The four surfaces are exactly the ones Variant B3 co-evolves (SPEC.md §5 Subsystem F.3):
    the system prompt and escalation policy, tool schemas/descriptions, deterministic pre-tool
    guardrails and retry logic, and failure-recovery exemplars. B2 (``vf-gepa``) is the special
    case that passes ``system_prompt`` alone.

    Every argument left as ``None`` is inherited unchanged from ``spec``; ``spec`` itself is
    never modified. The result is re-validated, so a mutation that (say) adds a validator for
    a tool it also deleted fails here rather than at rollout time.

    Raises:
        ValueError: if no surface was actually changed -- a provenance stamp with no mutation
            would make the evolution chain lie.
    """
    surfaces: dict[str, Any] = {
        "system_prompt": system_prompt,
        "tools": list(tools) if tools is not None else None,
        "pre_tool_validators": list(pre_tool_validators)
        if pre_tool_validators is not None
        else None,
        "retry_policy": retry_policy,
        "exemplars": list(exemplars) if exemplars is not None else None,
    }
    changes = {key: value for key, value in surfaces.items() if value is not None}
    if not changes:
        raise ValueError(
            "mutate_harness_spec() was called without any mutation; pass at least one of "
            "system_prompt, tools, pre_tool_validators, retry_policy, exemplars "
            "(or use bump_version() to re-stamp provenance on an unchanged spec)"
        )
    candidate = HarnessSpec.model_validate({**spec.model_dump(mode="python"), **changes})
    return bump_version(
        candidate,
        mutated_by=mutated_by,
        notes=notes,
        rationale=rationale,
        mutated_at=mutated_at,
    )
