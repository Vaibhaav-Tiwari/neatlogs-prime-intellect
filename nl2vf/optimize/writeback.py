"""Verified writeback into ``harness_spec.yaml`` (SPEC.md §3 invariant 1).

Invariant 1 is the one that decides whether this subsystem produced anything at all. Every
optimizer mutation must serialize back into the single shared harness artifact, through
:mod:`nl2vf.harness`, with provenance -- because the §6 holdout evaluation loads that file and
nothing else. An improvement that does not round-trip through the shared artifact does not
exist.

:func:`write_back` therefore does not trust its own write. It mutates through
``nl2vf.harness.mutate_harness_spec``, dumps through ``dump_harness_spec``, then **re-reads
the file from disk** and asserts, field by field:

* every surface the caller asked to change is present in the reloaded spec and equal to what
  was requested;
* every surface the caller did **not** ask to change is byte-identical to the parent;
* ``version`` is exactly ``parent + 1`` and ``provenance`` names this optimizer, with
  ``parent_version`` pointing back;
* the file re-serializes to the same bytes it was written with, so the next reader sees what
  this writer saw.

Any of those failing raises :class:`WritebackVerificationError`. That is a deliberately
paranoid amount of checking for a function that calls two library functions, and it is there
because the failure mode is a silent one: a mutation that is dropped on the way to disk leaves
an optimizer reporting a candidate it never actually shipped, and the holdout then measures
the baseline under the winner's name.

:func:`restrict_surfaces` is the other half: it refuses a mutation that touches a surface the
arm does not own, which is what keeps Variant B2 prompt-only (SPEC.md §9.1) instead of
quietly becoming a second B3.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from nl2vf.contracts import (
    Exemplar,
    HarnessSpec,
    OptimizerId,
    PreToolValidator,
    RetryPolicy,
    ToolSpec,
)
from nl2vf.harness import (
    DEFAULT_HARNESS_SPEC_PATH,
    dump_harness_spec,
    dumps_harness_spec,
    load_harness_spec,
    mutate_harness_spec,
)
from nl2vf.optimize.surfaces import Surface

__all__ = [
    "SurfaceMutation",
    "WritebackReceipt",
    "WritebackVerificationError",
    "restrict_surfaces",
    "surfaces_changed",
    "write_back",
]


class WritebackVerificationError(RuntimeError):
    """Raised when the harness written to disk is not the harness that was requested.

    Never expected. Reaching this means invariant 1 was broken between the optimizer's
    decision and the artifact the §6 evaluation will load, so it is fatal rather than a
    warning: the alternative is an experiment that reports an improvement it did not ship.
    """


@dataclass(frozen=True, slots=True)
class SurfaceMutation:
    """A proposed change to the inference-time surfaces. ``None`` means "inherit unchanged"."""

    system_prompt: str | None = None
    tools: tuple[ToolSpec, ...] | None = None
    pre_tool_validators: tuple[PreToolValidator, ...] | None = None
    retry_policy: RetryPolicy | None = None
    exemplars: tuple[Exemplar, ...] | None = None

    @property
    def surfaces(self) -> tuple[Surface, ...]:
        """Which surfaces this mutation touches, in invariant-1 declaration order."""
        touched: list[Surface] = []
        if self.system_prompt is not None:
            touched.append(Surface.SYSTEM_PROMPT)
        if self.tools is not None:
            touched.append(Surface.TOOLS)
        if self.pre_tool_validators is not None:
            touched.append(Surface.PRE_TOOL_VALIDATORS)
        if self.retry_policy is not None:
            touched.append(Surface.RETRY_POLICY)
        if self.exemplars is not None:
            touched.append(Surface.EXEMPLARS)
        return tuple(touched)

    @property
    def is_empty(self) -> bool:
        return not self.surfaces

    def apply_to(self, spec: HarnessSpec) -> HarnessSpec:
        """Return ``spec`` with this mutation applied, without bumping version or provenance.

        Used for *candidate evaluation*, where thousands of specs are scored and only the
        winner is written back. Candidates deliberately carry no provenance stamp: a version
        bump per candidate would make the evolution chain a log of everything tried rather
        than a record of what shipped.
        """
        payload = spec.model_dump(mode="python")
        if self.system_prompt is not None:
            payload["system_prompt"] = self.system_prompt
        if self.tools is not None:
            payload["tools"] = [tool.model_dump(mode="python") for tool in self.tools]
        if self.pre_tool_validators is not None:
            payload["pre_tool_validators"] = [
                validator.model_dump(mode="python") for validator in self.pre_tool_validators
            ]
        if self.retry_policy is not None:
            payload["retry_policy"] = self.retry_policy.model_dump(mode="python")
        if self.exemplars is not None:
            payload["exemplars"] = [
                exemplar.model_dump(mode="python") for exemplar in self.exemplars
            ]
        return HarnessSpec.model_validate(payload)


def restrict_surfaces(
    mutation: SurfaceMutation, allowed: Sequence[Surface], *, arm: str
) -> SurfaceMutation:
    """Return ``mutation`` unchanged, or raise if it touches a surface outside ``allowed``.

    The mechanism that keeps the §6 arms distinguishable. Variant B2 is prompt-only by
    decision (SPEC.md §9.1): "B2 must not quietly grow into B3 by also mutating tool schemas,
    guardrails or exemplars -- that separation is what makes the B2-vs-B3 comparison
    meaningful". Enforced here rather than trusted, because a B2 that drifted into B3's
    surface would still produce a valid harness, a plausible score, and a meaningless
    comparison.

    Raises:
        ValueError: if a disallowed surface is touched, or the mutation is empty.
    """
    permitted = set(allowed)
    overreach = [surface for surface in mutation.surfaces if surface not in permitted]
    if overreach:
        raise ValueError(
            f"Variant {arm} may only mutate "
            f"{sorted(surface.value for surface in permitted)}, but this mutation touches "
            f"{sorted(surface.value for surface in overreach)}. Widening an arm's surface "
            f"makes the cross-arm comparison in SPEC.md §6 measure two different things "
            f"under one name."
        )
    if mutation.is_empty:
        raise ValueError(
            f"Variant {arm} produced an empty mutation. Writing it back would stamp a "
            f"provenance record and bump the harness version for a change that does not "
            f"exist, which makes the evolution chain lie about what was tried."
        )
    return mutation


def surfaces_changed(before: HarnessSpec, after: HarnessSpec) -> tuple[Surface, ...]:
    """Which inference-time surfaces differ between two specs.

    Compares the surfaces only: ``version``, ``provenance`` and ``schema_version`` are
    bookkeeping and are deliberately excluded, so "did anything the model or runtime sees
    change" has a single answer.
    """
    changed: list[Surface] = []
    if before.system_prompt != after.system_prompt:
        changed.append(Surface.SYSTEM_PROMPT)
    if [t.model_dump(mode="json") for t in before.tools] != [
        t.model_dump(mode="json") for t in after.tools
    ]:
        changed.append(Surface.TOOLS)
    if [v.model_dump(mode="json") for v in before.pre_tool_validators] != [
        v.model_dump(mode="json") for v in after.pre_tool_validators
    ]:
        changed.append(Surface.PRE_TOOL_VALIDATORS)
    if before.retry_policy.model_dump(mode="json") != after.retry_policy.model_dump(mode="json"):
        changed.append(Surface.RETRY_POLICY)
    if [e.model_dump(mode="json") for e in before.exemplars] != [
        e.model_dump(mode="json") for e in after.exemplars
    ]:
        changed.append(Surface.EXEMPLARS)
    return tuple(changed)


@dataclass(frozen=True, slots=True)
class WritebackReceipt:
    """Proof that a mutation reached ``harness_spec.yaml`` and survived a re-read.

    Returned by :func:`write_back` after verification. :attr:`reloaded` is the spec **as read
    back from disk**, not the one that was written: downstream code should use it, so that any
    future serialization asymmetry surfaces as a wrong number here rather than as a silent
    divergence between what an optimizer chose and what the evaluation loads.
    """

    path: Path
    parent_version: int
    version: int
    mutated_by: OptimizerId
    surfaces: tuple[Surface, ...]
    reloaded: HarnessSpec

    @property
    def verified(self) -> bool:
        """Always ``True``: a receipt only exists once verification has passed."""
        return True

    def as_payload(self) -> dict[str, object]:
        """JSON-serializable form, for the research log's ``details``."""
        return {
            "harness_spec_path": str(self.path),
            "parent_version": self.parent_version,
            "version": self.version,
            "mutated_by": self.mutated_by.value,
            "surfaces_written": [surface.value for surface in self.surfaces],
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise WritebackVerificationError(
            f"{message} Invariant 1 requires the mutation to reach harness_spec.yaml, because "
            f"the SPEC.md §6 holdout evaluation loads that file and nothing else."
        )


def write_back(
    parent: HarnessSpec,
    mutation: SurfaceMutation,
    *,
    mutated_by: OptimizerId,
    path: Path | str = DEFAULT_HARNESS_SPEC_PATH,
    notes: str | None = None,
    rationale: str | None = None,
    mutated_at: datetime | None = None,
    allowed_surfaces: Iterable[Surface] | None = None,
    arm: str | None = None,
) -> WritebackReceipt:
    """Serialize ``mutation`` into ``path`` and verify by re-reading it.

    Args:
        parent: the harness revision this mutation was derived from.
        mutation: the surfaces to change. Must be non-empty.
        mutated_by: which optimizer produced it; recorded as provenance.
        path: the shared harness artifact to write. Defaults to repo-root
            ``harness_spec.yaml``; optimizers that must not touch the committed file pass a
            scratch path and the caller promotes it.
        notes: short provenance note, e.g. the generation and score that won.
        rationale: why this mutation was accepted. Worth filling in: it is the only place an
            evolved prompt's *reason* survives.
        mutated_at: provenance timestamp; defaults to now.
        allowed_surfaces: when given, the mutation is checked against it via
            :func:`restrict_surfaces` before anything is written.
        arm: arm name for that check's error message, e.g. ``"B2"``.

    Returns:
        A verified :class:`WritebackReceipt`.

    Raises:
        ValueError: if the mutation is empty or exceeds ``allowed_surfaces``.
        WritebackVerificationError: if the file on disk does not match what was requested.
    """
    if allowed_surfaces is not None:
        mutation = restrict_surfaces(mutation, tuple(allowed_surfaces), arm=arm or "(unnamed)")
    elif mutation.is_empty:
        raise ValueError(
            "write_back() received an empty mutation; a provenance stamp with no mutation "
            "would make the evolution chain lie (see nl2vf.harness.mutate_harness_spec)"
        )

    requested = mutation.surfaces
    mutated = mutate_harness_spec(
        parent,
        mutated_by=mutated_by,
        system_prompt=mutation.system_prompt,
        tools=list(mutation.tools) if mutation.tools is not None else None,
        pre_tool_validators=(
            list(mutation.pre_tool_validators)
            if mutation.pre_tool_validators is not None
            else None
        ),
        retry_policy=mutation.retry_policy,
        exemplars=list(mutation.exemplars) if mutation.exemplars is not None else None,
        notes=notes,
        rationale=rationale,
        mutated_at=mutated_at,
    )

    # Verify on a staging file and only then move it into place. A failed verification must
    # not leave the project's single source of truth in an unverified state: `harness_spec.yaml`
    # is what the §6 holdout evaluation loads, so a half-written one is worse than no write at
    # all. `os.replace` is atomic within a filesystem, so a reader either sees the old artifact
    # or the new verified one and never something in between.
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = final.with_name(f".{final.name}.nl2vf-staging")
    try:
        target = dump_harness_spec(mutated, staging)
        reloaded = load_harness_spec(target)
        _verify_written_spec(
            target, reloaded, parent=parent, mutation=mutation, mutated_by=mutated_by
        )
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    os.replace(staging, final)

    return WritebackReceipt(
        path=final,
        parent_version=parent.version,
        version=reloaded.version,
        mutated_by=mutated_by,
        surfaces=requested,
        reloaded=reloaded,
    )


def _verify_written_spec(
    target: Path,
    reloaded: HarnessSpec,
    *,
    parent: HarnessSpec,
    mutation: SurfaceMutation,
    mutated_by: OptimizerId,
) -> None:
    """Assert the spec on disk is exactly the spec that was requested.

    Split out so :func:`write_back` can run it against a staging file before anything is
    moved into place.

    Raises:
        WritebackVerificationError: naming the first discrepancy found.
    """
    requested = mutation.surfaces

    # 1. The write round-trips: the next reader sees these exact bytes.
    written_bytes = target.read_text(encoding="utf-8")
    _require(
        dumps_harness_spec(reloaded) == written_bytes,
        f"{target} does not re-serialize to its own contents, so a later writer would silently "
        f"reformat it.",
    )

    # 2. Provenance and version chain.
    _require(
        reloaded.version == parent.version + 1,
        f"{target} came back at version {reloaded.version}, expected {parent.version + 1}.",
    )
    _require(
        reloaded.provenance is not None and reloaded.provenance.mutated_by is mutated_by,
        f"{target} came back without provenance naming {mutated_by.value!r} "
        f"(got {reloaded.provenance.mutated_by.value if reloaded.provenance else None!r}).",
    )
    _require(
        reloaded.provenance is not None
        and reloaded.provenance.parent_version == parent.version,
        f"{target}'s provenance does not point back to parent version {parent.version}, so the "
        f"evolution chain is broken.",
    )

    # 3. Exactly the requested surfaces changed, and each carries the requested value.
    observed = surfaces_changed(parent, reloaded)
    unexpected = [surface for surface in observed if surface not in requested]
    _require(
        not unexpected,
        f"{target} changed surface(s) {[s.value for s in unexpected]} that were not requested; "
        f"an optimizer arm must not alter a surface it does not own.",
    )

    if mutation.system_prompt is not None:
        _require(
            reloaded.system_prompt == mutation.system_prompt,
            f"{target}'s system_prompt differs from the one requested "
            f"({len(reloaded.system_prompt)} vs {len(mutation.system_prompt)} chars).",
        )
    if mutation.tools is not None:
        _require(
            [t.model_dump(mode="json") for t in reloaded.tools]
            == [t.model_dump(mode="json") for t in mutation.tools],
            f"{target}'s tools differ from the ones requested.",
        )
    if mutation.pre_tool_validators is not None:
        _require(
            [v.model_dump(mode="json") for v in reloaded.pre_tool_validators]
            == [v.model_dump(mode="json") for v in mutation.pre_tool_validators],
            f"{target}'s pre_tool_validators differ from the ones requested. This surface is "
            f"never shown to the model, so nothing downstream would notice.",
        )
    if mutation.retry_policy is not None:
        _require(
            reloaded.retry_policy.model_dump(mode="json")
            == mutation.retry_policy.model_dump(mode="json"),
            f"{target}'s retry_policy differs from the one requested. This surface is never "
            f"shown to the model, so nothing downstream would notice.",
        )
    if mutation.exemplars is not None:
        _require(
            [e.model_dump(mode="json") for e in reloaded.exemplars]
            == [e.model_dump(mode="json") for e in mutation.exemplars],
            f"{target}'s exemplars differ from the ones requested.",
        )

    # 4. A requested surface that came back equal to the parent is a dropped mutation --
    #    unless the caller genuinely proposed the parent's own value, which is not a mutation.
    silently_dropped = [surface for surface in requested if surface not in observed]
    _require(
        not silently_dropped,
        f"{target} is unchanged on requested surface(s) "
        f"{[s.value for s in silently_dropped]}: the mutation proposed the parent's own value, "
        f"so this candidate is the baseline wearing a new version number.",
    )
