"""Optimizer / variant identifier plumbing, and one rename this package cannot make itself.

:class:`~nl2vf.contracts.OptimizerId` still spells Variant B2 ``B2_VF_GEPA`` / ``b2_vf_gepa``,
after a binary that **does not exist**: ``grep -ril 'gepa'`` over ``verifiers`` at the pinned
commit returns zero matches, and ``uv run vf-gepa`` fails with ``Failed to spawn``
(SPEC.md §9.1, PREFLIGHT §2, §2.1). SPEC.md §9.20 schedules the rename to ``B2_GEPA`` to
Agent 0 and Agent 5 jointly; ``nl2vf/contracts.py`` is Agent 0's and is not ours to edit, so
this module does the half that is ours:

* :data:`B2_GEPA` is the name the rest of this package uses, so the day the contract renames
  the member only this line changes.
* :func:`optimizer_slug` is the only thing that turns an :class:`OptimizerId` into text for a
  filename, a directory or a report, and it maps B2 to ``b2_gepa``. The enum *value*
  ``b2_vf_gepa`` still lands in ``harness_spec.yaml``'s provenance, because that is the
  contract's serialization and faking it would make the artifact disagree with the schema --
  recorded in the module docstring rather than worked around.

``vf-gepa`` as a *program* appears nowhere in this package;
``tests/test_no_vf_gepa.py`` asserts that mechanically over the whole repository.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from nl2vf.contracts import OptimizerId, VariantId

__all__ = [
    "B2_GEPA",
    "CONTRACT_B2_RENAME_PENDING",
    "OPTIMIZER_SLUGS",
    "VARIANT_FOR_OPTIMIZER",
    "optimizer_slug",
    "variant_for_optimizer",
]

B2_GEPA = OptimizerId.B2_VF_GEPA
"""Variant B2's optimizer id, under the name SPEC.md §9.1 and §9.20 give it.

An alias, not a new member: it *is* ``OptimizerId.B2_VF_GEPA``, so provenance written through
it validates against the contract unchanged.
"""

CONTRACT_B2_RENAME_PENDING = OptimizerId.B2_VF_GEPA.value == "b2_vf_gepa"
"""True while ``nl2vf.contracts.OptimizerId`` still names B2 after the missing binary.

Read by ``tests/test_no_vf_gepa.py``, which asserts the rename request stays visible: when
Agent 0 lands ``B2_GEPA``, this flips to ``False`` and the test tells us to delete the alias
rather than leaving a second spelling around forever.
"""

OPTIMIZER_SLUGS: dict[OptimizerId, str] = {
    OptimizerId.MANUAL: "manual",
    OptimizerId.B1_BRIEF_PATCH: "b1_brief_patch",
    OptimizerId.B2_VF_GEPA: "b2_gepa",
    OptimizerId.B3_HARNESS_COEVO: "b3_harness_coevo",
    OptimizerId.B4_BEST_OF_N: "b4_best_of_n",
}
"""Filesystem/report-safe slug per optimizer. B2's drops the ``vf_`` (SPEC.md §9.1)."""

VARIANT_FOR_OPTIMIZER: dict[OptimizerId, VariantId] = {
    OptimizerId.B1_BRIEF_PATCH: VariantId.B1,
    OptimizerId.B2_VF_GEPA: VariantId.B2,
    OptimizerId.B3_HARNESS_COEVO: VariantId.B3,
    OptimizerId.B4_BEST_OF_N: VariantId.B4,
}
"""Which §6 holdout arm each optimizer produces. ``MANUAL`` maps to no arm on purpose.

``OptimizerId.MANUAL`` is the provenance of a hand-authored harness revision -- which is what
Variant A *is* -- but Variant A is the unmodified production harness and is not produced by an
optimizer run, so mapping it here would invite ``nl2vf optimize --mode manual`` to look
supported. :func:`variant_for_optimizer` refuses it explicitly instead.
"""


def optimizer_slug(optimizer: OptimizerId) -> str:
    """Return the report/filesystem slug for ``optimizer``."""
    try:
        return OPTIMIZER_SLUGS[optimizer]
    except KeyError as exc:  # pragma: no cover - unreachable while the enum is closed
        raise ValueError(f"no slug declared for OptimizerId.{optimizer.name}") from exc


def variant_for_optimizer(optimizer: OptimizerId) -> VariantId:
    """Return the §6 holdout arm ``optimizer`` produces.

    Raises:
        ValueError: for :attr:`OptimizerId.MANUAL`, which is the provenance of a hand edit
            rather than an optimizer run.
    """
    try:
        return VARIANT_FOR_OPTIMIZER[optimizer]
    except KeyError:
        raise ValueError(
            f"OptimizerId.{optimizer.name} does not name an optimizer that can be run: it is "
            f"the provenance stamp for a hand-authored harness revision. The §6 arms produced "
            f"by optimizers are B1, B2, B3 and B4; Variant A is the unmodified production "
            f"harness_spec.yaml and is measured, not optimized."
        ) from None
