"""Per-workload compile recipes: the hand-supplied half of synthesis.

A recipe holds everything a compiled task needs that trace evidence alone cannot establish:
the world's relational schema, how each declared tool reads or mutates it, the withheld
post-episode assertions, and the recorded fix. Keeping that in one reviewable object per
workload -- rather than as special cases inside the compiler -- makes the boundary legible:
everything in :mod:`nl2vf.compiler.synthesize` is *derived from production*, and everything
here is *asserted by a human*.

Recipes are resolved by workload, so `nl2vf compile` can take an
:class:`~nl2vf.contracts.IncidentBundle` from `nl2vf extract` and know how to compile it.
A workload with no recipe is a loud failure, not a default: compiling with a guessed world
schema would produce a task that grades something nobody chose.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nl2vf.compiler.guard import guard_bundle
from nl2vf.compiler.recipes.ops_sql_agent import ops_sql_agent_recipe
from nl2vf.compiler.synthesize import IncidentRecipe
from nl2vf.contracts import HoldoutLock, IncidentBundle, WorkloadId
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH

__all__ = ["RECIPES", "recipe_for"]

RECIPES: dict[WorkloadId, Callable[[IncidentBundle], IncidentRecipe]] = {
    WorkloadId.OPS_SQL_AGENT: ops_sql_agent_recipe,
}
"""Workload -> recipe factory.

``WorkloadId.ORGANIC_CODE_AGENT`` is deliberately absent. Workload 2 runs a real coding agent
on the Aider polyglot Python track, where the world is a repository checkout and the ground
truth is the exercise's own bundled unittest suite -- a ``READ_FILE``/``WRITE_FILE`` world
plus a test-execution Layer 2, not a relational one. Its episode manifests do not exist yet,
and inventing a schema for them would mean compiling tasks whose ground truth nobody
supplied. :func:`recipe_for` therefore raises for it rather than guessing.
"""


def recipe_for(
    bundle: IncidentBundle,
    *,
    holdout_lock: HoldoutLock | None = None,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> IncidentRecipe:
    """The compile recipe for ``bundle``'s workload.

    A recipe **reads the bundle's trace payloads** to derive the subject order, the amounts
    the assertions check and each control's expected outcome, so it is a compile entrypoint
    in the sense invariant 2 means and carries its own firewall check.

    Raises:
        KeyError: if the workload has no recipe. Deliberately fatal -- see :data:`RECIPES`.
        HoldoutLeakageError: if any of the bundle's ids is in the frozen holdout.
        HoldoutLockMissingError: if there is no lock. The firewall fails closed.
    """
    guard_bundle(
        bundle,
        context=f"nl2vf.compiler.recipes.recipe_for(incident={bundle.incident_id})",
        lock=holdout_lock,
        lock_path=holdout_lock_path,
    )
    factory = RECIPES.get(bundle.workload)
    if factory is None:
        raise KeyError(
            f"no compile recipe for workload {bundle.workload.value!r}. A recipe supplies the "
            f"world's schema, each tool's world binding and the withheld post-episode "
            f"assertions -- none of which can be inferred from trace payloads alone. "
            f"Compiling without one would emit a task that grades a world nobody specified. "
            f"Available: {sorted(workload.value for workload in RECIPES)}."
        )
    return factory(bundle)
