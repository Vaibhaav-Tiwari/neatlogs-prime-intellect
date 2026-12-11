"""The holdout firewall at every Subsystem E entrypoint (SPEC.md §3 invariant 2).

Every function in this package that reads a trace id calls :func:`guard_trace_ids` first,
with a ``context`` string naming itself. That is more checks than are strictly necessary --
the gauntlet guards, then each gate guards again over the same ids -- and the redundancy is
the point: a gate is a public entrypoint, someone will eventually call one directly, and an
entrypoint that depends on its caller having remembered is an entrypoint with no guarantee.

:func:`nl2vf.firewall.assert_no_leakage` **fails closed**: a missing ``holdout_lock.json``
raises :class:`~nl2vf.firewall.HoldoutLockMissingError`. Nothing here catches that. There is
no ``holdout_lock.json`` at the repository root today (Agent 2 seals it from the real 60/40
split), so running the gauntlet without pointing ``--holdout-lock`` at a verified lock is
*supposed* to be fatal. A gauntlet that could grade without a verified holdout would
invalidate every holdout number §6 later reports, and the loudest possible failure is the
cheapest one.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from nl2vf.contracts import HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH, assert_no_leakage, load_holdout_lock

__all__ = ["guard_trace_ids", "load_verified_lock"]


def load_verified_lock(path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH) -> HoldoutLock:
    """Load and integrity-check the holdout lock once, for threading through many checks.

    A batch run guards hundreds of id sets; re-reading and re-hashing the file for each one
    is pure cost. Loading it once and passing it down keeps the check at every entrypoint
    without paying for the file at every entrypoint.
    """
    return load_holdout_lock(path)


def guard_trace_ids(
    trace_ids: Iterable[object],
    *,
    context: str,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> None:
    """Refuse to proceed if any of ``trace_ids`` is a frozen holdout id.

    Args:
        trace_ids: every id the caller is about to read.
        context: the entrypoint's own name, so the error says which one leaked.
        lock: an already-verified lock; loaded from ``lock_path`` when ``None``.
        lock_path: location of ``holdout_lock.json``.

    Raises:
        HoldoutLeakageError: a candidate id is in the holdout.
        HoldoutLockMissingError: there is no lock. Deliberately not caught anywhere.
    """
    candidates: Sequence[object] = list(trace_ids)
    assert_no_leakage(candidates, lock=lock, lock_path=lock_path, context=context)
