"""The one place every compiler entrypoint calls the holdout firewall (invariant 2).

SPEC.md §3 invariant 2 says *every* compiler and optimizer entrypoint must call
:func:`nl2vf.firewall.assert_no_leakage` on the full set of trace ids it is about to read,
with a context string naming the entrypoint, **before** reading any of them. "Every" was
previously honoured only by :func:`nl2vf.compiler.pipeline.compile_incident`. The public
``synthesize_tasks``, ``extract_world``, ``extract_faults`` and ``recipe_for`` all read
trace payloads with no check at all, so an auditor compiled a holdout trace id with no lock
file present.

That is not a formality. A holdout id reaching a compile input invalidates every holdout
number the project later reports, and the defence has to hold at each entrypoint rather than
at the one somebody remembered -- a caller reaching for ``synthesize_tasks`` directly (which
is a reasonable thing to do; it is public, documented and exported) must not be able to
bypass it.

The design choices here are both about making the right thing the easy thing:

* **Fail closed by default.** Every guarded entrypoint defaults ``holdout_lock_path`` to
  :data:`nl2vf.firewall.DEFAULT_HOLDOUT_LOCK_PATH`, and a missing lock raises
  :class:`~nl2vf.firewall.HoldoutLockMissingError`. There is no "skip the check" argument,
  because an argument that disables a tripwire gets passed.
* **Verify once, pass the lock down.** :func:`load_verified_lock` returns an
  integrity-checked :class:`~nl2vf.contracts.HoldoutLock` that callers thread through, so a
  batch compile does not re-read and re-hash the file per incident while still checking every
  entrypoint.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from nl2vf.contracts import ForensicTrace, HoldoutLock, IncidentBundle
from nl2vf.firewall import (
    DEFAULT_HOLDOUT_LOCK_PATH,
    assert_no_leakage,
    load_holdout_lock,
)

__all__ = [
    "guard_bundle",
    "guard_trace_ids",
    "guard_traces",
    "load_verified_lock",
]


def load_verified_lock(
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> HoldoutLock:
    """Load and integrity-check the holdout lock once, for threading through a compile.

    Raises:
        HoldoutLockMissingError: if there is no lock. The firewall fails closed.
        HoldoutLockIntegrityError: if the lock does not verify or is not canonical.
    """
    return load_holdout_lock(lock_path)


def guard_trace_ids(
    trace_ids: Iterable[object],
    *,
    context: str,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> None:
    """Assert no holdout id is among ``trace_ids``, naming ``context`` in any failure.

    Args:
        trace_ids: every trace id the caller is about to read.
        context: the entrypoint's own name, e.g. ``"nl2vf.compiler.synthesize_tasks"``.
            Required rather than optional: an error that does not say which entrypoint
            leaked is most of the work of fixing it.
        lock: an already-verified lock, to avoid re-reading in a loop.
        lock_path: used only when ``lock`` is ``None``.

    Raises:
        HoldoutLeakageError: if any id is in the frozen holdout.
        HoldoutLockMissingError: if no lock exists.
    """
    assert_no_leakage(trace_ids, lock=lock, lock_path=lock_path, context=context)


def guard_bundle(
    bundle: IncidentBundle,
    *,
    context: str,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> None:
    """Guard an incident bundle's **full** id set -- failing traces and controls alike.

    Controls are checked for the same reason incidents are: a holdout control leaking into
    the compile split invalidates the control-retention figure exactly as a holdout incident
    invalidates the fix-rate figure. :meth:`IncidentBundle.all_trace_ids` is what makes that
    structural rather than remembered.
    """
    guard_trace_ids(bundle.all_trace_ids(), context=context, lock=lock, lock_path=lock_path)


def guard_traces(
    traces: Iterable[ForensicTrace],
    *,
    context: str,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> None:
    """Guard a bare sequence of traces, for entrypoints that take traces rather than bundles."""
    guard_trace_ids(
        [trace.trace_id for trace in traces], context=context, lock=lock, lock_path=lock_path
    )
