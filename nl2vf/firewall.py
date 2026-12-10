"""The holdout firewall: the single chokepoint protecting SPEC.md §3 invariant 2.

Every compiler and optimizer entrypoint -- ``nl2vf.compiler``, ``vf-gepa`` wrappers, and
``nl2vf.optimize`` (B1/B2/B3/B4) -- MUST call :func:`assert_no_leakage` on the full set of
trace ids it is about to read, *before* reading any of them. A holdout trace id reaching a
compilation or optimization input is a fatal, non-recoverable condition: it invalidates
every holdout number the experiment later reports, so this module raises rather than warns.

The module is deliberately dependency-light (stdlib + :mod:`nl2vf.contracts` only) so that
nothing can plausibly justify bypassing it for import-cycle reasons.

Fail-closed by design:

* A missing ``holdout_lock.json`` raises :class:`HoldoutLockMissingError`. "No lock file"
  never means "no holdout to protect".
* A lock whose recomputed digest disagrees with its stored digest raises
  :class:`HoldoutLockIntegrityError` -- someone hand-edited the frozen split.

Owner: Agent 0 (foundation).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import SCHEMA_VERSION, HoldoutLock

DEFAULT_HOLDOUT_LOCK_PATH = Path("holdout_lock.json")
"""Repo-root-relative default location of the frozen holdout lock."""

DIGEST_ALGORITHM = "sha256"

CANONICALIZATION = """\
Canonical digest input for holdout_lock.json (do not change without a SCHEMA_VERSION bump):

 1. Take the holdout trace ids only. The compile-split ids are recorded in the lock for
    provenance but are NOT covered by the digest.
 2. Coerce each id with str(), then strip leading/trailing ASCII/Unicode whitespace.
 3. Reject the batch if any id is empty after stripping.
 4. Deduplicate exactly (a repeated id contributes once).
 5. Sort ascending by Unicode code point (Python's default str ordering, no locale, no
    case folding).
 6. Join the ids with a single "\\n" (U+000A) separator and append one trailing "\\n", so
    the input is a sequence of newline-terminated lines and the empty list is impossible
    (step 3 plus a non-empty list requirement).
 7. Encode UTF-8 (no BOM) and take the SHA-256 hexdigest, lowercase.

Equivalently: `sha256("".join(f"{i}\\n" for i in sorted(set(stripped_ids))).encode())`.
"""

__all__ = [
    "CANONICALIZATION",
    "DEFAULT_HOLDOUT_LOCK_PATH",
    "DIGEST_ALGORITHM",
    "HoldoutLeakageError",
    "HoldoutLockError",
    "HoldoutLockIntegrityError",
    "HoldoutLockMissingError",
    "assert_no_leakage",
    "canonical_trace_ids",
    "compute_holdout_digest",
    "load_holdout_lock",
    "write_holdout_lock",
]


class HoldoutLeakageError(RuntimeError):
    """Raised when a frozen holdout trace id appears in a compile/optimization input.

    Carries the offending ids on :attr:`leaked_trace_ids` so callers can log them without
    re-parsing the message.
    """

    def __init__(self, leaked_trace_ids: Iterable[str], *, context: str | None = None) -> None:
        self.leaked_trace_ids: list[str] = sorted(set(leaked_trace_ids))
        self.context = context
        where = f" in {context}" if context else ""
        super().__init__(
            f"Holdout firewall violation{where}: {len(self.leaked_trace_ids)} frozen holdout "
            f"trace id(s) reached a compile/optimization input: {self.leaked_trace_ids}. "
            f"This invalidates holdout results (SPEC.md §3 invariant 2) -- remove these ids "
            f"from the input rather than editing holdout_lock.json."
        )


class HoldoutLockError(RuntimeError):
    """Base class for problems with the holdout lock file itself."""


class HoldoutLockMissingError(HoldoutLockError):
    """Raised when the holdout lock file does not exist. The firewall fails closed."""

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"holdout lock not found at {path}. The firewall fails closed: generate the 60/40 "
            f"split and call write_holdout_lock() before compiling or optimizing "
            f"(SPEC.md §3 invariant 2)."
        )


class HoldoutLockIntegrityError(HoldoutLockError):
    """Raised when a lock file's stored digest disagrees with its id list."""

    def __init__(self, path: Path, *, stored: str, recomputed: str) -> None:
        self.path = path
        self.stored = stored
        self.recomputed = recomputed
        super().__init__(
            f"holdout lock {path} failed its SHA-256 integrity check: stored digest "
            f"{stored} but the recorded holdout_trace_ids hash to {recomputed}. The frozen "
            f"split was modified after it was sealed; restore it from version control."
        )


def canonical_trace_ids(trace_ids: Iterable[str]) -> list[str]:
    """Return the canonical form of ``trace_ids`` per :data:`CANONICALIZATION` steps 2-5.

    Raises:
        ValueError: if any id is empty or whitespace-only.
    """
    cleaned: set[str] = set()
    for raw in trace_ids:
        candidate = str(raw).strip()
        if not candidate:
            raise ValueError(
                "holdout trace ids must be non-empty after stripping whitespace; "
                f"got {raw!r} (see nl2vf.firewall.CANONICALIZATION)"
            )
        cleaned.add(candidate)
    return sorted(cleaned)


def compute_holdout_digest(trace_ids: Iterable[str]) -> str:
    """Compute the canonical lowercase SHA-256 hexdigest over ``trace_ids``.

    See :data:`CANONICALIZATION` for the exact byte-level definition.

    Raises:
        ValueError: if the id list is empty or contains a blank id.
    """
    canonical = canonical_trace_ids(trace_ids)
    if not canonical:
        raise ValueError(
            "refusing to digest an empty holdout id list (see CANONICALIZATION step 6)"
        )
    payload = "".join(f"{trace_id}\n" for trace_id in canonical)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_holdout_lock(
    holdout_trace_ids: Iterable[str],
    path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    *,
    compile_trace_ids: Iterable[str] = (),
    holdout_fraction: float = 0.4,
    neatlogs_dataset_id: str | None = None,
    note: str | None = None,
    created_at: datetime | None = None,
) -> HoldoutLock:
    """Seal ``holdout_trace_ids`` into a digest-checked lock file and return the model.

    Writes pretty-printed JSON with a trailing newline so the committed lock stays a clean,
    reviewable diff. Overwrites ``path`` if it already exists -- resealing a holdout is a
    deliberate act that shows up in version control.
    """
    target = Path(path)
    canonical = canonical_trace_ids(holdout_trace_ids)
    lock = HoldoutLock(
        schema_version=SCHEMA_VERSION,
        digest_algorithm=DIGEST_ALGORITHM,
        digest=compute_holdout_digest(canonical),
        holdout_trace_ids=canonical,
        compile_trace_ids=canonical_trace_ids(compile_trace_ids) if compile_trace_ids else [],
        holdout_fraction=holdout_fraction,
        neatlogs_dataset_id=neatlogs_dataset_id,
        created_at=created_at if created_at is not None else datetime.now(UTC),
        note=note,
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=False, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return lock


def load_holdout_lock(path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH) -> HoldoutLock:
    """Load and verify a holdout lock file.

    Raises:
        HoldoutLockMissingError: if ``path`` does not exist.
        HoldoutLockIntegrityError: if the stored digest does not match the id list.
        pydantic.ValidationError: if the file is not a well-formed :class:`HoldoutLock`.
    """
    target = Path(path)
    if not target.is_file():
        raise HoldoutLockMissingError(target)
    lock = HoldoutLock.model_validate_json(target.read_text(encoding="utf-8"))
    recomputed = compute_holdout_digest(lock.holdout_trace_ids)
    if recomputed != lock.digest:
        raise HoldoutLockIntegrityError(target, stored=lock.digest, recomputed=recomputed)
    return lock


def assert_no_leakage(
    candidate_trace_ids: Iterable[str],
    *,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    context: str | None = None,
) -> None:
    """Fail fatally if any of ``candidate_trace_ids`` is a frozen holdout trace id.

    This is the one function every compiler and optimizer entrypoint calls before touching
    its inputs. Pass ``context`` (e.g. ``"nl2vf compile --incident INC-12"``) so the error
    names the offending entrypoint as well as the offending ids.

    Args:
        candidate_trace_ids: every trace id the caller is about to read.
        lock: an already-verified lock, to avoid re-reading the file in a hot loop. When
            ``None``, the lock is loaded (and integrity-checked) from ``lock_path``.
        lock_path: location of ``holdout_lock.json``; used only when ``lock`` is ``None``.
        context: human-readable description of the calling entrypoint.

    Raises:
        HoldoutLeakageError: if any candidate id is in the holdout.
        HoldoutLockMissingError: if no lock exists (fail-closed).
        HoldoutLockIntegrityError: if the lock's digest does not verify.
    """
    verified = lock if lock is not None else load_holdout_lock(lock_path)
    holdout = set(verified.holdout_trace_ids)
    candidates = {str(raw).strip() for raw in candidate_trace_ids}
    leaked = candidates & holdout
    if leaked:
        raise HoldoutLeakageError(leaked, context=context)
