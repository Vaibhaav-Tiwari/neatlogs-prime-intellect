"""The holdout firewall: the single chokepoint protecting SPEC.md §3 invariant 2.

Every compiler and optimizer entrypoint -- ``nl2vf.compiler``, ``vf-gepa`` wrappers, and
``nl2vf.optimize`` (B1/B2/B3/B4) -- MUST call :func:`assert_no_leakage` on the full set of
trace ids it is about to read, *before* reading any of them. A holdout trace id reaching a
compilation or optimization input is a fatal, non-recoverable condition: it invalidates
every holdout number the experiment later reports, so this module raises rather than warns.

The module is deliberately dependency-light (stdlib + :mod:`nl2vf.contracts` only) so that
nothing can plausibly justify bypassing it for import-cycle reasons.

Fail-closed by design, at the trust boundary rather than only at the comparison:

* A missing ``holdout_lock.json`` raises :class:`HoldoutLockMissingError`. "No lock file"
  never means "no holdout to protect".
* Trace ids are **rejected, never repaired**, and validated against a positive character
  allowlist rather than a blacklist of bad characters. An id carrying whitespace, controls,
  or invisible/confusable characters raises instead of being quietly trimmed or normalized
  -- a near-miss id that silently stops comparing equal to the holdout id it represents is
  exactly how a holdout leaks (see :func:`nl2vf.contracts.trace_id_violation` and
  :data:`nl2vf.contracts.TRACE_ID_ALLOWED_CHARS`).
* A lock whose ids are not already in canonical form on disk raises
  :class:`HoldoutLockIntegrityError`. Hand edits are reported, not silently normalized,
  because silent repair hides tampering.
* The digest covers the **whole frozen split** -- schema version, holdout fraction, and
  both id lists -- so moving an id between the splits or editing the fraction is
  tamper-evident, not just editing the holdout list.
* :func:`assert_no_leakage` canonicalizes **both sides** of the comparison through the same
  helper, so the check stays correct even for a lock constructed in memory without
  validation.

Owner: Agent 0 (foundation).
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import (
    SCHEMA_VERSION,
    HoldoutLock,
    canonical_id_list_violations,
    trace_id_violation,
)

DEFAULT_HOLDOUT_LOCK_PATH = Path("holdout_lock.json")
"""Repo-root-relative default location of the frozen holdout lock."""

DIGEST_ALGORITHM = "sha256"

DIGEST_FORMAT_ID = "nl2vf-holdout-lock-v1"
"""First line of the digest input; identifies the canonicalization format itself.

Bump this (and :data:`nl2vf.contracts.SCHEMA_VERSION`) if the digest input ever changes, so
an old lock fails loudly against new code instead of being silently reinterpreted.
"""

CANONICALIZATION = """\
Canonical digest input for holdout_lock.json. Changing any byte of this definition
invalidates every lock sealed before the change, so the format carries its own id on the
first line (DIGEST_FORMAT_ID) and must not be altered without bumping both that id and
nl2vf.contracts.SCHEMA_VERSION.

Per-id rules (enforced by nl2vf.contracts.trace_id_violation; ids are REJECTED, never
silently repaired):

 1. Every id is a non-empty str. A non-str id is rejected.
 2. Every character of an id is drawn from the positive allowlist
    nl2vf.contracts.TRACE_ID_ALLOWED_CHARS -- currently [A-Za-z0-9._:-], verified against
    the id shapes captured in docs/PREFLIGHT.md §7.2/§8.4. Anything else is rejected, not
    trimmed: whitespace, controls, and invisible or confusable characters alike. This is an
    allowlist rather than a blacklist because Unicode keeps adding invisible characters
    that are not controls (variation selectors, the Hangul filler, tag characters), and
    each one would be a near-miss id that stops comparing equal to the holdout id it
    represents.
 3. Because every allowed character is ASCII, a well-formed id is trivially already in
    Unicode NFC, so no normalization question can arise -- strictly stronger than checking
    NFC. Widening the allowlist to non-ASCII would require reinstating an explicit NFC
    rejection (ids must never be normalized: two distinct real trace ids can collide under
    normalization, and a fail-closed raise is always safe where a silent rewrite is not).

Per-list rules:

 4. Each id list is deduplicated exactly, then sorted ascending by Unicode code point
    (Python's default str ordering: no locale, no case folding).
 5. The holdout list must be non-empty. The compile list may be empty.

Digest input: the following lines concatenated in exactly this order, each terminated by a
single <LF> (U+000A), encoded UTF-8 without BOM.

    nl2vf-holdout-lock-v1
    schema_version=<schema_version>
    holdout_fraction=<fraction>
    compile_trace_ids=<number of canonical compile ids>
    <canonical compile id 1>
    ...                            one line per canonical compile id, in canonical order
    holdout_trace_ids=<number of canonical holdout ids>
    <canonical holdout id 1>
    ...                            one line per canonical holdout id, in canonical order

 6. <fraction> is repr(float(holdout_fraction)): Python's shortest round-trip decimal form,
    e.g. 0.4 -> "0.4".
 7. The two count lines make the sections unambiguous: moving an id from one split to the
    other changes the digest even though the union of the splits is unchanged.
 8. The digest is the lowercase SHA-256 hexdigest of that byte string.

COVERED by the digest: schema_version, holdout_fraction, the canonical compile id list, the
canonical holdout id list.
NOT COVERED (provenance only, editable without resealing): digest_algorithm,
neatlogs_dataset_id, created_at, note.
"""

__all__ = [
    "CANONICALIZATION",
    "DEFAULT_HOLDOUT_LOCK_PATH",
    "DIGEST_ALGORITHM",
    "DIGEST_FORMAT_ID",
    "HoldoutLeakageError",
    "HoldoutLockError",
    "HoldoutLockIntegrityError",
    "HoldoutLockMissingError",
    "assert_no_leakage",
    "canonical_trace_ids",
    "compute_holdout_digest",
    "digest_for_lock",
    "digest_payload",
    "load_holdout_lock",
    "write_holdout_lock",
]


class HoldoutLeakageError(RuntimeError):
    """Raised when a frozen holdout trace id appears in a compile/optimization input.

    Carries the offending ids on :attr:`leaked_trace_ids` so callers can log them without
    re-parsing the message. Ids are reported in the folded form used for comparison (see
    :func:`assert_no_leakage`), which is the canonical form they appear in in the lock.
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
    """Raised when a lock's contents are not exactly as :func:`write_holdout_lock` sealed them.

    Construct via the classmethods rather than directly, so every variant carries the same
    "restore it from version control" guidance. :attr:`stored` and :attr:`recomputed` are set
    only for digest mismatches.
    """

    def __init__(
        self,
        message: str,
        *,
        path: Path | None = None,
        stored: str | None = None,
        recomputed: str | None = None,
    ) -> None:
        self.path = path
        self.stored = stored
        self.recomputed = recomputed
        super().__init__(message)

    @staticmethod
    def _where(path: Path | None) -> str:
        return str(path) if path is not None else "<in-memory HoldoutLock>"

    @classmethod
    def digest_mismatch(
        cls, path: Path | None, *, stored: str, recomputed: str
    ) -> HoldoutLockIntegrityError:
        return cls(
            f"holdout lock {cls._where(path)} failed its SHA-256 integrity check: stored digest "
            f"{stored} but the recorded frozen split hashes to {recomputed}. The split was "
            f"modified after it was sealed; restore it from version control.",
            path=path,
            stored=stored,
            recomputed=recomputed,
        )

    @classmethod
    def non_canonical(
        cls, path: Path | None, *, field: str, problems: Sequence[str]
    ) -> HoldoutLockIntegrityError:
        return cls(
            f"holdout lock {cls._where(path)} has a non-canonical {field}: "
            f"{'; '.join(problems)}. The ids are reported rather than normalized, because "
            f"silently repairing them would hide the edit and a padded id stops comparing "
            f"equal to the holdout id it is meant to protect (SPEC.md §3 invariant 2). "
            f"Restore the lock from version control, or reseal the split with "
            f"write_holdout_lock().",
            path=path,
        )

    @classmethod
    def corrupt(cls, path: Path | None, detail: str) -> HoldoutLockIntegrityError:
        return cls(
            f"holdout lock {cls._where(path)} could not be read: {detail}. Restore it from "
            f"version control.",
            path=path,
        )


def canonical_trace_ids(trace_ids: Iterable[object], *, field: str = "trace_ids") -> list[str]:
    """Return ``trace_ids`` deduplicated and sorted, rejecting any id that is not well formed.

    This is the one place ids become canonical. It normalizes *list shape* (order and
    duplicates) but never id *content*: see :data:`CANONICALIZATION` rules 1-3 and
    :func:`nl2vf.contracts.trace_id_violation`.

    Args:
        trace_ids: the ids to canonicalize.
        field: name used in the error message, e.g. ``"holdout_trace_ids"``.

    Raises:
        ValueError: if any id is not well formed.
    """
    ids = list(trace_ids)
    problems = [problem for problem in map(trace_id_violation, ids) if problem is not None]
    if problems:
        raise ValueError(
            f"{field} contains ids that are not well formed: {'; '.join(problems)}. "
            f"Ambiguous ids are rejected, never trimmed or normalized "
            f"(see nl2vf.firewall.CANONICALIZATION)."
        )
    # Every id is a str by now, so this only normalizes list shape, not id content.
    return sorted({str(trace_id) for trace_id in ids})


def digest_payload(
    holdout_trace_ids: Iterable[object],
    *,
    compile_trace_ids: Iterable[object] = (),
    holdout_fraction: float = 0.4,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Build the exact canonical digest input string documented in :data:`CANONICALIZATION`.

    Exposed so the digest can be recomputed and audited independently of
    :func:`compute_holdout_digest`.

    Raises:
        ValueError: if any id is not well formed, or the holdout list is empty.
    """
    holdout = canonical_trace_ids(holdout_trace_ids, field="holdout_trace_ids")
    compiled = canonical_trace_ids(compile_trace_ids, field="compile_trace_ids")
    if not holdout:
        raise ValueError(
            "refusing to digest an empty holdout id list: there would be nothing to protect "
            "(see CANONICALIZATION rule 5)"
        )
    lines = [
        DIGEST_FORMAT_ID,
        f"schema_version={schema_version}",
        f"holdout_fraction={float(holdout_fraction)!r}",
        f"compile_trace_ids={len(compiled)}",
        *compiled,
        f"holdout_trace_ids={len(holdout)}",
        *holdout,
    ]
    return "".join(f"{line}\n" for line in lines)


def compute_holdout_digest(
    holdout_trace_ids: Iterable[object],
    *,
    compile_trace_ids: Iterable[object] = (),
    holdout_fraction: float = 0.4,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Compute the canonical lowercase SHA-256 hexdigest over a whole frozen split.

    See :data:`CANONICALIZATION` for the exact byte-level definition, and
    :func:`digest_for_lock` for the convenience wrapper over an existing lock.

    Raises:
        ValueError: if any id is not well formed, or the holdout list is empty.
    """
    payload = digest_payload(
        holdout_trace_ids,
        compile_trace_ids=compile_trace_ids,
        holdout_fraction=holdout_fraction,
        schema_version=schema_version,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def digest_for_lock(lock: HoldoutLock) -> str:
    """Recompute the canonical digest of ``lock`` from its own fields."""
    return compute_holdout_digest(
        lock.holdout_trace_ids,
        compile_trace_ids=lock.compile_trace_ids,
        holdout_fraction=lock.holdout_fraction,
        schema_version=lock.schema_version,
    )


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
    """Seal a frozen split into a digest-checked lock file and return the model.

    Writes pretty-printed JSON with a trailing newline so the committed lock stays a clean,
    reviewable diff. Overwrites ``path`` if it already exists -- resealing a holdout is a
    deliberate act that shows up in version control.

    Raises:
        ValueError: if any id is not well formed, or the holdout list is empty.
    """
    target = Path(path)
    holdout = canonical_trace_ids(holdout_trace_ids, field="holdout_trace_ids")
    compiled = canonical_trace_ids(compile_trace_ids, field="compile_trace_ids")
    overlap = sorted(set(holdout) & set(compiled))
    if overlap:
        raise ValueError(
            f"refusing to seal a split in which {len(overlap)} id(s) appear on both sides: "
            f"{overlap}. The 60/40 partition must be disjoint (SPEC.md §3 invariant 2)."
        )
    lock = HoldoutLock(
        schema_version=SCHEMA_VERSION,
        digest_algorithm=DIGEST_ALGORITHM,
        digest=compute_holdout_digest(
            holdout,
            compile_trace_ids=compiled,
            holdout_fraction=holdout_fraction,
            schema_version=SCHEMA_VERSION,
        ),
        holdout_trace_ids=holdout,
        compile_trace_ids=compiled,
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


def _assert_lock_ids_are_canonical(lock: HoldoutLock, *, path: Path | None) -> None:
    """Raise if either id list of ``lock`` is not already in canonical form."""
    for field, ids in (
        ("holdout_trace_ids", lock.holdout_trace_ids),
        ("compile_trace_ids", lock.compile_trace_ids),
    ):
        problems = canonical_id_list_violations(ids)
        if problems:
            raise HoldoutLockIntegrityError.non_canonical(path, field=field, problems=problems)


def load_holdout_lock(path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH) -> HoldoutLock:
    """Load a holdout lock file and verify it is byte-for-byte as it was sealed.

    Strict on purpose: the ids **as stored on disk** must already be in canonical form. A
    hand-edited lock is reported rather than quietly repaired, because silent repair hides
    tampering -- and a padded id that no longer compares equal to the holdout id it
    represents is precisely how the firewall would be defeated.

    Raises:
        HoldoutLockMissingError: if ``path`` does not exist.
        HoldoutLockIntegrityError: if the file is unreadable, if either id list is not in
            canonical form, or if the stored digest does not match the recomputed one.
        pydantic.ValidationError: if the file is not a well-formed :class:`HoldoutLock`.
    """
    target = Path(path)
    if not target.is_file():
        raise HoldoutLockMissingError(target)
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HoldoutLockIntegrityError.corrupt(target, f"not valid JSON ({exc})") from exc
    if not isinstance(raw, dict):
        raise HoldoutLockIntegrityError.corrupt(
            target, f"must be a JSON object, got {type(raw).__name__}"
        )

    # Check the stored ids before model validation, so a hand edit is reported as a lock
    # integrity failure (with the offending ids) rather than a generic schema error.
    for field in ("holdout_trace_ids", "compile_trace_ids"):
        stored_ids = raw.get(field)
        if isinstance(stored_ids, list):
            problems = canonical_id_list_violations(stored_ids)
            if problems:
                raise HoldoutLockIntegrityError.non_canonical(
                    target, field=field, problems=problems
                )

    lock = HoldoutLock.model_validate(raw)
    recomputed = digest_for_lock(lock)
    if recomputed != lock.digest:
        raise HoldoutLockIntegrityError.digest_mismatch(
            target, stored=lock.digest, recomputed=recomputed
        )
    return lock


def _fold(value: object) -> str:
    """Fold a value for *comparison only*: coerce to str, strip, NFC-normalize.

    This is never persisted and never returned as a canonical id. It exists so that a
    near-miss id -- padded, or in a different Unicode normal form -- is still recognized as
    the holdout id it represents instead of slipping past the equality check. Case is
    deliberately **not** folded: trace ids are case-sensitive, and case folding could
    manufacture false positives between genuinely distinct ids.
    """
    return unicodedata.normalize("NFC", str(value).strip())


def assert_no_leakage(
    candidate_trace_ids: Iterable[object],
    *,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    context: str | None = None,
) -> None:
    """Fail fatally if any of ``candidate_trace_ids`` is a frozen holdout trace id.

    This is the one function every compiler and optimizer entrypoint calls before touching
    its inputs. Pass ``context`` (e.g. ``"nl2vf compile --incident INC-12"``) so the error
    names the offending entrypoint as well as the offending ids.

    Checks run in this order, and the order is deliberate:

    1. **Leakage**, comparing both sides folded (:func:`_fold`) as well as exactly, so a
       padded or differently-normalized id on *either* side is still caught. A leak is the
       scientifically fatal condition, so it is reported in preference to any complaint
       about how the ids were spelled.
    2. **Lock canonical form**, as defence in depth for a lock built in memory without
       validation (a lock loaded from disk has already passed this check).
    3. **Candidate well-formedness**, rejecting ambiguous ids that did not leak. The caller
       must clean its input upstream; this module will not guess what an id was meant to be.

    Args:
        candidate_trace_ids: every trace id the caller is about to read. Coerced with
            ``str()`` for comparison purposes only.
        lock: an already-verified lock, to avoid re-reading the file in a hot loop. When
            ``None``, the lock is loaded (and integrity-checked) from ``lock_path``.
        lock_path: location of ``holdout_lock.json``; used only when ``lock`` is ``None``.
        context: human-readable description of the calling entrypoint.

    Raises:
        HoldoutLeakageError: if any candidate id is in the holdout.
        HoldoutLockMissingError: if no lock exists (fail-closed).
        HoldoutLockIntegrityError: if the lock does not verify or is not canonical.
        ValueError: if a non-leaking candidate id is not well formed.
    """
    verified = lock if lock is not None else load_holdout_lock(lock_path)
    candidates = [str(raw) for raw in candidate_trace_ids]

    exact_holdout = set(verified.holdout_trace_ids)
    folded_holdout = {_fold(trace_id) for trace_id in verified.holdout_trace_ids}
    leaked = {
        _fold(candidate)
        for candidate in candidates
        if candidate in exact_holdout or _fold(candidate) in folded_holdout
    }
    if leaked:
        raise HoldoutLeakageError(leaked, context=context)

    _assert_lock_ids_are_canonical(verified, path=None if lock is not None else Path(lock_path))
    canonical_trace_ids(candidates, field="candidate_trace_ids")
