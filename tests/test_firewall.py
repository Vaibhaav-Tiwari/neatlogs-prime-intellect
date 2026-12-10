"""Holdout firewall tests (SPEC.md §3 invariant 2).

These tests are the reason the firewall can be trusted as a single chokepoint. They do not
just exercise the happy path -- each guard has at least one test that actively tries to get
*past* it: whitespace-padded ids on either side of the comparison, ids moved between the
splits, a hand-edited lock that still satisfies the old digest, and a missing lock.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nl2vf.contracts import SCHEMA_VERSION, HoldoutLock
from nl2vf.firewall import (
    DIGEST_FORMAT_ID,
    HoldoutLeakageError,
    HoldoutLockIntegrityError,
    HoldoutLockMissingError,
    assert_no_leakage,
    canonical_trace_ids,
    compute_holdout_digest,
    digest_for_lock,
    digest_payload,
    load_holdout_lock,
    write_holdout_lock,
)

HOLDOUT = ["tr-h-003", "tr-h-001", "tr-h-002"]
COMPILE = ["tr-c-001", "tr-c-002"]


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    path = tmp_path / "holdout_lock.json"
    write_holdout_lock(
        HOLDOUT,
        path,
        compile_trace_ids=COMPILE,
        neatlogs_dataset_id="ds-holdout-1",
        created_at=datetime(2026, 11, 5, tzinfo=UTC),
        note="60/40 stratified split for INC-0001",
    )
    return path


def padded_lock_on_disk(path: Path, *, field: str = "holdout_trace_ids") -> Path:
    """Write a lock whose stored ids carry whitespace but whose digest still verifies.

    This is the exact shape of the defect these tests exist to prevent: ``compute_*_digest``
    operates on canonical ids, so padding the stored list leaves the SHA-256 check happy
    while every padded id silently stops comparing equal to the holdout id it represents.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload[field] = [f" {trace_id}\n" for trace_id in payload[field]]
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Canonical form: ids are rejected, never repaired
# --------------------------------------------------------------------------------------


def test_canonical_trace_ids_sorts_and_deduplicates() -> None:
    assert canonical_trace_ids(HOLDOUT) == ["tr-h-001", "tr-h-002", "tr-h-003"]
    assert canonical_trace_ids(["b", "a", "b"]) == ["a", "b"]
    assert canonical_trace_ids([]) == []


@pytest.mark.parametrize(
    "bad_id",
    [
        " tr-h-001",
        "tr-h-001 ",
        "tr-h-001\n",
        "tr-h\t001",
        "tr-h-001 ",
        "tr​-h-001",
        "tr-h-001\x00",
        "tr-h-‮001",
        "",
    ],
    ids=[
        "leading-space",
        "trailing-space",
        "trailing-newline",
        "inner-tab",
        "nbsp",
        "zero-width-space",
        "nul",
        "rtl-override",
        "empty",
    ],
)
def test_whitespace_and_control_characters_are_rejected_not_trimmed(bad_id: str) -> None:
    with pytest.raises(ValueError, match="not well formed"):
        canonical_trace_ids([bad_id])


def test_non_nfc_ids_are_rejected_not_normalized() -> None:
    decomposed = "tr-café-001"  # 'e' + combining acute
    composed = "tr-café-001"  # precomposed 'é'
    assert decomposed != composed

    with pytest.raises(ValueError, match="NFC"):
        canonical_trace_ids([decomposed])
    # The precomposed form is already NFC, so it is accepted unchanged.
    assert canonical_trace_ids([composed]) == [composed]


def test_non_string_ids_are_rejected() -> None:
    with pytest.raises(ValueError, match="must be a string"):
        canonical_trace_ids([123])


# --------------------------------------------------------------------------------------
# Digest: exact canonicalization and full frozen-split coverage
# --------------------------------------------------------------------------------------


def test_digest_payload_matches_the_documented_byte_layout() -> None:
    payload = digest_payload(HOLDOUT, compile_trace_ids=COMPILE, holdout_fraction=0.4)
    assert payload == (
        "nl2vf-holdout-lock-v1\n"
        f"schema_version={SCHEMA_VERSION}\n"
        "holdout_fraction=0.4\n"
        "compile_trace_ids=2\n"
        "tr-c-001\n"
        "tr-c-002\n"
        "holdout_trace_ids=3\n"
        "tr-h-001\n"
        "tr-h-002\n"
        "tr-h-003\n"
    )
    assert payload.startswith(f"{DIGEST_FORMAT_ID}\n")


def test_digest_matches_an_independent_recomputation() -> None:
    # Independent one-liner, written from CANONICALIZATION rather than from the code path.
    expected = hashlib.sha256(
        (
            "nl2vf-holdout-lock-v1\n"
            f"schema_version={SCHEMA_VERSION}\n"
            "holdout_fraction=0.4\n"
            "compile_trace_ids=2\n"
            "tr-c-001\ntr-c-002\n"
            "holdout_trace_ids=3\n"
            "tr-h-001\ntr-h-002\ntr-h-003\n"
        ).encode()
    ).hexdigest()
    assert (
        compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE, holdout_fraction=0.4) == expected
    )


def test_digest_ignores_input_order_and_duplicates() -> None:
    baseline = compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE)
    assert compute_holdout_digest(list(reversed(HOLDOUT)), compile_trace_ids=COMPILE) == baseline
    assert compute_holdout_digest([*HOLDOUT, "tr-h-001"], compile_trace_ids=COMPILE) == baseline


def test_digest_covers_the_whole_frozen_split() -> None:
    baseline = compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE, holdout_fraction=0.4)

    # Holdout membership.
    assert compute_holdout_digest([*HOLDOUT, "tr-h-004"], compile_trace_ids=COMPILE) != baseline
    assert compute_holdout_digest(HOLDOUT[:2], compile_trace_ids=COMPILE) != baseline
    # Compile membership -- previously uncovered.
    assert compute_holdout_digest(HOLDOUT, compile_trace_ids=[*COMPILE, "tr-c-003"]) != baseline
    assert compute_holdout_digest(HOLDOUT, compile_trace_ids=[]) != baseline
    # The split ratio -- previously uncovered.
    assert (
        compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE, holdout_fraction=0.5) != baseline
    )
    # The schema version the lock was sealed under.
    assert (
        compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE, schema_version="9.9.9")
        != baseline
    )


def test_digest_distinguishes_moving_an_id_between_splits() -> None:
    """The union is identical; only which side an id sits on differs."""
    left = compute_holdout_digest(["a", "b"], compile_trace_ids=["c"])
    right = compute_holdout_digest(["a"], compile_trace_ids=["b", "c"])
    assert left != right


def test_digest_refuses_an_empty_holdout() -> None:
    with pytest.raises(ValueError, match="empty holdout id list"):
        compute_holdout_digest([], compile_trace_ids=COMPILE)


def test_digest_rejects_padded_ids_rather_than_hashing_them_stripped() -> None:
    """The root cause of the firewall bypass: stripping before hashing hid the padding."""
    with pytest.raises(ValueError, match="not well formed"):
        compute_holdout_digest([" tr-h-001 ", "tr-h-002", "tr-h-003"])


# --------------------------------------------------------------------------------------
# HoldoutLock cannot exist in a non-canonical state
# --------------------------------------------------------------------------------------


def _lock_kwargs(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "digest": compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE),
        "holdout_trace_ids": sorted(HOLDOUT),
        "compile_trace_ids": sorted(COMPILE),
    }
    payload.update(overrides)
    return payload


def test_holdout_lock_rejects_padded_ids() -> None:
    with pytest.raises(ValidationError, match="not in canonical form"):
        HoldoutLock(**_lock_kwargs(holdout_trace_ids=[" tr-h-001", "tr-h-002", "tr-h-003"]))
    with pytest.raises(ValidationError, match="not in canonical form"):
        HoldoutLock(**_lock_kwargs(compile_trace_ids=["tr-c-001\n", "tr-c-002"]))


def test_holdout_lock_rejects_unsorted_or_duplicated_ids() -> None:
    with pytest.raises(ValidationError, match="sorted ascending"):
        HoldoutLock(**_lock_kwargs(holdout_trace_ids=["tr-h-003", "tr-h-001", "tr-h-002"]))
    with pytest.raises(ValidationError, match="duplicate ids"):
        HoldoutLock(**_lock_kwargs(holdout_trace_ids=["tr-h-001", "tr-h-001", "tr-h-002"]))


def test_holdout_lock_rejects_padding_on_assignment_too() -> None:
    lock = HoldoutLock(**_lock_kwargs())
    with pytest.raises(ValidationError, match="not in canonical form"):
        lock.holdout_trace_ids = [" tr-h-001", "tr-h-002", "tr-h-003"]


# --------------------------------------------------------------------------------------
# Lock file lifecycle
# --------------------------------------------------------------------------------------


def test_write_then_load_round_trips_and_canonicalizes(lock_path: Path) -> None:
    lock = load_holdout_lock(lock_path)
    assert lock.holdout_trace_ids == ["tr-h-001", "tr-h-002", "tr-h-003"]
    assert lock.compile_trace_ids == ["tr-c-001", "tr-c-002"]
    assert lock.digest == digest_for_lock(lock)
    assert lock.digest_algorithm == "sha256"
    assert lock.holdout_fraction == 0.4
    assert lock.neatlogs_dataset_id == "ds-holdout-1"
    assert lock_path.read_text(encoding="utf-8").endswith("}\n")


def test_write_refuses_to_seal_overlapping_splits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both sides"):
        write_holdout_lock(
            HOLDOUT, tmp_path / "lock.json", compile_trace_ids=[*COMPILE, "tr-h-002"]
        )


def test_write_rejects_padded_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not well formed"):
        write_holdout_lock([" tr-h-001 "], tmp_path / "lock.json")


def test_load_detects_a_tampered_holdout_list(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    # Someone quietly drops a holdout trace but keeps the old digest.
    payload["holdout_trace_ids"] = ["tr-h-001", "tr-h-002"]
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError) as excinfo:
        load_holdout_lock(lock_path)
    assert excinfo.value.stored == compute_holdout_digest(HOLDOUT, compile_trace_ids=COMPILE)
    assert excinfo.value.recomputed == compute_holdout_digest(
        ["tr-h-001", "tr-h-002"], compile_trace_ids=COMPILE
    )
    assert "integrity check" in str(excinfo.value)


def test_load_detects_a_tampered_compile_list(lock_path: Path) -> None:
    """Previously uncovered by the digest: the compile split was not tamper-evident."""
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["compile_trace_ids"] = ["tr-c-001", "tr-c-002", "tr-c-003"]
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError, match="integrity check"):
        load_holdout_lock(lock_path)


def test_load_detects_a_tampered_holdout_fraction(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["holdout_fraction"] = 0.2
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError, match="integrity check"):
        load_holdout_lock(lock_path)


def test_load_detects_a_tampered_digest(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["digest"] = "0" * 64
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError):
        load_holdout_lock(lock_path)


def test_load_rejects_a_whitespace_padded_lock_on_disk(lock_path: Path) -> None:
    """Regression for the firewall bypass: padded stored ids must never load successfully.

    The padded lock still satisfies a digest computed over stripped ids, which is exactly
    why this has to be checked explicitly rather than inferred from the digest check.
    """
    padded_lock_on_disk(lock_path)

    with pytest.raises(HoldoutLockIntegrityError) as excinfo:
        load_holdout_lock(lock_path)
    message = str(excinfo.value)
    assert "non-canonical holdout_trace_ids" in message
    assert "must not contain whitespace" in message
    assert "tr-h-001" in message
    # Reported, not repaired.
    assert " tr-h-001\n" in json.loads(lock_path.read_text(encoding="utf-8"))["holdout_trace_ids"]


def test_load_rejects_a_padded_compile_list_on_disk(lock_path: Path) -> None:
    padded_lock_on_disk(lock_path, field="compile_trace_ids")
    with pytest.raises(HoldoutLockIntegrityError, match="non-canonical compile_trace_ids"):
        load_holdout_lock(lock_path)


def test_load_rejects_unsorted_ids_on_disk(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["holdout_trace_ids"] = ["tr-h-003", "tr-h-002", "tr-h-001"]
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(HoldoutLockIntegrityError, match="sorted ascending"):
        load_holdout_lock(lock_path)


def test_load_fails_closed_when_the_lock_is_missing(tmp_path: Path) -> None:
    with pytest.raises(HoldoutLockMissingError, match="fails closed"):
        load_holdout_lock(tmp_path / "nope.json")


def test_load_reports_a_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "holdout_lock.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(HoldoutLockIntegrityError, match="not valid JSON"):
        load_holdout_lock(path)

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(HoldoutLockIntegrityError, match="must be a JSON object"):
        load_holdout_lock(path)


# --------------------------------------------------------------------------------------
# The chokepoint itself
# --------------------------------------------------------------------------------------


def test_assert_no_leakage_accepts_a_clean_compile_set(lock_path: Path) -> None:
    assert_no_leakage(COMPILE, lock_path=lock_path, context="nl2vf compile")
    assert_no_leakage([], lock_path=lock_path)


def test_assert_no_leakage_raises_naming_the_offending_ids(lock_path: Path) -> None:
    with pytest.raises(HoldoutLeakageError) as excinfo:
        assert_no_leakage(
            ["tr-c-001", "tr-h-003", "tr-h-001"],
            lock_path=lock_path,
            context="nl2vf optimize --mode b2_vf_gepa",
        )
    error = excinfo.value
    assert error.leaked_trace_ids == ["tr-h-001", "tr-h-003"]
    assert error.context == "nl2vf optimize --mode b2_vf_gepa"
    message = str(error)
    assert "tr-h-001" in message
    assert "tr-h-003" in message
    assert "tr-c-001" not in message
    assert "nl2vf optimize --mode b2_vf_gepa" in message
    assert "invariant 2" in message


def test_leak_is_detected_when_the_candidate_id_is_padded(lock_path: Path) -> None:
    """A padded candidate must not slip past the comparison."""
    with pytest.raises(HoldoutLeakageError) as excinfo:
        assert_no_leakage([" tr-h-002\n"], lock_path=lock_path)
    assert excinfo.value.leaked_trace_ids == ["tr-h-002"]


def test_leak_is_detected_when_the_locks_ids_are_padded(lock_path: Path) -> None:
    """Regression for the firewall bypass, on the lock side of the comparison.

    A lock built in memory without validation (``model_construct``) stands in for the
    hand-edited file that ``load_holdout_lock`` now refuses outright. The leak must still be
    DETECTED as a leak -- previously the padded holdout ids simply failed to match and
    ``tr-h-002`` sailed into the compile input.
    """
    clean = load_holdout_lock(lock_path)
    padded = HoldoutLock.model_construct(
        **{**clean.model_dump(), "holdout_trace_ids": [f" {i}\n" for i in clean.holdout_trace_ids]}
    )
    assert padded.holdout_trace_ids == [" tr-h-001\n", " tr-h-002\n", " tr-h-003\n"]

    with pytest.raises(HoldoutLeakageError) as excinfo:
        assert_no_leakage(["tr-c-001", "tr-h-002"], lock=padded, context="nl2vf compile")
    assert excinfo.value.leaked_trace_ids == ["tr-h-002"]


def test_padded_lock_is_rejected_even_when_nothing_leaked(lock_path: Path) -> None:
    """Defence in depth: an unvalidated non-canonical lock cannot be used at all."""
    clean = load_holdout_lock(lock_path)
    padded = HoldoutLock.model_construct(
        **{**clean.model_dump(), "holdout_trace_ids": [f" {i}\n" for i in clean.holdout_trace_ids]}
    )
    with pytest.raises(HoldoutLockIntegrityError, match="non-canonical holdout_trace_ids"):
        assert_no_leakage(COMPILE, lock=padded)


def test_assert_no_leakage_rejects_ambiguous_candidate_ids(lock_path: Path) -> None:
    """A non-leaking but ambiguous candidate id is refused rather than guessed at."""
    with pytest.raises(ValueError, match="candidate_trace_ids contains ids that are not well"):
        assert_no_leakage([" tr-c-001 "], lock_path=lock_path)


def test_assert_no_leakage_accepts_a_prevalidated_lock(lock_path: Path) -> None:
    lock = load_holdout_lock(lock_path)
    absent = Path("/nonexistent/holdout_lock.json")
    # An explicit lock short-circuits the file read, so the bogus path is never touched.
    assert_no_leakage(COMPILE, lock=lock, lock_path=absent)
    with pytest.raises(HoldoutLeakageError):
        assert_no_leakage(["tr-h-001"], lock=lock)


def test_assert_no_leakage_fails_closed_without_a_lock(tmp_path: Path) -> None:
    with pytest.raises(HoldoutLockMissingError):
        assert_no_leakage(["tr-c-001"], lock_path=tmp_path / "absent.json")


def test_leakage_error_is_fatal_not_a_warning() -> None:
    assert issubclass(HoldoutLeakageError, Exception)
    assert not issubclass(HoldoutLeakageError, Warning)
