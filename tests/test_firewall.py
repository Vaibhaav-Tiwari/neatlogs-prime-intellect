"""Holdout firewall tests (SPEC.md §3 invariant 2).

These tests are the reason the firewall can be trusted as a single chokepoint: they pin the
digest canonicalization byte-for-byte, prove tampering is detected, and prove the module
fails closed when the lock is absent.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nl2vf.firewall import (
    HoldoutLeakageError,
    HoldoutLockIntegrityError,
    HoldoutLockMissingError,
    assert_no_leakage,
    canonical_trace_ids,
    compute_holdout_digest,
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


# --------------------------------------------------------------------------------------
# Canonicalization & digest
# --------------------------------------------------------------------------------------


def test_digest_matches_the_documented_canonicalization() -> None:
    expected = hashlib.sha256(b"tr-h-001\ntr-h-002\ntr-h-003\n").hexdigest()
    assert compute_holdout_digest(HOLDOUT) == expected


def test_digest_ignores_order_duplicates_and_surrounding_whitespace() -> None:
    baseline = compute_holdout_digest(HOLDOUT)
    assert compute_holdout_digest(reversed(HOLDOUT)) == baseline
    assert compute_holdout_digest([*HOLDOUT, "tr-h-001"]) == baseline
    assert compute_holdout_digest([" tr-h-001 ", "tr-h-002\n", "\ttr-h-003"]) == baseline


def test_digest_is_sensitive_to_membership() -> None:
    assert compute_holdout_digest(HOLDOUT) != compute_holdout_digest([*HOLDOUT, "tr-h-004"])
    assert compute_holdout_digest(HOLDOUT) != compute_holdout_digest(HOLDOUT[:2])


def test_canonicalization_rejects_blank_ids() -> None:
    assert canonical_trace_ids([" a ", "b"]) == ["a", "b"]
    with pytest.raises(ValueError, match="non-empty"):
        canonical_trace_ids(["tr-h-001", "   "])
    with pytest.raises(ValueError, match="non-empty"):
        compute_holdout_digest(["tr-h-001", ""])


def test_digest_refuses_an_empty_id_list() -> None:
    with pytest.raises(ValueError, match="empty holdout id list"):
        compute_holdout_digest([])


# --------------------------------------------------------------------------------------
# Lock file lifecycle
# --------------------------------------------------------------------------------------


def test_write_then_load_round_trips_and_canonicalizes(lock_path: Path) -> None:
    lock = load_holdout_lock(lock_path)
    assert lock.holdout_trace_ids == ["tr-h-001", "tr-h-002", "tr-h-003"]
    assert lock.compile_trace_ids == ["tr-c-001", "tr-c-002"]
    assert lock.digest == compute_holdout_digest(HOLDOUT)
    assert lock.digest_algorithm == "sha256"
    assert lock.holdout_fraction == 0.4
    assert lock.neatlogs_dataset_id == "ds-holdout-1"
    assert lock_path.read_text(encoding="utf-8").endswith("}\n")


def test_load_detects_a_tampered_id_list(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    # Someone quietly moves a holdout trace into the compile split but keeps the old digest.
    payload["holdout_trace_ids"] = ["tr-h-001", "tr-h-002"]
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError) as excinfo:
        load_holdout_lock(lock_path)
    assert excinfo.value.stored == compute_holdout_digest(HOLDOUT)
    assert excinfo.value.recomputed == compute_holdout_digest(["tr-h-001", "tr-h-002"])
    assert "integrity check" in str(excinfo.value)


def test_load_detects_a_tampered_digest(lock_path: Path) -> None:
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    payload["digest"] = "0" * 64
    lock_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with pytest.raises(HoldoutLockIntegrityError):
        load_holdout_lock(lock_path)


def test_load_fails_closed_when_the_lock_is_missing(tmp_path: Path) -> None:
    with pytest.raises(HoldoutLockMissingError, match="fails closed"):
        load_holdout_lock(tmp_path / "nope.json")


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


def test_assert_no_leakage_catches_whitespace_padded_ids(lock_path: Path) -> None:
    with pytest.raises(HoldoutLeakageError) as excinfo:
        assert_no_leakage([" tr-h-002\n"], lock_path=lock_path)
    assert excinfo.value.leaked_trace_ids == ["tr-h-002"]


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
