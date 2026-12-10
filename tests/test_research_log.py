"""Research-log tests (SPEC.md §7 rule 3).

The load-bearing property is that the log is **append-only**: these tests try to catch a
writer that rewrites, truncates, reorders or drops a prior record, because a research log you
can launder makes the counterevidence requirement meaningless.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nl2vf.contracts import (
    SCHEMA_VERSION,
    GateId,
    IterationRecord,
    Subsystem,
    VariantId,
    WorkloadId,
)
from nl2vf.research_log import append_iteration, iter_iterations, read_iterations


def record(index: int = 1, **overrides: object) -> IterationRecord:
    payload: dict[str, object] = {
        "iteration_id": f"iter-{index:03d}",
        "recorded_at": datetime(2026, 12, 10, 9, index, tzinfo=UTC),
        "agent": "Agent 4",
        "subsystem": Subsystem.VALIDATION,
        "bottleneck": "Gate 2B survival on Workload 2 organic coding incidents",
        "baseline": "Variant A: incident pass^5 = 0.12 on the frozen holdout",
        "baseline_metrics": {"incident_pass_pow_5": 0.12},
        "delta": "Gate 2B survival 4/11 -> 7/11 after seeding the filesystem workspace",
        "delta_metrics": {"gate_2b_survivors": 7.0},
        "counterevidence": (
            "INC-0007 still fails Gate 2B: the incident depends on wall-clock drift across a "
            "release boundary that the replay cannot reproduce. Classified as "
            "non-reproducible-world rather than repaired."
        ),
        "counterevidence_trace_ids": ["tr-h-0007"],
    }
    payload.update(overrides)
    return IterationRecord.model_validate(payload)


# --------------------------------------------------------------------------------------
# Append-only behaviour
# --------------------------------------------------------------------------------------


def test_append_creates_the_log_and_writes_one_line(tmp_path: Path) -> None:
    path = tmp_path / "research_log" / "iterations.jsonl"
    assert not path.exists()

    returned = append_iteration(record(1), path)
    assert returned == path

    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert len(text.splitlines()) == 1
    assert json.loads(text)["iteration_id"] == "iter-001"


def test_prior_lines_survive_an_append_byte_for_byte(tmp_path: Path) -> None:
    """The regression that matters: an append must not rewrite what is already there."""
    path = tmp_path / "iterations.jsonl"
    append_iteration(record(1), path)
    append_iteration(record(2), path)
    before = path.read_bytes()

    append_iteration(record(3), path)
    after = path.read_bytes()

    assert after.startswith(before), "earlier records were modified by a later append"
    assert len(after.splitlines()) == 3
    assert [r.iteration_id for r in read_iterations(path)] == ["iter-001", "iter-002", "iter-003"]


def test_append_never_truncates_an_existing_log(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    for index in range(1, 6):
        append_iteration(record(index), path)
        assert len(path.read_text(encoding="utf-8").splitlines()) == index


def test_append_preserves_a_foreign_leading_line(tmp_path: Path) -> None:
    """A record written by another agent (or an earlier schema version) is left alone."""
    path = tmp_path / "iterations.jsonl"
    foreign = '{"schema_version":"1.0.0","iteration_id":"legacy-001","note":"hand written"}\n'
    path.write_text(foreign, encoding="utf-8")

    append_iteration(record(2), path)

    text = path.read_text(encoding="utf-8")
    assert text.startswith(foreign)
    assert len(text.splitlines()) == 2


def test_append_completes_a_truncated_final_line(tmp_path: Path) -> None:
    """A file not ending in a newline must not get the new record glued onto its last line."""
    path = tmp_path / "iterations.jsonl"
    partial = '{"iteration_id":"iter-000"}'  # no trailing newline
    path.write_text(partial, encoding="utf-8")

    append_iteration(record(1), path)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == partial, "the pre-existing line's bytes were altered"
    assert json.loads(lines[1])["iteration_id"] == "iter-001"
    assert len(lines) == 2


def test_multiline_prose_stays_on_one_jsonl_line(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    append_iteration(
        record(1, counterevidence="First line of the failure.\nSecond line.\n\nThird."), path
    )
    append_iteration(record(2), path)

    text = path.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 2
    assert "\\n" in text, "embedded newlines must be JSON-escaped, not literal"
    assert read_iterations(path)[0].counterevidence.count("\n") == 3


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


def test_round_trip_through_the_log(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    original = record(1, variant=VariantId.B3, workload=WorkloadId.ORGANIC_CODE_AGENT)
    append_iteration(original, path)
    assert read_iterations(path) == [original]


def test_reading_a_missing_log_yields_nothing_and_does_not_create_it(tmp_path: Path) -> None:
    path = tmp_path / "absent.jsonl"
    assert read_iterations(path) == []
    assert list(iter_iterations(path)) == []
    assert not path.exists(), "reading the log must never create it"


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    append_iteration(record(1), path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n   \n")
    append_iteration(record(2), path)
    assert len(read_iterations(path)) == 2


def test_a_corrupt_line_is_reported_with_its_location(tmp_path: Path) -> None:
    path = tmp_path / "iterations.jsonl"
    append_iteration(record(1), path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    with pytest.raises(json.JSONDecodeError, match="iterations.jsonl:2"):
        read_iterations(path)


def test_the_committed_log_is_readable(repo_root: Path) -> None:
    """The committed log starts empty; it must still parse as an empty log, not an error."""
    assert read_iterations(repo_root / "research_log" / "iterations.jsonl") == []


# --------------------------------------------------------------------------------------
# The schema itself
# --------------------------------------------------------------------------------------


def test_counterevidence_is_required() -> None:
    with pytest.raises(ValidationError, match="counterevidence"):
        IterationRecord.model_validate(
            {
                "iteration_id": "iter-001",
                "agent": "Agent 4",
                "subsystem": Subsystem.VALIDATION,
                "bottleneck": "b",
                "baseline": "a",
                "delta": "d",
            }
        )


@pytest.mark.parametrize(
    "evasion",
    ["", "   ", "none", "None.", "N/A", "n/a", "nothing", "TBD", "-", "no counterevidence"],
)
def test_counterevidence_rejects_non_answers(evasion: str) -> None:
    """An optional-in-practice field would fill the log with successes only."""
    with pytest.raises(ValidationError, match="counterevidence|non-answer|blank"):
        record(1, counterevidence=evasion)


def test_substantive_counterevidence_is_accepted() -> None:
    entry = record(
        1,
        counterevidence=(
            "Nothing failed on the 11 compiled tasks, but I only exercised the SQL workload; "
            "the organic coding incidents were never run, so this is untested there."
        ),
    )
    assert "untested" in entry.counterevidence


def test_timestamp_must_be_timezone_aware() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        record(1, recorded_at=datetime(2026, 12, 10, 9, 0))  # noqa: DTZ001


def test_timestamp_defaults_to_now_utc() -> None:
    before = datetime.now(UTC)
    entry = IterationRecord.model_validate(
        {
            "iteration_id": "iter-001",
            "agent": "Agent 0",
            "subsystem": Subsystem.FOUNDATION,
            "bottleneck": "b",
            "baseline": "a",
            "delta": "d",
            "counterevidence": "The harness round-trip test does not cover YAML aliases.",
        }
    )
    assert before <= entry.recorded_at <= datetime.now(UTC)
    assert entry.recorded_at.tzinfo is not None


def test_iteration_record_round_trips_and_forbids_unknown_fields() -> None:
    entry = record(1, gate=GateId.G2B_SANDBOX_REPLAY)
    payload = json.loads(entry.model_dump_json())
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["subsystem"] == "validation"
    assert payload["gate"] == "2B"
    assert IterationRecord.model_validate(payload) == entry

    payload["improvment"] = "typo"
    with pytest.raises(ValidationError, match="improvment"):
        IterationRecord.model_validate(payload)
