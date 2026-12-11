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
        "subsystems": [Subsystem.VALIDATION],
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


def test_every_line_of_the_committed_log_is_a_valid_iteration_record(repo_root: Path) -> None:
    """Every committed entry must parse against the canonical schema. Empty is fine.

    This deliberately does NOT assert the log is empty. SPEC.md §7 rule 3 requires every
    autonomous session to append an entry, so an emptiness assertion would forbid the
    behaviour the spec mandates and fail the moment any agent complied -- and it would catch
    nothing, because the thing worth catching is a malformed or schema-drifting entry, which
    this assertion does catch and `== []` never could. It also stays true as the log grows,
    which is the point of an append-only file.
    """
    path = repo_root / "research_log" / "iterations.jsonl"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    records = read_iterations(path)  # raises on a malformed or non-conforming line
    assert len(records) == len(lines)

    for record in records:
        assert record.counterevidence.strip(), (
            f"{record.iteration_id}: counterevidence is blank, which §7 rule 3 forbids"
        )
        assert record.subsystems, f"{record.iteration_id}: no subsystem attributed"


# --------------------------------------------------------------------------------------
# The schema itself
# --------------------------------------------------------------------------------------


def test_counterevidence_is_required() -> None:
    with pytest.raises(ValidationError, match="counterevidence"):
        IterationRecord.model_validate(
            {
                "iteration_id": "iter-001",
                "agent": "Agent 4",
                "subsystems": [Subsystem.VALIDATION],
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
            "subsystems": [Subsystem.FOUNDATION],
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
    assert payload["subsystems"] == ["validation"]
    assert payload["gate"] == "2B"
    assert IterationRecord.model_validate(payload) == entry

    payload["improvment"] = "typo"
    with pytest.raises(ValidationError, match="improvment"):
        IterationRecord.model_validate(payload)


# --------------------------------------------------------------------------------------
# Expressiveness: the shared file has one schema, so it must hold every subsystem's entries
# --------------------------------------------------------------------------------------


def test_subsystems_accepts_a_list_for_work_spanning_two() -> None:
    """The compiler and reward layers (SPEC.md §5 C and D) are owned together."""
    entry = record(1, subsystems=[Subsystem.COMPILER, Subsystem.REWARDS])
    assert entry.subsystems == [Subsystem.COMPILER, Subsystem.REWARDS]
    assert json.loads(entry.model_dump_json())["subsystems"] == ["compiler", "rewards"]


def test_a_bare_subsystem_value_is_wrapped() -> None:
    assert record(1, subsystems=Subsystem.COMPILER).subsystems == [Subsystem.COMPILER]
    assert record(1, subsystems="rewards").subsystems == [Subsystem.REWARDS]


def test_subsystems_cannot_be_empty() -> None:
    with pytest.raises(ValidationError):
        record(1, subsystems=[])


def test_details_holds_subsystem_specific_structure() -> None:
    """The sanctioned home for per-subsystem content, so nobody invents a second schema."""
    entry = record(
        1,
        subsystems=[Subsystem.COMPILER, Subsystem.REWARDS],
        event="compile_attempt",
        source_neatlogs_trace_ids=["7c6827e5e4cff803401f0330187f1045"],
        details={
            "incident_id": "INC-2026-0042",
            "package_dir": "compiled_tasksets/nl2vf-inc-2026-0042",
            "scoring_mode": "shared",
            "tasks_emitted": 3,
            "degradations": ["layer2_anti_tampering", "tier4_network_isolation"],
            "repairs_applied": [],
            "uncompilable_reason": None,
            "layer1_cost_free": True,
        },
    )
    restored = IterationRecord.model_validate(json.loads(entry.model_dump_json()))
    assert restored == entry
    assert restored.details["degradations"] == [
        "layer2_anti_tampering",
        "tier4_network_isolation",
    ]
    assert restored.details["uncompilable_reason"] is None
    assert restored.event == "compile_attempt"


def test_details_does_not_excuse_a_missing_required_field() -> None:
    """A required field cannot be smuggled into details to dodge the schema."""
    with pytest.raises(ValidationError, match="counterevidence"):
        IterationRecord.model_validate(
            {
                "iteration_id": "iter-001",
                "agent": "agent-3",
                "subsystems": [Subsystem.COMPILER],
                "bottleneck": "b",
                "baseline": "a",
                "delta": "d",
                "details": {"counterevidence": "hidden down here"},
            }
        )


def test_details_rejects_non_json_values() -> None:
    with pytest.raises(ValidationError):
        record(1, details={"when": object()})


def test_the_legacy_singular_subsystem_key_is_still_read() -> None:
    """Entries were written against the singular key before it became a list.

    This log is append-only, so refusing a well-formed historical entry would eventually
    force a history edit — the one thing the file's guarantee forbids. Reading both spellings
    is permanently cheaper than rewriting a record.
    """
    entry = IterationRecord.model_validate(
        {
            "schema_version": "1.0.0",
            "iteration_id": "agent2-extract-subsystem-b-001",
            "recorded_at": "2026-12-10T17:00:00+00:00",
            "agent": "Agent 2",
            "subsystem": "extract",
            "bottleneck": "b",
            "baseline": "a",
            "delta": "d",
            "counterevidence": "Control mining was only exercised against recorded fixtures.",
        }
    )
    assert entry.subsystems == [Subsystem.EXTRACT]
    assert entry.schema_version == "1.0.0"
    # It re-serializes in the current spelling; the alias is read-only.
    assert 'subsystem"' not in entry.model_dump_json()
    assert json.loads(entry.model_dump_json())["subsystems"] == ["extract"]


def test_both_subsystem_spellings_with_different_values_is_an_error() -> None:
    with pytest.raises(ValidationError, match="only"):
        IterationRecord.model_validate(
            {
                "iteration_id": "i",
                "recorded_at": "2026-12-10T17:00:00+00:00",
                "agent": "a",
                "subsystem": "extract",
                "subsystems": ["compiler"],
                "bottleneck": "b",
                "baseline": "a",
                "delta": "d",
                "counterevidence": "Something concrete that failed.",
            }
        )


def test_the_compile_iteration_id_is_unique_per_run() -> None:
    """``iteration_id`` declares itself "unique within the log"; the emitter broke that.

    It was derived from (incident, attempt, status) alone, which collides on every re-run.
    One id reached 31 occurrences on main, and those were **not** duplicate records: they
    differed in ``details``, ``delta``, ``counterevidence`` and ``schema_version``. Thirty-one
    genuinely different compile runs shared one key, so anything joining or deduplicating on
    it either collapses 31 runs into 1 or counts 1 run 31 times, depending on direction.

    The id now carries a short digest of the record's own content, excluding ``recorded_at``.
    Content-derived rather than random or time-based, which buys both properties this test
    pins: distinct runs get distinct ids, and re-emitting an identical record yields the same
    id, so the key is reproducible from the data instead of from when it happened.
    """
    import json
    import tempfile
    from pathlib import Path

    from nl2vf.compiler.fixtures import FIXTURE_HOLDOUT_LOCK, ops_sql_incident_bundle
    from nl2vf.compiler.pipeline import compile_incident
    from nl2vf.compiler.plan import GradingProfile
    from nl2vf.harness import load_harness_spec
    from tests.conftest import REPO_ROOT

    harness = load_harness_spec(REPO_ROOT / "harness_spec.yaml")
    with tempfile.TemporaryDirectory() as scratch:
        log = Path(scratch) / "iterations.jsonl"
        out = Path(scratch) / "out"  # one output dir, so content differs only where intended
        for _ in range(2):
            compile_incident(
                ops_sql_incident_bundle(),
                harness=harness,
                out_dir=out,
                holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
                profile=GradingProfile.SHARED_WORKSPACE,
                research_log=log,
            )
        compile_incident(
            ops_sql_incident_bundle(),
            harness=harness,
            out_dir=out,
            holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
            profile=GradingProfile.ISOLATED_CONTAINER,
            research_log=log,
        )
        ids = [
            json.loads(line)["iteration_id"]
            for line in log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    assert len(ids) == 3, ids
    assert ids[0] == ids[1], (
        f"re-emitting an identical record produced a different id ({ids[0]} vs {ids[1]}), so "
        f"the key is not reproducible from the data"
    )
    assert ids[2] != ids[0], (
        f"a genuinely different run (isolated vs shared grading) reused the id {ids[0]} -- "
        f"this is the collision that made 31 distinct runs indistinguishable"
    )
    assert all(len(i.rsplit("-", 1)[-1]) == 12 for i in ids), ids
