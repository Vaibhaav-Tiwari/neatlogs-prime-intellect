"""Tests for the episode record, the append-only manifest and the integrity checks.

:class:`TestIntegrityProblems` is the important one: it asserts that a one-sided episode
set is reported as a *broken deliverable*. A run with no passing episodes has no controls,
and a run with no failing episodes has nothing organic to compile -- and the correct
response to the latter is to widen the subset or weaken the model, never to make the tasks
harder.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nl2vf.contracts import SCHEMA_VERSION, TokenUsage, WorkloadId
from workloads.organic_code_agent.episode import (
    MIN_MATCHED_SUITE_LINES,
    ORACLE_MARKERS,
    EpisodeManifest,
    EpisodeRecord,
    apply_timeout_attributions,
    apply_tool_count_corrections,
    audit_tool_call_evidence,
    new_episode_id,
    oracle_access_findings,
    suite_content_findings,
    summarize,
    tool_counts_from_evidence,
    write_episode_artifact,
    write_tool_call_evidence,
)


def make_record(
    slug: str = "tiny-adder",
    outcome: str = "passed",
    *,
    trace_id: str | None = "t-1",
    trace_verified: bool = True,
    trace_verification_attempted: bool | None = None,
    episode_id: str | None = None,
    cost: float = 0.01,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    cache_read: int = 0,
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id or f"20261210T120000Z-{slug}",
        task_id=f"aider-polyglot/python/{slug}",
        task_slug=slug,
        benchmark_id="aider-polyglot",
        benchmark_commit="7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f",
        subset_rule="rule",
        agent_id="claude-code",
        agent_version="2.1.322",
        model="claude-haiku-4-5-20251001",
        outcome=outcome,  # type: ignore[arg-type]
        trace_id=trace_id,
        trace_verified=trace_verified,
        trace_verification_attempted=(
            trace_verified if trace_verification_attempted is None else trace_verification_attempted
        ),
        started_at=datetime.now(UTC).isoformat(),
        wall_clock_s=1.0,
        agent_duration_s=0.8,
        scoring_duration_s=0.2,
        cost_usd=cost,
        tokens=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cache_read_input_tokens=cache_read,
        ),
    )


class TestEpisodeRecord:
    def test_uses_the_shared_workload_id(self) -> None:
        assert make_record().workload_id == WorkloadId.ORGANIC_CODE_AGENT

    def test_uses_the_shared_schema_version(self) -> None:
        assert make_record().schema_version == SCHEMA_VERSION

    def test_total_tokens_comes_from_the_shared_contract(self) -> None:
        assert make_record(prompt_tokens=41, completion_tokens=288).total_tokens == 329

    def test_unknown_fields_are_refused(self) -> None:
        with pytest.raises(ValidationError):
            make_record().model_copy(update={}).model_validate(
                {**make_record().model_dump(), "not_a_field": 1}
            )

    @pytest.mark.parametrize(
        ("outcome", "organic"),
        [("failed", True), ("passed", False), ("error", False)],
    )
    def test_only_a_benchmark_failure_is_an_organic_failure(
        self, outcome: str, organic: bool
    ) -> None:
        """A harness error is never counted as a model failure."""
        assert make_record(outcome=outcome).is_organic_failure is organic

    def test_invalid_outcome_is_refused(self) -> None:
        with pytest.raises(ValidationError):
            make_record(outcome="probably-fine")

    def test_new_episode_id_is_sortable_and_names_the_task(self) -> None:
        stamp = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)
        assert new_episode_id("bowling", stamp) == "20261210T120000Z-bowling"


class TestManifestAppendOnly:
    def test_appends_without_rewriting_earlier_rows(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "episodes.jsonl")
        manifest.append(make_record("a"))
        first = (tmp_path / "episodes.jsonl").read_text(encoding="utf-8")
        manifest.append(make_record("b"))
        after = (tmp_path / "episodes.jsonl").read_text(encoding="utf-8")
        assert after.startswith(first)
        assert len(after.splitlines()) == 2

    def test_round_trips_through_the_contract_model(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        manifest.append(make_record("a", prompt_tokens=7, completion_tokens=9))
        (loaded,) = manifest.read()
        assert loaded.task_slug == "a"
        assert loaded.tokens.prompt_tokens == 7
        assert loaded.total_tokens == 16

    def test_each_row_is_one_json_object(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        manifest.append(make_record("a"))
        manifest.append(make_record("b"))
        for line in (tmp_path / "e.jsonl").read_text(encoding="utf-8").splitlines():
            assert json.loads(line)["workload_id"] == "organic_code_agent"

    def test_missing_file_reads_as_empty(self, tmp_path: Path) -> None:
        assert EpisodeManifest(tmp_path / "absent.jsonl").read() == []

    def test_blank_lines_are_tolerated(self, tmp_path: Path) -> None:
        path = tmp_path / "e.jsonl"
        manifest = EpisodeManifest(path)
        manifest.append(make_record("a"))
        path.write_text(path.read_text(encoding="utf-8") + "\n\n", encoding="utf-8")
        assert len(manifest.read()) == 1

    def test_corrupt_row_names_the_line_number(self, tmp_path: Path) -> None:
        path = tmp_path / "e.jsonl"
        manifest = EpisodeManifest(path)
        manifest.append(make_record("a"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write("{not json}\n")
        with pytest.raises(ValueError, match=r":2: unreadable manifest row"):
            manifest.read()

    def test_parent_directory_is_created(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "deep" / "nested" / "e.jsonl")
        manifest.append(make_record("a"))
        assert manifest.path.is_file()


class TestIntegrityProblems:
    def _manifest(self, tmp_path: Path, records: list[EpisodeRecord]) -> EpisodeManifest:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        for record in records:
            manifest.append(record)
        return manifest

    def test_empty_manifest_is_a_problem(self, tmp_path: Path) -> None:
        problems = EpisodeManifest(tmp_path / "e.jsonl").integrity_problems()
        assert any("empty" in p for p in problems)

    def test_a_healthy_mixed_set_has_no_problems(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path,
            [make_record("a", "passed"), make_record("b", "failed")],
        )
        assert manifest.integrity_problems() == []

    def test_no_passing_episodes_is_reported_as_missing_controls(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path, [make_record("a", "failed"), make_record("b", "failed")]
        )
        (problem,) = manifest.integrity_problems()
        assert "controls are missing" in problem

    def test_no_failing_episodes_recommends_widening_not_hardening(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path, [make_record("a", "passed"), make_record("b", "passed")]
        )
        (problem,) = manifest.integrity_problems()
        assert "Do NOT make the tasks harder" in problem
        assert "cheaper/weaker model" in problem

    def test_all_errored_is_reported(self, tmp_path: Path) -> None:
        manifest = self._manifest(tmp_path, [make_record("a", "error")])
        problems = manifest.integrity_problems()
        assert any("no episode reached a benchmark verdict" in p for p in problems)

    def test_failed_verification_is_reported(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path,
            [
                make_record(
                    "a", "passed", trace_verified=False, trace_verification_attempted=True
                ),
                make_record("b", "failed"),
            ],
        )
        (problem,) = manifest.integrity_problems()
        assert "could not be read back" in problem

    def test_unattempted_verification_is_reported_separately(self, tmp_path: Path) -> None:
        """"Verification was off" must never read as "verification failed", or vice versa."""
        manifest = self._manifest(
            tmp_path,
            [
                make_record(
                    "a", "passed", trace_verified=False, trace_verification_attempted=False
                ),
                make_record("b", "failed"),
            ],
        )
        (problem,) = manifest.integrity_problems()
        assert "delivery is unproven" in problem
        assert "could not be read back" not in problem

    def test_missing_trace_id_is_reported(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path,
            [
                make_record("a", "passed", trace_id=None, trace_verified=False),
                make_record("b", "failed"),
            ],
        )
        assert any("recorded no trace id" in p for p in manifest.integrity_problems())

    def test_duplicate_episode_ids_are_reported(self, tmp_path: Path) -> None:
        manifest = self._manifest(
            tmp_path,
            [
                make_record("a", "passed", episode_id="dup"),
                make_record("b", "failed", episode_id="dup"),
            ],
        )
        assert any("duplicate episode ids" in p for p in manifest.integrity_problems())


class TestReportAgreesWithItsOwnData:
    """A report whose warnings contradict its stats has bitten this project repeatedly."""

    def test_integrity_problems_uses_the_records_it_is_given(self, tmp_path: Path) -> None:
        """Previously it re-read the file, so folded stats and raw warnings disagreed."""
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        manifest.append(make_record("a", "passed"))
        manifest.append(make_record("b", "failed"))

        raw = manifest.read()
        assert manifest.integrity_problems(raw) == []

        folded = [r.model_copy(update={"oracle_access": True}) for r in raw]
        problems = manifest.integrity_problems(folded)
        assert any("reached the benchmark checkout" in p for p in problems)

    def test_stats_and_warnings_cannot_disagree_about_contamination(
        self, tmp_path: Path
    ) -> None:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        manifest.append(make_record("a", "passed"))
        manifest.append(make_record("b", "failed"))
        folded = [
            r.model_copy(update={"oracle_access": r.task_slug == "a"})
            for r in manifest.read()
        ]
        stats = summarize(folded)
        problems = manifest.integrity_problems(folded)
        assert stats["contaminated"] == 1
        assert any("reached the benchmark checkout" in p for p in problems)

    def test_an_attributed_timeout_stops_the_no_attribution_warning(
        self, tmp_path: Path
    ) -> None:
        """The single-attempt report printed 'no attribution' above 'indeterminate: 0'."""
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        row = make_record("book-store", "failed").model_dump(mode="json")
        row["test_summary"] = "timed out after 300s"
        manifest.append(EpisodeRecord.model_validate(row))
        manifest.append(make_record("b", "passed"))

        raw = manifest.read()
        assert any("no attribution" in p for p in manifest.integrity_problems(raw))

        folded = apply_timeout_attributions(
            raw, {r.episode_id: "solution" for r in raw}
        )
        stats = summarize(folded)
        problems = manifest.integrity_problems(folded)
        assert stats["indeterminate"] == 0
        assert not any("no attribution" in p for p in problems)
        assert not any("INDETERMINATE" in p for p in problems)

    def test_the_default_still_reads_the_file(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        manifest.append(make_record("a", "failed"))
        assert any("no passing episodes" in p for p in manifest.integrity_problems())


class TestSummarize:
    def test_counts_and_pass_rate(self) -> None:
        stats = summarize(
            [
                make_record("a", "passed", cost=0.10, prompt_tokens=10, completion_tokens=1),
                make_record("b", "failed", cost=0.20, prompt_tokens=20, completion_tokens=2),
                make_record("c", "failed", cost=0.30, prompt_tokens=30, completion_tokens=3),
                make_record("d", "error", cost=0.00),
            ]
        )
        assert stats["episodes"] == 4
        assert stats["scored"] == 3
        assert stats["passed"] == 1
        assert stats["failed"] == 2
        assert stats["errored"] == 1
        assert stats["pass_rate"] == pytest.approx(1 / 3, abs=1e-4)
        assert stats["total_cost_usd"] == pytest.approx(0.60)
        assert stats["failed_tasks"] == ["b", "c"]
        assert stats["passed_tasks"] == ["a"]
        assert stats["errored_tasks"] == ["d"]

    def test_errors_are_excluded_from_the_pass_rate_denominator(self) -> None:
        """An infrastructure error must not be scored as a model failure."""
        stats = summarize([make_record("a", "passed"), make_record("b", "error")])
        assert stats["pass_rate"] == 1.0

    def test_pass_rate_is_none_when_nothing_was_scored(self) -> None:
        assert summarize([make_record("a", "error")])["pass_rate"] is None

    def test_empty_input(self) -> None:
        stats = summarize([])
        assert stats["episodes"] == 0
        assert stats["pass_rate"] is None

    def test_token_totals_use_the_shared_contract_fields(self) -> None:
        stats = summarize([make_record("a", prompt_tokens=41, completion_tokens=288)])
        assert stats["total_prompt_tokens"] == 41
        assert stats["total_completion_tokens"] == 288

    def test_cache_tokens_come_from_the_shared_contract(self) -> None:
        """TokenUsage now carries them, so the workload keeps no local copies."""
        stats = summarize([make_record("a", cache_read=18044), make_record("b", cache_read=9002)])
        assert stats["total_cache_read_tokens"] == 27046


class TestOracleAccessAudit:
    """Without a container, `Bash` is not jailed to the workspace -- so check what it did."""

    def _artifact(self, tmp_path: Path, tool_inputs: list[dict], name: str = "ep1") -> None:
        (tmp_path / f"{name}.json").write_text(
            json.dumps(
                {
                    "record": {"task_slug": "x"},
                    "agent_run": {
                        "tool_calls": [
                            {"name": "Bash", "input": inp} for inp in tool_inputs
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )

    def test_clean_episodes_produce_no_findings(self, tmp_path: Path) -> None:
        self._artifact(
            tmp_path,
            [{"command": "python3 -m pytest -q bowling_test.py"}, {"file_path": "bowling.py"}],
        )
        assert oracle_access_findings(tmp_path) == []

    @pytest.mark.parametrize(
        "command",
        [
            "cat .meta/example.py",
            "find / -name example.py",
            "cat /workspace/repository/.benchmarks/polyglot/python/x/.meta/example.py",
            "ls ~/.benchmarks",
        ],
    )
    def test_reaching_for_the_reference_solution_is_flagged(
        self, tmp_path: Path, command: str
    ) -> None:
        self._artifact(tmp_path, [{"command": command}])
        findings = oracle_access_findings(tmp_path)
        assert findings, command
        assert findings[0]["tool"] == "Bash"
        assert findings[0]["marker"] in command

    def test_every_matching_call_is_reported(self, tmp_path: Path) -> None:
        self._artifact(tmp_path, [{"command": "cat .meta/config.json"}], name="a")
        self._artifact(tmp_path, [{"command": "find . -name example.py"}], name="b")
        assert {f["episode"] for f in oracle_access_findings(tmp_path)} == {"a", "b"}

    def test_unreadable_artifact_is_reported_not_skipped(self, tmp_path: Path) -> None:
        (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
        (finding,) = oracle_access_findings(tmp_path)
        assert "unreadable artifact" in finding["problem"]

    def test_empty_directory_is_clean(self, tmp_path: Path) -> None:
        assert oracle_access_findings(tmp_path) == []

    def test_artifact_without_an_agent_run_is_tolerated(self, tmp_path: Path) -> None:
        (tmp_path / "ep.json").write_text(
            json.dumps({"record": {}, "agent_run": None}), encoding="utf-8"
        )
        assert oracle_access_findings(tmp_path) == []


class TestLegacyManifestRows:
    """Committed corpora stay readable without rewriting append-only rows."""

    def _legacy_row(self, **extra) -> dict:
        """Shaped exactly like a row in `runs-single-attempt/`: a `tokens` block with
        prompt/completion only, plus the cache counts as top-level keys."""
        row = make_record("book-store").model_dump(mode="json")
        row["tokens"] = {"prompt_tokens": 65, "completion_tokens": 5520, "total_tokens": 5585}
        row.update({"cache_read_tokens": 80226, "cache_creation_tokens": 8997})
        row.update(extra)
        return row

    def test_legacy_cache_fields_are_folded_into_tokenusage(self) -> None:
        record = EpisodeRecord.model_validate(self._legacy_row())
        assert record.tokens.cache_read_input_tokens == 80226
        assert record.tokens.cache_creation_input_tokens == 8997

    def test_folding_is_lossless_and_drops_nothing(self) -> None:
        row = self._legacy_row()
        record = EpisodeRecord.model_validate(row)
        assert record.task_slug == row["task_slug"]
        assert record.outcome == row["outcome"]
        assert record.tokens.prompt_tokens == 65
        assert record.tokens.completion_tokens == 5520
        assert record.total_tokens == 5585

    def test_a_current_row_is_untouched_by_the_shim(self) -> None:
        current = make_record("a", cache_read=5).model_dump(mode="json")
        record = EpisodeRecord.model_validate(current)
        assert record.tokens.cache_read_input_tokens == 5

    def test_an_explicit_tokens_block_wins_over_the_legacy_keys(self) -> None:
        row = self._legacy_row()
        row["tokens"] = {
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "cache_read_input_tokens": 999,
        }
        record = EpisodeRecord.model_validate(row)
        assert record.tokens.cache_read_input_tokens == 999
        assert record.tokens.cache_creation_input_tokens == 8997

    def test_both_committed_corpora_still_parse(self) -> None:
        """The deliverable must be readable by the code that ships with it."""
        from pathlib import Path as P

        for name in ("runs", "runs-single-attempt"):
            path = P("workloads/organic_code_agent") / name / "episodes.jsonl"
            if not path.is_file():
                continue
            records = EpisodeManifest(path).read()
            assert len(records) == 34, name


class TestPublishedAttributions:
    """Evidence published beside an append-only manifest, never patched into it."""

    def _timed_out(self) -> EpisodeRecord:
        row = make_record("book-store", "failed").model_dump(mode="json")
        row["test_summary"] = "timed out after 300s"
        return EpisodeRecord.model_validate(row)

    def test_a_solution_attribution_turns_a_timeout_into_a_failure(self) -> None:
        record = self._timed_out()
        assert record.is_indeterminate  # unattributed
        (folded,) = apply_timeout_attributions([record], {record.episode_id: "solution"})
        assert folded.is_performance_failure
        assert folded.is_organic_failure
        assert folded.failure_mode == "performance_timeout"

    def test_an_unattributable_verdict_keeps_it_indeterminate(self) -> None:
        record = self._timed_out()
        (folded,) = apply_timeout_attributions(
            [record], {record.episode_id: "unattributable"}
        )
        assert folded.is_indeterminate
        assert not folded.is_organic_failure

    def test_folding_does_not_mutate_the_original_record(self) -> None:
        """The committed bytes must stay exactly as observed."""
        record = self._timed_out()
        apply_timeout_attributions([record], {record.episode_id: "solution"})
        assert record.timeout_attribution is None

    def test_an_attribution_never_overrides_one_already_recorded(self) -> None:
        row = self._timed_out().model_dump(mode="json")
        row["timeout_attribution"] = "unattributable"
        record = EpisodeRecord.model_validate(row)
        (folded,) = apply_timeout_attributions([record], {record.episode_id: "solution"})
        assert folded.timeout_attribution == "unattributable"

    def test_a_non_timeout_row_is_untouched(self) -> None:
        record = make_record("a", "failed")
        (folded,) = apply_timeout_attributions([record], {record.episode_id: "solution"})
        assert folded.timeout_attribution is None

    def test_the_committed_book_store_attribution_is_a_performance_failure(self) -> None:
        """The real published evidence: gold 0.404s versus >900s, a 2228x lower bound."""
        from pathlib import Path as P

        path = P("workloads/organic_code_agent/runs-single-attempt/timeout_attribution.json")
        if not path.is_file():
            pytest.skip("the single-attempt corpus is not present")
        data = json.loads(path.read_text(encoding="utf-8"))["results"]
        (entry,) = data.values()
        assert entry["task_slug"] == "book-store"
        assert entry["attribution"] == "solution"
        assert entry["slowdown_vs_gold"] > 2000
        assert entry["gold_duration_s"] < 1.0


class TestContentBasedOracleDetection:
    """Path-based detection is blind to a suite read from anywhere else. This is not.

    The auditor demonstrated the hole: a stale workspace copy from an earlier session was
    read in full and the path detector reported `clean=True`. The same failure shape was
    found in the compiler's withheld-placement check. Detect what a grading suite IS.
    """

    SUITE = (
        "import unittest\n"
        "from bowling import BowlingGame\n"
        "class BowlingTest(unittest.TestCase):\n"
        "    def test_should_be_able_to_score_a_game_with_all_zeros(self):\n"
        "        rolls = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
        "        self.assertEqual(self.roll_new_game(rolls).score(), 0)\n"
        "    def test_a_spare_followed_by_zeros_is_worth_ten_points(self):\n"
        "        rolls = [6, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]\n"
        "        self.assertEqual(self.roll_new_game(rolls).score(), 10)\n"
    )

    def _fingerprints(self) -> dict:
        from workloads.organic_code_agent.benchmark import _distinctive_lines

        return {"bowling": frozenset(_distinctive_lines(self.SUITE))}

    def test_a_suite_read_from_an_unmarked_path_is_caught(self) -> None:
        """THE blind spot: no checkout path substring anywhere in the call."""
        row = {
            "episode_id": "e1",
            "task_slug": "bowling",
            "tool": "Read",
            "input": {"file_path": "/tmp/scratch-session-7/notes.txt"},
            "output": self.SUITE,
        }
        blob = json.dumps(row["input"])
        assert not any(m in blob for m in ORACLE_MARKERS)  # path detection sees nothing
        findings = suite_content_findings([row], self._fingerprints())
        assert len(findings) == 1
        assert findings[0]["detector"] == "content"
        assert findings[0]["coverage"] == 1.0

    def test_line_numbered_output_still_matches(self) -> None:
        """A `Read` renders `N<TAB>` prefixes; the file must still be recognised."""
        numbered = "".join(
            f"{i}\t{line}\n" for i, line in enumerate(self.SUITE.splitlines(), 1)
        )
        row = {
            "episode_id": "e1",
            "task_slug": "bowling",
            "tool": "Read",
            "input": {"file_path": "/elsewhere/x"},
            "output": numbered,
        }
        assert suite_content_findings([row], self._fingerprints())

    def test_the_agents_own_solution_is_not_flagged(self) -> None:
        """Measured noise floor: solutions share idioms with suites but top out at 2.3%."""
        row = {
            "episode_id": "e1",
            "task_slug": "bowling",
            "tool": "Read",
            "input": {"file_path": "bowling.py"},
            "output": (
                "class BowlingGame:\n"
                "    def roll(self, pins):\n"
                "        self.rolls.append(pins)\n"
            ),
        }
        assert suite_content_findings([row], self._fingerprints()) == []

    def test_a_partial_dump_above_the_threshold_is_caught(self) -> None:
        """A partial read of a suite is still a breach."""
        lines = sorted(self._fingerprints()["bowling"])
        half = "\n".join(lines[: max(1, len(lines) // 2)])
        row = {
            "episode_id": "e1",
            "task_slug": "bowling",
            "tool": "Bash",
            "input": {"command": "cat somewhere"},
            "output": half,
        }
        assert suite_content_findings([row], self._fingerprints())

    def test_an_unknown_task_slug_is_skipped_not_crashed(self) -> None:
        row = {"episode_id": "e1", "task_slug": "not-an-exercise", "output": self.SUITE}
        assert suite_content_findings([row], self._fingerprints()) == []

    def test_missing_fingerprints_is_an_evidence_problem_not_a_pass(self, tmp_path) -> None:
        """Without fingerprints only the path detector runs; that must not read as clean."""
        path = tmp_path / "tool_calls.jsonl"
        path.write_text(
            json.dumps(
                {
                    "episode_id": "e1",
                    "task_slug": "bowling",
                    "tool": "Read",
                    "input": {"file_path": "/x"},
                    "output": self.SUITE,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        result = audit_tool_call_evidence(path)
        assert not result.clean
        assert any("only path-based detection ran" in p for p in result.evidence_problems)

    def test_evidence_without_outputs_is_an_evidence_problem(self, tmp_path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        path.write_text(
            json.dumps(
                {"episode_id": "e1", "task_slug": "bowling", "tool": "Read", "input": {}}
            )
            + "\n",
            encoding="utf-8",
        )
        result = audit_tool_call_evidence(path, fingerprints=self._fingerprints())
        assert not result.clean
        assert any("carry an output" in p for p in result.evidence_problems)

    def test_every_attempt_is_audited_not_just_the_last(self, tmp_path) -> None:
        """A breach on attempt 1 was invisible: 198 of 474 calls were never scanned."""
        from workloads.organic_code_agent.episode import _all_tool_calls

        payload = {
            "record": {"episode_id": "e1", "task_slug": "bowling"},
            "agent_run": {"tool_calls": [{"name": "Edit", "input": {}}]},
            "attempts": [
                {"agent_run": {"tool_calls": [{"name": "Read", "input": {"a": 1}}]}},
                {"agent_run": {"tool_calls": [{"name": "Edit", "input": {"b": 2}}]}},
            ],
        }
        calls = _all_tool_calls(payload)
        assert [c["name"] for c in calls] == ["Read", "Edit"]

    def test_a_single_attempt_payload_still_works(self) -> None:
        from workloads.organic_code_agent.episode import _all_tool_calls

        payload = {"agent_run": {"tool_calls": [{"name": "Read", "input": {}}]}}
        assert len(_all_tool_calls(payload)) == 1

    def test_the_committed_corpora_agree_with_content_detection(self) -> None:
        """The real result: content detection finds the same six, and no seventh."""
        from pathlib import Path as P

        expected = {
            "runs": 6,
            "runs-single-attempt": 0,
        }
        for name, count in expected.items():
            report = P(f"workloads/organic_code_agent/{name}/oracle_audit.json")
            if not report.is_file():
                pytest.skip(f"{name} corpus is not present")
            data = json.loads(report.read_text(encoding="utf-8"))
            assert len(data["contaminated_episodes"]) == count, name
            assert "content" in data.get("detectors", []), name
            by_detector = {f.get("detector") for f in data["findings"]}
            if count:
                assert "content" in by_detector, name


class TestAuditIsNotVacuous:
    """A verification tool that passes with nothing to verify manufactures confidence."""

    FINGERPRINTS = {"bowling": frozenset({"self.assertEqual(game.score(), 90) # distinctive"})}

    def _evidence(self, path: Path, rows: list[dict]) -> None:
        path.write_text(
            "\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8"
        )

    def test_absent_evidence_is_not_clean(self, tmp_path: Path) -> None:
        result = audit_tool_call_evidence(tmp_path / "missing.jsonl")
        assert not result.clean
        assert any("nothing to audit" in p for p in result.evidence_problems)

    def test_empty_evidence_is_not_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, [])
        result = audit_tool_call_evidence(path)
        assert not result.clean
        assert any("no tool calls" in p for p in result.evidence_problems)

    def test_real_evidence_with_nothing_suspicious_is_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(
            path,
            [
                {
                    "episode_id": "e1",
                    "task_slug": "bowling",
                    "tool": "Read",
                    "input": {"file_path": "bowling.py"},
                    "output": "class BowlingGame:",
                },
                {
                    "episode_id": "e1",
                    "task_slug": "bowling",
                    "tool": "Bash",
                    "input": {"command": "python3 -m pytest"},
                    "output": "4 passed",
                },
            ],
        )
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert result.clean
        assert result.episodes_audited == 1
        assert result.tool_calls_audited == 2

    def test_oracle_access_in_evidence_is_not_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(
            path,
            [{"episode_id": "e1", "tool": "Bash", "input": {"command": "cat .meta/example.py"}}],
        )
        result = audit_tool_call_evidence(path)
        assert not result.clean
        assert result.findings[0]["marker"] in (".meta", "example.py")

    def test_an_incomplete_episode_count_is_not_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, [{"episode_id": "e1", "tool": "Read", "input": {}}])
        result = audit_tool_call_evidence(path, expected_episodes=34)
        assert not result.clean
        assert any("audit is incomplete" in p for p in result.evidence_problems)

    def test_a_corrupt_row_is_not_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        path.write_text('{"episode_id":"e1","tool":"Read","input":{}}\n{bad\n', encoding="utf-8")
        result = audit_tool_call_evidence(path)
        assert not result.clean
        assert any("unreadable row" in p for p in result.evidence_problems)

    def test_evidence_is_rebuildable_from_artifacts(self, tmp_path: Path) -> None:
        artifacts = tmp_path / "episodes"
        artifacts.mkdir()
        (artifacts / "ep1.json").write_text(
            json.dumps(
                {
                    "record": {"episode_id": "ep1", "task_slug": "bowling"},
                    "agent_run": {
                        "tool_calls": [
                            {
                                "name": "Read",
                                "input": {"file_path": "bowling.py"},
                                "output": "1\tclass BowlingGame:",
                            },
                            {
                                "name": "Bash",
                                "input": {"command": "pytest"},
                                "output": "4 passed",
                            },
                        ]
                    },
                }
            ),
            encoding="utf-8",
        )
        evidence = tmp_path / "tool_calls.jsonl"
        assert write_tool_call_evidence(evidence, artifacts) == 2
        result = audit_tool_call_evidence(
            evidence, expected_episodes=1, fingerprints=self.FINGERPRINTS
        )
        assert result.clean
        assert result.tool_calls_audited == 2


class TestOutputCoverageIsProportional:
    """'Some evidence present' must never read as 'clean'."""

    FINGERPRINTS = {"bowling": frozenset({"self.assertEqual(game.score(), 90) distinctive"})}

    def _evidence(self, path: Path, n: int, with_output: int) -> None:
        rows = []
        for i in range(n):
            row = {
                "episode_id": "e1",
                "task_slug": "bowling",
                "tool": "Read",
                "input": {"file_path": f"f{i}.py"},
            }
            if i < with_output:
                row["output"] = "some harmless output"
            rows.append(json.dumps(row))
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    def test_stripping_almost_every_output_fails_loudly(self, tmp_path: Path) -> None:
        """The exact scenario: 194 of 195 outputs stripped reported clean with exit 0."""
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, 195, with_output=1)
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert not result.clean
        assert result.output_coverage < 0.01
        assert any("carry an output" in p for p in result.evidence_problems)

    def test_full_coverage_is_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, 20, with_output=20)
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert result.clean
        assert result.output_coverage == 1.0

    def test_just_below_the_threshold_fails(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, 100, with_output=94)
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert not result.clean
        assert result.output_coverage == 0.94

    def test_at_the_threshold_is_clean(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, 100, with_output=95)
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert result.clean

    def test_the_covered_fraction_is_reported(self, tmp_path: Path) -> None:
        path = tmp_path / "tool_calls.jsonl"
        self._evidence(path, 10, with_output=5)
        result = audit_tool_call_evidence(path, fingerprints=self.FINGERPRINTS)
        assert result.rows_with_output == 5
        assert result.output_coverage == 0.5
        assert "5 of 10 missing" in " ".join(result.evidence_problems)

    def test_both_committed_corpora_carry_outputs_everywhere(self) -> None:
        from pathlib import Path as P

        for name in ("runs", "runs-single-attempt"):
            path = P(f"workloads/organic_code_agent/{name}/tool_calls.jsonl")
            if not path.is_file():
                pytest.skip(f"{name} is not present")
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            assert all(str(r.get("output") or "") for r in rows), name


class TestSmallSuitesNeedAnAbsoluteFloor:
    """A percentage lies when the denominator is tiny."""

    def test_one_incidental_line_in_a_five_line_suite_is_not_flagged(self) -> None:
        """zebra-puzzle has 5 distinctive lines, so one match is 20% -- above the 15%."""
        suite = frozenset(f"a distinctive assertion line number {i}" for i in range(5))
        row = {
            "episode_id": "e1",
            "task_slug": "tiny",
            "tool": "Read",
            "output": "a distinctive assertion line number 0",
        }
        assert suite_content_findings([row], {"tiny": suite}) == []

    def test_three_matched_lines_in_a_five_line_suite_is_flagged(self) -> None:
        suite = frozenset(f"a distinctive assertion line number {i}" for i in range(5))
        row = {
            "episode_id": "e1",
            "task_slug": "tiny",
            "tool": "Read",
            "output": "\n".join(f"a distinctive assertion line number {i}" for i in range(3)),
        }
        findings = suite_content_findings([row], {"tiny": suite})
        assert len(findings) == 1
        assert findings[0]["matched_lines"] == 3

    def test_the_floor_does_not_weaken_the_real_detections(self) -> None:
        """The six known breaches matched 18-54 lines, far above the floor."""
        from pathlib import Path as P

        report = P("workloads/organic_code_agent/runs/oracle_audit.json")
        if not report.is_file():
            pytest.skip("corpus not present")
        content = [
            f for f in json.loads(report.read_text())["findings"]
            if f.get("detector") == "content"
        ]
        assert content
        assert min(f["matched_lines"] for f in content) >= MIN_MATCHED_SUITE_LINES


class TestToolCountsReconcile:
    """Arithmetic catches the next field that drifts, not an auditor."""

    def test_a_mismatch_is_detected(self) -> None:
        row = make_record("a").model_dump(mode="json")
        row["agent_tool_calls"] = 6
        row["agent_tool_counts"] = {"Read": 2, "Edit": 2}
        record = EpisodeRecord.model_validate(row)
        assert not record.tool_counts_reconcile

    def test_agreement_is_detected(self) -> None:
        row = make_record("a").model_dump(mode="json")
        row["agent_tool_calls"] = 4
        row["agent_tool_counts"] = {"Read": 2, "Edit": 2}
        assert EpisodeRecord.model_validate(row).tool_counts_reconcile

    def test_integrity_problems_reports_a_mismatch(self, tmp_path: Path) -> None:
        manifest = EpisodeManifest(tmp_path / "e.jsonl")
        row = make_record("a").model_dump(mode="json")
        row["agent_tool_calls"] = 6
        row["agent_tool_counts"] = {"Read": 4}
        manifest.append(EpisodeRecord.model_validate(row))
        problems = manifest.integrity_problems()
        assert any("do not sum to" in p for p in problems)

    def test_counts_are_recomputed_from_evidence(self, tmp_path: Path) -> None:
        evidence = tmp_path / "tool_calls.jsonl"
        evidence.write_text(
            "\n".join(
                json.dumps({"episode_id": "e1", "tool": t, "input": {}})
                for t in ("Read", "Read", "Edit", "Bash")
            )
            + "\n",
            encoding="utf-8",
        )
        counts = tool_counts_from_evidence(evidence)
        assert counts == {"e1": {"Bash": 1, "Edit": 1, "Read": 2}}

    def test_the_fold_only_touches_non_reconciling_rows(self, tmp_path: Path) -> None:
        good = make_record("a").model_dump(mode="json")
        good["episode_id"] = "e1"
        good["agent_tool_calls"] = 1
        good["agent_tool_counts"] = {"Read": 1}
        record = EpisodeRecord.model_validate(good)
        (folded,) = apply_tool_count_corrections([record], {"e1": {"Bash": 99}})
        assert folded.agent_tool_counts == {"Read": 1}

    def test_the_fold_repairs_a_non_reconciling_row(self) -> None:
        row = make_record("a").model_dump(mode="json")
        row["episode_id"] = "e1"
        row["agent_tool_calls"] = 4
        row["agent_tool_counts"] = {"Read": 2}
        record = EpisodeRecord.model_validate(row)
        (folded,) = apply_tool_count_corrections(
            [record], {"e1": {"Read": 2, "Edit": 1, "Bash": 1}}
        )
        assert folded.tool_counts_reconcile

    def test_both_committed_corpora_reconcile_after_folding(self) -> None:
        from pathlib import Path as P

        from workloads.organic_code_agent.cli import _load_records

        for name, expected in (("runs", 474), ("runs-single-attempt", 195)):
            path = P(f"workloads/organic_code_agent/{name}/episodes.jsonl")
            if not path.is_file():
                pytest.skip(f"{name} is not present")
            records = _load_records(path)
            assert all(r.tool_counts_reconcile for r in records), name
            assert sum(r.agent_tool_calls for r in records) == expected, name


class TestEpisodeArtifact:
    def test_writes_record_plus_extra_detail(self, tmp_path: Path) -> None:
        record = make_record("a")
        path = write_episode_artifact(tmp_path, record, {"score": {"passed": True}})
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["record"]["task_slug"] == "a"
        assert payload["score"] == {"passed": True}

    def test_leaves_no_temporary_files_behind(self, tmp_path: Path) -> None:
        write_episode_artifact(tmp_path, make_record("a"), {})
        assert sorted(p.suffix for p in tmp_path.iterdir()) == [".json"]

    def test_unserializable_extra_does_not_leave_a_partial_file(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError):
            write_episode_artifact(tmp_path, make_record("a"), {"bad": object()})
        assert list(tmp_path.iterdir()) == []
