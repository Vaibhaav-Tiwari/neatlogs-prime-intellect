"""Tests for the benchmark adapter.

The load-bearing cases here are the ones that protect the workload's central claim:

* :class:`TestOracleContainment` -- the reference solution must never reach the agent.
* :class:`TestTestsAreBenchmarkOwned` -- scoring must use pristine, benchmark-owned tests,
  so an agent that rewrites or deletes the tests gains nothing.
* :class:`TestNoPostHocSelection` -- the subset rule cannot express "the tasks that failed".
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from workloads.organic_code_agent import benchmark as bench

PY = sys.executable


class TestDiscovery:
    def test_returns_lexicographic_order(self, fixture_checkout: Path) -> None:
        tasks = bench.discover(fixture_checkout)
        assert [t.slug for t in tasks] == ["tiny-adder", "tiny-multi"]

    def test_task_id_is_fully_qualified(self, fixture_checkout: Path) -> None:
        task = bench.discover(fixture_checkout)[0]
        assert task.task_id == "aider-polyglot/python/tiny-adder"

    def test_limit_takes_a_prefix_of_the_declared_order(self, fixture_checkout: Path) -> None:
        assert [t.slug for t in bench.discover(fixture_checkout, limit=1)] == ["tiny-adder"]

    def test_limit_larger_than_the_subset_is_not_an_error(self, fixture_checkout: Path) -> None:
        assert len(bench.discover(fixture_checkout, limit=99)) == 2

    @pytest.mark.parametrize("limit", [0, -1])
    def test_limit_below_one_is_rejected(self, fixture_checkout: Path, limit: int) -> None:
        with pytest.raises(ValueError, match="limit must be >= 1"):
            bench.discover(fixture_checkout, limit=limit)

    def test_missing_practice_root_is_reported(self, tmp_path: Path) -> None:
        with pytest.raises(bench.BenchmarkError, match="not a directory"):
            bench.discover(tmp_path)


class TestTaskMetadata:
    def test_filenames_come_from_the_benchmarks_own_config(self, adder_task) -> None:
        assert adder_task.solution_files == ("tiny_adder.py",)
        assert adder_task.test_files == ("tiny_adder_test.py",)

    def test_shared_test_helper_is_copied_but_not_collected(self, multi_task) -> None:
        # Mirrors the real `paasio` exercise: files.test lists a helper alongside the suite.
        assert multi_task.test_files == ("tiny_multi_test.py", "test_helpers.py")
        assert multi_task.test_entrypoints == ("tiny_multi_test.py",)

    def test_appended_instructions_are_included(self, multi_task) -> None:
        assert multi_task.instruction_files == ("instructions.md", "instructions.append.md")
        text = bench.read_instructions(multi_task)
        assert "must return a list" in text

    def test_missing_config_is_reported(self, tmp_path: Path) -> None:
        (tmp_path / "broken").mkdir()
        with pytest.raises(bench.BenchmarkError, match="missing .meta/config.json"):
            bench.load_task(tmp_path / "broken")

    def test_unparseable_config_is_reported(self, tmp_path: Path) -> None:
        exercise = tmp_path / "broken"
        (exercise / ".meta").mkdir(parents=True)
        (exercise / ".meta" / "config.json").write_text("{not json", encoding="utf-8")
        with pytest.raises(bench.BenchmarkError, match="unreadable .meta/config.json"):
            bench.load_task(exercise)

    @pytest.mark.parametrize(
        ("files", "message"),
        [
            ({"solution": [], "test": ["x_test.py"]}, "no solution file"),
            ({"solution": ["x.py"], "test": []}, "no test file"),
            ({"solution": ["x.py"], "test": ["helper.py"]}, r"no \*_test\.py"),
        ],
    )
    def test_incomplete_config_is_reported(
        self, tmp_path: Path, files: dict, message: str
    ) -> None:
        exercise = tmp_path / "partial"
        (exercise / ".meta").mkdir(parents=True)
        (exercise / ".docs").mkdir(parents=True)
        (exercise / ".docs" / "instructions.md").write_text("do a thing", encoding="utf-8")
        (exercise / ".meta" / "config.json").write_text(
            json.dumps({"files": files}), encoding="utf-8"
        )
        with pytest.raises(bench.BenchmarkError, match=message):
            bench.load_task(exercise)

    def test_missing_instructions_is_reported(self, tmp_path: Path) -> None:
        exercise = tmp_path / "silent"
        (exercise / ".meta").mkdir(parents=True)
        (exercise / ".meta" / "config.json").write_text(
            json.dumps({"files": {"solution": ["x.py"], "test": ["x_test.py"]}}), encoding="utf-8"
        )
        with pytest.raises(bench.BenchmarkError, match="no .docs/instructions"):
            bench.load_task(exercise)


class TestOracleContainment:
    """``.meta/`` holds the reference solution. It must never reach the agent."""

    def test_workspace_holds_only_the_solution_stub(self, adder_task, tmp_path: Path) -> None:
        """Upstream withholds tests, .meta and .docs; only the stub reaches the agent."""
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        names = sorted(p.name for p in workspace.rglob("*"))
        assert names == ["tiny_adder.py"]
        assert not (workspace / ".meta").exists()
        assert not (workspace / ".docs").exists()
        assert not (workspace / "tiny_adder_test.py").exists()

    def test_no_file_in_the_workspace_contains_the_oracle_marker(
        self, adder_task, tmp_path: Path
    ) -> None:
        # The fixture's example.py carries a unique marker; if it appears anywhere in the
        # agent's workspace, the oracle has leaked.
        marker = "UNIQUE_REFERENCE_SOLUTION_MARKER"
        assert marker in (adder_task.source_dir / ".meta" / "example.py").read_text()
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        for path in workspace.rglob("*"):
            if path.is_file():
                assert marker not in path.read_text(encoding="utf-8", errors="replace")

    def test_the_stub_not_the_answer_is_what_the_agent_gets(
        self, adder_task, tmp_path: Path
    ) -> None:
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        stub = (workspace / "tiny_adder.py").read_text(encoding="utf-8")
        assert "pass" in stub
        assert "return a + b" not in stub

    def test_prompt_contains_no_solution_text(self, adder_task) -> None:
        from workloads.organic_code_agent.agent import build_prompt

        prompt = build_prompt(bench.read_instructions(adder_task), adder_task.solution_files)
        assert "UNIQUE_REFERENCE_SOLUTION_MARKER" not in prompt
        assert "return a + b" not in prompt
        assert "tiny_adder.py" in prompt

    def test_prompt_leaks_no_test_assertion_text(self, adder_task) -> None:
        """The suite is withheld, so none of its assertions may appear in the prompt."""
        from workloads.organic_code_agent.agent import build_prompt

        prompt = build_prompt(bench.read_instructions(adder_task), adder_task.solution_files)
        suite = (adder_task.source_dir / "tiny_adder_test.py").read_text(encoding="utf-8")
        for assertion in ("assertEqual(add(2, 3), 5)", "total([1, 2, 3, 4]), 10"):
            assert assertion in suite  # the fixture really does contain it
            assert assertion not in prompt

    def test_workspace_refuses_to_overwrite(self, adder_task, tmp_path: Path) -> None:
        bench.materialize_workspace(adder_task, tmp_path / "ws")
        with pytest.raises(FileExistsError):
            bench.materialize_workspace(adder_task, tmp_path / "ws")


class TestTestsAreBenchmarkOwned:
    """Scoring must never trust anything the agent left in the workspace."""

    def test_gold_reference_solution_passes(self, adder_task, tmp_path: Path) -> None:
        result = bench.gold_check(adder_task, tmp_path, python_executable=PY)
        assert result.passed
        assert result.tests_passed == 4
        assert result.returncode == 0

    def test_gold_passes_for_the_multi_test_file_exercise(self, multi_task, tmp_path: Path) -> None:
        result = bench.gold_check(multi_task, tmp_path, python_executable=PY)
        assert result.passed, result.output_tail

    def test_untouched_stub_fails(self, adder_task, tmp_path: Path) -> None:
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        solution = bench.collect_solution(adder_task, workspace)
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        result = bench.run_benchmark_tests(score_dir, adder_task, python_executable=PY)
        assert not result.passed
        assert result.tests_failed == 4

    def test_sabotaged_workspace_tests_are_discarded(self, adder_task, tmp_path: Path) -> None:
        """An agent that rewrites the suite to pass trivially must still fail."""
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        (workspace / "tiny_adder_test.py").write_text(
            "def test_trivially_passes():\n    assert True\n", encoding="utf-8"
        )
        solution = bench.collect_solution(adder_task, workspace)
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)

        # The pristine suite, not the agent's rewrite, is what landed in the score dir.
        assert "UNIQUE" not in (score_dir / "tiny_adder_test.py").read_text(encoding="utf-8")
        assert "trivially_passes" not in (score_dir / "tiny_adder_test.py").read_text(
            encoding="utf-8"
        )
        result = bench.run_benchmark_tests(score_dir, adder_task, python_executable=PY)
        assert not result.passed

    def test_scoring_supplies_tests_the_agent_never_had(
        self, adder_task, tmp_path: Path
    ) -> None:
        """The agent's workspace has no suite at all; scoring brings a pristine one."""
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        assert not (workspace / "tiny_adder_test.py").exists()
        (workspace / "tiny_adder.py").write_text(
            "def add(a, b):\n    return a + b\n\n\ndef total(values):\n    return sum(values)\n",
            encoding="utf-8",
        )
        solution = bench.collect_solution(adder_task, workspace)
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        result = bench.run_benchmark_tests(score_dir, adder_task, python_executable=PY)
        assert result.passed  # a genuinely correct answer still passes

    def test_only_declared_solution_files_reach_the_score_dir(
        self, adder_task, tmp_path: Path
    ) -> None:
        workspace = bench.materialize_workspace(adder_task, tmp_path / "ws")
        (workspace / "sitecustomize.py").write_text("raise SystemExit(0)", encoding="utf-8")
        (workspace / "conftest.py").write_text("raise SystemExit(0)", encoding="utf-8")
        solution = bench.collect_solution(adder_task, workspace)
        assert set(solution) == {"tiny_adder.py"}
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        assert not (score_dir / "sitecustomize.py").exists()
        assert not (score_dir / "conftest.py").exists()

    def test_missing_solution_file_scores_as_a_failure_not_a_crash(
        self, adder_task, tmp_path: Path
    ) -> None:
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution={})
        result = bench.run_benchmark_tests(score_dir, adder_task, python_executable=PY)
        assert not result.passed
        assert result.returncode != 0

    def test_os_exit_zero_does_not_score_as_a_pass(self, adder_task, tmp_path: Path) -> None:
        """A solution that kills the interpreter during collection exits 0 with 0 tests."""
        solution = {"tiny_adder.py": "import os\nos._exit(0)\n"}
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        result = bench.run_benchmark_tests(score_dir, adder_task, python_executable=PY)
        assert result.returncode == 0  # pytest really does report success
        assert result.tests_passed == 0
        assert not result.passed  # but we do not
        assert any("no tests were collected" in p for p in result.verdict_problems)

    def test_a_pass_must_match_the_reference_assertion_count(
        self, adder_task, tmp_path: Path
    ) -> None:
        """Closes the wider hole: a solution that silently drops some tests."""
        correct = (
            "def add(a, b):\n    return a + b\n\n\ndef total(values):\n    return sum(values)\n"
        )
        score_dir = bench.materialize_score_dir(
            adder_task, tmp_path / "score", solution={"tiny_adder.py": correct}
        )
        ok = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, expected_tests=4
        )
        assert ok.passed and ok.tests_passed == 4

        short = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, expected_tests=99
        )
        assert not short.passed
        assert any("tests went missing" in p for p in short.verdict_problems)

    def test_an_ordinary_failure_is_not_reported_as_missing_tests(
        self, adder_task, tmp_path: Path
    ) -> None:
        """A wrong-but-complete solution collects every test; nothing went missing."""
        wrong = "def add(a, b):\n    return a - b\n\n\ndef total(values):\n    return 0\n"
        score_dir = bench.materialize_score_dir(
            adder_task, tmp_path / "score", solution={"tiny_adder.py": wrong}
        )
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, expected_tests=4
        )
        assert not result.passed
        assert result.tests_passed + result.tests_failed == 4
        assert not any("tests went missing" in p for p in result.verdict_problems)
        assert result.verdict_problems == ["non-zero exit status 1"]

    def test_verdict_problems_is_empty_exactly_when_passed(
        self, adder_task, tmp_path: Path
    ) -> None:
        correct = (
            "def add(a, b):\n    return a + b\n\n\ndef total(values):\n    return sum(values)\n"
        )
        good = bench.run_benchmark_tests(
            bench.materialize_score_dir(
                adder_task, tmp_path / "ok", solution={"tiny_adder.py": correct}
            ),
            adder_task,
            python_executable=PY,
        )
        bad = bench.run_benchmark_tests(
            bench.materialize_score_dir(adder_task, tmp_path / "bad", solution={}),
            adder_task,
            python_executable=PY,
        )
        assert good.passed and good.verdict_problems == []
        assert not bad.passed and bad.verdict_problems

    def test_timeout_is_reported_rather_than_raised(self, adder_task, tmp_path: Path) -> None:
        solution = {"tiny_adder.py": "import time\ntime.sleep(30)\n"}
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, timeout_s=2.0
        )
        assert result.timed_out
        assert not result.passed
        assert "timed out" in result.summary
        # The "empty exactly when passed" invariant must hold on the timeout path too.
        assert len(result.verdict_problems) == 1
        assert "timed out after 2s" in result.verdict_problems[0]
        # No reference duration was supplied, so the cause is unattributable.
        assert result.timeout_attribution == "unattributable"
        assert "INDETERMINATE" in result.verdict_problems[0]

    def test_the_timeout_path_keeps_the_expected_count(self, adder_task, tmp_path: Path) -> None:
        solution = {"tiny_adder.py": "import time\ntime.sleep(30)\n"}
        score_dir = bench.materialize_score_dir(adder_task, tmp_path / "score", solution=solution)
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, timeout_s=2.0, expected_tests=4
        )
        assert result.expected_tests == 4

    def test_gold_check_needs_a_declared_example(self, adder_task, tmp_path: Path) -> None:
        import dataclasses

        no_example = dataclasses.replace(adder_task, example_files=())
        with pytest.raises(bench.BenchmarkError, match="no example"):
            bench.materialize_score_dir(
                no_example, tmp_path / "score", use_reference_solution=True
            )

    def test_multi_file_reference_solutions_are_paired_positionally(
        self, adder_task, tmp_path: Path
    ) -> None:
        """Other polyglot tracks are not 1:1 -- a C++ exercise declares a .cpp and a .h."""
        import dataclasses

        meta = adder_task.source_dir / ".meta"
        (meta / "example_two.py").write_text("SECOND = 2\n", encoding="utf-8")
        try:
            two = dataclasses.replace(
                adder_task,
                solution_files=("tiny_adder.py", "tiny_adder_extra.py"),
                example_files=(".meta/example.py", ".meta/example_two.py"),
            )
            score_dir = bench.materialize_score_dir(
                two, tmp_path / "score", use_reference_solution=True
            )
            assert "UNIQUE_REFERENCE_SOLUTION_MARKER" in (
                score_dir / "tiny_adder.py"
            ).read_text(encoding="utf-8")
            # The second file must be mapped too, not left as the stub.
            assert (score_dir / "tiny_adder_extra.py").read_text(encoding="utf-8") == "SECOND = 2\n"
        finally:
            (meta / "example_two.py").unlink()

    def test_mismatched_example_and_solution_counts_are_refused(
        self, adder_task, tmp_path: Path
    ) -> None:
        import dataclasses

        mismatched = dataclasses.replace(
            adder_task, solution_files=("tiny_adder.py", "tiny_adder_extra.py")
        )
        with pytest.raises(bench.BenchmarkError, match="cannot pair them"):
            bench.materialize_score_dir(
                mismatched, tmp_path / "score", use_reference_solution=True
            )


class TestScoringTimeout:
    """A timeout must never be the thing that decides an episode."""

    def test_the_default_has_headroom_over_every_reference_solution(
        self, adder_task, multi_task, tmp_path: Path
    ) -> None:
        """The ceiling is evidence-based: correct answers score in well under a second."""
        slowest = 0.0
        for i, task in enumerate((adder_task, multi_task)):
            gold = bench.gold_check(task, tmp_path / str(i), python_executable=PY)
            assert gold.passed
            slowest = max(slowest, gold.duration_s)
        assert slowest < 5.0
        assert bench.DEFAULT_SCORE_TIMEOUT_S >= 100 * slowest

    def test_the_default_exceeds_upstreams_180s(self) -> None:
        """Upstream uses 60*3; a timeout here must be harder to hit, not easier."""
        assert bench.DEFAULT_SCORE_TIMEOUT_S > 180.0


class TestTimeoutAttribution:
    """A timeout is only indeterminate when it cannot be pinned on the submitted code."""

    SLOW = "import time" + chr(10) + "time.sleep(30)" + chr(10)

    def test_a_pathologically_slow_solution_is_a_performance_failure(
        self, adder_task, tmp_path: Path
    ) -> None:
        """Measured case: book-store gold scores in 0.399s, the agent's never finished
        in 900s -- a >2258x lower bound. That is the code, not the machine."""
        score_dir = bench.materialize_score_dir(
            adder_task, tmp_path / "s", solution={"tiny_adder.py": self.SLOW}
        )
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, timeout_s=2.0, gold_duration_s=0.01
        )
        assert result.timed_out
        assert result.timeout_attribution == "solution"
        assert result.slowdown_vs_gold == pytest.approx(200.0)
        assert "performance failure of the submitted code" in result.verdict_problems[0]

    def test_an_unknown_reference_duration_stays_unattributable(
        self, adder_task, tmp_path: Path
    ) -> None:
        score_dir = bench.materialize_score_dir(
            adder_task, tmp_path / "s", solution={"tiny_adder.py": self.SLOW}
        )
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, timeout_s=2.0, gold_duration_s=None
        )
        assert result.timeout_attribution == "unattributable"
        assert "cannot be attributed" in result.verdict_problems[0]

    def test_a_slow_reference_makes_the_timeout_ambiguous(
        self, adder_task, tmp_path: Path
    ) -> None:
        """If the reference itself is near the ceiling, blaming the code is a guess."""
        score_dir = bench.materialize_score_dir(
            adder_task, tmp_path / "s", solution={"tiny_adder.py": self.SLOW}
        )
        result = bench.run_benchmark_tests(
            score_dir, adder_task, python_executable=PY, timeout_s=2.0, gold_duration_s=1.0
        )
        assert result.timeout_attribution == "unattributable"
        assert result.slowdown_vs_gold == pytest.approx(2.0)
        assert "only 2x headroom" in result.verdict_problems[0]

    @pytest.mark.parametrize(
        ("timeout_s", "gold_s", "expected"),
        [
            (900.0, 0.399, "solution"),
            (100.0, 1.0, "solution"),
            (99.0, 1.0, "unattributable"),
            (2.0, 0.0, "unattributable"),
        ],
    )
    def test_the_attribution_threshold(
        self, timeout_s: float, gold_s: float, expected: str
    ) -> None:
        attribution, _, _ = bench._attribute_timeout(timeout_s, gold_s)
        assert attribution == expected

    def test_the_book_store_case_attributes_to_the_solution(self) -> None:
        """The real measurement, pinned so the threshold cannot drift past it."""
        attribution, ratio, _ = bench._attribute_timeout(900.0, 0.399)
        assert attribution == "solution"
        assert ratio is not None and ratio > 2000


class TestCheckoutSealing:
    """Withholding the tests is not enough if the agent can find them on disk."""

    def test_the_checkout_is_unreadable_inside_the_context(self, tmp_path: Path) -> None:
        checkout = tmp_path / "co"
        checkout.mkdir()
        (checkout / "secret_test.py").write_text("assert True", encoding="utf-8")
        with bench.checkout_sealed(checkout):
            with pytest.raises(PermissionError):
                list(checkout.iterdir())

    def test_permissions_are_restored_afterwards(self, tmp_path: Path) -> None:
        checkout = tmp_path / "co"
        checkout.mkdir()
        before = checkout.stat().st_mode
        with bench.checkout_sealed(checkout):
            pass
        assert checkout.stat().st_mode == before
        assert list(checkout.iterdir()) == []

    def test_permissions_are_restored_even_when_the_body_raises(self, tmp_path: Path) -> None:
        """Scoring needs the pristine tests, so the seal must never be left on."""
        checkout = tmp_path / "co"
        checkout.mkdir()
        before = checkout.stat().st_mode
        with pytest.raises(RuntimeError), bench.checkout_sealed(checkout):
            raise RuntimeError("agent exploded")
        assert checkout.stat().st_mode == before

    def test_scoring_still_works_after_a_seal(self, adder_task, tmp_path: Path) -> None:
        with bench.checkout_sealed(adder_task.source_dir.parent.parent.parent.parent):
            pass
        result = bench.gold_check(adder_task, tmp_path, python_executable=PY)
        assert result.passed


class TestCheckoutMustBePristine:
    """A matching HEAD is not a pristine tree, and the difference corrupts a corpus."""

    def _repo(self, path: Path) -> None:
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(path),
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(path)], check=True, env=env)
        (path / "suite_test.py").write_text("assert True", encoding="utf-8")
        subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=env)
        subprocess.run(["git", "-C", str(path), "commit", "-qm", "c"], check=True, env=env)

    def test_a_modified_tree_is_refused_even_at_the_right_commit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Measured: a leaked run wrote its solution into the pinned checkout."""
        repo = tmp_path / "co"
        self._repo(repo)
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        monkeypatch.setattr(bench, "BENCHMARK_COMMIT", head)

        assert bench.ensure_checkout(repo) == repo  # pristine: fine

        (repo / "suite_test.py").write_text("assert False  # tampered", encoding="utf-8")
        with pytest.raises(bench.BenchmarkError, match="has been MODIFIED"):
            bench.ensure_checkout(repo)

    def test_an_untracked_file_also_counts_as_modified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "co"
        self._repo(repo)
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        monkeypatch.setattr(bench, "BENCHMARK_COMMIT", head)
        (repo / "__pycache__").mkdir()
        (repo / "__pycache__" / "x.pyc").write_text("x", encoding="utf-8")
        with pytest.raises(bench.BenchmarkError, match="has been MODIFIED"):
            bench.ensure_checkout(repo)

    def test_the_error_says_how_to_restore_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = tmp_path / "co"
        self._repo(repo)
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        monkeypatch.setattr(bench, "BENCHMARK_COMMIT", head)
        (repo / "suite_test.py").write_text("tampered", encoding="utf-8")
        with pytest.raises(bench.BenchmarkError) as excinfo:
            bench.ensure_checkout(repo)
        assert "checkout --" in str(excinfo.value)
        assert "clean -fd" in str(excinfo.value)

    def test_the_real_checkout_is_pristine(self) -> None:
        """Regression: the leaked run left tree_building.py modified; it is restored."""
        root = Path(".benchmarks/polyglot")
        if not (root / ".git").is_dir():
            pytest.skip("the benchmark checkout is not present")
        bench.ensure_checkout(root, allow_clone=False)


class TestNoPostHocSelection:
    def test_subset_rule_pins_the_commit(self) -> None:
        assert bench.BENCHMARK_COMMIT in bench.SUBSET_RULE
        assert "all-tasks" in bench.SUBSET_RULE
        assert "sorted-by-slug" in bench.SUBSET_RULE

    def test_subset_rule_records_a_prefix_limit(self) -> None:
        assert bench.subset_rule(None) == bench.SUBSET_RULE
        assert bench.subset_rule(5).endswith(":first-5")

    def test_discover_has_no_way_to_select_by_outcome(self) -> None:
        """The only selector is a prefix count -- outcomes are not an input at all."""
        import inspect

        params = set(inspect.signature(bench.discover).parameters)
        assert params == {"checkout", "limit"}


class TestCheckoutPinning:
    def _repo(self, path: Path) -> str:
        path.mkdir(parents=True, exist_ok=True)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(path),
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@example.com",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@example.com",
        }
        subprocess.run(["git", "init", "-q", str(path)], check=True, env=env)
        (path / "f.txt").write_text("x", encoding="utf-8")
        subprocess.run(["git", "-C", str(path), "add", "."], check=True, env=env)
        subprocess.run(["git", "-C", str(path), "commit", "-qm", "c"], check=True, env=env)
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()

    def test_wrong_commit_is_refused(self, tmp_path: Path) -> None:
        head = self._repo(tmp_path / "repo")
        with pytest.raises(bench.BenchmarkError, match="expected pinned"):
            bench.ensure_checkout(tmp_path / "repo")
        assert head != bench.BENCHMARK_COMMIT

    def test_absent_checkout_without_cloning_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(bench.BenchmarkError, match="cloning is disabled"):
            bench.ensure_checkout(tmp_path / "absent", allow_clone=False)


class TestCountParsing:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("4 passed in 0.02s", (4, 0, 0)),
            ("31 failed in 0.18s", (0, 31, 0)),
            ("2 failed, 3 passed in 0.10s", (3, 2, 0)),
            ("1 error in 0.08s", (0, 0, 1)),
            ("", (0, 0, 0)),
        ],
    )
    def test_counts(self, line: str, expected: tuple[int, int, int]) -> None:
        passed, failed, errored, _ = bench._parse_counts(line)
        assert (passed, failed, errored) == expected

    def test_summary_is_the_last_non_blank_line(self) -> None:
        _, _, _, summary = bench._parse_counts("collecting\n\n4 passed in 0.02s\n\n")
        assert summary == "4 passed in 0.02s"
