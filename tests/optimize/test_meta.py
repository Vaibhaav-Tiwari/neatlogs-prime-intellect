"""Meta-checks on this test suite, for the ways a test suite silently stops testing.

Both patterns here cost real coverage without failing anything, which is the only kind of
test-suite bug worth a test of its own.
"""

from __future__ import annotations

import ast
from pathlib import Path

SUITE = Path(__file__).resolve().parent


def _modules() -> list[Path]:
    return sorted(path for path in SUITE.glob("test_*.py"))


def test_there_are_modules_to_check() -> None:
    assert len(_modules()) >= 7, [path.name for path in _modules()]


def test_no_module_level_importorskip() -> None:
    """``pytest.importorskip`` at module level skips the WHOLE module, not one test.

    It raises ``Skipped`` at import time, so collection of everything in the file is aborted
    -- including tests defined *above* the call. Verified: a two-test module with a mid-file
    ``importorskip`` of a missing package reports ``1 skipped``.

    This suite had exactly that bug for the four ``gepa`` tests. With ``gepa`` absent (CI's
    default sync) it would have skipped all ~45 tests in ``test_arms.py`` and reported
    success. Use ``pytest.mark.skipif`` instead, which skips only what it marks.
    """
    offenders: list[str] = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:  # module level only -- inside a function it is fine
            for call in ast.walk(node):
                if not isinstance(call, ast.Call):
                    continue
                func = call.func
                name = (
                    func.attr
                    if isinstance(func, ast.Attribute)
                    else func.id
                    if isinstance(func, ast.Name)
                    else ""
                )
                if name == "importorskip" and isinstance(node, ast.Expr | ast.Assign):
                    offenders.append(f"{path.name}:{call.lineno}")
    assert offenders == [], (
        f"module-level pytest.importorskip at {offenders}: this skips the entire module, "
        f"silently dropping every test in it. Use @pytest.mark.skipif on the tests that "
        f"actually need the optional dependency."
    )


def test_every_module_defines_at_least_one_test() -> None:
    """A file whose tests were all renamed away collects nothing and reports nothing."""
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        tests = [
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        ]
        assert tests, f"{path.name} defines no test functions"


CLI_OUTPUT_ATTRS = ("output", "stdout", "stderr")
"""Attributes holding *rendered* CLI text. An assertion on one of these tests the renderer."""


def test_no_assertion_matches_raw_cli_output() -> None:
    """Rendered CLI text must be normalised before it is matched (docs/PREFLIGHT.md §12.7b).

    CI sets ``FORCE_COLOR``; Rich then styles output and Typer styles option names, putting
    escapes *inside* a token -- so ``assert "--help" in result.output`` passes locally and
    fails in CI. That is exactly how this branch's first CI run went red after a green local
    suite, in this very file's neighbour.

    The two defences (``NO_COLOR=1`` on the runner, and ``cli_text()`` on the text) are both
    conventions a new test can forget, so this sweep is the thing that notices. It allows a
    raw attribute inside an assertion's *message* -- ``assert x, result.output`` is a failure
    report, not a check -- and inside a ``normalise``/``cli.text`` call, which is the point.
    """
    offenders: list[str] = []
    for path in _modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assert):
                continue
            # Only the TEST expression; `msg` is a failure report and may be raw.
            for inner in ast.walk(node.test):
                if not isinstance(inner, ast.Attribute):
                    continue
                if inner.attr not in CLI_OUTPUT_ATTRS:
                    continue
                source = ast.get_source_segment(
                    path.read_text(encoding="utf-8"), node.test
                ) or ""
                if "cli.text(" in source or "normalise" in source or "cli_text(" in source:
                    continue
                offenders.append(f"{path.name}:{node.lineno}: {source[:90]}")
    assert offenders == [], (
        f"these assertions match RAW CLI output, which is environment-dependent styling and "
        f"wrapping rather than behaviour: {offenders}. Pass it through the `normalise_cli` / "
        f"`cli.text` normaliser first, and assert the exit code separately."
    )


def test_the_sweep_would_catch_a_raw_assertion(tmp_path: Path) -> None:
    """Guard the guard: a sweep with a bug in its matcher silently permits everything."""
    probe = tmp_path / "test_probe.py"
    probe.write_text(
        "def test_x(cli):\n"
        "    result = cli.invoke(['--help'])\n"
        "    assert '--help' in result.output\n",
        encoding="utf-8",
    )
    tree = ast.parse(probe.read_text(encoding="utf-8"))
    found = [
        inner.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
        for inner in ast.walk(node.test)
        if isinstance(inner, ast.Attribute) and inner.attr in CLI_OUTPUT_ATTRS
    ]
    assert found == ["output"], found
