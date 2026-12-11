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
