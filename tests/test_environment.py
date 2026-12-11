"""Environment invariants: the hard tests must actually run, and the override must hold.

Two properties, both of which exist because this project keeps catching the same shape of
problem -- a suite that looks green because the expensive checks quietly did not execute.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_the_integration_suite_can_actually_run() -> None:
    """FAIL -- not skip -- if ``verifiers`` is missing from a synced environment.

    ``tests/test_compiled_taskset_vf.py`` holds the 19 tests that prove an emitted package
    is a working ``verifiers`` v1 taskset rather than a plausible-looking directory. It
    guards itself with ``importorskip``, which is right for robustness and wrong as the only
    signal: a skipped suite and a passing suite look identical in a summary line, and that is
    precisely how a green run can mean nothing.

    ``verifiers`` is in ``[tool.uv] default-groups``, so a plain ``uv sync --locked``
    installs it and this test passes. If it is ever missing, this goes RED rather than
    letting 19 tests evaporate -- which also makes CI fail when the integration suite was
    never executed, without needing any change to the workflow file.
    """
    pytest.importorskip  # noqa: B018 - referenced in the docstring above, not called here
    try:
        import verifiers.v1  # noqa: F401
    except ImportError as exc:  # pragma: no cover - the whole point is that this is red
        pytest.fail(
            f"`verifiers` is not importable, so the 19 integration tests in "
            f"tests/test_compiled_taskset_vf.py would SILENTLY SKIP ({exc}). It is declared "
            f"in [dependency-groups] verifiers and listed in [tool.uv] default-groups, so "
            f"`uv sync --locked` installs it. This test fails loudly rather than letting a "
            f"run look green with the hard half of the suite missing."
        )


def test_nothing_in_the_repository_imports_autogen() -> None:
    """Pin the premise of the protobuf override.

    ``pyproject.toml`` carries ``override-dependencies = ["protobuf>=6.31.1,<7"]``. That
    overrides a *declared* constraint: ``neatlogs`` pulls
    ``openinference-instrumentation-autogen-agentchat`` -> ``autogen-core``, which pins
    ``protobuf>=5.29.3,<5.30``, while ``verifiers`` pulls ``prime-sandboxes``, which requires
    ``protobuf>=6.31.1``. Without the override ``uv lock`` has **no solution at all** and
    even the base sync fails.

    The override is safe only because ``autogen`` is never imported here -- the instrumented
    framework is one this project does not use, and the protobuf actually exercised at
    runtime is OpenTelemetry's OTLP exporter, which works on 6.x (Workload 1's 394
    instrumentation tests pass under 6.33.6). That premise is an assumption, so it is
    checked: if anything starts importing ``autogen``, this goes red and the override has to
    be re-justified rather than silently violated.
    """
    offenders: list[str] = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        skipped = {".venv", ".venv-verifiers", "vendor", "__pycache__", "compiled_tasksets"}
        if any(part in skipped for part in path.parts):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            if any(name.split(".")[0].startswith("autogen") for name in names):
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {names}")
    assert not offenders, (
        f"these modules import autogen: {offenders}. The protobuf override in "
        f"pyproject.toml forces 6.x over autogen-core's declared <5.30 pin, which is only "
        f"defensible while autogen is never imported. Re-justify the override, or drop it "
        f"and split the environments again."
    )


def test_the_protobuf_override_is_declared_and_bounded() -> None:
    """The override must exist and must not be open-ended.

    An unbounded ``protobuf`` override would let a future resolution jump majors silently;
    ``<7`` keeps it to the line that was actually tested.
    """
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'override-dependencies = ["protobuf>=6.31.1,<7"]' in pyproject
    assert 'default-groups = ["dev", "verifiers"]' in pyproject
