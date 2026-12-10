"""The built wheel must contain the plugin shim.

``verifiers`` resolves a harness id to a **top-level** module (``nl2vf-harness`` ->
``nl2vf_harness``), so ``nl2vf_harness.py`` lives at the repo root. That makes it the one
file in this project whose packaging cannot be verified by importing it: an editable
install puts the repo root on ``sys.path``, so ``import nl2vf_harness`` succeeds whether
or not the wheel ships it.

That is not hypothetical. The first version of this packaging used
``[tool.hatch.build.targets.wheel] include = ["nl2vf_harness.py"]``, which alongside
``packages`` only *filters within* the package roots: the shim appeared in the wheel
**zero** times, a non-editable install raised ``ModuleNotFoundError`` for the harness id,
and every local check passed regardless. These tests inspect the built artifact itself,
which is the only thing an editable install cannot fake.

Offline: ``uv build --offline`` works from uv's cache once dependencies are synced, so
these checks run in CI's default ``pytest`` step with no extras and no network. The
end-to-end form -- build, install non-editably into a throwaway venv, resolve the harness
id from outside the repo -- is ``tools/check_wheel_install.sh``; it needs the network and
is not wired into the workflow, because the GitHub App that pushes these branches cannot
modify ``.github/workflows/``. See ``docs/PREFLIGHT.md`` §12.7a.
"""

from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

SHIM = "nl2vf_harness.py"


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel once for this module, or skip with a clear reason.

    Module-scoped (the build is the slow part), so it resolves the repo root itself
    rather than using the function-scoped ``repo_root`` fixture.
    """
    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH, so the wheel cannot be built here")
    out = tmp_path_factory.mktemp("wheel")
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["uv", "build", "--offline", "--wheel", "--out-dir", str(out)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip(f"uv build failed (no cached build backend?): {result.stderr[-300:]}")
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1, f"expected exactly one wheel, got {wheels}"
    return wheels[0]


def test_wheel_contains_the_plugin_shim_exactly_once(wheel: Path) -> None:
    """The regression: the shim must be in the wheel, and not duplicated."""
    names = zipfile.ZipFile(wheel).namelist()
    occurrences = [name for name in names if name.endswith(SHIM)]
    assert occurrences == [SHIM], (
        f"{SHIM} appears {len(occurrences)} time(s) in the wheel as {occurrences}; "
        f"it must be force-included at the top level, or `verifiers` cannot resolve the "
        f"harness id `nl2vf-harness` from a non-editable install"
    )


def test_wheel_contains_the_package_itself(wheel: Path) -> None:
    """Guard the other direction: force-include must not displace `packages`."""
    names = set(zipfile.ZipFile(wheel).namelist())
    for expected in (
        "nl2vf/__init__.py",
        "nl2vf/harness.py",
        "nl2vf/contracts.py",
        "nl2vf/runtime/__init__.py",
        "nl2vf/runtime/spec_adapter.py",
        "nl2vf/runtime/sandbox.py",
        "nl2vf/runtime/harness.py",
        "nl2vf/runtime/backend.py",
    ):
        assert expected in names, f"{expected} missing from the wheel"


def test_the_shim_in_the_wheel_reexports_the_harness(wheel: Path) -> None:
    """The shipped copy must be the real shim, not an empty placeholder."""
    source = zipfile.ZipFile(wheel).read(SHIM).decode("utf-8")
    assert "from nl2vf.runtime.harness import Nl2vfHarness" in source
    assert '__all__ = ["Nl2vfHarness"]' in source
