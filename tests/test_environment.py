"""Environment invariants: the hard tests must actually run, and the override must hold.

Two properties, both of which exist because this project keeps catching the same shape of
problem -- a suite that looks green because the expensive checks quietly did not execute.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _integration_test_count() -> int:
    """How many tests ``test_compiled_taskset_vf.py`` actually defines, counted not quoted.

    The docstrings here used to say "19" in three places and the suite had grown to 21. A
    hardcoded count in prose is a fact with no owner: it is right when written and silently
    wrong afterwards, and someone outside this file had to notice. Counting it makes the
    number self-maintaining, and the assertion below then has something real to compare.
    """
    import ast

    source = (REPO_ROOT / "tests" / "test_compiled_taskset_vf.py").read_text(encoding="utf-8")
    return sum(
        1
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    )


def test_the_integration_suite_can_actually_run() -> None:
    """FAIL -- not skip -- if ``verifiers`` is missing from a synced environment.

    ``tests/test_compiled_taskset_vf.py`` holds the tests that prove an emitted package is a
    working ``verifiers`` v1 taskset rather than a plausible-looking directory. It guards
    itself with ``importorskip``, which is right for robustness and wrong as the only signal:
    a skipped suite and a passing suite look identical in a summary line, and that is
    precisely how a green run can mean nothing.

    ``verifiers`` is declared as a PEP 735 **group** in ``[tool.uv] default-groups``, not as
    an optional extra, and that distinction is the reason this is CI-enforced: an extra never
    installs under a bare ``uv sync --locked`` -- which is what CI runs -- whereas a group
    does. So the byte-identical-prompt guarantee and the rest of the glue suite execute on
    every PR rather than skipping quietly. If ``verifiers`` ever goes missing this goes RED
    rather than letting the suite evaporate, and it does so without needing any change to the
    workflow file, which a worker cannot edit anyway.
    """
    pytest.importorskip  # noqa: B018 - referenced in the docstring above, not called here
    count = _integration_test_count()
    try:
        import verifiers.v1  # noqa: F401
    except ImportError as exc:  # pragma: no cover - the whole point is that this is red
        pytest.fail(
            f"`verifiers` is not importable, so the {count} integration tests in "
            f"tests/test_compiled_taskset_vf.py would SILENTLY SKIP ({exc}). It is declared "
            f"in [dependency-groups] verifiers and listed in [tool.uv] default-groups, so "
            f"`uv sync --locked` installs it. This test fails loudly rather than letting a "
            f"run look green with the hard half of the suite missing."
        )


def test_the_integration_suite_has_not_quietly_shrunk() -> None:
    """A floor on the suite's size, so deletion is a decision rather than an accident.

    Not an exact equality: that would turn every legitimate addition into a failing test and
    train people to bump the number without reading it, which is how the stale "19" survived.
    A floor catches the case that matters -- tests disappearing -- while additions pass.
    """
    count = _integration_test_count()
    assert count >= 21, (
        f"tests/test_compiled_taskset_vf.py defines {count} tests, fewer than the 21 recorded "
        f"when this floor was set. Tests that prove an emitted package really loads under "
        f"`verifiers` should not vanish silently; if the removal is intended, lower the floor "
        f"in the same commit so it is visible in review."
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


def test_the_verifiers_constraint_is_identical_in_its_two_declarations() -> None:
    """``[project.optional-dependencies]`` and ``[dependency-groups]`` must agree exactly.

    The constraint has to be written twice: PEP 735 dependency groups cannot include an
    extra, and the GROUP is what installs verifiers under the bare ``uv sync --locked`` that
    CI runs -- without it every verifiers-dependent test skips instead of running, including
    this subsystem's compiled-taskset tests. A worker cannot edit the workflow to add
    ``--all-extras``, so the duplication is structural rather than careless.

    Which makes this test the thing that stops it drifting. The group previously held a bare
    ``"verifiers"`` with no upper bound while the extra said ``>=0.5.0,<0.6.0``, so a 0.6.0
    release would have been installed by default and tested against while the declared
    support range still said otherwise.

    It is the same lesson as the degradation lists: two sites agree right up until one is
    edited.
    """
    import tomllib

    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = manifest["project"]["optional-dependencies"]["verifiers"]
    group = manifest["dependency-groups"]["verifiers"]
    assert extra == group, (
        f"the verifiers constraint differs between its two declarations: extra={extra}, "
        f"group={group}. They install the same library; a difference means the version "
        f"tested is not the version declared as supported."
    )


def test_no_repo_wide_source_override_pins_a_dependency_to_a_commit() -> None:
    """``[tool.uv.sources]`` changes resolution for every agent, so it needs a decision.

    A git source here held the whole repository at ``0.5.1.dev4`` as a side effect of one
    branch's declaration.

    **Correction to an earlier version of this docstring, which had the version relationship
    wrong.** It claimed ``0.5.1.dev4`` was "a prerelease BEHIND the released 0.5.1". It is
    not: the two **diverge** from ``v0.5.0`` -- the dev build is +4 unreleased commits, the
    release is +1 -- so the pinned build contained *more* code than ships, not less. All 21
    deltas are attributed: 19 dev-only Prime/ACP features and 2 from the release dropping
    ``orjson``. Recorded here because the claim was wrong in the direction that sounds
    reassuring, and a false rationale in a docstring survives review by reading as
    explanation -- the same way the ``returns`` and ``transient`` docstrings in this project
    argued for the bugs they were defending.

    The decision stands, for the reasons that actually apply rather than the one first given:
    the compiled tasksets are meant to be installable packages, so validating them against a
    build nobody can install makes "it passes vf-validate" a claim about the wrong artifact;
    and a repo-wide override arriving as a consequence of someone's branch is the wrong
    mechanism whichever version wins. PREFLIGHT §3 was re-verified against the release and
    nothing moved, so this is hygiene rather than behaviour.

    Dropping the source was also not sufficient on its own: ``uv lock`` is conservative and
    retained the already-locked prerelease, now sourced from the registry instead of git, so
    the pin had to be removed AND the package explicitly upgraded. This test fails if a source
    override reappears without being an explicit, documented choice.
    """
    import tomllib

    def overrides(manifest: dict) -> list[str]:
        return sorted(manifest.get("tool", {}).get("uv", {}).get("sources", {}))

    # Self-verifying: the predicate is shown to flag a synthetic manifest carrying exactly
    # the override that caused the problem. Checked inline rather than by mutating the real
    # file, because planting a fake git source makes `uv` attempt a clone before pytest even
    # starts -- so the obvious way to prove this guard fires cannot actually run it.
    planted = {
        "tool": {
            "uv": {
                "sources": {
                    "verifiers": {
                        "git": "https://github.com/PrimeIntellect-ai/verifiers.git",
                        "rev": "613f98a0281d89d0538d2f6134cf004cd9c507a3",
                    }
                }
            }
        }
    }
    assert overrides(planted) == ["verifiers"], "the predicate does not detect an override"
    assert overrides({"tool": {"uv": {}}}) == [], "the predicate false-positives on no uv config"

    manifest = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    declared = overrides(manifest)
    assert not declared, (
        f"[tool.uv.sources] declares {declared}, which overrides resolution for the whole "
        f"repository. If a commit pin is genuinely wanted it should be a deliberate decision "
        f"with its rationale in pyproject.toml, not a side effect of one branch."
    )
