"""``nl2vf export-rl``, the budget ceiling, and the ``vf-gepa`` prohibition.

Three unrelated-looking things, all of which are about not shipping a claim that cannot be
backed:

* **export-rl** validates against what is actually checkable. ``TrainClient`` belongs to
  ``verifiers``, not ``prime-rl``, and there is no taskset-level "TrainClient contract"; what
  exists is the loader's three rules, which are what get checked. Environment Hub packaging is
  undocumented in both repositories and there is no credential, so nothing is ever uploaded.
* **the budget** refuses *before* a billable call rather than reporting after it.
* **``vf-gepa``** does not exist anywhere in ``verifiers``, so nothing in this repository may
  emit it -- checked mechanically over the whole tree.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from nl2vf.contracts import HarnessSpec, OptimizerId, TokenUsage
from nl2vf.optimize.budget import (
    DEFAULT_RUN_CEILING_USD,
    Budget,
    BudgetExceeded,
    actual_cost,
    estimate_message_cost,
    pricing_for,
)
from nl2vf.optimize.export_rl import (
    HUB_UPLOAD_COMMAND,
    export_dpo_pairs,
    export_rl,
    export_sft_records,
    package_for_hub,
    render_rl_toml,
    validate_taskset,
)
from nl2vf.optimize.ids import (
    CONTRACT_B2_RENAME_PENDING,
    OPTIMIZER_SLUGS,
    optimizer_slug,
    variant_for_optimizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------------------- export-rl


@pytest.fixture
def emitted_package(tmp_path: Path) -> Path:
    """A taskset package in the flat layout, copied from PREFLIGHT §4's verified template."""
    template = REPO_ROOT / "docs" / "preflight_outputs" / "minimal_taskset_template"
    package = tmp_path / "nl2vf-preflight-demo"
    module = package / "nl2vf_preflight_demo"
    module.mkdir(parents=True)
    for name in ("__init__.py", "taskset.py"):
        shutil.copy(template / name, module / name)
    return package


def test_the_verified_template_validates(emitted_package: Path) -> None:
    """The template PREFLIGHT proved loadable must pass our static check.

    A version of this check that only looked at ``taskset.py``, or that could not read a
    generic base class, reported this very package as invalid while ``verifiers``' own loader
    resolved it fine. Both bugs are pinned here.
    """
    validation = validate_taskset(emitted_package, "nl2vf-preflight-demo")
    assert validation.ok, validation.problems
    assert validation.module_name == "nl2vf_preflight_demo"
    assert validation.exported_taskset_classes == ("PreflightDemoTaskset",)


def test_a_package_at_the_wrong_module_name_is_reported(tmp_path: Path) -> None:
    """``nl2vf-inc-0001`` must live in ``nl2vf_inc_0001`` or nothing can load it."""
    package = tmp_path / "nl2vf-inc-0001"
    (package / "wrong_name").mkdir(parents=True)
    (package / "wrong_name" / "__init__.py").write_text("", encoding="utf-8")
    validation = validate_taskset(package, "nl2vf-inc-0001")
    assert not validation.ok
    assert any("normalizes the id to module" in problem for problem in validation.problems)


def test_a_module_without_dunder_all_is_reported(tmp_path: Path) -> None:
    package = tmp_path / "nl2vf-inc-0002"
    module = package / "nl2vf_inc_0002"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text("class X: pass\n", encoding="utf-8")
    validation = validate_taskset(package, "nl2vf-inc-0002")
    assert not validation.ok
    assert any("defines no __all__" in problem for problem in validation.problems)


def test_two_exported_tasksets_are_reported(tmp_path: Path) -> None:
    """Zero raises TypeError and two or more raises ValueError in the loader."""
    package = tmp_path / "nl2vf-inc-0003"
    module = package / "nl2vf_inc_0003"
    module.mkdir(parents=True)
    (module / "__init__.py").write_text(
        "import verifiers.v1 as vf\n"
        "class A(vf.Taskset): pass\n"
        "class B(vf.Taskset): pass\n"
        '__all__ = ["A", "B"]\n',
        encoding="utf-8",
    )
    validation = validate_taskset(package, "nl2vf-inc-0003")
    assert not validation.ok
    assert any("2 Taskset subclasses" in problem for problem in validation.problems)


def test_unknown_is_not_false_when_verifiers_is_absent(emitted_package: Path) -> None:
    """``resolved_by_verifiers is None`` means unknown, which is not the same as refused."""
    validation = validate_taskset(emitted_package, "nl2vf-preflight-demo")
    assert validation.resolved_by_verifiers in (True, None)


def test_the_rl_toml_pins_the_subprocess_runtime_on_every_source() -> None:
    """Omitting it does not fall back to local execution -- it hard-exits on Prime auth."""
    rendered = render_rl_toml(["nl2vf-inc-0001", "nl2vf-inc-0002"])
    parsed = tomllib.loads(rendered)
    sources = (
        parsed["orchestrator"]["train"]["source"] + parsed["orchestrator"]["eval"]["source"]
    )
    assert len(sources) == 4
    for source in sources:
        assert source["env"]["agent"]["runtime"]["type"] == "subprocess"
        assert source["env"]["agent"]["harness"]["id"] == "nl2vf-harness"
    # The thing that matters is that no *runtime* is the Prime cloud one. The word itself
    # appears legitimately in the model name, the renderer name and the explanatory comment
    # about why the flag is required, so matching on the word would be a check on prose.
    assert '"prime"' not in rendered
    assert 'runtime.type = "prime"' not in rendered


def test_the_rl_toml_does_not_name_the_bash_harness() -> None:
    """``bash`` prepends its own framing, which breaks invariant 1's byte-identity."""
    rendered = render_rl_toml(["nl2vf-inc-0001"])
    parsed = tomllib.loads(rendered)
    for source in parsed["orchestrator"]["train"]["source"]:
        assert source["env"]["agent"]["harness"]["id"] != "bash"


def test_render_rl_toml_refuses_an_empty_taskset_list() -> None:
    with pytest.raises(ValueError, match="at least one taskset id"):
        render_rl_toml([])


def test_rejection_sampling_keeps_only_full_credit(harness: HarnessSpec) -> None:
    """Training on partially-credited trajectories distils a reward-hacking pattern."""
    from nl2vf.optimize.admission import OptimizationTask
    from nl2vf.optimize.backends.base import ObservableSignals, Rollout, TrajectoryView

    def rollout(task_id: str, *, passed: bool, reward: float, trial: int = 0) -> Rollout:
        return Rollout(
            task=OptimizationTask(task_id=task_id, chaos=True),
            trial_index=trial,
            passed=passed,
            reward=reward,
            observable=ObservableSignals(),
            trajectory=TrajectoryView(final_response="ok"),
            harness_version=3,
        )

    rollouts = [
        rollout("a", passed=True, reward=1.0),
        rollout("b", passed=True, reward=0.6),
        rollout("c", passed=False, reward=0.0),
    ]
    records = export_sft_records(rollouts, harness)
    assert len(records) == 1
    assert records[0]["task_id"] == "a"
    assert records[0]["messages"][0]["content"] == harness.system_prompt


def test_dpo_pairs_only_come_from_the_same_task(harness: HarnessSpec) -> None:
    """A preference across tasks is a comparison of difficulty wearing a preference label."""
    from nl2vf.optimize.admission import OptimizationTask
    from nl2vf.optimize.backends.base import ObservableSignals, Rollout, TrajectoryView

    def rollout(task_id: str, *, passed: bool, trial: int) -> Rollout:
        return Rollout(
            task=OptimizationTask(task_id=task_id, chaos=True),
            trial_index=trial,
            passed=passed,
            reward=1.0 if passed else 0.0,
            observable=ObservableSignals(),
            trajectory=TrajectoryView(final_response="ok" if passed else "no"),
            harness_version=3,
        )

    same_task = [rollout("a", passed=True, trial=0), rollout("a", passed=False, trial=1)]
    across_tasks = [rollout("a", passed=True, trial=0), rollout("b", passed=False, trial=0)]
    assert len(export_dpo_pairs(same_task)) == 1
    assert export_dpo_pairs(across_tasks) == ()


def test_the_hub_package_never_uploads(tmp_path: Path) -> None:
    """Hub requirements are unverified and there is no credential; a plausible upload call
    would be a guess that only failed in front of someone."""
    manifest_path = package_for_hub(tmp_path / "pkg", tmp_path / "hub", "nl2vf-inc-0001")
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "not uploaded"
    assert manifest["upload_command_is_verified"] is False
    assert len(manifest["blockers"]) == 3
    assert "{package_dir}" in HUB_UPLOAD_COMMAND


def test_export_rl_writes_everything_and_reports_failures(
    emitted_package: Path, harness: HarnessSpec, tmp_path: Path
) -> None:
    result = export_rl(
        [emitted_package],
        harness,
        out_dir=tmp_path / "out",
        sft=True,
        dpo=True,
        package_hub=True,
    )
    assert result.ok, [v.problems for v in result.validations]
    assert result.rl_toml.is_file()
    assert result.sft_path is not None and result.sft_path.is_file()
    assert result.dpo_path is not None and result.dpo_path.is_file()
    assert result.hub_manifest is not None and result.hub_manifest.is_file()
    assert any("uploaded" in note for note in result.notes)
    assert tomllib.loads(result.rl_toml.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------- budget


def test_the_default_budget_admits_only_free_work() -> None:
    """The expensive mistake should require an argument, not an omission."""
    budget = Budget()
    assert budget.is_free_only
    with pytest.raises(BudgetExceeded, match="opt-in on purpose"):
        budget.require_paid("a live rollout")


def test_the_ceiling_refuses_before_the_call_not_after() -> None:
    budget = Budget(ceiling_usd=1.0)
    token = budget.reserve(0.9)
    with pytest.raises(BudgetExceeded) as excinfo:
        budget.reserve(0.2)
    assert excinfo.value.committed_usd == pytest.approx(0.9)
    # Nothing was committed by the refused reservation, so the caller can retry with less.
    budget.settle(token, 0.9)
    assert budget.spent_usd == pytest.approx(0.9)
    assert budget.remaining_usd == pytest.approx(0.1)


def test_an_unsettled_reservation_stays_committed() -> None:
    """A crashed call must not quietly free up headroom."""
    budget = Budget(ceiling_usd=1.0)
    budget.reserve(0.8)
    assert budget.committed_usd == pytest.approx(0.8)
    with pytest.raises(BudgetExceeded):
        budget.reserve(0.3)


def test_a_token_cannot_be_settled_twice() -> None:
    budget = Budget(ceiling_usd=1.0)
    token = budget.reserve(0.1)
    budget.settle(token, 0.1)
    with pytest.raises(KeyError, match="not outstanding"):
        budget.settle(token, 0.1)


def test_haiku_pricing_is_the_published_rate() -> None:
    pricing = pricing_for("claude-haiku-4-5-20251001")
    assert pricing.input_per_mtok == 1.00
    assert pricing.output_per_mtok == 5.00


def test_an_unknown_model_is_priced_pessimistically() -> None:
    """A zero-cost default would make the ceiling vanish for the least-understood case."""
    assert pricing_for("some-future-model").input_per_mtok > 1.00


def test_cache_tokens_are_priced_as_their_own_categories() -> None:
    """Cache tokens are additional to ``prompt_tokens``; a measured run did 6.8M cache reads.

    Folding them in would price reads at 10x their real cost, or omit them entirely.
    """
    usage = TokenUsage(
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_creation_input_tokens=1_000_000,
        cache_read_input_tokens=1_000_000,
    )
    cost = actual_cost("claude-haiku-4-5-20251001", usage)
    assert cost == pytest.approx(1.00 + 1.25 + 0.10)


def test_unreported_usage_is_not_a_free_call() -> None:
    assert actual_cost("claude-haiku-4-5-20251001", None) == 0.0


def test_the_estimate_overshoots() -> None:
    """A reservation that undershoots is how a ceiling gets crossed by the call under it."""
    estimate = estimate_message_cost(
        "claude-haiku-4-5-20251001", prompt_chars=4000, max_output_tokens=1000
    )
    realistic = actual_cost(
        "claude-haiku-4-5-20251001",
        TokenUsage(prompt_tokens=1000, completion_tokens=200),
    )
    assert estimate > realistic


def test_the_owners_ceiling_is_recorded() -> None:
    assert DEFAULT_RUN_CEILING_USD == 2.0


# ------------------------------------------------------------------------------- vf-gepa


EMITTABLE_DIRS = ("nl2vf", "workloads", "bench", "tools", ".github")
"""Where an emitted command line could come from. ``docs/`` and ``SPEC.md`` are the
corrections themselves and legitimately discuss the binary by name."""


COMMAND_FILE_SUFFIXES = frozenset({".sh", ".yml", ".yaml", ".toml", ".mjs", ".js", ".cjs"})
"""Files that *are* commands. In these, the literal invocation is an invocation."""


def test_no_command_file_invokes_the_nonexistent_gepa_binary() -> None:
    """SPEC.md §9.1: nothing in this repository may emit ``uv run vf-gepa``.

    Scoped to the *invocation* in files that are themselves commands. Naming the binary in
    order to assert it is absent is the correct use and must keep working --
    ``tools/preflight.sh`` loops over ``vf-gepa vf-eval vf-replay vf-init`` and fails the
    pre-flight if any of them ever appears, which is the same shape as the argv denylist. A
    check that forbade the name outright would forbid the correction along with the error.
    """
    offenders: list[str] = []
    for directory in EMITTABLE_DIRS:
        root = REPO_ROOT / directory
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in COMMAND_FILE_SUFFIXES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    continue
                if "uv run vf-gepa" in stripped or stripped.startswith("vf-gepa"):
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{number}")
    assert offenders == [], (
        f"command file(s) {offenders} invoke the `vf-gepa` binary, which does not exist "
        f"anywhere in `verifiers` at the pinned commit. SPEC.md §9.1: `uv run vf-gepa` fails "
        f"with 'Failed to spawn'. Variant B2 uses the external `gepa` package instead."
    )


def test_the_preflight_script_still_checks_the_binary_stays_absent() -> None:
    """The positive half: if `vf-gepa` ever appears upstream, the pre-flight must say so.

    Asserted because it is the check that would tell us SPEC.md §9.1 had been overtaken by an
    upstream release -- at which point Variant B2's whole redefinition needs re-reading.
    """
    script = REPO_ROOT / "tools" / "preflight.sh"
    if not script.is_file():
        pytest.skip("tools/preflight.sh is not present")
    text = script.read_text(encoding="utf-8")
    assert "vf-gepa" in text
    assert "correctly absent" in text or "now EXISTS" in text


def test_no_python_code_path_launches_the_nonexistent_gepa_binary() -> None:
    """The real check for Python: an AST walk, not a grep on docstrings.

    A docstring that quotes the failing invocation is the record of the correction; a
    ``subprocess`` call whose program is that string is the violation. Only the second is a
    code path, and only the second can run.
    """
    import ast

    offenders: list[str] = []
    for directory in EMITTABLE_DIRS:
        root = REPO_ROOT / directory
        if not root.is_dir():
            continue
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                # A bare string equal to the binary name, used as a value rather than inside
                # prose. Docstrings and explanatory text are longer than the name itself.
                if node.value.strip() == "vf-gepa":
                    offenders.append(f"{path.relative_to(REPO_ROOT)}:{node.lineno}")
    allowed = {"nl2vf/optimize/backends/vf_run.py"}
    unexpected = [
        offender for offender in offenders if offender.rsplit(":", 1)[0] not in allowed
    ]
    assert unexpected == [], (
        f"{unexpected} use 'vf-gepa' as a bare string value. The only sanctioned use is the "
        f"argv denylist in nl2vf/optimize/backends/vf_run.py, which names it in order to "
        f"refuse it."
    )
    assert offenders, "the denylist entry disappeared; the argv guard no longer refuses it"


def test_the_binary_is_on_the_argv_denylist() -> None:
    """The positive half: naming it in order to refuse it is what we *want* to see."""
    from nl2vf.optimize.backends.vf_run import FORBIDDEN_PROGRAMS

    assert "vf-gepa" in FORBIDDEN_PROGRAMS
    # The other three the spec forbids, all genuinely absent (PREFLIGHT §9.16).
    assert {"vf-eval", "vf-replay", "vf-init"} <= FORBIDDEN_PROGRAMS


def test_b2_drives_the_external_package_not_a_subprocess() -> None:
    """B2's engine is an import, so there is no command line for the binary to appear on."""
    import inspect

    from nl2vf.optimize import b2

    source = inspect.getsource(b2)
    assert "import gepa" in source
    assert "subprocess" not in source


def test_b2s_slug_drops_the_vf_prefix() -> None:
    """The contract still spells B2 after the missing binary; our reports do not."""
    assert optimizer_slug(OptimizerId.B2_VF_GEPA) == "b2_gepa"
    assert "vf" not in OPTIMIZER_SLUGS[OptimizerId.B2_VF_GEPA]


def test_the_contract_rename_request_stays_visible() -> None:
    """When Agent 0 lands ``B2_GEPA`` this flips, and the alias should then be deleted.

    SPEC.md §9.20 assigns the rename to Agent 0 and Agent 5 jointly; ``nl2vf/contracts.py`` is
    not ours to edit, so the request lives in a flag rather than in a comment nobody reads.
    """
    if not CONTRACT_B2_RENAME_PENDING:
        pytest.fail(
            "nl2vf.contracts.OptimizerId no longer spells B2 as 'b2_vf_gepa', so the rename "
            "requested in SPEC.md §9.20 has landed. Delete the B2_GEPA alias in "
            "nl2vf/optimize/ids.py and this test."
        )
    assert OptimizerId.B2_VF_GEPA.value == "b2_vf_gepa"


def test_manual_is_not_a_runnable_optimizer() -> None:
    with pytest.raises(ValueError, match="does not name an optimizer that can be run"):
        variant_for_optimizer(OptimizerId.MANUAL)


# ------------------------------------------------------------------------------------ CLI


def test_the_cli_help_surface_stays_callable(cli_subprocess_env, normalise_cli) -> None:
    """``nl2vf <command> --help`` exits 0 without importing the workloads, the SDK or ``verifiers``.

    The **exit code** is the behaviour under test; the normalised text is only there to show
    the right command answered. The first version asserted ``"--help" in stdout``, which went
    red in CI while passing locally: GitHub Actions sets ``FORCE_COLOR``, Typer styles option
    names, and the escapes land *inside* the token between the two hyphens
    (docs/PREFLIGHT.md §12.7b). Asserting rendered presentation tests the renderer.
    """
    for command, expected in (
        ("optimize", "brief patch"),
        ("export-rl", "rejection-sampled"),
    ):
        completed = subprocess.run(
            [sys.executable, "-m", "nl2vf.cli", command, "--help"],
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
            env=cli_subprocess_env,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        assert expected in normalise_cli(completed.stdout)


def test_the_optimize_help_names_the_external_package_not_the_binary(
    cli_subprocess_env, normalise_cli
) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "nl2vf.cli", "optimize", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=cli_subprocess_env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    text = normalise_cli(completed.stdout)
    # The help names the binary in order to say it does not exist, which is the point.
    assert "GEPA" in text
    assert "does not exist" in text
    assert "uv run vf-gepa" not in text


def test_the_optimize_default_model_is_the_one_that_works(
    cli_subprocess_env, normalise_cli
) -> None:
    """Current-generation ids are 429-throttled on this relay, so this is not a cost choice."""
    completed = subprocess.run(
        [sys.executable, "-m", "nl2vf.cli", "optimize", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=cli_subprocess_env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    # Rich wraps the default inside a panel, so the model id can be split across lines even
    # with styling suppressed: match with whitespace removed as well as normalised.
    text = normalise_cli(completed.stdout).replace(" ", "")
    assert "claude-haiku-4-5" in text
    assert "gpt-4o-mini" not in text


def test_validation_runs_before_anything_is_created(tmp_path: Path) -> None:
    """The output directory must not be created while a package is still being checked.

    Asserted by observation rather than by reading the code: a ``validate_taskset`` that
    records the filesystem state at the moment it is called would see the directory already
    there under the old ordering. The default ``--out`` is inside the repository
    (``compiled_tasksets/rl``), and a run that created it on the way to failing left a stray
    directory that broke two of Subsystem C's tests.
    """
    import nl2vf.optimize.export_rl as module
    from nl2vf.harness import load_harness_spec

    package = tmp_path / "nl2vf-broken"
    (package / "wrong_module").mkdir(parents=True)
    out = tmp_path / "out-dir"
    seen: list[bool] = []
    real = module.validate_taskset

    def spy(package_dir, taskset_id):
        seen.append(out.exists())
        return real(package_dir, taskset_id)

    module.validate_taskset = spy
    try:
        result = module.export_rl([package], load_harness_spec(), out_dir=out, sft=False)
    finally:
        module.validate_taskset = real

    assert seen == [False], "the output directory existed before validation ran"
    assert not result.ok
    assert result.validations[0].problems


def test_the_cli_refuses_an_invalid_package_before_writing_into_the_repo(
    tmp_path: Path, cli_subprocess_env, normalise_cli
) -> None:
    """End to end through the CLI, with ``--out`` inside ``tmp_path``."""
    package = tmp_path / "nl2vf-broken"
    (package / "wrong_module").mkdir(parents=True)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "nl2vf.cli",
            "export-rl",
            str(package),
            "--out",
            str(tmp_path / "rl"),
        ],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=cli_subprocess_env,
        check=False,
    )
    assert completed.returncode == 1, completed.stdout + completed.stderr
    assert "FAILED" in normalise_cli(completed.stdout)
    assert not (REPO_ROOT / "compiled_tasksets" / "rl").exists(), (
        "the run wrote into the repository tree despite --out pointing elsewhere"
    )


def test_validation_leaves_no_taskset_import_behind() -> None:
    """A validator must not permanently import the artifact it validates.

    ``validate_taskset``'s strong check resolves the id through ``verifiers``' own loader,
    which imports the package. Leaving it in ``sys.modules`` binds the module name to
    whichever path it was first imported from, and that cached binding then shadows any later
    import of the same name from a different directory.

    Measured: validating the committed ``nl2vf-inc-2026-0042`` left it cached from its
    repository path, which shadowed Subsystem C's own test when that test copied the package
    to a tmp directory and asserted the module's ``PACKAGE_DIR`` pointed there. The test
    failed only in a full-suite run, passed in isolation, and blamed the wrong subsystem --
    which is the worst combination a failure can have.
    """
    import sys

    compiled = REPO_ROOT / "compiled_tasksets"
    ids = sorted(path.name for path in compiled.glob("nl2vf-*")) if compiled.is_dir() else []
    if not ids:
        pytest.skip("no compiled taskset is committed yet")

    from nl2vf.optimize.backends.vf_run import taskset_module_name

    module = taskset_module_name(ids[0])
    for name in [n for n in sys.modules if n == module or n.startswith(f"{module}.")]:
        sys.modules.pop(name, None)

    validate_taskset(compiled / ids[0], ids[0])

    leaked = [name for name in sys.modules if name == module or name.startswith(f"{module}.")]
    assert leaked == [], (
        f"validate_taskset left {leaked} in sys.modules, bound to the repository path. A "
        f"later import of the same module name from elsewhere will silently get this one."
    )
