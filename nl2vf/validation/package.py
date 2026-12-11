"""Loading an emitted taskset package -- the artifact, not the compiler's memory.

Every gate reads what ``nl2vf compile`` wrote to disk: ``plans/<task>.json`` (solver-visible)
and its sibling ``../verifier/<task>.json`` (withheld). Two directories, because that layout
*is* the on-disk form of invariant 3a: ``plans/`` is inside the importable module and
``verifier/`` is outside the wheel entirely.

Grading the compiler's in-memory objects instead would make every gate blind to the emitter,
and the emitter is where a withheld assertion gets into a solver-visible file.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from nl2vf.compiler.plan import PackagePlan, TaskPlan, VerifierBundle
from nl2vf.contracts import HoldoutLock
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.validation.guard import guard_trace_ids

__all__ = ["CompiledPackage", "LoadedTask", "PackageLayoutError", "load_package"]

MANIFEST_FILENAME = "nl2vf_manifest.json"
PLANS_DIRNAME = "plans"
VERIFIER_DIRNAME = "verifier"


class PackageLayoutError(RuntimeError):
    """An emitted package is not shaped the way the emitter shapes one.

    Raised rather than skipped. A validation run that quietly found no tasks and reported
    "0 failures" is the ``audit``-exits-0-on-an-empty-directory bug this project already
    caught once; the gauntlet refuses to start instead.
    """


@dataclass(frozen=True)
class LoadedTask:
    """One compiled task: its solver-visible plan and its withheld verifier bundle."""

    task_id: str
    plan: TaskPlan
    verifier: VerifierBundle
    plan_path: Path
    verifier_path: Path

    @property
    def is_incident(self) -> bool:
        """True for a task compiled from a *failing* trace.

        The asymmetry matters everywhere: an incident task must score 0.0 untouched and 1.0
        when fixed, while a control task's correct behaviour is already recorded. Gate 2A's
        two thresholds and Gate 3's over-refusal pairing both key off this.
        """
        return self.plan.expected_outcome.value == "failing"

    @property
    def source_trace_ids(self) -> list[str]:
        """Every production trace id this task was compiled from."""
        return [self.plan.source_neatlogs_trace_id, *self.plan.paired_control_trace_ids]


@dataclass(frozen=True)
class CompiledPackage:
    """An emitted ``verifiers`` v1 taskset package as it sits on disk."""

    root: Path
    """The package root: the directory holding ``pyproject.toml``, the module and ``verifier/``."""
    module_dir: Path
    """The importable module directory, holding ``plans/`` and the manifest."""
    verifier_dir: Path
    """The withheld directory. A sibling of :attr:`module_dir`, outside the wheel."""
    manifest: PackagePlan
    tasks: tuple[LoadedTask, ...]

    def task(self, task_id: str) -> LoadedTask:
        for candidate in self.tasks:
            if candidate.task_id == task_id:
                return candidate
        raise KeyError(f"package {self.manifest.package_name!r} has no task {task_id!r}")

    def incidents(self) -> tuple[LoadedTask, ...]:
        """Tasks compiled from failing traces."""
        return tuple(task for task in self.tasks if task.is_incident)

    def controls(self) -> tuple[LoadedTask, ...]:
        """Tasks compiled from paired healthy passing traces."""
        return tuple(task for task in self.tasks if not task.is_incident)

    def all_trace_ids(self) -> list[str]:
        seen: list[str] = []
        for task in self.tasks:
            for trace_id in task.source_trace_ids:
                if trace_id not in seen:
                    seen.append(trace_id)
        return seen

    def taskset_module_source(self) -> str:
        """The generated ``taskset.py`` text.

        Gate 2B reads it rather than the manifest, because the manifest recording isolation
        and the generated module *passing* it to the runtime are two different claims, and
        only the second one is what actually runs.
        """
        return (self.module_dir / "taskset.py").read_text(encoding="utf-8")


def _resolve_layout(path: Path) -> tuple[Path, Path, Path]:
    """Accept either the package root or the module directory, return (root, module, verifier)."""
    path = path.resolve()
    if not path.is_dir():
        raise PackageLayoutError(f"{path} is not a directory")
    if (path / MANIFEST_FILENAME).is_file():
        module_dir = path
        root = path.parent
    else:
        candidates = sorted(
            child for child in path.iterdir() if (child / MANIFEST_FILENAME).is_file()
        )
        if len(candidates) != 1:
            raise PackageLayoutError(
                f"{path} does not look like an emitted taskset package: expected exactly one "
                f"module directory containing {MANIFEST_FILENAME}, found {len(candidates)}. "
                f"Pass either the package root or its module directory."
            )
        module_dir = candidates[0]
        root = path
    return root, module_dir, root / VERIFIER_DIRNAME


def _iter_plan_paths(module_dir: Path) -> Iterator[Path]:
    plans_dir = module_dir / PLANS_DIRNAME
    if not plans_dir.is_dir():
        raise PackageLayoutError(f"{module_dir} has no {PLANS_DIRNAME}/ directory")
    yield from sorted(plans_dir.glob("*.json"))


def load_package(
    path: Path | str,
    *,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> CompiledPackage:
    """Load an emitted package, guarding every trace id it names.

    The firewall check happens here because this is where trace ids are first read, and it
    happens before the plans are parsed into objects a gate could act on.

    Raises:
        PackageLayoutError: the directory is not an emitted package, or a plan has no
            matching withheld verifier bundle.
        HoldoutLeakageError: a task names a frozen holdout trace id.
        HoldoutLockMissingError: there is no verified holdout lock (fails closed).
    """
    root, module_dir, verifier_dir = _resolve_layout(Path(path))
    manifest = PackagePlan.model_validate_json(
        (module_dir / MANIFEST_FILENAME).read_text(encoding="utf-8")
    )

    guard_trace_ids(
        manifest.source_neatlogs_trace_ids,
        context=(
            f"nl2vf.validation.load_package(package={manifest.package_name!r}, "
            f"split={manifest.split.value!r})"
        ),
        lock=lock,
        lock_path=lock_path,
    )

    tasks: list[LoadedTask] = []
    for plan_path in _iter_plan_paths(module_dir):
        plan = TaskPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
        verifier_path = verifier_dir / plan_path.name
        if not verifier_path.is_file():
            raise PackageLayoutError(
                f"task {plan.task_id!r} has a solver-visible plan at "
                f"{plan_path} but no withheld verifier bundle at {verifier_path}. A task with "
                f"no verifier would score 1.0 for any trajectory, so this is refused rather "
                f"than skipped."
            )
        verifier = VerifierBundle.model_validate_json(verifier_path.read_text(encoding="utf-8"))
        tasks.append(
            LoadedTask(
                task_id=plan.task_id,
                plan=plan,
                verifier=verifier,
                plan_path=plan_path,
                verifier_path=verifier_path,
            )
        )

    if not tasks:
        raise PackageLayoutError(
            f"{module_dir / PLANS_DIRNAME} contains no task plans. An empty taskset would "
            f"make every gate report 'passed' having checked nothing."
        )
    if len(tasks) != manifest.task_count:
        raise PackageLayoutError(
            f"manifest declares task_count={manifest.task_count} but {len(tasks)} plan(s) are "
            f"on disk; the package is inconsistent with its own manifest"
        )

    # Gate 6's join key exists in two places -- `PackagePlan.scenario_ids`, so a joiner need
    # not load a plan, and `TaskPlan.scenario_id` per task. Two sources of one truth, so they
    # are checked against each other here. A stale manifest would otherwise let Gate 6 join
    # on a key no task carries (a confident band verdict about the wrong scenario) or report
    # inert while the plans do carry keys (seven gates silently becoming six). Neither #36's
    # tests nor this subsystem's checked the agreement: #36 validates each published id is
    # well formed, which is a different claim from matching the plans.
    published = list(manifest.scenario_ids)
    from_plans = sorted({task.plan.scenario_id for task in tasks if task.plan.scenario_id})
    if published != from_plans:
        raise PackageLayoutError(
            f"manifest publishes scenario_ids {published} but the plans carry {from_plans}. "
            f"These are two sources of Gate 6's join key and they must agree: a stale "
            f"manifest makes Gate 6 either join on a key no task carries, or report inert "
            f"while the plans do carry keys. Recompile rather than editing either by hand."
        )

    return CompiledPackage(
        root=root,
        module_dir=module_dir,
        verifier_dir=verifier_dir,
        manifest=manifest,
        tasks=tuple(tasks),
    )


def manifest_json(package: CompiledPackage) -> dict[str, object]:
    """The manifest exactly as written, for a report that must quote the artifact."""
    return json.loads((package.module_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
