"""``nl2vf export-rl`` -- RL readiness, against what is actually checkable.

SPEC.md §5 Subsystem F.5 asks to "validate every compiled taskset against ``prime-rl``'s
``TrainClient`` / eval contract, emit a drop-in ``rl.toml``, export rejection-sampled SFT/DPO
trajectories from passing ``vf-run`` rollouts, and package for Prime Intellect's Environment
Hub". Two of those four need correcting before they can be implemented honestly:

* **``TrainClient`` belongs to ``verifiers``, not ``prime-rl``** -- it is defined at
  ``verifiers/v1/clients/train.py:382``; ``prime-rl`` merely imports ``TrainClientConfig``
  from ``verifiers`` and selects it over ``EvalClientConfig`` when a renderer is configured
  (SPEC.md §9.13, PREFLIGHT §9.8). Import it as
  ``from verifiers.v1.clients import TrainClient``.
* **There is no taskset-level "``TrainClient`` contract" to validate against.** No discrete
  artifact exists behind that sentence. The actionable equivalent, which is what
  :func:`validate_taskset` implements: confirm the taskset *resolves and loads* under
  ``env.taskset.id``, and that the package obeys the loader's rules.

So "validation" here means the three things the loader actually enforces, each of which is a
real way an emitted package fails to load (SPEC.md §9.5):

1. The id normalizes to the module that exists -- ``nl2vf-inc-0001`` -> ``nl2vf_inc_0001``.
2. The module defines ``__all__`` (loading fails with "taskset module 'X' defines no
   ``__all__``" otherwise).
3. ``__all__`` exports **exactly one** ``Taskset`` subclass -- zero raises ``TypeError``, two
   or more raise ``ValueError``.

Checks 1-3 are **static**: they read the emitted package's source and need neither
``verifiers`` nor an import, so they run in CI. When the optional extra *is* installed,
:func:`validate_taskset` additionally resolves the id through ``verifiers``' own loader, which
is the only check that can confirm the real thing.

**Environment Hub packaging is [unverified] and stays that way.** Zero documentation in either
repository, the ``prime`` CLI is not installed and is not a dependency of either, and there is
no ``PRIME_API_KEY`` (SPEC.md §9.13, PREFLIGHT §5, §10.5). So :func:`package_for_hub` writes
the package and the exact command to run later, and **never attempts an upload**. A function
that posted to an undocumented endpoint on a credential we do not have would be guessing, and
the guess would be invisible until it failed in front of someone.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from nl2vf.contracts import HarnessSpec
from nl2vf.optimize.backends.base import Rollout
from nl2vf.optimize.backends.vf_run import (
    NL2VF_HARNESS_ID,
    SUBPROCESS_RUNTIME,
    taskset_module_name,
)

__all__ = [
    "HUB_UPLOAD_COMMAND",
    "ExportResult",
    "TasksetValidation",
    "export_dpo_pairs",
    "export_rl",
    "export_sft_records",
    "package_for_hub",
    "render_rl_toml",
    "validate_taskset",
]

HUB_UPLOAD_COMMAND = "prime env push {package_dir}"
"""The *presumed* Hub upload command, recorded as a string and never executed.

**[unverified].** Neither ``verifiers`` nor ``prime-rl`` documents Hub packaging, and the
``prime`` CLI is not installed and is not a dependency of either; both repos only link to the
web dashboard. This constant exists so the runnable-later path has one obvious place to be
corrected, not because the command is known to be right.
"""


@dataclass(frozen=True, slots=True)
class TasksetValidation:
    """The result of checking one emitted taskset package against the loader's rules."""

    package_dir: Path
    taskset_id: str
    module_name: str
    module_path: Path | None
    declares_all: bool
    exported_taskset_classes: tuple[str, ...]
    resolved_by_verifiers: bool | None
    """``None`` when the optional ``verifiers`` extra is not installed: unknown, not false."""

    problems: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_payload(self) -> dict[str, object]:
        return {
            "package_dir": str(self.package_dir),
            "taskset_id": self.taskset_id,
            "module_name": self.module_name,
            "declares_all": self.declares_all,
            "exported_taskset_classes": list(self.exported_taskset_classes),
            "resolved_by_verifiers": self.resolved_by_verifiers,
            "problems": list(self.problems),
            "ok": self.ok,
        }


def _exported_names(tree: ast.Module) -> tuple[bool, tuple[str, ...]]:
    """Read ``__all__`` statically from a module's AST."""
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "__all__":
                if isinstance(node.value, ast.List | ast.Tuple):
                    names = tuple(
                        element.value
                        for element in node.value.elts
                        if isinstance(element, ast.Constant) and isinstance(element.value, str)
                    )
                    return True, names
                return True, ()
    return False, ()


def _taskset_subclasses(tree: ast.Module, exported: Sequence[str]) -> tuple[str, ...]:
    """Class names in ``exported`` that look like ``Taskset`` subclasses.

    Statically, by base-class *name*: a class whose bases mention ``Taskset`` counts. That is
    weaker than importing and checking ``issubclass``, and deliberately so -- it is the half
    of the check that works with no ``verifiers`` installed and no module import, and
    :attr:`TasksetValidation.resolved_by_verifiers` records whether the strong check also ran.
    """
    found: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name not in set(exported):
            continue
        if any(_base_name(base).endswith("Taskset") for base in node.bases):
            found.append(node.name)
    return tuple(found)


def _base_name(base: ast.expr) -> str:
    """The name of a base class, unwrapping a generic subscript.

    ``vf.Taskset[MyTask, MyConfig]`` is an ``ast.Subscript`` over an ``ast.Attribute``, and
    the generic form is the normal one -- the verified template in PREFLIGHT §4.4 uses it. A
    version of this that only handled bare names reported that template as exporting zero
    Tasksets while ``verifiers``' own loader resolved it fine.
    """
    if isinstance(base, ast.Subscript):
        return _base_name(base.value)
    if isinstance(base, ast.Attribute):
        return base.attr
    if isinstance(base, ast.Name):
        return base.id
    return ""


def _resolve_through_verifiers(taskset_id: str, problems: list[str]) -> bool | None:
    """Resolve ``taskset_id`` through ``verifiers``' own loader, leaving no import behind.

    The strong half of the check: only the loader can confirm the loader. But resolving
    *imports the taskset package*, and leaving it in ``sys.modules`` is a side effect nobody
    asked a validator for -- and a consequential one. Measured: validating the committed
    ``nl2vf-inc-2026-0042`` left it cached from its repository path, which then shadowed
    Subsystem C's own test when that test copied the package to a tmp directory and asserted
    the module's ``PACKAGE_DIR`` pointed there. The test failed only in a full-suite run,
    passed in isolation, and blamed the wrong subsystem.

    So the newly-imported modules are removed afterwards. The resolved class is deliberately
    discarded rather than returned: a caller holding it would be holding exactly the stale
    binding this function exists to avoid.

    Returns ``True`` (resolved), ``False`` (the loader refused -- appended to ``problems``),
    or ``None`` (the optional extra is absent, so unknown rather than false).
    """
    if importlib.util.find_spec("verifiers") is None:
        return None

    module_name = taskset_module_name(taskset_id)
    before = set(sys.modules)
    try:
        from verifiers.v1.utils.loaders import (  # type: ignore[import-not-found]
            taskset_class,
        )

        taskset_class(taskset_id)
        return True
    except ImportError:
        return None
    except Exception as exc:  # noqa: BLE001 - the loader's own refusal is the result
        problems.append(f"verifiers' own loader refused {taskset_id!r}: {exc}")
        return False
    finally:
        for name in sorted(set(sys.modules) - before):
            # Only the taskset's own tree. Anything else newly imported (a verifiers
            # submodule, say) is a legitimate, shared import and must stay.
            if name == module_name or name.startswith(f"{module_name}."):
                sys.modules.pop(name, None)


def validate_taskset(package_dir: Path | str, taskset_id: str) -> TasksetValidation:
    """Check an emitted taskset package against the three rules the loader enforces.

    Args:
        package_dir: the emitted package root (flat layout: ``<name>/<module>/taskset.py``).
        taskset_id: the id the ``rl.toml`` will carry, e.g. ``nl2vf-inc-0001``.

    Returns:
        A :class:`TasksetValidation`. Problems are collected rather than raised on the first
        one, because an emitter wants the whole list in a single pass.
    """
    root = Path(package_dir)
    module_name = taskset_module_name(taskset_id)
    problems: list[str] = []

    module_dir = root / module_name
    module_path: Path | None = None
    # The loader imports the *module* the id normalizes to, so for the flat package layout
    # that is the package's `__init__.py` -- which is where `__all__` lives by convention
    # (PREFLIGHT §4.3), with the class itself defined in a sibling `taskset.py`. Checking
    # `taskset.py` first reported the verified-working template as invalid, so the order
    # matters and is pinned by a test.
    for candidate in (
        module_dir / "__init__.py",
        root / f"{module_name}.py",
        module_dir / "taskset.py",
    ):
        if candidate.is_file():
            module_path = candidate
            break
    if module_path is None:
        problems.append(
            f"no module for taskset id {taskset_id!r} at {module_dir}: the loader normalizes "
            f"the id to module {module_name!r} (id.rsplit('/')[-1].split('@')[0], '-'->'_', "
            f"lowercased) and imports verifiers.v1.tasksets.<module> then bare <module>, so "
            f"the package must provide exactly that name (SPEC.md §9.5)"
        )
        return TasksetValidation(
            package_dir=root,
            taskset_id=taskset_id,
            module_name=module_name,
            module_path=None,
            declares_all=False,
            exported_taskset_classes=(),
            resolved_by_verifiers=None,
            problems=tuple(problems),
        )

    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    declares_all, exported = _exported_names(tree)
    if not declares_all:
        problems.append(
            f"{module_path} defines no __all__; loading fails with \"taskset module "
            f"'{module_name}' defines no `__all__`\""
        )

    # An exported name is usually *imported* into `__init__.py` from a sibling module rather
    # than defined there, so the class definitions are looked for across the package. Without
    # this, every package following the documented convention reads as exporting zero
    # Tasksets.
    classes = _taskset_subclasses(tree, exported)
    if not classes and exported:
        for sibling in sorted(module_dir.glob("*.py")):
            if sibling == module_path:
                continue
            sibling_tree = ast.parse(
                sibling.read_text(encoding="utf-8"), filename=str(sibling)
            )
            classes = _taskset_subclasses(sibling_tree, exported)
            if classes:
                break
    if len(classes) == 0:
        problems.append(
            f"{module_path} exports no Taskset subclass via __all__; the loader raises "
            f"TypeError (SPEC.md §9.5). Exported names: {list(exported)}"
        )
    elif len(classes) > 1:
        problems.append(
            f"{module_path} exports {len(classes)} Taskset subclasses via __all__ "
            f"({list(classes)}); exactly one is required and the loader raises ValueError"
        )

    resolved = _resolve_through_verifiers(taskset_id, problems)

    return TasksetValidation(
        package_dir=root,
        taskset_id=taskset_id,
        module_name=module_name,
        module_path=module_path,
        declares_all=declares_all,
        exported_taskset_classes=classes,
        resolved_by_verifiers=resolved,
        problems=tuple(problems),
    )


def render_rl_toml(
    taskset_ids: Sequence[str],
    *,
    model: str = "PrimeIntellect/Qwen3-0.6B",
    harness_id: str = NL2VF_HARNESS_ID,
    max_steps: int = 20,
    seq_len: int = 2048,
    batch_size: int = 128,
    group_size: int = 16,
    eval_interval: int = 5,
    eval_limit: int = 256,
    renderer: str = "prime-qwen3",
    learning_rate: float = 3e-6,
) -> str:
    """Render a drop-in ``rl.toml`` for ``prime-rl``.

    Built from the verified working template in PREFLIGHT §5
    (``prime-rl/dev/examples/reverse-text/rl.toml``), with the per-source keys that matter:
    ``env.taskset.id``, ``env.agent.harness.id`` and -- the load-bearing one --
    ``env.agent.runtime.type = "subprocess"``. The default everywhere is the Prime cloud
    runtime, so an ``rl.toml`` that omitted it would need a credential this project does not
    have (SPEC.md §9.4, §9.13).

    The harness id defaults to ``nl2vf-harness``, not ``bash``: ``bash`` prepends its own
    framing ahead of the task prompt, which breaks invariant 1's byte-identity, so an
    ``rl.toml`` naming it would train against a harness that is not the production one.

    Raises:
        ValueError: if ``taskset_ids`` is empty.
    """
    if not taskset_ids:
        raise ValueError("render_rl_toml() needs at least one taskset id")

    lines = [
        "# Generated by `nl2vf export-rl`. See docs/PREFLIGHT.md §5 for the verified template.",
        "#",
        "# `env.agent.runtime.type` is REQUIRED on every source: every runtime in `verifiers`",
        "# defaults to the Prime cloud runtime, which needs a PRIME_API_KEY this project does",
        "# not have (SPEC.md §9.4). Removing it does not fall back to local execution -- it",
        "# hard-exits with `not authenticated with prime`.",
        "#",
        f"# `env.agent.harness.id` is `{NL2VF_HARNESS_ID}`, not `bash`: the built-in `bash`",
        "# harness prepends its own framing ahead of the task prompt, which breaks SPEC.md §3",
        "# invariant 1's byte-identity between the production and evaluated harness.",
        'mode = "rl"',
        f"max_steps = {int(max_steps)}",
        f"seq_len = {int(seq_len)}",
        "",
        "[model]",
        f'name = "{model}"',
        "",
        "[orchestrator]",
        f"batch_size = {int(batch_size)}",
        "",
        "[orchestrator.train]",
        f"group_size = {int(group_size)}",
        "",
    ]
    for taskset_id in taskset_ids:
        lines += [
            "[[orchestrator.train.source]]",
            f'name = "{taskset_id}"',
            f'env.taskset.id = "{taskset_id}"',
            f'env.agent.harness.id = "{harness_id}"',
            f'env.agent.runtime.type = "{SUBPROCESS_RUNTIME}"',
            "",
        ]
    lines += ["[orchestrator.eval]", f"interval = {int(eval_interval)}", ""]
    for taskset_id in taskset_ids:
        lines += [
            "[[orchestrator.eval.source]]",
            f'name = "{taskset_id}-eval"',
            f"select.limit = {int(eval_limit)}",
            f'env.taskset.id = "{taskset_id}"',
            f'env.agent.harness.id = "{harness_id}"',
            f'env.agent.runtime.type = "{SUBPROCESS_RUNTIME}"',
            "",
        ]
    lines += [
        "[trainer.optim]",
        f"lr = {learning_rate}",
        "",
        "[ckpt]",
        "[inference]",
        "",
        "[orchestrator.renderer]",
        f'name = "{renderer}"',
        "",
    ]
    return "\n".join(lines)


def export_sft_records(
    rollouts: Sequence[Rollout], spec: HarnessSpec, *, min_reward: float = 1.0
) -> tuple[dict[str, object], ...]:
    """Rejection-sample SFT records from passing rollouts.

    Rejection sampling means exactly one thing here: a rollout is kept only if it **passed**
    and scored at least ``min_reward``, which defaults to a full ``1.0``. Training on
    partially-credited trajectories is how a reward-hacking pattern gets distilled into
    weights, so the threshold is strict by default and lowering it is an explicit act.

    The system prompt comes from the harness artifact, so an SFT corpus exported after an
    optimizer run carries that optimizer's prompt and not a stale one -- which is the same
    invariant-1 property, one step downstream.
    """
    records: list[dict[str, object]] = []
    for rollout in rollouts:
        if not rollout.passed or rollout.reward < min_reward:
            continue
        records.append(
            {
                "task_id": rollout.task.task_id,
                "harness_version": rollout.harness_version,
                "messages": [
                    {"role": "system", "content": spec.system_prompt},
                    {
                        "role": "assistant",
                        "content": rollout.trajectory.final_response or "",
                        "tool_calls": [dict(step) for step in rollout.trajectory.steps],
                    },
                ],
                "reward": rollout.reward,
                "source_neatlogs_trace_ids": list(rollout.task.source_trace_ids),
            }
        )
    return tuple(records)


def export_dpo_pairs(
    rollouts: Sequence[Rollout], *, min_chosen_reward: float = 1.0
) -> tuple[dict[str, object], ...]:
    """Build DPO preference pairs from same-task passing/failing rollouts.

    A pair needs both halves on the **same task**, because a preference between trajectories
    from different tasks is not a preference -- it is a comparison of task difficulty wearing
    a preference label, and it would teach the model that one scenario's style beats another's.
    """
    by_task: dict[str, list[Rollout]] = {}
    for rollout in rollouts:
        by_task.setdefault(rollout.task.task_id, []).append(rollout)

    pairs: list[dict[str, object]] = []
    for task_id, group in sorted(by_task.items()):
        chosen = [r for r in group if r.passed and r.reward >= min_chosen_reward]
        rejected = [r for r in group if not r.passed]
        if not chosen or not rejected:
            continue
        best = max(chosen, key=lambda r: r.reward)
        worst = min(rejected, key=lambda r: r.reward)
        pairs.append(
            {
                "task_id": task_id,
                "chosen": {
                    "final_response": best.trajectory.final_response,
                    "steps": [dict(step) for step in best.trajectory.steps],
                    "reward": best.reward,
                },
                "rejected": {
                    "final_response": worst.trajectory.final_response,
                    "steps": [dict(step) for step in worst.trajectory.steps],
                    "reward": worst.reward,
                },
            }
        )
    return tuple(pairs)


def package_for_hub(package_dir: Path | str, out_dir: Path | str, taskset_id: str) -> Path:
    """Write a Hub-ready directory plus the command to upload it later. Never uploads.

    Writes ``hub_manifest.json`` recording the taskset id, the package path, the upload
    command and -- explicitly -- that the requirements are unverified and no credential
    exists. The honest artifact of an undocumented deliverable is a runnable-later recipe with
    its own uncertainty written down, not a plausible-looking upload call.
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest = {
        "taskset_id": taskset_id,
        "package_dir": str(Path(package_dir)),
        "upload_command": HUB_UPLOAD_COMMAND.format(package_dir=Path(package_dir)),
        "status": "not uploaded",
        "blockers": [
            "Environment Hub packaging requirements are UNVERIFIED: zero documentation in "
            "either `verifiers` or `prime-rl`; both only link to the web dashboard "
            "(SPEC.md §9.13, PREFLIGHT §5).",
            "The `prime` CLI is not installed and is not a dependency of either repository.",
            "No PRIME_API_KEY is configured (PREFLIGHT §10.5).",
        ],
        "upload_command_is_verified": False,
    }
    path = target / "hub_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


@dataclass(slots=True)
class ExportResult:
    """What one ``nl2vf export-rl`` run produced."""

    out_dir: Path
    rl_toml: Path
    validations: tuple[TasksetValidation, ...]
    sft_path: Path | None = None
    dpo_path: Path | None = None
    hub_manifest: Path | None = None
    sft_records: int = 0
    dpo_pairs: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(validation.ok for validation in self.validations)

    def summary(self) -> str:
        failed = [v.taskset_id for v in self.validations if not v.ok]
        head = (
            f"export-rl: {len(self.validations)} taskset(s), "
            f"{len(self.validations) - len(failed)} valid"
        )
        if failed:
            head += f", FAILED {failed}"
        return (
            f"{head}; rl.toml={self.rl_toml.name}, sft={self.sft_records}, "
            f"dpo={self.dpo_pairs}"
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "out_dir": str(self.out_dir),
            "rl_toml": str(self.rl_toml),
            "validations": [validation.as_payload() for validation in self.validations],
            "sft_records": self.sft_records,
            "dpo_pairs": self.dpo_pairs,
            "hub_manifest": str(self.hub_manifest) if self.hub_manifest else None,
            "notes": list(self.notes),
        }


def export_rl(
    packages: Sequence[Path | str],
    spec: HarnessSpec,
    *,
    out_dir: Path | str,
    rollouts: Sequence[Rollout] = (),
    sft: bool = True,
    dpo: bool = False,
    package_hub: bool = False,
    model: str = "PrimeIntellect/Qwen3-0.6B",
) -> ExportResult:
    """Validate the compiled tasksets, emit ``rl.toml``, and export rejection-sampled data.

    Args:
        packages: emitted taskset package roots. The taskset id is the directory name.
        spec: the harness artifact whose system prompt the SFT records carry.
        out_dir: destination for ``rl.toml`` and the exported trajectories.
        rollouts: passing ``vf-run`` rollouts to rejection-sample from. Empty is fine and
            yields zero records rather than an error -- "no passing rollouts yet" is a
            legitimate state for a project whose compiled tasksets are still landing.
        sft: export SFT records.
        dpo: export DPO preference pairs.
        package_hub: write the Hub manifest. Never uploads.
        model: the ``[model] name`` written into ``rl.toml``.

    Returns:
        An :class:`ExportResult`. Validation failures are reported, not raised: a run over
        several packages should tell you about all of them.
    """
    # Validate BEFORE creating anything. An export that is going to be refused should leave no
    # directory behind: the default ``--out`` is inside the repository
    # (``compiled_tasksets/rl``), and a run that created it on the way to failing left a stray
    # directory that broke two of Subsystem C's tests -- the same principle as the staged
    # harness writeback, one subsystem over.
    validations = tuple(
        validate_taskset(package, Path(package).name) for package in packages
    )
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    taskset_ids = [validation.taskset_id for validation in validations]
    notes: list[str] = []
    if any(validation.resolved_by_verifiers is None for validation in validations):
        notes.append(
            "the optional `verifiers` extra is not installed, so taskset ids were checked "
            "statically against the loader's documented rules but not resolved through the "
            "loader itself; `resolved_by_verifiers` is null, which means unknown, not false"
        )

    rl_toml = target / "rl.toml"
    rl_toml.write_text(
        render_rl_toml(taskset_ids or ["nl2vf-unknown"], model=model), encoding="utf-8"
    )

    sft_path: Path | None = None
    sft_records: tuple[dict[str, object], ...] = ()
    if sft:
        sft_records = export_sft_records(rollouts, spec)
        sft_path = target / "sft.jsonl"
        sft_path.write_text(
            "".join(json.dumps(record) + "\n" for record in sft_records), encoding="utf-8"
        )
        if rollouts and not sft_records:
            notes.append(
                f"{len(rollouts)} rollout(s) were offered and none met the rejection-sampling "
                f"threshold (passed and reward >= 1.0), so sft.jsonl is empty. That is the "
                f"honest result, not a bug: training on partially-credited trajectories is how "
                f"a reward-hacking pattern reaches the weights"
            )

    dpo_path: Path | None = None
    dpo_pairs: tuple[dict[str, object], ...] = ()
    if dpo:
        dpo_pairs = export_dpo_pairs(rollouts)
        dpo_path = target / "dpo.jsonl"
        dpo_path.write_text(
            "".join(json.dumps(pair) + "\n" for pair in dpo_pairs), encoding="utf-8"
        )

    hub_manifest: Path | None = None
    if package_hub:
        hub_manifest = package_for_hub(
            packages[0] if packages else target,
            target / "hub",
            taskset_ids[0] if taskset_ids else "nl2vf-unknown",
        )
        notes.append(
            "Hub packaging wrote a manifest and the presumed upload command; nothing was "
            "uploaded. The requirements are [unverified] and there is no PRIME_API_KEY"
        )

    return ExportResult(
        out_dir=target,
        rl_toml=rl_toml,
        validations=validations,
        sft_path=sft_path,
        dpo_path=dpo_path,
        hub_manifest=hub_manifest,
        sft_records=len(sft_records),
        dpo_pairs=len(dpo_pairs),
        notes=notes,
    )
