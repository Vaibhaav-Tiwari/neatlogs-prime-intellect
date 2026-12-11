"""Emission: compiled task plans become an installable ``verifiers`` v1 package.

The layout and conventions here are not from ``verifiers``' docs -- they are from the
template PREFLIGHT §4 wrote from scratch, installed and ran ``vf-validate`` against, plus the
taskset-id resolution rules read out of ``utils/loaders.py``:

* **Flat layout**, ``<package>/<module>/``, not ``src/``. The docs show ``src/``; every
  environment that actually ships in the ``verifiers`` repository is flat, so flat is what
  the repository is built and tested with.
* **The module must define ``__all__``**, or loading fails with *"taskset module 'X' defines
  no ``__all__``"*, and ``__all__`` must export **exactly one** ``Taskset`` subclass -- zero
  raises ``TypeError``, two or more raise ``ValueError``.
* **The taskset id determines the module name.** The id is normalized
  ``name = id.rsplit("/", 1)[-1].split("@", 1)[0]`` and then
  ``module = name.replace("-", "_").lower()``, so a taskset id of ``nl2vf-inc-0001`` must
  live in the importable module ``nl2vf_inc_0001``. :func:`module_name_for` is the one place
  that rule is implemented.

What lands on disk, and why it is split that way::

    <package-name>/
      pyproject.toml                  hatchling, flat wheel target
      README.md                       what this is, how to run it, what is degraded
      <module_name>/                  <-- THE WHEEL. Everything the solver may see.
        __init__.py                   re-exports exactly one Taskset subclass
        taskset.py                    a named subclass + PACKAGE_DIR + compiled profile
        nl2vf_manifest.json           provenance, trace receipts, degradations, digests
        plans/<task_id>.json          SOLVER-VISIBLE: world seed, tool surface, faults
      verifier/                       <-- NOT in the wheel. Grader-side only.
        <task_id>.json                WITHHELD: Layer 1/2/3, gold trajectory
        private_tests.py              byte-identical copy of nl2vf/rewards/withheld.py

``verifier/`` is deliberately a **sibling** of the module directory rather than a child, and
``[tool.hatch.build.targets.wheel] packages = ["<module>"]`` therefore excludes it. That is
not tidiness. An independent audit of the rootless sandbox that provides Tier 4 found it
isolates the *network* only: the host filesystem is readable and writable from inside it, and
``ScoringConfig(mode="isolated")`` is unavailable, so there is no sandbox boundary between
solver and grader. If the withheld assertions lived inside the installed module, any
shell-capable solver could find them with ``import <module>; print(<module>.__file__)`` --
a stable, published path. Outside the wheel they are at least not carried along by
installation, and
:attr:`~nl2vf.compiler.runtime_support.NL2VFTasksetConfig.verifier_dir` /
``$NL2VF_VERIFIER_DIR`` let an operator put them somewhere the solver genuinely cannot reach.

None of that is a boundary, and the compiler does not pretend otherwise: when the solver's
tool surface or harness could reach the filesystem, every rollout carries
``nl2vf/degraded/layer2_ground_truth_reachable = 1.0`` and the package manifest says so. A
Gate 2B pass a solver could have read its way to looks like evidence and is not.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.compiler.engine import engine_digest
from nl2vf.compiler.guard import guard_trace_ids
from nl2vf.compiler.plan import (
    PLAN_FORMAT_VERSION,
    DegradationRecord,
    GradingProfile,
    PackagePlan,
    TaskPlan,
)
from nl2vf.contracts import ARTIFACT_ROOT, SCHEMA_VERSION, HoldoutLock, TaskSpec
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH

__all__ = [
    "ALWAYS_DEGRADATIONS",
    "ARTIFACT_PATHS_BY_PROFILE",
    "DEFAULT_PACKAGE_ROOT",
    "GROUND_TRUTH_REACHABLE",
    "SHARED_WORKSPACE_DEGRADATIONS",
    "emit_package",
    "package_degradations",
    "module_name_for",
    "package_name_for",
    "taskset_class_name_for",
    "unpinned_response_surfaces",
    "verifiers_commit",
]

DEFAULT_PACKAGE_ROOT = Path("compiled_tasksets")
"""Where emitted packages go, per the §4 repository layout."""

PINNED_VERIFIERS_COMMIT = "613f98a0281d89d0538d2f6134cf004cd9c507a3"
"""The ``verifiers`` commit PREFLIGHT §1 pins, recorded in every emitted manifest."""

ARTIFACT_PATHS_BY_PROFILE = {
    GradingProfile.ISOLATED_CONTAINER: (f"{ARTIFACT_ROOT}/nl2vf",),
    GradingProfile.SHARED_WORKSPACE: (),
}
"""Graded artifact paths per grading profile, derived from the contract constant.

Previously this module carried an ``ARTIFACT_PATH_CONTRACT_BLOCKER`` note, because
``nl2vf.contracts.ARTIFACT_ROOT`` hardcoded ``/workspace/artifacts`` while SPEC.md §9.2 had
corrected invariant 5 to ``vf.ARTIFACTS_DIR``. ``TaskSpec`` validated against the wrong
root, so the real path raised and the field had to be left empty. PR #8 derives
``ARTIFACT_ROOT`` from ``vf.ARTIFACTS_DIR``, so the blocker is gone and the paths are
recorded for real.

``SHARED_WORKSPACE`` is **legitimately empty**, and that is a statement about the profile
rather than about the contract: the grader shares the solver's filesystem, so there is
nothing to collect, and ``/logs`` is not creatable on a subprocess host anyway. An empty
list here means "this profile collects nothing", not "we could not say".
"""

ALWAYS_DEGRADATIONS: tuple[DegradationRecord, ...] = (
    DegradationRecord(
        property_name="retry_cannot_recover_a_recorded_failure",
        tier_or_layer="Tier 1 / invariant 1 surface 4",
        reason=(
            "The declared retry_policy IS carried and enforced -- a retryable failure makes "
            "max_attempts attempts on the declared (recorded, not slept) backoff schedule, "
            "and mutating the policy changes that count. What it cannot do is turn a "
            "model-visible failure into a success, because the Tier 1 fault frontier is "
            "indexed by model-visible call and the corpus records nothing else: a Neatlogs "
            "trace has one span per tool call the agent made, so it cannot say how many "
            "upstream attempts happened inside one of them. Advancing the frontier per retry "
            "attempt instead would make attempt 2 succeed inside the same call, which would "
            "delete the recorded 429 from the model's view and leave the compiled task with "
            "no failure to recover from -- Layer 1's detection parity on the rate-limit would "
            "go quiet and the incident would stop being replayed at all. The faithful reading "
            "is also the evidence-supported one: the recorded trace shows the agent SEEING "
            "that 429 under production's own retry policy, so in that episode the retries "
            "exhausted."
        ),
        evidence=(
            "nl2vf/compiler/guardrails.py module docstring; the incident trace's single "
            "erroring get_order span (nl2vf/compiler/fixtures/incident_INC-2026-0042.json); "
            "tests/test_invariant1_enforced.py::"
            "test_the_fault_still_reaches_the_model_so_the_incident_survives"
        ),
        restored_by=(
            "a corpus that records per-attempt upstream retries (Neatlogs RETRY-kind spans, "
            "or retry_attempts on the tool span); then the frontier could be indexed by "
            "attempt and a retried call could genuinely recover inside one model turn"
        ),
    ),
)
"""Degradations that hold under every grading profile.

Separate from the profile-specific lists because these are not about isolation: they are
limits the *evidence* imposes, not limits the runtime imposes, and conflating the two would
make a corpus limitation look like something a better sandbox could fix.
"""

SHARED_WORKSPACE_DEGRADATIONS: tuple[DegradationRecord, ...] = (
    DegradationRecord(
        property_name="layer2_anti_tampering",
        tier_or_layer="Layer 2",
        reason=(
            "ScoringConfig(mode='isolated') requires a backend with SUPPORTS_TASK_IMAGES, "
            "which only the docker and prime backends set; verifiers' "
            "grading.verifier_runtime() raises on subprocess. Layer 2 therefore grades in "
            "the solver's own runtime. Anti-gaslighting is INTACT -- the withheld assertions "
            "read the real post-episode SQLite world and file tree -- but the grader was "
            "reachable from the solver, so anti-tampering is not enforced."
        ),
        evidence="SPEC.md §9.16 Q3; verifiers/v1/grading.py:101; runtimes/backends/*.py",
        restored_by=(
            "any image-capable runtime (docker group membership, a PRIME_API_KEY, or a "
            "custom backend with SUPPORTS_TASK_IMAGES); then compile with "
            "--grading isolated_container"
        ),
    ),
    DegradationRecord(
        property_name="tier4_network_isolation",
        tier_or_layer="Tier 4",
        reason=(
            "vf.NetworkPolicyConfig is enforced by the runtime, and the subprocess runtime "
            "enforces nothing: resolve_runtime_config() refuses a task that requires a "
            "policy there. Hermeticity still holds BY CONSTRUCTION -- no module on the tool "
            "path has an outbound client, a DNS lookup or a credential read -- but that is a "
            "property of the code, not an enforced sandbox boundary."
        ),
        evidence=(
            "SPEC.md §9.16 Q2; verifiers/v1/utils/compile.py resolve_runtime_config; "
            "nl2vf/compiler/world.py and toolkit.py import only the standard library"
        ),
        restored_by=(
            "a runtime that enforces egress (docker, prime, or a custom rootless-netns "
            "backend); then run with --taskset.enforce_network_policy true, which makes the "
            "policy a checked property"
        ),
    ),
)
"""The two properties the no-container default gives up, stated once and attached everywhere.

Both travel into the manifest, into every ``GateReport`` the pipeline emits, and onto every
rollout as ``nl2vf/degraded/<property>`` metrics. A number produced under these is still a
usable number; it is just never mistakable for one produced without them.
"""

GROUND_TRUTH_REACHABLE = DegradationRecord(
    property_name="layer2_ground_truth_reachable",
    tier_or_layer="Layer 2",
    reason=(
        "This task's tool surface grants the solver file access, and no sandbox separates "
        "the solver from the grader (ScoringConfig(mode='isolated') is unavailable). The "
        "rootless sandbox that provides Tier 4 isolates the NETWORK only: the host "
        "filesystem is readable and writable from inside it. So the solver could read the "
        "withheld assertions, and could write the expected rows into the graded SQLite "
        "world without using the tools at all. The `tool_execution` half of Layer 2 still "
        "means something -- it reads the host-side record of what ran, not the filesystem -- "
        "and the Gaslighter case is unaffected. The `world_state` half is not trustworthy "
        "under this condition, and a Layer 2 pass recorded with this degradation is NOT "
        "evidence of a real fix."
    ),
    evidence=(
        "independent audit of the rootless runtime (network-only isolation; host "
        "filesystem, environment and PIDs visible); SPEC.md §9.16 Q3 for the isolated-"
        "grading blocker"
    ),
    restored_by=(
        "an image-capable runtime for ScoringConfig(mode='isolated'), or a mount namespace "
        "that hides the verifier directory from the solver; failing both, a tool surface "
        "with no file access"
    ),
)
"""Recorded when a solver could read or rewrite Layer 2's ground truth.

Attached per-package by :func:`emit_package` when the tool surface grants file access, and
per-rollout by the task when the harness is not declared shell-free. Over-reporting this is
safe; under-reporting it publishes a Gate 2B number that a solver could have manufactured.
"""

ISOLATED_CONTAINER_CAVEATS: tuple[DegradationRecord, ...] = (
    DegradationRecord(
        property_name="isolated_grading_unverified",
        tier_or_layer="Layer 2",
        reason=(
            "This package is compiled for ScoringConfig(mode='isolated'), which needs an "
            "image-capable runtime. No such runtime exists in any AO sandbox (the Docker "
            "socket is present but the user is not in the docker group and sudo needs a "
            "password; there is no PRIME_API_KEY), so this grading path has NOT been "
            "executed. It is emitted because it is the correct configuration, not because "
            "it has been verified. Running it on subprocess fails loudly from verifiers "
            "itself rather than degrading silently."
        ),
        evidence="SPEC.md §9.16 (measured in two AO sandboxes); PREFLIGHT §10.5",
        restored_by="run it once on a docker or prime runtime and record the result",
    ),
)


def verifiers_commit() -> str:
    """The installed ``verifiers`` commit, falling back to the pinned one.

    Recorded in the manifest so a compiled package names the library version that defines
    what its plan means.
    """
    try:
        import verifiers  # noqa: PLC0415 - optional at emit time
    except ImportError:
        return PINNED_VERIFIERS_COMMIT
    return getattr(verifiers, "__version__", None) or PINNED_VERIFIERS_COMMIT


# --------------------------------------------------------------------------------------
# Naming (the loader's rules, implemented once)
# --------------------------------------------------------------------------------------


def package_name_for(incident_id: str) -> str:
    """The distribution name for an incident's package, e.g. ``nl2vf-inc-0001``."""
    slug = re.sub(r"[^a-z0-9]+", "-", incident_id.lower()).strip("-")
    if not slug:
        raise ValueError(f"incident id {incident_id!r} has no usable characters for a name")
    return slug if slug.startswith("nl2vf-") else f"nl2vf-{slug}"


def module_name_for(taskset_id: str) -> str:
    """The importable module a taskset id resolves to.

    Implements ``verifiers/v1/utils/loaders.py``'s rule exactly: strip any owner prefix and
    ``@version`` suffix, then replace ``-`` with ``_`` and lowercase. Resolution tries
    ``verifiers.v1.tasksets.<module>`` first and then the bare top-level ``<module>``, which
    is where an emitted package installs itself.
    """
    name = taskset_id.rsplit("/", 1)[-1].split("@", 1)[0]
    module = name.replace("-", "_").lower()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", module):
        raise ValueError(
            f"taskset id {taskset_id!r} normalizes to {module!r}, which is not a valid Python "
            f"module name. verifiers resolves a taskset id to a module by that exact rule, so "
            f"an id that does not normalize cleanly cannot be loaded."
        )
    return module


def taskset_class_name_for(incident_id: str) -> str:
    """A readable ``Taskset`` subclass name, e.g. ``Inc0001Taskset``."""
    parts = [part for part in re.split(r"[^A-Za-z0-9]+", incident_id) if part]
    camel = "".join(part[:1].upper() + part[1:].lower() for part in parts)
    camel = re.sub(r"^Nl2Vf", "", camel) or "Incident"
    if not camel[0].isalpha():
        camel = f"Incident{camel}"
    return f"{camel}Taskset"


# --------------------------------------------------------------------------------------
# Emission
# --------------------------------------------------------------------------------------


def emit_package(
    plans: list[TaskPlan],
    *,
    out_dir: Path | str = DEFAULT_PACKAGE_ROOT,
    profile: GradingProfile,
    nl2vf_version: str,
    overwrite: bool = True,
    holdout_lock: HoldoutLock | None = None,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    incident_title: str = "",
) -> tuple[Path, PackagePlan, list[TaskSpec]]:
    """Write an installable package for ``plans`` and return its path, manifest and TaskSpecs.

    All plans must share one incident id: a package is one incident cluster, which is what
    makes the tool surface and the Detection signatures shared across its tasks.

    Raises:
        ValueError: if ``plans`` is empty or spans more than one incident.
    """
    if not plans:
        raise ValueError("emit_package() needs at least one compiled TaskPlan")
    # The last check before anything reaches disk. Writing a package for a holdout trace is
    # as invalidating as compiling one, and this is the step that makes it durable.
    guard_trace_ids(
        [plan.source_neatlogs_trace_id for plan in plans]
        + [tid for plan in plans for tid in plan.paired_control_trace_ids],
        context="nl2vf.compiler.emit.emit_package",
        lock=holdout_lock,
        lock_path=holdout_lock_path,
    )
    incidents = {plan.incident_id for plan in plans}
    if len(incidents) != 1:
        raise ValueError(
            f"a compiled package is one incident cluster, but these plans span "
            f"{sorted(incidents)}. "
            f"Emit one package per incident so its tool surface and Detection signatures are "
            f"shared by construction."
        )

    incident_id = plans[0].incident_id
    package_name = package_name_for(incident_id)
    module_name = module_name_for(package_name)
    class_name = taskset_class_name_for(incident_id)

    root = Path(out_dir) / package_name
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} already exists; pass overwrite=True to replace it")
        shutil.rmtree(root)
    module_dir = root / module_name
    (module_dir / "plans").mkdir(parents=True)
    # Grader-side, outside the wheel. See the module docstring.
    verifier_dir = root / "verifier"
    verifier_dir.mkdir(parents=True)

    for plan in plans:
        # The solver-visible copy keeps every field and nulls the withheld half explicitly,
        # so `"verifier": null` is visible in the file an auditor reads rather than being a
        # key that merely happens to be absent.
        _write_json(
            module_dir / "plans" / f"{plan.task_id}.json",
            plan.stripped().model_dump(mode="json"),
        )
        withheld = plan.withheld().model_dump(mode="json")
        # The gold trajectory is the recorded fix. Gate 1 replays it through the task rather
        # than through the grader, but it is still not something to hand an agent, so it is
        # withheld alongside the assertions.
        withheld["gold_trajectory"] = plan.model_dump(mode="json")["gold_trajectory"]
        withheld["gold_final_reply"] = plan.gold_final_reply
        _write_json(verifier_dir / f"{plan.task_id}.json", withheld)

    shutil.copyfile(_withheld_source(), verifier_dir / "private_tests.py")
    verifier_dir.chmod(0o700)

    degradations = package_degradations(
        profile,
        tool_surface_grants_file_access=plans[0].tool_surface_grants_file_access,
        plans=plans,
    )
    manifest = PackagePlan(
        plan_format_version=PLAN_FORMAT_VERSION,
        schema_version=SCHEMA_VERSION,
        package_name=package_name,
        module_name=module_name,
        taskset_id=package_name,
        taskset_class=class_name,
        incident_id=incident_id,
        incident_title=incident_title,
        scenario_ids=sorted({p.scenario_id for p in plans if p.scenario_id}),
        workload=plans[0].workload,
        split=plans[0].split,
        grading_profile=profile,
        scoring_mode=profile.scoring_mode,
        source_neatlogs_trace_ids=sorted({plan.source_neatlogs_trace_id for plan in plans}),
        harness_version=plans[0].harness_version,
        harness_spec_digest=plans[0].harness_spec_digest,
        engine_digest=engine_digest(),
        nl2vf_version=nl2vf_version,
        verifiers_commit=verifiers_commit(),
        degradations=degradations,
        solver_isolation=plans[0].solver_isolation,
        task_count=len(plans),
        compile_attempt=plans[0].compile_attempt,
        created_at=datetime.now(UTC).isoformat(),
    )
    _write_json(module_dir / "nl2vf_manifest.json", manifest.model_dump(mode="json"))

    (root / "pyproject.toml").write_text(
        _pyproject(package_name, module_name, incident_id), encoding="utf-8"
    )
    (root / "README.md").write_text(_readme(manifest, plans), encoding="utf-8")
    (module_dir / "__init__.py").write_text(
        _init_py(module_name, class_name), encoding="utf-8"
    )
    (module_dir / "taskset.py").write_text(
        _taskset_py(manifest, plans), encoding="utf-8"
    )

    specs = [_task_spec(plan, profile) for plan in plans]
    return root, manifest, specs


def unpinned_response_surfaces(plans: list[TaskPlan]) -> DegradationRecord | None:
    """The tools whose response shape nothing verifies, as a reportable degradation.

    ``ResponseParityReport.unpinned_tools`` was computed and published nowhere -- not the
    manifest, not the degradations, not the research log -- while its own docstring said it
    existed "so an unchecked surface is visible as unchecked". A field whose entire purpose is
    visibility, invisible. This is the same failure this project keeps hitting: the Layer 2
    isolation degradation only mattered because it was recorded, and a degradation nobody can
    read is not a disclosure.

    Returns ``None`` when every tool is pinned, so the entry **disappears on its own** as each
    ``ResponseSurface`` is declared. A known gap that shrinks visibly is worth more than a
    footnote that has to be remembered.
    """
    unpinned = sorted(
        {
            contract.name
            for plan in plans
            for contract in plan.tools
            if contract.binding.response_surface is None
        }
    )
    if not unpinned:
        return None
    pinned = sorted(
        {
            contract.name
            for plan in plans
            for contract in plan.tools
            if contract.binding.response_surface is not None
        }
    )
    return DegradationRecord(
        property_name="tool_response_shape_unverified",
        tier_or_layer="Tier 2",
        reason=(
            f"{len(unpinned)} of {len(unpinned) + len(pinned)} tool(s) declare no "
            f"ResponseSurface, so nothing compares their payload shape against production's: "
            f"{', '.join(unpinned)}. Pinned and verified by execution: "
            f"{', '.join(pinned) or '(none)'}. For an unpinned tool the compiled payload may "
            f"omit a field production returns or add one it does not, and the compile-time "
            f"allowlist in check_response_parity cannot refuse it -- so for these tools the "
            f"only remaining guard is the payload-neutrality VOCABULARY scan, which a "
            f"paraphrased imperative under a novel key can pass. Measured divergence at the "
            f"time of writing: search_tickets shares no key name with production's payload. "
            f"This is a consequence of deferring the response-shape rewrite, not an unknown."
        ),
        evidence=(
            "nl2vf/compiler/response_parity.py (ResponseParityReport.unpinned_tools); "
            "tests/test_payload_neutrality.py bounds what the vocabulary scan does cover"
        ),
        restored_by=(
            "declaring a ResponseSurface for each listed tool, pinned to production's own "
            "payload seam by a drift test; the parity check then refuses the package until "
            "every shape matches, and this record disappears"
        ),
    )


def package_degradations(
    profile: GradingProfile,
    *,
    tool_surface_grants_file_access: bool = False,
    plans: list[TaskPlan] | None = None,
) -> list[DegradationRecord]:
    """Every property this package does not enforce. **The single source of truth.**

    It was two sources, and they had already diverged: ``emit`` built its own list for the
    manifest while ``pipeline.degradations_for`` built another for the ``GateReport``, so the
    emitted manifest recorded two degradations where the gate report recorded four. The
    retry-recovery limit and the reachable-ground-truth caveat were in the report nobody
    installs and absent from the artifact everybody does -- which is the "computed but
    unpublished" failure again, one layer up. ``pipeline.degradations_for`` now delegates
    here, so the two cannot disagree.
    """
    records = list(ALWAYS_DEGRADATIONS)
    records += list(
        SHARED_WORKSPACE_DEGRADATIONS
        if profile is GradingProfile.SHARED_WORKSPACE
        else ISOLATED_CONTAINER_CAVEATS
    )
    if not profile.enforces_anti_tampering and tool_surface_grants_file_access:
        records.append(GROUND_TRUTH_REACHABLE)
    if plans:
        unpinned = unpinned_response_surfaces(plans)
        if unpinned is not None:
            records.append(unpinned)
    return records


def _task_spec(plan: TaskPlan, profile: GradingProfile) -> TaskSpec:
    """The cross-subsystem :class:`~nl2vf.contracts.TaskSpec` for one compiled task.

    ``artifact_paths`` comes from :data:`ARTIFACT_PATHS_BY_PROFILE`, so it is derived from
    ``nl2vf.contracts.ARTIFACT_ROOT`` and never a hardcoded literal.
    ``private_test_paths`` names the staged assertion script relative to the package, which
    is a path and not the assertions themselves.
    """
    from nl2vf.contracts import RewardLayer, ScoringMode

    verifier = plan.withheld()
    layers = [RewardLayer.DETECTION_PARITY]
    if verifier.layer2_assertions:
        layers.append(RewardLayer.ISOLATED_STATE_ASSERTIONS)
    if verifier.layer3_questions:
        layers.append(RewardLayer.SEMANTIC_JUDGE)

    return TaskSpec(
        task_id=plan.task_id,
        incident_id=plan.incident_id,
        source_neatlogs_trace_id=plan.source_neatlogs_trace_id,
        split=plan.split,
        workload=plan.workload,
        expected_outcome=plan.expected_outcome,
        prompt=plan.prompt,
        harness_version=plan.harness_version,
        scoring_mode=(
            ScoringMode.ISOLATED
            if profile is GradingProfile.ISOLATED_CONTAINER
            else ScoringMode.COLOCATED
        ),
        reward_layers=layers,
        toolset_name="hermetic_world",
        tool_schemas={tool.name: dict(tool.json_schema) for tool in plan.tools},
        artifact_paths=list(ARTIFACT_PATHS_BY_PROFILE[profile]),
        private_test_paths=["verifier/private_tests.py"],
        gold_trajectory_trace_id=plan.source_neatlogs_trace_id if plan.gold_trajectory else None,
        detection_ids=[s.detection_id for s in verifier.layer1_signatures],
        compile_attempt=plan.compile_attempt,
        network_isolated=False,
    )


def _withheld_source() -> Path:
    import nl2vf.rewards.withheld as withheld

    return Path(withheld.__file__)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _pyproject(package_name: str, module_name: str, incident_id: str) -> str:
    return f'''[project]
name = "{package_name}"
version = "0.1.0"
description = "nl2vf-compiled verifiers v1 taskset for Neatlogs incident {incident_id}."
requires-python = ">=3.12"
# Intentionally empty. This package is data plus a thin subclass; its behaviour lives in
# `nl2vf.compiler.runtime_support`, and `verifiers` provides the task framework. Both must
# be importable in the environment that runs it -- see README.md. They are not declared as
# dependencies because neither is published to an index at the pins this project uses, and
# a dependency that cannot resolve is worse than a documented prerequisite.
dependencies = []

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["{module_name}"]
'''


def _init_py(module_name: str, class_name: str) -> str:
    return f'''"""nl2vf-compiled taskset package. Generated -- edit the compiler, not this file.

`verifiers` requires the taskset module to define ``__all__`` exporting **exactly one**
``Taskset`` subclass: zero raises ``TypeError``, two or more raise ``ValueError``.
"""

from {module_name}.taskset import {class_name}

__all__ = ["{class_name}"]
'''


def _wrap(text: str, *, prefix: str = "  - ", width: int = 96) -> str:
    """Wrap a generated comment line so the emitted package passes the project's linter.

    Generated code is still code someone reads in review, so it is held to the same line
    length as hand-written source rather than exempted from it.
    """
    import textwrap

    return "\n".join(
        textwrap.fill(
            text,
            width=width,
            initial_indent=prefix,
            subsequent_indent=" " * len(prefix) + "  ",
            break_long_words=False,
            break_on_hyphens=False,
        ).splitlines()
    )


def _taskset_py(manifest: PackagePlan, plans: list[TaskPlan]) -> str:
    isolations = [plan.solver_isolation.model_dump(mode="json") for plan in plans]
    distinct = {json.dumps(item, sort_keys=True) for item in isolations}
    if len(distinct) != 1:
        raise ValueError(
            f"tasks in one package declare {len(distinct)} different solver isolations; this "
            f"module states one, so a per-task difference would be silently lost -- which is "
            f"the same class of defect as the runtime's default-off controls"
        )
    # Rendered one key per line: the single-line repr of this dict is 149 characters, and
    # the emitted module is linted like any other source. Generated code that cannot pass the
    # project's own lint is generated code nobody will keep regenerating.
    isolation = "{\n" + "".join(
        f"    {key!r}: {value!r},\n" for key, value in isolations[0].items()
    ) + "}"
    receipts = "\n".join(
        _wrap(
            f"{plan.task_id}  <-  neatlogs trace {plan.source_neatlogs_trace_id} "
            f"({plan.expected_outcome.value})"
        )
        for plan in plans
    )
    degraded = "\n".join(
        _wrap(
            f"{record.property_name} ({record.tier_or_layer}) -- restored by: "
            f"{record.restored_by}"
        )
        for record in manifest.degradations
    ) or "  - (none)"
    return f'''"""Compiled taskset for Neatlogs incident {manifest.incident_id}.

GENERATED by `nl2vf compile`. Do not edit: edit the compiler and recompile, or the engine
digest check will refuse to load this package.

Trace receipts (SPEC.md §6.5) -- every task names the production trace it came from:
{receipts}

Grading profile as compiled: {manifest.grading_profile.value}
  -> ScoringConfig(mode="{manifest.scoring_mode}")
Properties NOT enforced under this profile:
{degraded}

Behaviour lives in `nl2vf.compiler.runtime_support`, which interprets `plans/*.json` and
`verifier/*.json`. `plans/` is solver-visible; `verifier/` is withheld and never declared in
`TaskData.artifacts` (SPEC.md §3 invariant 3a) -- it reaches a grader only through
`Task.stage_verifier`.
"""

from pathlib import Path

from nl2vf.compiler.runtime_support import IncidentTaskset

PACKAGE_DIR = str(Path(__file__).resolve().parent)
"""Where this package's plans, manifest and staged assertion script live."""

SOLVER_ISOLATION = {isolation}
"""The runtime isolation EVERY task in this package requires, stated explicitly.

All three controls default to the unsafe value in the runtime -- filesystem isolation off,
PID isolation off, and an environment allowlist of `None` that passes the entire parent
environment to the solver. A package that did not state them would run fully unisolated
while being indistinguishable from one that asked for isolation, so they are stated here,
in the generated source, where an auditor reads the values rather than inferring them.

`task_view` is empty because the solver reaches this task's world only over MCP; every path
added would be one a shell-capable solver could read, and an empty view is what keeps the
withheld `verifier/` material unreachable by placement.

NOT a claim of Gate 2B anti-tampering: `SUPPORTS_TASK_IMAGES` is still False, so
`ScoringConfig(mode='isolated')` is unavailable and the withheld assertions are protected by
WHERE THEY SIT, not by a sandbox boundary.
"""

COMPILED_GRADING_PROFILE = "{manifest.grading_profile.value}"
"""The grading placement this package was compiled for.

Used unless the operator sets `--taskset.grading` explicitly, so a package compiled for
isolated grading is never silently downgraded by a config default.
"""

NL2VF_MANIFEST = str(Path(PACKAGE_DIR) / "nl2vf_manifest.json")


class {manifest.taskset_class}(IncidentTaskset):
    """The {manifest.task_count} compiled task(s) of incident {manifest.incident_id}."""


__all__ = ["{manifest.taskset_class}"]
'''


def _readme(manifest: PackagePlan, plans: list[TaskPlan]) -> str:
    rows = "\n".join(
        f"| `{plan.task_id}` | {plan.expected_outcome.value} | `{plan.source_neatlogs_trace_id}` | "
        f"{len(plan.withheld().layer1_signatures)} | {len(plan.withheld().layer2_assertions)} | "
        f"{len(plan.withheld().layer3_questions)} | {len(plan.faults)} |"
        for plan in plans
    )
    degradations = "\n".join(
        f"### `{record.property_name}` ({record.tier_or_layer}) — NOT enforced\n\n"
        f"{record.reason}\n\n"
        f"- **Evidence:** {record.evidence}\n"
        f"- **Restored by:** {record.restored_by}\n"
        for record in manifest.degradations
    ) or "_None: every declared property is enforced under this profile._"
    return f"""# `{manifest.package_name}`

An `nl2vf`-compiled `verifiers` v1 taskset for Neatlogs incident
**{manifest.incident_id}** ({manifest.workload.value}, `{manifest.split.value}` split).
Generated by `nl2vf compile`; do not edit by hand.

## Tasks

| task | expected | neatlogs trace receipt | L1 | L2 | L3 | faults |
| :-- | :-- | :-- | --: | --: | --: | --: |
{rows}

`L1`/`L2`/`L3` are the counts of Detection signatures, withheld state assertions and atomic
judge questions. `faults` is the number of Tier 1 replayed failure-frontier scripts.

## Running it

This package is data plus a thin `Taskset` subclass. It needs `verifiers` (commit
`{manifest.verifiers_commit}`) and `nl2vf` ({manifest.nl2vf_version}) importable:

```bash
uv pip install -e .            # from this directory
uv run vf-validate {manifest.taskset_id} --only-setup --runtime.type subprocess
uv run vf-validate {manifest.taskset_id} --only-gold  --runtime.type subprocess
uv run vf-validate {manifest.taskset_id} --only-noop  --runtime.type subprocess
```

`--runtime.type subprocess` is **required**, not optional: `vf-validate` and `vf-run` default
to the Prime cloud runtime and hard-exit without a `PRIME_API_KEY`.

## Grading

Compiled for the **{manifest.grading_profile.value}** profile →
`ScoringConfig(mode="{manifest.scoring_mode}")`. Override with
`--taskset.grading isolated_container` (needs an image-capable runtime) or
`--taskset.grading shared_workspace`. Whichever runs is recorded on every rollout as
`nl2vf/layer2_anti_tampering_enforced`.

The reward is **multiplicative**: `Layer 1 x Layer 2 x Layer 3`. Each is a hard gate, so no
amount of good behaviour in one layer can buy back a failure in another.

## What is not enforced

{degradations}

## Reproducibility

- `engine_digest`: `{manifest.engine_digest[:16]}…` — the `nl2vf` modules that interpret this
  plan. Loading refuses on a mismatch; pass `--taskset.require_engine_digest false` to
  proceed, and every rollout then carries `nl2vf/engine_digest_mismatch = 1.0`.
- `harness_spec_digest`: `{manifest.harness_spec_digest[:16]}…` — harness revision
  {manifest.harness_version}. The system prompt and every tool schema in `plans/` are copied
  verbatim from that `harness_spec.yaml` (SPEC.md §3 invariant 1). After a B2/B3 harness
  mutation, recompile.
- `plan_format_version`: `{manifest.plan_format_version}`.
"""
