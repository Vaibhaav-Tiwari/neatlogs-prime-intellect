"""Dump the `verifiers` v1 API surface that PREFLIGHT §3 inventories, as diffable text.

This is the drift check for §3. Every line is deterministic -- no addresses, no dict
ordering, no timestamps, and install-path prefixes are normalised -- so the output can be
compared across two installs, or against a committed baseline, with plain `diff`.

    python tools/verifiers_api_probe.py \
      | diff docs/preflight_outputs/verifiers_api_surface_0.5.1.txt -

An empty diff means every symbol, signature, pydantic field, method, `ClassVar`, backend
capability flag and built-in environment config that §3 records is unchanged. Any hunk is
a §3 claim to re-read against the source before trusting it.

The committed baseline was captured under released `verifiers` 0.5.1; see PREFLIGHT §1.1
for the 2026-12-11 comparison against the `613f98a0` (`0.5.1.dev4`) checkout, which found
only the `__version__` line.
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys

import verifiers
import verifiers.v1 as vf

OUT: list[str] = []


def emit(line: str = "") -> None:
    OUT.append(line)


def scrub(text: str) -> str:
    """Remove anything that varies between runs or installs but is not an API change."""
    import re

    text = re.sub(r"0x[0-9a-f]+", "0xADDR", text)
    text = re.sub(r"<function [^>]*>", "<function>", text)
    text = re.sub(r"<factory>", "<factory>", text)
    # Site-packages vs source-tree paths are an install detail, not an API fact.
    text = re.sub(r"(/[\w./-]*)?(site-packages|vendor)/", "<PREFIX>/", text)
    return text


emit("### version")
emit(f"__version__ = {verifiers.__version__}")
emit()

emit("### verifiers.v1.__all__ (sorted)")
emit(json.dumps(sorted(getattr(vf, "__all__", [])), indent=0))
emit()

SYMBOLS = [
    "Taskset", "Toolset", "ToolsetConfig", "SharedToolsetConfig", "Harness",
    "ScoringConfig", "ScoringJudgeConfig", "TaskData", "TaskConfig", "TasksetConfig",
    "Task", "ServicesSpec", "ComposeSpec", "NetworkPolicyConfig", "Trace", "TraceTask",
    "ModelCall", "MessageNode", "AgentInfo", "Runtime", "RuntimeConfig",
    "SubprocessConfig", "DockerConfig", "PrimeConfig", "CustomRuntimeConfig",
    "Deployment", "DeploymentConfig", "Artifact", "Judge", "RubricJudge",
    "DecisionJudge", "ReferenceJudge", "Reward", "Error", "ToolCall", "AgentConfig",
    "RetryConfig", "SamplingConfig", "SelectConfig", "TrainClientConfig",
    "EvalClientConfig", "reward", "metric", "tool", "stop", "intercept",
    "ARTIFACTS_DIR", "capture_patch", "resolve_head", "grade_submission",
]

emit("### symbol presence and signatures")
for name in SYMBOLS:
    try:
        obj = getattr(vf, name)
    except AttributeError:
        emit(f"{name}: *** MISSING ***")
        continue
    kind = type(obj).__name__
    if isinstance(obj, str):
        emit(f"{name}: str = {obj!r}")
        continue
    try:
        sig = str(inspect.signature(obj))
    except Exception as exc:  # noqa: BLE001 - recording the failure is the point
        sig = f"<no signature: {type(exc).__name__}>"
    emit(f"{name}: {kind} {scrub(sig)}")
emit()

emit("### pydantic fields")
for name in SYMBOLS:
    obj = getattr(vf, name, None)
    fields = getattr(obj, "model_fields", None)
    if not fields:
        continue
    emit(f"-- {name}")
    for field, info in sorted(fields.items()):
        annotation = scrub(str(getattr(info, "annotation", "?")))
        default = scrub(repr(getattr(info, "default", "?")))
        emit(f"   {field}: {annotation} = {default}")
emit()

emit("### methods the gates call")
METHODS = {
    "Task": [
        "setup", "validate", "score", "rescore", "finalize", "deployment_spec",
        "stage_verifier", "grading_task", "toolsets", "with_data",
        "with_system_prompt", "runtime_env", "defer_scoring", "hooks", "nudge",
        "plugged_judges", "config_type", "data_type", "finalize_services",
    ],
    "Taskset": ["load", "select", "include", "exclude", "shuffle", "skip", "take",
                "toolsets", "task_type"],
    "Toolset": ["register", "run", "serve", "setup", "setup_task"],
    "Runtime": ["run", "exec", "run_background", "run_uv_script", "prepare_uv_script",
                "read", "write", "expose", "host_url", "set_network", "with_env",
                "attach", "temp_path", "run_program"],
    "Harness": ["setup", "launch", "score", "session", "resume", "cleanup",
                "replay_view", "resolve_prompt", "install_skills"],
}
for cls_name, methods in METHODS.items():
    cls = getattr(vf, cls_name, None)
    emit(f"-- {cls_name}")
    for method in methods:
        attr = getattr(cls, method, None)
        if attr is None:
            emit(f"   {method}: *** ABSENT ***")
            continue
        if isinstance(attr, property):
            emit(f"   {method}: property")
            continue
        try:
            sig = scrub(str(inspect.signature(attr)))
        except Exception as exc:  # noqa: BLE001
            sig = f"<no signature: {type(exc).__name__}>"
        emit(f"   {method}{sig} async={inspect.iscoroutinefunction(attr)}")
emit()

emit("### harness class vars")
for flag in [
    "APPENDS_SYSTEM_PROMPT", "SUPPORTS_MCP", "SUPPORTS_TOOL_INTERCEPTION",
    "SUPPORTS_RESUME", "EXECUTES_CODE", "SUPPORTS_SKILLS", "NEEDS_CONTAINER",
    "SUPPORTS_MEMORY_RESTORE",
]:
    emit(f"Harness.{flag} = {getattr(vf.Harness, flag, '*** ABSENT ***')}")
emit()

emit("### runtime backend capability flags")
from verifiers.v1.runtimes import backend_cls  # noqa: E402

FLAGS = [
    "SUPPORTS_TASK_IMAGES", "SUPPORTS_COMPOSE", "SUPPORTS_PORT_EXPOSURE",
    "SUPPORTS_USER_SWITCHING", "SUPPORTS_MEMORY_LIMIT", "SUPPORTS_DISK_LIMIT",
    "SUPPORTS_STOP_CONFIRMATION", "SUPPORTS_MEMORY_SNAPSHOTS", "is_local",
]
for label, cfg in [
    ("subprocess", vf.SubprocessConfig()),
    ("docker", vf.DockerConfig()),
    ("prime", vf.PrimeConfig()),
]:
    backend = backend_cls(cfg)
    values = " ".join(f"{f}={getattr(backend, f, '?')}" for f in FLAGS)
    emit(f"{label}: {values}")
emit()

emit("### NetworkPolicyConfig semantics")
emit(f"subprocess inherits NetworkPolicyConfig: "
     f"{isinstance(vf.SubprocessConfig(), vf.NetworkPolicyConfig)}")
emit(f"docker inherits NetworkPolicyConfig: "
     f"{isinstance(vf.DockerConfig(), vf.NetworkPolicyConfig)}")
for allow, block in [(["*"], []), ([], ["*"]), ([], []), (["a.example"], [])]:
    try:
        policy = vf.NetworkPolicyConfig(allow=allow, block=block)
        emit(f"allow={allow} block={block} -> restricted={policy.network_restricted}")
    except Exception as exc:  # noqa: BLE001
        emit(f"allow={allow} block={block} -> REJECTED {type(exc).__name__}")
emit()

emit("### ScoringConfig modes")
emit(f"mode literal: {vf.ScoringConfig.model_fields['mode'].annotation}")
for mode in ("shared", "isolated"):
    emit(f"ScoringConfig(mode={mode!r}).mode = {vf.ScoringConfig(mode=mode).mode}")
emit()

emit("### built-in environments and their configs")
for module, cfg_name in [
    ("verifiers.v1.envs.user_sim", "UserSimEnvConfig"),
    ("verifiers.v1.envs.best_of_n", "BestOfNEnvConfig"),
    ("verifiers.v1.envs.best_of_n_judge", "BestOfNJudgeEnvConfig"),
    ("verifiers.v1.envs.agentic_judge", "AgenticJudgeEnvConfig"),
    ("verifiers.v1.envs.single_agent", "SingleAgentEnvConfig"),
]:
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001
        emit(f"{module}: *** IMPORT FAILED *** {type(exc).__name__}")
        continue
    emit(f"{module}: __all__={sorted(getattr(mod, '__all__', []))}")
    cfg = getattr(mod, cfg_name, None)
    if cfg is None or not hasattr(cfg, "model_fields"):
        emit(f"   {cfg_name}: *** ABSENT ***")
        continue
    emit(f"   {cfg_name} fields: {sorted(cfg.model_fields)}")
emit()

emit("### ScoreConfig weights (best-of-n-judge / agentic-judge)")
try:
    from verifiers.v1.envs.agentic_judge.env import ScoreConfig

    cfg = ScoreConfig()
    emit(f"ScoreConfig fields: {sorted(ScoreConfig.model_fields)}")
    emit(f"ScoreConfig() = task_weight={cfg.task_weight} judge_weight={cfg.judge_weight}")
except Exception as exc:  # noqa: BLE001
    emit(f"ScoreConfig: *** {type(exc).__name__}: {exc} ***")
emit()

emit("### best-of-n-judge construction guards")
try:
    import verifiers.v1.envs.best_of_n_judge.env as bonj

    src = inspect.getsource(bonj.BestOfNJudgeEnv.__init__)
    for line in src.splitlines():
        stripped = line.strip()
        if "raise ValueError" in stripped or "EXECUTES_CODE" in stripped \
                or "SUPPORTS_TASK_IMAGES" in stripped:
            emit(f"   {stripped}")
except Exception as exc:  # noqa: BLE001
    emit(f"   *** {type(exc).__name__} ***")
emit()

emit("### builtin harness ids and NEEDS_CONTAINER")
from verifiers.v1.utils.loaders import builtin_harness_ids, harness_class  # noqa: E402

for hid in builtin_harness_ids():
    cls = harness_class(hid)
    emit(f"{hid}: NEEDS_CONTAINER={cls.NEEDS_CONTAINER} "
         f"EXECUTES_CODE={cls.EXECUTES_CODE} SUPPORTS_MCP={cls.SUPPORTS_MCP}")
emit()

emit("### interception + clients import paths")
for module, name in [
    ("verifiers.v1.interception", "InterceptionServer"),
    ("verifiers.v1.clients", "TrainClient"),
    ("verifiers.v1.clients", "Client"),
]:
    try:
        getattr(importlib.import_module(module), name)
        emit(f"{module}.{name}: present")
    except Exception as exc:  # noqa: BLE001
        emit(f"{module}.{name}: *** {type(exc).__name__} ***")
emit()

emit("### toolset launch + grading internals the gates rely on")
try:
    from verifiers.v1.mcp.toolset import BaseToolsetConfig

    emit(f"BaseToolsetConfig.runtime default: {BaseToolsetConfig().runtime.type}")
    emit(f"BaseToolsetConfig fields: {sorted(BaseToolsetConfig.model_fields)}")
except Exception as exc:  # noqa: BLE001
    emit(f"BaseToolsetConfig: *** {type(exc).__name__} ***")
try:
    from verifiers.v1.grading import verifier_runtime

    emit(f"verifier_runtime{scrub(str(inspect.signature(verifier_runtime)))}")
except Exception as exc:  # noqa: BLE001
    emit(f"verifier_runtime: *** {type(exc).__name__} ***")
try:
    from verifiers.v1.utils.compile import resolve_runtime_config

    emit(f"resolve_runtime_config{scrub(str(inspect.signature(resolve_runtime_config)))}")
except Exception as exc:  # noqa: BLE001
    emit(f"resolve_runtime_config: *** {type(exc).__name__} ***")

sys.stdout.write("\n".join(OUT) + "\n")
