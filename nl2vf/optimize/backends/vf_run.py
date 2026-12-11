"""The ``vf-run`` backend: the path the §6 holdout evaluation actually takes.

Everything about this module is shaped by one fact: **``vf-validate`` and ``vf-run`` default to
the Prime cloud runtime**, and without a credential they hard-exit with
``SystemExit: not authenticated with prime``. ``docker`` is not a fallback either -- the socket
is ``root:docker`` 0660, the worker is in no supplementary groups and ``sudo`` needs a password
(PREFLIGHT §12). So every invocation this project emits must pass
``--runtime.type subprocess`` **explicitly**, and :func:`build_vf_run_argv` is the only place
that constructs one, with :func:`assert_argv_is_safe` asserting the property on the finished
list rather than trusting the construction.

The harness id is ``nl2vf-harness`` (:mod:`nl2vf.runtime.harness`), not ``bash``. The built-in
``bash`` harness is a real LLM-driven agent, but it **prepends its own framing** ("You are a
coding agent. You have access to a bash tool...") ahead of the task prompt, which breaks
invariant 1's byte-identity (PREFLIGHT §12.3). ``nl2vf-harness`` keeps ``bash``'s proven chat
loop, drops the framing, and sources every inference-time surface from ``harness_spec.yaml``.

The holdout firewall is applied **twice**, independently: in-process through
:func:`~nl2vf.optimize.admission.admit`, and at the subprocess boundary through
``--select.include.files.ids`` / ``--select.exclude.files.ids``, written from the lock itself
(SPEC.md §9.4). The two cannot fail together: the id files come from ``holdout_lock.json``, not
from the task list, so a bug in our task plumbing cannot reach them.

**What is verified and what is not.** :func:`build_vf_run_argv` and
:func:`assert_argv_is_safe` are pure and fully unit-tested offline, including that no argv can
reach the Prime runtime and that no argv ever names ``vf-gepa``. End-to-end execution needs
compiled tasksets, which Subsystem C emits; until one exists this backend's
:meth:`VfRunBackend.run` is exercised against a stub executable in the test suite and has
**not** been run against a real taskset. That is stated here rather than implied by the
presence of the code.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nl2vf.contracts import HarnessSpec
from nl2vf.harness import dump_harness_spec
from nl2vf.optimize.admission import AdmittedInputs, selection_id_files
from nl2vf.optimize.backends.base import (
    BackendCapabilities,
    ObservableSignals,
    Rollout,
    RolloutBatch,
    TrajectoryView,
)
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.surfaces import B3_SURFACES

__all__ = [
    "FORBIDDEN_PROGRAMS",
    "NL2VF_HARNESS_ID",
    "SUBPROCESS_RUNTIME",
    "EPISODE_SAFE_KEYS",
    "RUNTIME_FLAG_BY_PROGRAM",
    "TRACE_SAFE_KEYS",
    "UnsafeArgvError",
    "VfRunBackend",
    "VfRunOutcome",
    "assert_argv_is_safe",
    "build_vf_run_argv",
    "episode_rollouts",
    "episode_task_id",
    "parse_vf_run_output",
    "read_traces_jsonl",
    "taskset_module_name",
]

SUBPROCESS_RUNTIME = "subprocess"
"""The only runtime type this project may emit. ``prime`` needs a key; ``docker`` is unusable."""

NL2VF_HARNESS_ID = "nl2vf-harness"
"""Our container-free harness: ``bash``'s chat loop without ``bash``'s prompt framing."""

FORBIDDEN_PROGRAMS = frozenset({"vf-gepa", "vf-eval", "vf-replay", "vf-init"})
"""Binaries that do not exist in ``verifiers`` at the pinned commit, and must never be emitted.

``vf-gepa`` is the consequential one: zero occurrences of the string "gepa" anywhere in the
repository, and ``uv run vf-gepa`` fails with ``Failed to spawn``. The other three the spec
already forbids, and PREFLIGHT §9.16 confirms all four are genuinely absent.
"""

FORBIDDEN_RUNTIMES = frozenset({"prime", "docker"})
"""Runtime types this project may not select. ``prime`` bills and needs a key we lack;
``docker`` is present as a binary but unusable by the sandbox user, so selecting it produces a
permission error that looks like a broken harness."""


class UnsafeArgvError(RuntimeError):
    """Raised when a constructed command line would violate a hard project constraint."""


def taskset_module_name(taskset_id: str) -> str:
    """Normalize a taskset id to the module ``verifiers`` will import it from.

    ``utils/loaders.py:84-141``: the id is normalized
    ``name = plugin_id.rsplit("/",1)[-1].split("@",1)[0]``, then
    ``module = name.replace("-","_").lower()``; resolution tries
    ``verifiers.v1.tasksets.<module>`` first, then bare ``<module>``. So ``nl2vf-inc-0001``
    must live in module ``nl2vf_inc_0001``, and an emitter that gets this wrong produces a
    package nothing can load (SPEC.md §9.5).
    """
    name = taskset_id.rsplit("/", 1)[-1].split("@", 1)[0]
    return name.replace("-", "_").lower()


RUNTIME_FLAG_BY_PROGRAM: dict[str, str] = {
    "vf-run": "--env.agent.runtime.type",
    "vf-validate": "--runtime.type",
    "vf-debug": "--runtime.type",
}
"""Which flag selects the runtime, **per program**. Measured, and not interchangeable.

SPEC.md §9.4 says to pass ``--runtime.type subprocess`` on every ``vf-validate`` / ``vf-run``
invocation. That is right for ``vf-validate`` and **wrong for ``vf-run``**, which has no
top-level ``--runtime.type`` at all and rejects it outright::

    $ vf-run <taskset> -n 1 -r 1 --runtime.type subprocess --dry-run
    Failed to validate config: 1 validation error for RunnerConfig
    --runtime  Extra inputs are not permitted -- did you mean --run.name?

``vf-run``'s runtime lives under the agent: ``--env.agent.runtime.type``. Measured on
``verifiers`` 0.5.1 with the pre-flight demo taskset, by reading the resolved config
``--dry-run`` writes to ``configs/resolved/run.json``:

* with the flag:    ``.env.agent.runtime = {"type": "subprocess"}``
* without it:       ``{"type": "prime", "allow": ["*"], "image": "python:3.11-slim", ...}``

So the default really is the Prime cloud runtime *with unrestricted network*, and the
correction matters twice over: emit §9.4's flag on ``vf-run`` and the command dies; omit it
and the command silently bills. Reported to the project owner for routing into §9.4.
"""


def build_vf_run_argv(
    taskset_id: str,
    *,
    rollouts: int = 1,
    num_tasks: int | None = None,
    env_id: str | None = None,
    harness_id: str = NL2VF_HARNESS_ID,
    include_ids_file: Path | str | None = None,
    exclude_ids_file: Path | str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_var: str | None = None,
    output_dir: Path | str | None = None,
    dry_run: bool = False,
    toolset_runtime: bool = True,
    extra: Sequence[str] = (),
    program: str = "vf-run",
) -> list[str]:
    """Build a ``vf-*`` command line that cannot default to the Prime runtime.

    Every flag used here is verified present against ``verifiers`` 0.5.1: ``-r/--num-rollouts``,
    ``-n``, ``-o/--output-dir``, ``--dry-run``, ``--env.id``, ``--env.agent.harness.id``,
    ``--env.agent.model``, ``--select.include.files.ids`` /
    ``--select.exclude.files.ids``, and the per-program runtime flag from
    :data:`RUNTIME_FLAG_BY_PROGRAM`.

    Args:
        taskset_id: the compiled taskset id, e.g. ``nl2vf-inc-0001``.
        rollouts: ``-r``, rollouts per task.
        num_tasks: ``-n``, task cap.
        env_id: ``--env.id``, e.g. ``user-sim``. Omit for the default single-agent env.
        harness_id: ``--env.agent.harness.id``. Defaults to ours; ``bash`` prepends its own
            framing and would break invariant 1's byte-identity.
        include_ids_file: file of ids to include -- the compile split's positive allowlist.
        exclude_ids_file: file of ids to exclude -- the frozen holdout.
        model: ``-m``, the model id.
        base_url: ``--client.base-url``. Defaults to Prime Inference
            (``https://api.pinference.ai/api/v1``) with ``--client.api-key-var PRIME_API_KEY``,
            which this project cannot reach -- so leaving both unset is the *inference*
            equivalent of letting the runtime default to Prime. Verified working recipe:
            ``base_url=f"{os.environ['ANTHROPIC_BASE_URL']}/v1"``,
            ``api_key_var="ANTHROPIC_API_KEY"``, with ``ANTHROPIC_API_KEY`` set to any
            non-empty placeholder (the relay supplies the real credential, SPEC.md §9.17).
            Measured: ``2/2 episodes ok, mean reward 1.000`` on the pre-flight demo taskset.
        api_key_var: ``--client.api-key-var``: the *name* of the env var holding the key, not
            the key. Nothing secret enters the argv.
        output_dir: ``-o``. The run writes ``configs/`` and ``traces.jsonl`` under it, which
            is the machine-readable result -- far better than parsing stdout.
        dry_run: ``--dry-run``: resolve and validate the config, write it out, and exit.
            Costs nothing and is how the runtime choice is *verified* rather than asserted.
        toolset_runtime: also pin ``--env.taskset.tools.runtime.type``, the runtime a
            compiled task's own ``vf.Toolset`` runs in. There are **three** independent
            runtime knobs on a ``vf-run`` invocation and all three default to Prime.
        extra: additional flags, appended verbatim and then re-checked.
        program: the executable. Checked against :data:`FORBIDDEN_PROGRAMS`.

    Returns:
        The argv, already passed through :func:`assert_argv_is_safe`.

    Raises:
        UnsafeArgvError: if the result would reach a forbidden runtime or program, or if
            ``program`` is not one whose runtime flag has been measured.
    """
    runtime_flag = RUNTIME_FLAG_BY_PROGRAM.get(Path(program).name)
    if runtime_flag is None:
        raise UnsafeArgvError(
            f"no measured runtime flag for program {program!r}. The flag differs by program "
            f"({RUNTIME_FLAG_BY_PROGRAM}) and guessing it either kills the command or lets it "
            f"default to the Prime cloud runtime, so an unmeasured program is refused."
        )

    argv = [program, taskset_id, "-r", str(int(rollouts))]
    if num_tasks is not None:
        argv += ["-n", str(int(num_tasks))]
    argv += [runtime_flag, SUBPROCESS_RUNTIME]
    if toolset_runtime and Path(program).name == "vf-run":
        # A THIRD runtime, found by reading a real compiled taskset's resolved config:
        # `env.taskset.tools.runtime.type`, the runtime the task's own `vf.Toolset` runs in.
        # Subsystem C's emitted taskset already sets it to subprocess, but a taskset that did
        # not would default to Prime like everything else -- and the failure would surface as
        # an authentication error from a component nobody was looking at. Set explicitly.
        argv += ["--env.taskset.tools.runtime.type", SUBPROCESS_RUNTIME]
    if harness_id:
        argv += ["--env.agent.harness.id", harness_id]
    if env_id:
        argv += ["--env.id", env_id]
    if model:
        argv += ["-m", model]
    if base_url:
        argv += ["--client.base-url", base_url]
    if api_key_var:
        argv += ["--client.api-key-var", api_key_var]
    if include_ids_file is not None:
        argv += ["--select.include.files.ids", str(include_ids_file)]
    if exclude_ids_file is not None:
        argv += ["--select.exclude.files.ids", str(exclude_ids_file)]
    if output_dir is not None:
        argv += ["-o", str(output_dir)]
    if dry_run:
        argv += ["--dry-run", "True"]
    argv += list(extra)
    assert_argv_is_safe(argv)
    return argv


def assert_argv_is_safe(argv: Sequence[str]) -> None:
    """Assert a command line obeys the project's hard constraints.

    Checked on the *finished* list rather than trusted from the construction, because the
    construction takes an ``extra`` passthrough and because a future caller may assemble an
    argv by hand. Four properties:

    1. The program is not one of the four binaries that do not exist.
    2. The program's own runtime flag is present and is ``subprocess`` -- and the flag is the
       one *that program* accepts (:data:`RUNTIME_FLAG_BY_PROGRAM`), since ``vf-run`` rejects
       ``vf-validate``'s spelling outright.
    3. No runtime flag anywhere selects ``prime`` or ``docker``.
    4. ``vf-gepa`` appears nowhere in the argv, in any position.

    Raises:
        UnsafeArgvError: naming the violated property.
    """
    if not argv:
        raise UnsafeArgvError("empty argv")
    program = Path(argv[0]).name
    if program in FORBIDDEN_PROGRAMS:
        raise UnsafeArgvError(
            f"{program!r} does not exist in `verifiers` at the pinned commit (SPEC.md §9.1, "
            f"PREFLIGHT §2.1): `uv run {program}` fails with 'Failed to spawn'. Nothing in "
            f"this repository may emit it."
        )
    for token in argv:
        for forbidden in FORBIDDEN_PROGRAMS:
            if forbidden in token:
                raise UnsafeArgvError(
                    f"argv mentions {forbidden!r}, which does not exist: {list(argv)}"
                )

    runtime_flags = [
        (flag, argv[index + 1])
        for index, flag in enumerate(argv)
        if flag.endswith("runtime.type") and index + 1 < len(argv)
    ]
    expected_flag = RUNTIME_FLAG_BY_PROGRAM.get(program)
    if expected_flag is not None:
        # Wrong spelling first: it is the more specific diagnosis, and reporting "you did not
        # pass X" when the caller passed a sibling program's X is actively misleading.
        wrong_spelling = [
            flag
            for flag, _ in runtime_flags
            if flag != expected_flag and flag in set(RUNTIME_FLAG_BY_PROGRAM.values())
        ]
        if wrong_spelling:
            raise UnsafeArgvError(
                f"{program} does not accept {wrong_spelling}; it takes {expected_flag}. "
                f"`vf-run --runtime.type subprocess` fails outright with 'Extra inputs are "
                f"not permitted', so this would not run at all. argv: {list(argv)}"
            )
        if expected_flag not in argv:
            raise UnsafeArgvError(
                f"argv does not pass {expected_flag}: {program} defaults to the **Prime "
                f"cloud** runtime with unrestricted network (measured: the resolved config "
                f"without the flag is {{'type': 'prime', 'allow': ['*']}}). Note the flag "
                f"differs by program -- {program} takes {expected_flag}, not whichever "
                f"spelling another vf-* binary accepts. argv: {list(argv)}"
            )
    if not runtime_flags:
        raise UnsafeArgvError(
            f"argv passes no runtime flag at all; {program} would default to the Prime cloud "
            f"runtime. argv: {list(argv)}"
        )
    for flag, value in runtime_flags:
        if value in FORBIDDEN_RUNTIMES:
            raise UnsafeArgvError(
                f"{flag}={value!r} is not available: `prime` needs a PRIME_API_KEY this "
                f"project does not have, and `docker` is installed but unusable by the "
                f"sandbox user (the socket is root:docker 0660, sudo needs a password). Use "
                f"{SUBPROCESS_RUNTIME!r}. argv: {list(argv)}"
            )
        if value != SUBPROCESS_RUNTIME:
            raise UnsafeArgvError(
                f"{flag}={value!r} is not {SUBPROCESS_RUNTIME!r}; this project runs "
                f"container-free. argv: {list(argv)}"
            )


_EPISODE_LINE = re.compile(r"(?P<ok>\d+)\s*/\s*(?P<total>\d+)\s+episodes\s+ok", re.I)
_REWARD_LINE = re.compile(r"mean\s+reward\s+(?P<reward>[0-9.]+)", re.I)

EPISODE_SAFE_KEYS: frozenset[str] = frozenset(
    {"id", "attempt", "ok", "is_timeout", "num_input_tokens", "num_output_tokens",
     "num_total_tokens", "num_turns", "errors"}
)
"""Episode-level keys of ``traces.jsonl`` that carry no ground truth.

**``task.data`` is deliberately absent, and this is the important part.** Measured on
``verifiers`` 0.5.1: every episode record in ``traces.jsonl`` embeds the full serialized
``TaskData``, **including the task's answer** -- the pre-flight demo task's record contains
``"answer": "0"`` verbatim. So a Variant B4 selector assembled by passing ``task.data``
through would be reading the graded answer out of what looks like a telemetry file, with
nothing raising. :func:`episode_rollouts` projects against this allowlist instead of filtering
against a denylist, so a new oracle-bearing field added upstream is excluded by default rather
than included by default.
"""

TRACE_SAFE_KEYS: frozenset[str] = frozenset(
    {"id", "attempt", "ok", "has_error", "is_completed", "is_timeout", "is_truncated",
     "is_format_violation", "num_turns", "num_branches", "num_input_tokens",
     "num_output_tokens", "num_total_tokens", "last_reply", "stop_condition", "tools",
     "errors", "request_rewrites", "response_rewrites"}
)
"""Per-rollout trace keys that are production-observable.

Excludes ``reward``, ``rewards`` and ``metrics``: those are the graded verdict, which the arm
is *scored* on but which its selector may not *read* (SPEC.md §3 invariant 3). Also excludes
``task``, for the reason above, and ``nodes``/``calls``, which carry full message content
including tool results.
"""


@dataclass(frozen=True, slots=True)
class VfRunOutcome:
    """What was recovered from a ``vf-run`` invocation."""

    returncode: int
    episodes_ok: int | None
    episodes_total: int | None
    mean_reward: float | None
    episodes: tuple[dict[str, Any], ...]
    """Raw episode records from ``traces.jsonl``. Not safe to hand to a judge -- see above."""

    traces_path: Path | None = None
    stdout: str = ""
    stderr: str = ""

    @property
    def succeeded(self) -> bool:
        return self.returncode == 0


def read_traces_jsonl(path: Path | str) -> tuple[dict[str, Any], ...]:
    """Read ``traces.jsonl``: one JSON object per episode, each with a ``traces`` list.

    Verified against ``verifiers`` 0.5.1 by running the pre-flight demo taskset: episode keys
    are ``id, attempt, env, errors, is_timeout, num_input_tokens, num_output_tokens,
    num_total_tokens, num_turns, ok, run, task, traces``, and each entry of ``traces`` carries
    ``reward``, ``rewards``, ``metrics``, ``nodes``, ``calls``, ``tools``, ``last_reply`` and
    the timing/usage counters.
    """
    records: list[dict[str, Any]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            records.append(payload)
    return tuple(records)


def parse_vf_run_output(
    returncode: int, stdout: str, stderr: str, *, output_dir: Path | str | None = None
) -> VfRunOutcome:
    """Recover a run's results, preferring ``traces.jsonl`` over the console summary.

    ``vf-run`` writes ``configs/`` and ``traces.jsonl`` under ``output_dir / run.dir``, which
    is a machine-readable artifact and is what this reads. The human-readable summary line
    (``0/4 episodes ok, mean reward 0.000: <dir>``) is parsed as a cross-check, and as the
    only available signal when the run died before writing anything.

    ``episodes_total`` of ``None`` means "nothing was recovered" and must not be read as zero.
    """
    traces_path: Path | None = None
    episodes: tuple[dict[str, Any], ...] = ()
    if output_dir is not None:
        candidates = sorted(Path(output_dir).glob("*/traces.jsonl"))
        if candidates:
            traces_path = candidates[-1]
            episodes = read_traces_jsonl(traces_path)

    episode_match = _EPISODE_LINE.search(stdout) or _EPISODE_LINE.search(stderr)
    reward_match = _REWARD_LINE.search(stdout) or _REWARD_LINE.search(stderr)
    return VfRunOutcome(
        returncode=returncode,
        episodes_ok=(
            sum(1 for episode in episodes if episode.get("ok"))
            if episodes
            else (int(episode_match.group("ok")) if episode_match else None)
        ),
        episodes_total=(
            len(episodes)
            if episodes
            else (int(episode_match.group("total")) if episode_match else None)
        ),
        mean_reward=float(reward_match.group("reward")) if reward_match else None,
        episodes=episodes,
        traces_path=traces_path,
        stdout=stdout,
        stderr=stderr,
    )


def episode_rollouts(episode: dict[str, Any]) -> tuple[dict[str, Any], tuple[dict[str, Any], ...]]:
    """Project one ``traces.jsonl`` episode onto its safe keys plus its safe per-rollout views.

    Projection by **positive allowlist**, not by removing known-bad keys: ``task.data`` carries
    the answer and ``reward``/``rewards``/``metrics`` carry the grade, and a denylist would let
    the next upstream field through by default.
    """
    safe_episode = {key: value for key, value in episode.items() if key in EPISODE_SAFE_KEYS}
    traces = episode.get("traces")
    safe_traces = tuple(
        {key: value for key, value in trace.items() if key in TRACE_SAFE_KEYS}
        for trace in (traces if isinstance(traces, list) else [])
        if isinstance(trace, dict)
    )
    return safe_episode, safe_traces


def episode_task_id(episode: dict[str, Any]) -> str | None:
    """The task id of an episode record, read without carrying the rest of ``task.data``.

    Reaches into ``task.data`` for exactly one field -- the id -- and returns nothing else
    from it. The id is a propagation-safe identifier; its neighbours in that dict are not.
    """
    task = episode.get("task")
    if not isinstance(task, dict):
        return None
    data = task.get("data")
    if not isinstance(data, dict):
        return None
    value = data.get("id")
    return str(value) if value is not None else None


@dataclass(slots=True)
class VfRunBackend:
    """Evaluate a candidate harness by driving a compiled taskset through ``vf-run``.

    The candidate harness reaches the subprocess the only way invariant 1 permits: it is
    **written to a harness-spec file** that the compiled taskset loads. There is no
    command-line channel for a prompt, and inventing one would be exactly the sim-to-real
    translation layer invariant 1 exists to remove.

    Not yet exercised against a real taskset -- see the module docstring.
    """

    taskset_id: str
    workdir: Path
    harness_spec_path: Path | None = None
    program: str = "vf-run"
    env_id: str | None = None
    harness_id: str = NL2VF_HARNESS_ID
    model: str | None = None
    base_url: str | None = None
    api_key_var: str | None = None
    timeout_seconds: float = 900.0
    extra_flags: tuple[str, ...] = ()
    last: VfRunOutcome | None = field(default=None, init=False, repr=False)

    @property
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=f"vf-run[{self.taskset_id}]",
            surfaces=B3_SURFACES,
            # The compiled taskset binds validators; without a loaded taskset we cannot
            # enumerate them, and `None` means "unconstrained" rather than "none", which is
            # the honest answer for a capability we have not measured.
            validator_names=None,
            deterministic=False,
            requires_network=True,
        )

    def observe_harness(self, spec: HarnessSpec) -> dict[str, Any]:
        """What the evaluated harness derives from the spec.

        Delegates to :mod:`nl2vf.runtime.spec_adapter`, which is what ``nl2vf-harness``
        itself uses, so the reachability probe measures the real rendering rather than a
        reconstruction of it.
        """
        from nl2vf.runtime.spec_adapter import (
            exemplar_messages,
            openai_tools,
            system_prompt,
            validators_for_tool,
        )

        return {
            "system_prompt": system_prompt(spec),
            "tools": openai_tools(spec),
            "exemplars": exemplar_messages(spec),
            "validators": {
                tool.name: [v.model_dump(mode="json") for v in validators_for_tool(spec, tool.name)]
                for tool in spec.tools
            },
            "retry_policy": spec.retry_policy.model_dump(mode="json"),
        }

    def argv_for(
        self, inputs: AdmittedInputs, *, trials: int, dry_run: bool = False
    ) -> list[str]:
        """The exact command line this backend would run. Pure, so it is testable alone."""
        selection = selection_id_files(inputs, self.workdir / "select")
        return build_vf_run_argv(
            self.taskset_id,
            rollouts=trials,
            num_tasks=len(inputs),
            env_id=self.env_id,
            harness_id=self.harness_id,
            include_ids_file=selection.include,
            exclude_ids_file=selection.exclude,
            model=self.model,
            base_url=self.base_url,
            api_key_var=self.api_key_var,
            output_dir=self.workdir / "outputs",
            dry_run=dry_run,
            toolset_runtime=True,
            extra=self.extra_flags,
            program=self.program,
        )

    def run(
        self,
        spec: HarnessSpec,
        inputs: AdmittedInputs,
        *,
        trials: int = 1,
        candidate_id: str = "baseline",
        budget: Budget | None = None,
    ) -> RolloutBatch:
        """Write the candidate harness, run ``vf-run``, and parse what comes back.

        Raises:
            UnsafeArgvError: if the argv would reach a forbidden runtime.
            FileNotFoundError: if the program is not on ``PATH``. Reported rather than
                swallowed: a missing ``vf-run`` means the optional ``verifiers`` extra is not
                installed, and silently returning zero rollouts would look like a taskset
                where every candidate fails.
        """
        self.workdir.mkdir(parents=True, exist_ok=True)
        spec_path = self.harness_spec_path or (self.workdir / "harness_spec.yaml")
        dump_harness_spec(spec, spec_path)

        argv = self.argv_for(inputs, trials=trials)
        if shutil.which(argv[0]) is None:
            raise FileNotFoundError(
                f"{argv[0]!r} is not on PATH. It ships with the optional `verifiers` extra: "
                f"`uv sync --locked --extra verifiers`. Returning an empty batch instead "
                f"would be indistinguishable from a taskset on which every candidate fails."
            )

        completed = subprocess.run(  # noqa: S603 - argv is built and asserted above
            argv,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
            cwd=self.workdir,
            check=False,
        )
        outcome = parse_vf_run_output(
            completed.returncode,
            completed.stdout,
            completed.stderr,
            output_dir=self.workdir / "outputs",
        )
        self.last = outcome

        by_task: dict[str, dict[str, Any]] = {}
        for episode in outcome.episodes:
            task_id = episode_task_id(episode)
            if task_id is not None:
                by_task[task_id] = episode

        rollouts: list[Rollout] = []
        for task in inputs.tasks:
            episode = by_task.get(task.task_id)
            if episode is None:
                rollouts.append(
                    Rollout(
                        task=task,
                        trial_index=0,
                        passed=False,
                        reward=0.0,
                        observable=ObservableSignals(),
                        trajectory=TrajectoryView(),
                        harness_version=spec.version,
                        candidate_id=candidate_id,
                        error="no episode in traces.jsonl for this task id",
                    )
                )
                continue
            safe_episode, safe_traces = episode_rollouts(episode)
            graded = episode.get("traces") if isinstance(episode.get("traces"), list) else []
            for trial, safe_trace in enumerate(safe_traces):
                raw = graded[trial] if trial < len(graded) else {}
                # `reward` is read here to SCORE the rollout, which is what the experiment
                # measures. It never reaches ObservableSignals or TrajectoryView, so it
                # cannot reach a B4 selector -- see nl2vf.optimize.backends.base.
                reward = float(raw.get("reward", 0.0)) if isinstance(raw, dict) else 0.0
                rollouts.append(
                    Rollout(
                        task=task,
                        trial_index=trial,
                        passed=bool(safe_trace.get("ok")) and reward >= 1.0,
                        reward=max(0.0, min(1.0, reward)),
                        observable=ObservableSignals(
                            tool_calls=len(safe_trace.get("tools") or ()),
                            produced_final_answer=bool(safe_trace.get("last_reply")),
                            stop_reason=str(safe_trace.get("stop_condition") or "") or None,
                            model_calls=int(safe_trace.get("num_turns") or 0),
                            tool_errors=len(safe_trace.get("errors") or ()),
                        ),
                        trajectory=TrajectoryView(
                            final_response=(
                                str(safe_trace["last_reply"])
                                if safe_trace.get("last_reply")
                                else None
                            ),
                            stop_reason=str(safe_trace.get("stop_condition") or "") or None,
                            user_turns=int(safe_trace.get("num_turns") or 0),
                        ),
                        harness_version=spec.version,
                        candidate_id=candidate_id,
                        error=(
                            None
                            if safe_trace.get("ok")
                            else f"rollout errored: {safe_trace.get('errors')}"
                        ),
                    )
                )
            if not safe_traces:
                rollouts.append(
                    Rollout(
                        task=task,
                        trial_index=0,
                        passed=False,
                        reward=0.0,
                        observable=ObservableSignals(),
                        trajectory=TrajectoryView(),
                        harness_version=spec.version,
                        candidate_id=candidate_id,
                        error=f"episode produced no traces: {safe_episode.get('errors')}",
                    )
                )
        return RolloutBatch(
            candidate_id=candidate_id,
            harness_version=spec.version,
            rollouts=tuple(rollouts),
            cost_usd=0.0,
            latency_ms_total=0.0,
        )
