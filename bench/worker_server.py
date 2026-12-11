"""The variant runner: every arm is its ``harness_spec.yaml`` snapshot, never code.

SPEC.md §3 invariant 1 says the production agent and the compiled ``verifiers`` ``Harness``
consume the *same* artifact, so that no sim-to-real drift can hide in a translation layer.
Bench is where that invariant is cashed in or lost: if ``run_matrix`` reconstructed an arm
from code -- "B3 is A plus these guardrails" -- then the holdout numbers would describe a
harness that was never serialized, never reviewed, and never run in production. There would be
no error; the numbers would simply be about something else.

So :class:`VariantRegistry` is built from **paths to YAML snapshots** and nothing else. It
loads each through :func:`nl2vf.harness.load_harness_spec`, digests the bytes, and refuses:

* an arm with no snapshot (there is no default, and no code path that synthesizes one);
* two distinct arms whose snapshots are byte-identical. That one is subtle and important: if
  an optimizer silently failed to write its mutation back, B2's snapshot is still A's, and
  B2's "result" is a second measurement of A. Both arms would plot, the delta would be pure
  noise, and a reader would see two arms where there is one. SPEC.md invariant 1 requires the
  write-back; identical digests are the evidence it did not happen;
* :attr:`VariantId.ORACLE_CEILING`, which is a post-hoc rescoring and has no harness.

Why there is a localhost HTTP server at all
-------------------------------------------

SPEC.md §6 asked for one because it believed ``neatlogs evals run`` could only execute a
JavaScript module, making an out-of-process hop unavoidable. §9.10 (PREFLIGHT §8.3, §9.13)
disproved that: the CLI branches on ``extname(file) === ".py"`` and runs Python task files
natively, so :mod:`bench.eval_task` calls :class:`VariantWorker` **in-process** and the HTTP
hop is not on the critical path.

It is kept, optional and off by default, for the two jobs it is actually good at: driving a
variant from a non-Python harness (a JS task file, ``curl``, a notebook) and isolating a
long-lived model client from a short-lived evaluator process. :class:`BenchWorkerServer` binds
loopback only and refuses any other interface -- it executes rollouts, and a rollout executor
reachable from the network is a remote code execution surface, not a convenience.

Execution is pluggable on purpose
---------------------------------

Running a rollout needs a compiled taskset (Agent 3) and the reward stack (Agent 3/4), which
land on separate branches. :class:`RolloutExecutor` is the seam. Two implementations ship:

* :class:`RecordedExecutor` replays recorded rollouts, so tests, chart rendering and CI need
  no inference, no network and no container.
* :class:`SubprocessVfExecutor` builds and runs the real ``vf-run`` invocation. Its argv
  builder is a pure function and is unit-tested offline -- including that
  ``--runtime.type subprocess`` is always present, because ``vf-run`` defaults to the Prime
  cloud runtime and we hold no key (§9.4, PREFLIGHT §2.3) -- while the subprocess call itself
  raises a named error until a compiled taskset exists to point it at. A stub that returned
  plausible rollouts would be strictly worse than one that refuses.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from nl2vf.contracts import (
    EXPERIMENTAL_VARIANTS,
    HarnessSpec,
    RolloutResult,
    VariantId,
)
from nl2vf.harness import load_harness_spec
from nl2vf.runtime.spec_adapter import initial_messages, openai_tools

__all__ = [
    "LOOPBACK_HOSTS",
    "BenchWorkerServer",
    "RecordedExecutor",
    "RolloutExecutor",
    "RolloutRequest",
    "SubprocessVfExecutor",
    "VariantRegistry",
    "VariantSnapshot",
    "VariantWorker",
    "VariantWorkerError",
    "build_vf_run_argv",
    "model_surface_digest",
]

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
"""The only interfaces :class:`BenchWorkerServer` will bind.

Not a hardening nicety. The worker exists to execute agent rollouts against a harness
artifact; exposing that off-host would publish an unauthenticated code-execution endpoint.
"""


class VariantWorkerError(RuntimeError):
    """Raised when an arm cannot be served from an artifact, or two arms are the same artifact."""


@dataclass(frozen=True, slots=True)
class VariantSnapshot:
    """One arm, as loaded from its ``harness_spec.yaml`` snapshot on disk."""

    variant: VariantId
    path: Path
    spec: HarnessSpec
    digest: str
    """SHA-256 over the snapshot's raw bytes. The *artifact's* identity."""

    surface_digest: str
    """SHA-256 over the rendered model-facing surface. The identity that actually differs.

    Computed through :mod:`nl2vf.runtime.spec_adapter` -- the one code path that turns
    ``harness_spec.yaml`` into a prompt, tool definitions and a retry plan -- so bench reads
    the arms exactly as the production agent and the compiled ``verifiers`` harness do. Two
    specs can differ in bytes (a comment, a provenance stamp, a version bump) and render
    identically, which is the case that matters: an optimizer that stamped a new revision
    without changing anything the model sees has produced a second copy of its parent, and the
    difference between the two arms is noise.
    """

    @property
    def harness_version(self) -> int:
        return self.spec.version

    @property
    def snapshot_dir(self) -> Path:
        return self.path.parent

    def describe(self) -> dict[str, Any]:
        """Receipt-shaped summary, safe to log and to embed in a report."""
        return {
            "variant": self.variant.value,
            "path": str(self.path),
            "harness_version": self.harness_version,
            "digest": self.digest,
            "surface_digest": self.surface_digest,
            "mutated_by": (
                self.spec.provenance.mutated_by.value if self.spec.provenance else None
            ),
            "tool_count": len(self.spec.tools),
            "validator_count": len(self.spec.pre_tool_validators),
            "exemplar_count": len(self.spec.exemplars),
        }


def model_surface_digest(spec: HarnessSpec) -> str:
    """SHA-256 over everything the model actually sees, rendered through the one shared path.

    The four inference-time surfaces SPEC.md §5 Subsystem F.3 names -- system prompt, tool
    schemas and descriptions, deterministic pre-tool guardrails plus retry logic, and
    failure-recovery exemplars -- in their rendered form rather than their stored form.

    Rendering goes through :mod:`nl2vf.runtime.spec_adapter`, never through a local copy of
    the same logic. A second renderer in bench would be a second definition of what an arm is,
    and invariant 1 exists precisely to prevent a measured harness and a served harness from
    drifting apart in a translation layer.
    """
    payload = {
        "messages": initial_messages(spec, ""),
        "tools": openai_tools(spec),
        "retry_policy": spec.retry_policy.model_dump(mode="json"),
        "pre_tool_validators": [v.model_dump(mode="json") for v in spec.pre_tool_validators],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class RolloutRequest:
    """One unit of work: run ``variant`` on ``task_id``, trial ``trial_index``."""

    variant: VariantId
    task_id: str
    trial_index: int
    taskset_dir: Path | None = None
    model: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


class RolloutExecutor(Protocol):
    """How a rollout actually gets run. The seam between bench and the rest of the pipeline."""

    def execute(self, snapshot: VariantSnapshot, request: RolloutRequest) -> RolloutResult:
        """Run one rollout of ``snapshot``'s harness on ``request``'s task."""
        ...


class VariantRegistry:
    """The arms, each bound to exactly one ``harness_spec.yaml`` snapshot.

    Construct with :meth:`from_paths`. Membership is fixed at construction: there is no
    ``register`` method, because an arm appearing midway through a matrix run is an arm whose
    rollouts do not cover the same grid as the others.
    """

    def __init__(self, snapshots: Mapping[VariantId, VariantSnapshot]) -> None:
        if not snapshots:
            raise VariantWorkerError(
                "VariantRegistry cannot be empty. An empty registry makes the holdout "
                "firewall 'run' over zero arms and report success, which is this project's "
                "signature failure in a new place: a verifier that passes because it had "
                "nothing to verify -- the `audit` that exited 0 on an empty directory, the "
                "`flush()` that returned True while every span failed. Build it with "
                "from_paths(), which refuses empty with a fuller explanation."
            )
        self._snapshots = dict(snapshots)

    @classmethod
    def from_paths(
        cls,
        paths: Mapping[VariantId, Path | str],
        *,
        allow_identical_snapshots: bool = False,
    ) -> VariantRegistry:
        """Load every arm's snapshot from disk.

        Args:
            paths: one ``harness_spec.yaml`` snapshot per arm.
            allow_identical_snapshots: permit two arms to share byte-identical YAML. Default
                ``False``; set it only when the duplication is the deliberate subject of the
                experiment (an A-vs-A null round, say), and never to work around an optimizer
                whose write-back failed.

        Raises:
            VariantWorkerError: if ``paths`` is empty, names the oracle line, points at a
                missing file, or -- unless explicitly allowed -- gives two arms the same
                artifact.
            FileNotFoundError: via :func:`nl2vf.harness.load_harness_spec`.
        """
        if not paths:
            raise VariantWorkerError(
                "no variant snapshots supplied. Every arm is defined by its "
                "harness_spec.yaml artifact (SPEC.md §3 invariant 1); there is no code path "
                "that synthesizes one."
            )
        if VariantId.ORACLE_CEILING in paths:
            raise VariantWorkerError(
                "VariantId.ORACLE_CEILING has no harness snapshot: it is a post-hoc "
                "rescoring of Variant B4's candidates with the withheld Layer 2 assertions, "
                "reported as a dashed reference line only (SPEC.md §6)."
            )

        loaded: dict[VariantId, VariantSnapshot] = {}
        for variant, raw_path in paths.items():
            path = Path(raw_path)
            if not path.is_file():
                raise VariantWorkerError(
                    f"variant {variant.value} points at {path}, which does not exist. An arm "
                    f"with no artifact cannot be run, and must not be reconstructed in code."
                )
            spec = load_harness_spec(path)
            loaded[variant] = VariantSnapshot(
                variant=variant,
                path=path,
                spec=spec,
                digest=hashlib.sha256(path.read_bytes()).hexdigest(),
                surface_digest=model_surface_digest(spec),
            )

        if not allow_identical_snapshots:
            by_surface: dict[str, list[VariantSnapshot]] = {}
            for snapshot in loaded.values():
                by_surface.setdefault(snapshot.surface_digest, []).append(snapshot)
            collisions = [
                sorted(group, key=lambda s: EXPERIMENTAL_VARIANTS.index(s.variant))
                for group in by_surface.values()
                if len(group) > 1
            ]
            if collisions:
                detail = "; ".join(
                    f"{[s.variant.value for s in group]} share model surface "
                    f"{group[0].surface_digest[:12]}… "
                    + (
                        "(byte-identical artifacts)"
                        if len({s.digest for s in group}) == 1
                        else "(artifacts differ only outside the model-facing surface -- a "
                        "version bump or provenance stamp with no mutation)"
                    )
                    for group in collisions
                )
                raise VariantWorkerError(
                    f"arms render an identical model-facing surface: {detail}. Two arms built "
                    f"from one surface are one arm measured twice: the delta between them is "
                    f"noise, and plotting both shows a comparison that does not exist. The "
                    f"usual cause is an optimizer that did not serialize its mutation back "
                    f"into harness_spec.yaml (SPEC.md §3 invariant 1). Pass "
                    f"allow_identical_snapshots=True only if the duplication is deliberate."
                )
        return cls(loaded)

    def __contains__(self, variant: object) -> bool:
        return variant in self._snapshots

    def __len__(self) -> int:
        return len(self._snapshots)

    @property
    def variants(self) -> list[VariantId]:
        """The registered arms in §6 reporting order."""
        return [v for v in EXPERIMENTAL_VARIANTS if v in self._snapshots]

    @property
    def missing_variants(self) -> list[VariantId]:
        """Arms §6 requires that have no snapshot here.

        Reported rather than ignored: a five-way matrix rendered with three arms, and no note
        saying which two are absent, reads as a complete result. Variant B4 is the live
        example -- ``best-of-n-judge`` needs a container judge runtime that can execute code
        and raises on ``subprocess`` (PREFLIGHT §10.4, SPEC.md §9.16), so it may legitimately
        be absent and must be labelled NOT RUN rather than dropped.
        """
        return [v for v in EXPERIMENTAL_VARIANTS if v not in self._snapshots]

    def snapshot(self, variant: VariantId) -> VariantSnapshot:
        """The snapshot for ``variant``.

        Raises:
            VariantWorkerError: if the arm is not registered. Never falls back to another
                arm's artifact.
        """
        try:
            return self._snapshots[variant]
        except KeyError:
            raise VariantWorkerError(
                f"variant {variant.value} has no registered harness snapshot (registered: "
                f"{[v.value for v in self.variants]})"
            ) from None

    def describe(self) -> dict[str, Any]:
        """Per-arm receipts plus the absent arms, for the matrix report's provenance block."""
        return {
            "variants": {v.value: self.snapshot(v).describe() for v in self.variants},
            "missing_variants": [v.value for v in self.missing_variants],
        }


class VariantWorker:
    """Executes rollouts for registered arms. The in-process entrypoint bench actually uses."""

    def __init__(self, registry: VariantRegistry, executor: RolloutExecutor) -> None:
        self._registry = registry
        self._executor = executor

    @property
    def registry(self) -> VariantRegistry:
        return self._registry

    def run(self, request: RolloutRequest) -> RolloutResult:
        """Run one rollout, checking that what came back describes what was asked for.

        The post-conditions matter more than they look. An executor that returned a rollout
        for a different task, arm or harness revision would be silently averaged into the
        wrong cell, and the resulting matrix would be internally consistent and wrong.
        """
        snapshot = self._registry.snapshot(request.variant)
        result = self._executor.execute(snapshot, request)
        if result.variant is not request.variant:
            raise VariantWorkerError(
                f"executor returned a rollout for variant {result.variant.value} in response "
                f"to a request for {request.variant.value}"
            )
        if result.task_id != request.task_id:
            raise VariantWorkerError(
                f"executor returned a rollout for task {result.task_id!r} in response to a "
                f"request for {request.task_id!r}"
            )
        if result.trial_index != request.trial_index:
            raise VariantWorkerError(
                f"executor returned trial_index {result.trial_index} for a request for "
                f"{request.trial_index}; the k repeats would stop being k distinct repeats"
            )
        if result.harness_version != snapshot.harness_version:
            raise VariantWorkerError(
                f"executor returned harness_version {result.harness_version} for variant "
                f"{request.variant.value}, whose snapshot {snapshot.path} is version "
                f"{snapshot.harness_version}. The rollout did not run the artifact this arm "
                f"is defined by (SPEC.md §3 invariant 1)."
            )
        return result


class RecordedExecutor:
    """Replays recorded rollouts. The offline path for tests, CI and chart rendering.

    Keyed on ``(variant, task_id, trial_index)``, and a miss raises rather than improvising:
    a recorded executor that invented a rollout would turn a missing fixture into a silent
    data point, and the whole reason the fixtures exist is to make the numbers auditable.
    """

    def __init__(self, rollouts: Iterable[RolloutResult]) -> None:
        self._by_key: dict[tuple[VariantId, str, int], RolloutResult] = {}
        for rollout in rollouts:
            key = (rollout.variant, rollout.task_id, rollout.trial_index)
            if key in self._by_key:
                raise VariantWorkerError(
                    f"two recorded rollouts for {key}; the replay would be ambiguous"
                )
            self._by_key[key] = rollout

    def execute(self, snapshot: VariantSnapshot, request: RolloutRequest) -> RolloutResult:
        key = (request.variant, request.task_id, request.trial_index)
        try:
            return self._by_key[key]
        except KeyError:
            raise VariantWorkerError(
                f"no recorded rollout for {key} (snapshot {snapshot.path}). Refusing to "
                f"synthesize one: a fabricated rollout is indistinguishable from a measured "
                f"one once it is in the mean."
            ) from None


def build_vf_run_argv(
    *,
    taskset_dir: Path | str,
    env_id: str,
    num_rollouts: int,
    include_ids_file: Path | str,
    model: str,
    base_url: str | None = None,
    extra: Sequence[str] = (),
) -> list[str]:
    """Build the ``vf-run`` argv for a holdout rollout batch. Pure, so it can be tested offline.

    Three things are non-negotiable and are asserted rather than documented:

    * ``--runtime.type subprocess``. ``vf-run`` defaults to the **Prime cloud** runtime and
      exits with ``not authenticated with prime`` (PREFLIGHT §2.3); we hold no key, and a run
      that silently fell back to a paid cloud runtime is exactly the kind of surprise this
      project's spend ceiling exists to prevent.
    * ``--select.include.files.ids``. The holdout id file is the CLI-boundary expression of
      invariant 2, and it is an **inclusion** list here: bench evaluates the frozen 40% and
      nothing else.
    * ``-r <k>``. ``vf-run``'s default is 1 rollout, which would turn ``pass^5`` into
      ``pass@1`` with no error anywhere.

    Returns the argv list; it is never shell-interpolated by this function.
    """
    if num_rollouts < 1:
        raise ValueError(f"num_rollouts must be at least 1, got {num_rollouts}")
    include_path = Path(include_ids_file)
    if not include_path.is_file():
        raise ValueError(
            f"include_ids_file {include_path} does not exist; without the holdout id file "
            f"vf-run would evaluate the whole taskset, compile split included"
        )

    argv = [
        "vf-run",
        str(taskset_dir),
        "--env.id",
        env_id,
        "--runtime.type",
        "subprocess",
        "-r",
        str(num_rollouts),
        "--select.include.files.ids",
        str(include_path),
        "--model",
        model,
    ]
    if base_url:
        argv += ["--base-url", base_url]
    argv += list(extra)
    return argv


@dataclass(frozen=True, slots=True)
class SubprocessVfExecutor:
    """Runs a rollout through ``vf-run --runtime.type subprocess``.

    Deliberately unfinished in one respect, and loud about it: parsing ``vf-run``'s rollout
    output into :class:`~nl2vf.contracts.RolloutResult` requires a compiled taskset to observe
    the output shape of, and none exists on ``main`` yet (Agent 3's compiler is on a separate
    branch). :meth:`execute` therefore raises a named error rather than returning something
    plausible. :func:`build_vf_run_argv` -- the part that can be verified without a taskset,
    and the part that carries the two flags whose absence costs money or invalidates the
    holdout -- is pure and tested.
    """

    env_id: str
    include_ids_file: Path
    model: str
    base_url: str | None = None
    timeout_s: float = 900.0

    def argv_for(self, snapshot: VariantSnapshot, request: RolloutRequest) -> list[str]:
        """The exact argv this executor would run. Inspectable without running anything."""
        if request.taskset_dir is None:
            raise ValueError(
                f"RolloutRequest for {request.variant.value}/{request.task_id} has no "
                f"taskset_dir; vf-run needs a compiled taskset to execute"
            )
        return build_vf_run_argv(
            taskset_dir=request.taskset_dir,
            env_id=self.env_id,
            num_rollouts=1,
            include_ids_file=self.include_ids_file,
            model=request.model or self.model,
            base_url=self.base_url,
            extra=["--select.include.ids", request.task_id],
        )

    def execute(self, snapshot: VariantSnapshot, request: RolloutRequest) -> RolloutResult:
        argv = self.argv_for(snapshot, request)
        raise NotImplementedError(
            "SubprocessVfExecutor cannot yet parse vf-run output into a RolloutResult: no "
            "compiled taskset exists on main to observe the output shape of (Agent 3's "
            "compiler, PR #7). The invocation it would run is:\n  "
            + shlex.join(argv)
            + "\nRun bench with RecordedExecutor until a taskset lands. Returning a "
            "plausible rollout here would put fabricated numbers into the matrix, which is "
            "worse than this error."
        )

    def probe(self) -> subprocess.CompletedProcess[str]:
        """Check ``vf-run --help`` is callable. The one thing this executor can verify today."""
        return subprocess.run(  # noqa: S603 - fixed argv, no shell, no user input
            ["vf-run", "--help"],
            capture_output=True,
            text=True,
            timeout=self.timeout_s,
            check=False,
        )


class _WorkerRequestHandler(BaseHTTPRequestHandler):
    """Minimal JSON handler. Three routes, no framework, no static files, no templating."""

    server_version = "nl2vf-bench-worker/1.0"
    worker: VariantWorker

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        """Silence the default stderr access log; the matrix run owns the console."""

    def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "variants": len(self.worker.registry)})
        elif self.path == "/variants":
            self._send_json(200, self.worker.registry.describe())
        else:
            self._send_json(404, {"error": f"no route {self.path!r}"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        if self.path != "/rollout":
            self._send_json(404, {"error": f"no route {self.path!r}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            request = RolloutRequest(
                variant=VariantId(payload["variant"]),
                task_id=str(payload["task_id"]),
                trial_index=int(payload["trial_index"]),
                taskset_dir=Path(payload["taskset_dir"]) if payload.get("taskset_dir") else None,
                model=payload.get("model"),
                extra=payload.get("extra") or {},
            )
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"bad rollout request: {exc}"})
            return
        try:
            result = self.worker.run(request)
        except (VariantWorkerError, NotImplementedError) as exc:
            self._send_json(422, {"error": str(exc)})
            return
        self._send_json(200, json.loads(result.model_dump_json()))


class BenchWorkerServer:
    """Loopback-only HTTP wrapper around :class:`VariantWorker`. Optional (see module docstring).

    Use as a context manager; :attr:`port` is the bound port, so ``port=0`` picks a free one
    and tests need no fixed port.
    """

    def __init__(self, worker: VariantWorker, *, host: str = "127.0.0.1", port: int = 0) -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"BenchWorkerServer refuses to bind {host!r}: it executes agent rollouts, so "
                f"anything but {sorted(LOOPBACK_HOSTS)} publishes an unauthenticated "
                f"code-execution endpoint"
            )
        handler = type("_BoundHandler", (_WorkerRequestHandler,), {"worker": worker})
        self._httpd = ThreadingHTTPServer((host, port), handler)
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[0], self.port
        return f"http://{host}:{port}"

    def start(self) -> BenchWorkerServer:
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def __enter__(self) -> BenchWorkerServer:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.stop()
