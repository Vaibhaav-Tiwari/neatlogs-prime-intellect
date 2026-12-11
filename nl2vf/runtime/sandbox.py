"""Rootless process isolation: real egress denial without a container runtime.

Why this exists: AO sandboxes expose no usable container runtime (the Docker socket is
``root:docker`` 0660 and the worker is in no extra groups; ``sudo`` needs a password), so
``--runtime.type docker`` is unavailable and ``prime`` needs credentials we do not have.
``verifiers``' ``subprocess`` runtime works but enforces *nothing*: ``SubprocessConfig``
has a single field (``type``) and does not inherit ``NetworkPolicyConfig``, so SPEC.md
§5 Subsystem C Tier 4 ("no external network leakage") was simply not enforced. Evidence
and measurements: ``docs/PREFLIGHT.md`` §12.

What this module provides, measured rather than assumed:

* **Default-deny egress.** A command wrapped by :meth:`Sandbox.wrap` runs in a fresh
  network namespace entered via unprivileged ``unshare --user --map-root-user --net``.
  Both DNS and raw-IP egress fail. Bare ``unshare --net`` is denied in this sandbox;
  nesting it inside a *user* namespace is what makes it available to a non-root user.
* **An explicit route allowlist.** A fresh netns has its own loopback, so host-loopback
  services -- the ``verifiers`` interception server and MCP toolset servers -- would be
  unreachable and the agent could not even call the model. :class:`Sandbox` therefore
  bridges each allowlisted route over a **UNIX domain socket**, which crosses a network
  namespace because it is a filesystem object rather than a network one, and re-exposes
  it inside the namespace on the same loopback port. Nothing not on the allowlist is
  reachable.
* **Filesystem isolation.** :meth:`Sandbox.wrap` can add ``--mount``, under which
  ``mount --bind`` and ``mount -t tmpfs`` work rootlessly and do not affect the host
  view, so a grading step can be handed a fresh empty filesystem at a chosen path.

What it deliberately does **not** provide: it cannot materialize an arbitrary OCI
image. Anything that needs a task image must fail loudly rather than silently run
unisolated -- see :class:`nl2vf.runtime.backend.RootlessBackend`, whose
``SUPPORTS_TASK_IMAGES`` is ``False`` for exactly this reason.

Requires ``unshare`` (util-linux) and ``socat``. :func:`isolation_support` reports what
is actually available on the current host; callers should treat a missing capability as
a hard error, never as a silent downgrade.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlsplit

__all__ = [
    "IsolationSupport",
    "IsolationUnavailable",
    "Route",
    "Sandbox",
    "default_system_paths",
    "isolation_support",
    "parse_route",
]

_UNSHARE_BASE = ("unshare", "--user", "--map-root-user")
_RELAY_STARTUP_TIMEOUT_SECONDS = 10.0
_RELAY_POLL_SECONDS = 0.05


class IsolationUnavailable(RuntimeError):
    """The host cannot provide the isolation that was asked for.

    Raised rather than degrading, so a caller never believes a policy is enforced when
    it is not.
    """


@dataclass(frozen=True)
class IsolationSupport:
    """What this host can actually enforce, probed by running the real thing."""

    unshare: bool
    socat: bool
    user_namespace: bool
    network_namespace: bool
    mount_namespace: bool
    pid_namespace: bool = False
    pivot_root: bool = False
    detail: str = ""

    @property
    def can_deny_egress(self) -> bool:
        return self.unshare and self.user_namespace and self.network_namespace

    @property
    def can_allowlist_routes(self) -> bool:
        return self.can_deny_egress and self.socat

    @property
    def can_isolate_filesystem(self) -> bool:
        """A mount namespace: enough for tmpfs/bind mounts that do not touch the host."""
        return self.unshare and self.user_namespace and self.mount_namespace

    @property
    def can_restrict_filesystem(self) -> bool:
        """`pivot_root` into a declared task view, so the host filesystem is *absent*.

        Stronger than :attr:`can_isolate_filesystem`, and the one that matters for
        anti-tampering: without it a solver can read Layer 2 withheld assertions and
        credentials straight off the host.
        """
        return self.can_isolate_filesystem and self.pivot_root

    @property
    def can_isolate_pids(self) -> bool:
        """A PID namespace plus a fresh `/proc`, so host processes are invisible."""
        return self.unshare and self.user_namespace and self.pid_namespace and self.mount_namespace


def _probe(extra: Sequence[str]) -> bool:
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [*_UNSHARE_BASE, *extra, "true"],
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def isolation_support() -> IsolationSupport:
    """Probe the host's rootless isolation capabilities by exercising them.

    Cheap (three ``unshare ... true`` calls) and honest: it reports what succeeded, not
    what the kernel claims to offer.
    """
    has_unshare = shutil.which("unshare") is not None
    has_socat = shutil.which("socat") is not None
    if not has_unshare:
        return IsolationSupport(
            unshare=False,
            socat=has_socat,
            user_namespace=False,
            network_namespace=False,
            mount_namespace=False,
            detail="unshare (util-linux) is not on PATH",
        )
    user_ns = _probe(())
    mount_ns = user_ns and _probe(("--mount",))
    return IsolationSupport(
        unshare=True,
        socat=has_socat,
        user_namespace=user_ns,
        network_namespace=user_ns and _probe(("--net",)),
        mount_namespace=mount_ns,
        pid_namespace=user_ns and _probe(("--pid", "--fork")),
        pivot_root=mount_ns and shutil.which("pivot_root") is not None,
        detail="probed via unshare",
    )


@dataclass(frozen=True)
class Route:
    """A host TCP endpoint that stays reachable inside an otherwise sealed namespace."""

    host: str
    port: int

    @property
    def key(self) -> str:
        return f"{self.host}:{self.port}"


def parse_route(target: str) -> Route:
    """Parse a framework route into a :class:`Route`.

    ``verifiers`` passes routes to ``RuntimeBackend.prepare_execution`` as URLs
    (``http://127.0.0.1:41337``), but ``host:port`` is accepted too so the backend can
    add endpoints it knows directly.
    """
    candidate = target.strip()
    if "//" in candidate:
        parts = urlsplit(candidate)
        host, port = parts.hostname, parts.port
        if port is None and parts.scheme in ("http", "https"):
            port = 80 if parts.scheme == "http" else 443
    else:
        head, _, tail = candidate.rpartition(":")
        host, port = (head or None), (int(tail) if tail.isdigit() else None)
    if not host or port is None:
        raise ValueError(
            f"cannot parse {target!r} as a route; expected a URL with a port "
            f"(http://127.0.0.1:8080) or host:port"
        )
    return Route(host=host, port=int(port))


_SYSTEM_CANDIDATES = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc", "/opt")


def default_system_paths() -> tuple[str, ...]:
    """Read-only host paths a restricted root needs in order to run an interpreter.

    Derived, not hardcoded: the standard system directories that exist, plus the running
    interpreter's own prefix and the real directory of its executable. On this host
    ``/usr/local/bin/python3`` is a shim for ``/opt/freestyle/python/bin/python3``, so a
    list that stopped at ``/usr`` produced ``exec: .../python3: not found`` -- the
    interpreter's prefix has to be discovered rather than assumed.
    """
    paths: list[str] = [path for path in _SYSTEM_CANDIDATES if Path(path).exists()]
    for extra in (sys.base_prefix, sys.prefix, str(Path(sys.executable).resolve().parent)):
        root = Path(extra)
        if not root.exists():
            continue
        # Skip anything already covered by a candidate above.
        if any(root == Path(p) or Path(p) in root.parents for p in paths):
            continue
        paths.append(str(root))
    return tuple(dict.fromkeys(paths))


@dataclass
class Sandbox:
    """Default-deny network isolation for child processes, with a route allowlist.

    Lifecycle::

        sandbox = Sandbox()
        sandbox.allow_routes(["http://127.0.0.1:41337"])   # interception, MCP, ...
        argv = sandbox.wrap(["python3", "agent.py"])        # sealed + allowlisted
        ...
        sandbox.close()

    Each allowlisted route gets a host-side ``socat`` bridging a UNIX socket to the real
    TCP endpoint. :meth:`wrap` prefixes the command with ``unshare --user
    --map-root-user --net`` and an in-namespace shell that brings up loopback, starts
    the namespace-side ``socat`` listeners on the same ports, and then ``exec``s the
    real command. Nothing outside the allowlist is reachable.

    Not thread-safe; one instance per runtime.
    """

    isolate_filesystem: bool = False
    """Also enter a mount namespace, so ``tmpfs``/bind mounts inside do not touch the host."""
    tmpfs_paths: tuple[str, ...] = ()
    """Absolute paths to mount a fresh empty ``tmpfs`` over (requires a mount namespace)."""

    task_view: tuple[str, ...] = ()
    """Host paths the command may see, read-write. Implies a restricted root.

    With this set, the command runs after ``pivot_root`` into a fresh ``tmpfs`` holding
    only :attr:`system_paths` (read-only) and these paths. **The rest of the host
    filesystem is absent, not merely unreadable** -- which is what stops a shell-capable
    solver reading Layer 2 withheld assertions or ``.env`` off the host (SPEC.md §5
    Subsystem D; measured in ``docs/PREFLIGHT.md`` §12.9)."""

    system_paths: tuple[str, ...] | None = None
    """Read-only host paths bound into the restricted root. ``None`` derives them from
    the running interpreter -- see :func:`default_system_paths`."""

    isolate_pids: bool = False
    """Enter a PID namespace with a fresh ``/proc``, so host processes are invisible."""

    env_allowlist: tuple[str, ...] | None = None
    """Environment variable names the command may inherit. ``None`` passes the parent
    environment through unchanged.

    The parent environment is where this project's only working Neatlogs credential
    lives, so an agent with a shell can read it out of ``/proc/self/environ`` unless the
    set handed to the child is an explicit allowlist. ``()`` passes nothing."""

    support: IsolationSupport = field(default_factory=isolation_support)

    _routes: dict[str, Route] = field(default_factory=dict, init=False, repr=False)
    _bridges: list[subprocess.Popen] = field(default_factory=list, init=False, repr=False)
    _socket_dir: Path | None = field(default=None, init=False, repr=False)
    _root_dir: Path | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate the request, then the host.

        Argument checks come first on purpose. A relative ``task_view`` path or an
        incoherent ``tmpfs_paths`` is a caller bug and should raise the same ``ValueError``
        on every machine; raising ``IsolationUnavailable`` first made the API's contract
        depend on whether the host happened to support namespaces, which is how two of
        this module's own tests passed locally and failed on a GitHub runner (no user
        namespaces there).
        """
        for path in (*self.task_view, *self.tmpfs_paths):
            if not path.startswith("/"):
                raise ValueError(f"paths must be absolute, got {path!r}")
        if self.tmpfs_paths and not self.isolate_filesystem:
            raise ValueError("tmpfs_paths requires isolate_filesystem=True (a mount namespace)")
        for name in self.env_allowlist or ():
            if not name.replace("_", "").isalnum():
                raise ValueError(f"env_allowlist names must be identifiers, got {name!r}")

        if not self.support.can_deny_egress:
            raise IsolationUnavailable(
                "rootless network isolation is unavailable on this host "
                f"(unshare={self.support.unshare}, user_ns={self.support.user_namespace}, "
                f"net_ns={self.support.network_namespace}); refusing to run unisolated. "
                "Use --runtime.type docker or prime, or drop the network policy."
            )
        if self.isolate_filesystem and not self.support.can_isolate_filesystem:
            raise IsolationUnavailable(
                "rootless mount isolation is unavailable on this host "
                f"(mount_ns={self.support.mount_namespace}); refusing to claim it."
            )
        if self.task_view and not self.support.can_restrict_filesystem:
            raise IsolationUnavailable(
                "a restricted task view needs a mount namespace and pivot_root "
                f"(mount_ns={self.support.mount_namespace}, "
                f"pivot_root={self.support.pivot_root}); refusing to claim filesystem "
                "isolation this host cannot provide. Drop task_view and keep withheld "
                "assertions off any solver-reachable path, or use a container runtime."
            )
        if self.isolate_pids and not self.support.can_isolate_pids:
            raise IsolationUnavailable(
                "PID isolation needs a PID namespace and a mount namespace for a fresh "
                f"/proc (pid_ns={self.support.pid_namespace}, "
                f"mount_ns={self.support.mount_namespace}); refusing to claim it."
            )

    # ------------------------------------------------------------------ allowlist

    @property
    def routes(self) -> list[Route]:
        return list(self._routes.values())

    def allow_routes(self, targets: Iterable[str | Route]) -> None:
        """Permit these host endpoints inside the namespace. Idempotent per endpoint."""
        if self._closed:
            raise RuntimeError("sandbox is closed")
        for target in targets:
            route = target if isinstance(target, Route) else parse_route(target)
            if route.key in self._routes:
                continue
            if not self.support.can_allowlist_routes:
                raise IsolationUnavailable(
                    "a route allowlist needs socat, which is not on PATH; without it the "
                    "namespace would be sealed away from the interception server and the "
                    "agent could not reach the model"
                )
            self._routes[route.key] = route
            self._start_bridge(route)

    def _socket_path(self, route: Route) -> Path:
        if self._socket_dir is None:
            # 0700 by mkdtemp: the bridge sockets are the one hole in the sandbox.
            self._socket_dir = Path(mkdtemp(prefix="nl2vf-routes-"))
        return self._socket_dir / f"{route.host.replace(':', '_')}-{route.port}.sock"

    def _start_bridge(self, route: Route) -> None:
        """Host side: UNIX socket -> the allowlisted TCP endpoint."""
        path = self._socket_path(route)
        if path.exists():
            path.unlink()
        argv = [
            "socat",
            f"UNIX-LISTEN:{path},fork,mode=600",
            f"TCP:{route.host}:{route.port}",
        ]
        bridge = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
            argv,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._bridges.append(bridge)
        deadline = time.monotonic() + _RELAY_STARTUP_TIMEOUT_SECONDS
        while not path.exists():
            if bridge.poll() is not None:
                raise IsolationUnavailable(
                    f"socat bridge for {route.key} exited with {bridge.returncode} before "
                    f"creating {path}"
                )
            if time.monotonic() > deadline:
                raise IsolationUnavailable(
                    f"socat bridge for {route.key} did not create {path} within "
                    f"{_RELAY_STARTUP_TIMEOUT_SECONDS}s"
                )
            time.sleep(_RELAY_POLL_SECONDS)

    # ----------------------------------------------------------------- execution

    def _restricted_root(self) -> Path:
        """A unique, writable mountpoint for the restricted root.

        Allocated with ``mkdtemp`` rather than a fixed path: ``/`` is not writable even
        as the mapped root of a user namespace (``mkdir /nl2vf-root`` -> permission
        denied), and a fixed name under ``/tmp`` would collide between concurrent
        sandboxes.
        """
        if self._root_dir is None:
            self._root_dir = Path(mkdtemp(prefix="nl2vf-root-"))
        return self._root_dir

    def _restricted_root_lines(self) -> list[str]:
        """Shell that pivots into a fresh root holding only the declared task view.

        Nothing runs here unless :attr:`task_view` is set. The order matters: ``/tmp`` is
        a fresh ``tmpfs`` and would shadow any task-view path beneath it, so the task
        view is bound *after* ``/tmp``. Found the hard way -- with the binds the other
        way round the command failed with ``No such file or directory`` on a path that
        had just been mounted.

        ``pivot_root`` then ``umount -l`` on the old root is what makes the host
        filesystem *absent* rather than merely unreadable; a chroot alone can be escaped
        by a process holding a descriptor outside it.
        """
        if not self.task_view:
            return []

        root = str(self._restricted_root())
        system = self.system_paths if self.system_paths is not None else default_system_paths()
        lines = [
            f"mkdir -p {root} || exit 125",
            f"mount -t tmpfs tmpfs {root} || exit 125",
        ]
        for path in system:
            if not Path(path).exists():
                continue  # filtered here, so the generated shell stays straight-line
            quoted = shlex.quote(path)
            target = shlex.quote(f"{root}{path}")
            lines += [
                f"mkdir -p {target} 2>/dev/null || true",
                # Read-only where the kernel allows it; a plain bind otherwise, so a
                # host that rejects `-o ro` degrades to writable rather than failing.
                f"mount --bind -o ro {quoted} {target} 2>/dev/null"
                f" || mount --bind {quoted} {target} 2>/dev/null || true",
            ]
        # /proc before the task view: a fresh proc is what hides host PIDs.
        lines += [
            f"mkdir -p {root}/proc {root}/dev {root}/tmp {root}/old || exit 125",
            f"mount -t proc proc {root}/proc 2>/dev/null || true",
            f"mount -t tmpfs tmpfs {root}/tmp || exit 125",
        ]
        for node in ("null", "zero", "urandom", "random"):
            lines.append(
                f"touch {root}/dev/{node} 2>/dev/null; "
                f"mount --bind /dev/{node} {root}/dev/{node} 2>/dev/null || true"
            )
        for path in self.task_view:
            quoted = shlex.quote(path)
            target = shlex.quote(f"{root}{path}")
            lines += [
                f"mkdir -p {target} || exit 125",
                f"mount --bind {quoted} {target} || exit 125",
            ]
        lines += [
            f"cd {root} || exit 125",
            "pivot_root . old || exit 125",
            # Detach the old root: without this the host tree stays reachable at /old.
            "umount -l /old 2>/dev/null || true",
            "rmdir /old 2>/dev/null || true",
        ]
        return lines

    def _inner_script(self, argv: Sequence[str]) -> str:
        """The shell run *inside* the namespace: loopback, mounts, relays, command, cleanup.

        Two details are load-bearing and were both found the hard way:

        * Every relay's stdio goes to ``/dev/null``. A backgrounded ``socat`` that
          inherits the captured stdout/stderr pipes holds them open after the real
          command exits, so ``subprocess.communicate()`` blocks until its timeout.
        * The command is **not** ``exec``'d. The shell stays alive to reap the relays
          and to propagate the command's exit status, because an ``exec``'d command
          leaves the relays orphaned and the network namespace alive with them.
        """
        lines = ["ip link set lo up 2>/dev/null || true"]
        for path in self.tmpfs_paths:
            quoted = shlex.quote(path)
            lines.append(f"mkdir -p {quoted} || exit 125")
            lines.append(f"mount -t tmpfs tmpfs {quoted} || exit 125")
        if self.isolate_pids and not self.task_view:
            # Entering a PID namespace is not enough: /proc is still the host's procfs,
            # so every host PID stays listed (147 of them) and their `environ` stays
            # readable. Without this the flag was a silent no-op unless `task_view`
            # happened to be set, which mounted a fresh /proc as part of the new root.
            lines.append("mount -t proc proc /proc || exit 125")
        lines += self._restricted_root_lines()

        relays = list(self._routes.values())
        if relays:
            lines.append("relays=''")
        for route in relays:
            socket_path = shlex.quote(str(self._socket_path(route)))
            lines.append(
                f"socat TCP-LISTEN:{route.port},bind=127.0.0.1,fork,reuseaddr "
                f"UNIX-CONNECT:{socket_path} >/dev/null 2>&1 &"
            )
            lines.append('relays="$relays $!"')
        if relays:
            # Wait for every relay to accept before the command dials it.
            checks = " && ".join(
                f"(exec 3<>/dev/tcp/127.0.0.1/{route.port}) 2>/dev/null" for route in relays
            )
            lines += [
                "i=0",
                "while [ $i -lt 100 ]; do",
                f"  if {checks}; then break; fi",
                "  i=$((i+1)); sleep 0.05",
                "done",
            ]

        lines.append(shlex.join(argv))
        lines.append("status=$?")
        if relays:
            lines.append("kill $relays 2>/dev/null || true")
        lines.append("exit $status")
        return "\n".join(lines)

    def _env_stage(self, rest: str) -> str:
        """Stage 0: replace **this shell's own** environment, then run ``rest``.

        Scrubbing only the final command is not enough, and the gap was a live
        credential leak. ``wrap()`` produces ``unshare ... sh -c <script>``, and on the
        real backend path ``SubprocessBackend.run`` hands that ``sh`` the whole of
        ``os.environ``. With a PID namespace that ``sh`` is **PID 1**, so an agent whose
        own environment was correctly reduced to three variables still recovered all 70
        host variables -- ``NEATLOGS_PROJECT_AUTH_KEY`` among them -- from
        ``/proc/1/environ``.

        The fix is ``exec env -i``: ``exec`` replaces the process image while keeping the
        PID, so PID 1's ``environ`` becomes the allowlisted set and nothing in the tree
        below it ever sees the host's. It is done in the shell rather than in Python for
        the same reason the leaf scrub was -- ``SubprocessBackend`` builds the child
        environment itself -- and the values are read here, at runtime, so a credential
        the caller passed deliberately per-call (a model key) still survives if it is
        allowlisted.

        Each name is guarded with ``${N+x}`` so an unset variable is omitted rather than
        forwarded as empty, which would mask a missing value as a set-but-blank one.
        """
        keep = list(dict.fromkeys((*(self.env_allowlist or ()), "PATH")))
        lines = ["set --"]
        for name in keep:
            lines.append(f'if [ "${{{name}+x}}" = x ]; then set -- "$@" "{name}=${name}"; fi')
        lines.append(f'exec env -i "$@" sh -c {shlex.quote(rest)}')
        return "\n".join(lines)

    def wrap(self, argv: Sequence[str]) -> list[str]:
        """``argv``, rewritten to run sealed inside the namespace."""
        if self._closed:
            raise RuntimeError("sandbox is closed")
        if not argv:
            raise ValueError("argv must not be empty")
        namespaces = ["--net"]
        if self.isolate_filesystem or self.task_view or self.isolate_pids:
            # A restricted root and a fresh /proc both need a mount namespace.
            namespaces.append("--mount")
        if self.isolate_pids or self.task_view:
            # --fork is required: unshare must not itself become PID 1.
            namespaces += ["--pid", "--fork"]
        script = self._inner_script(argv)
        if self.env_allowlist is not None:
            # Stage 0 re-execs this shell with a scrubbed environment before anything
            # else runs, so PID 1 never holds the host's variables (see _env_stage).
            script = self._env_stage(script)
        return [*_UNSHARE_BASE, *namespaces, "sh", "-c", script]

    def child_env(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        """The environment to hand the command, reduced to :attr:`env_allowlist`.

        ``env_allowlist=None`` passes ``base`` through unchanged. Otherwise only the
        named variables survive, which is the only way to keep a shell-capable agent
        from reading credentials out of its own ``/proc/self/environ``: the namespace
        work above isolates the network, filesystem and PIDs, but a child inherits its
        parent's environment regardless.

        ``PATH`` is always kept when present -- without it the restricted root cannot
        find an interpreter, and the failure looks like a packaging bug rather than a
        policy decision.
        """
        source = dict(os.environ if base is None else base)
        if self.env_allowlist is None:
            return source
        keep = {*self.env_allowlist, "PATH"}
        return {name: value for name, value in source.items() if name in keep}

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout: float | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Convenience: run ``argv`` sealed and capture its output. Used by tests."""
        return subprocess.run(  # noqa: S603 - argv built by wrap(), no shell
            self.wrap(argv),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**self.child_env(), **(env or {})},
            check=False,
        )

    # ------------------------------------------------------------------ teardown

    def close(self) -> None:
        """Stop every bridge and remove the socket directory. Idempotent."""
        self._closed = True
        for bridge in self._bridges:
            if bridge.poll() is None:
                bridge.terminate()
        for bridge in self._bridges:
            try:
                bridge.wait(timeout=5)
            except subprocess.TimeoutExpired:
                bridge.kill()
        self._bridges.clear()
        self._routes.clear()
        if self._socket_dir is not None:
            shutil.rmtree(self._socket_dir, ignore_errors=True)
            self._socket_dir = None
        if self._root_dir is not None:
            # The mounts live in a namespace that is already gone; only the empty
            # mountpoint remains on the host.
            shutil.rmtree(self._root_dir, ignore_errors=True)
            self._root_dir = None

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
