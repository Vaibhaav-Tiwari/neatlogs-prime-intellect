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
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp
from urllib.parse import urlsplit

__all__ = [
    "IsolationSupport",
    "IsolationUnavailable",
    "Route",
    "Sandbox",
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
    detail: str = ""

    @property
    def can_deny_egress(self) -> bool:
        return self.unshare and self.user_namespace and self.network_namespace

    @property
    def can_allowlist_routes(self) -> bool:
        return self.can_deny_egress and self.socat

    @property
    def can_isolate_filesystem(self) -> bool:
        return self.unshare and self.user_namespace and self.mount_namespace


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
    return IsolationSupport(
        unshare=True,
        socat=has_socat,
        user_namespace=user_ns,
        network_namespace=user_ns and _probe(("--net",)),
        mount_namespace=user_ns and _probe(("--mount",)),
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
    support: IsolationSupport = field(default_factory=isolation_support)

    _routes: dict[str, Route] = field(default_factory=dict, init=False, repr=False)
    _bridges: list[subprocess.Popen] = field(default_factory=list, init=False, repr=False)
    _socket_dir: Path | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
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
        if self.tmpfs_paths and not self.isolate_filesystem:
            raise ValueError("tmpfs_paths requires isolate_filesystem=True (a mount namespace)")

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

    def wrap(self, argv: Sequence[str]) -> list[str]:
        """``argv``, rewritten to run sealed inside the namespace."""
        if self._closed:
            raise RuntimeError("sandbox is closed")
        if not argv:
            raise ValueError("argv must not be empty")
        namespaces = ["--net"]
        if self.isolate_filesystem:
            namespaces.append("--mount")
        return [*_UNSHARE_BASE, *namespaces, "sh", "-c", self._inner_script(argv)]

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
            env={**os.environ, **(env or {})},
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

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
