"""Rootless isolation: prove egress is actually denied, not merely configured.

These tests run real child processes through ``unshare``; they need no container, no
inference and no optional extras. Where the host cannot provide a capability they skip
rather than pass vacuously -- a green run here must mean the isolation genuinely held.

The property under test is SPEC.md §5 Subsystem C Tier 4 ("no external network
leakage"), which ``verifiers``' subprocess runtime cannot enforce at all
(``docs/PREFLIGHT.md`` §12.2).
"""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from nl2vf.runtime.sandbox import (
    IsolationSupport,
    IsolationUnavailable,
    Route,
    Sandbox,
    isolation_support,
    parse_route,
)

SUPPORT = isolation_support()

# Pure-policy tests must not depend on the host: GitHub runners have no user
# namespaces, so a real `Sandbox(...)` raises there. This synthetic support lets those
# tests construct one anywhere. It is never used by a test that actually executes
# anything -- those are skip-marked on the real SUPPORT below.
FULL_SUPPORT = IsolationSupport(
    unshare=True,
    socat=True,
    user_namespace=True,
    network_namespace=True,
    mount_namespace=True,
    pid_namespace=True,
    pivot_root=True,
    detail="synthetic (tests)",
)

needs_netns = pytest.mark.skipif(
    not SUPPORT.can_deny_egress,
    reason=f"host cannot deny egress rootlessly: {SUPPORT}",
)
needs_routes = pytest.mark.skipif(
    not SUPPORT.can_allowlist_routes,
    reason=f"host cannot allowlist routes (needs socat): {SUPPORT}",
)
needs_mountns = pytest.mark.skipif(
    not SUPPORT.can_isolate_filesystem,
    reason=f"host cannot isolate the filesystem rootlessly: {SUPPORT}",
)

# Probes run *inside* the sandbox and print one line per checked property.
_EGRESS_PROBE = """
import socket
socket.setdefaulttimeout(5)
for label, target in (("DNS", ("example.com", 443)), ("RAWIP", ("1.1.1.1", 443))):
    try:
        conn = socket.create_connection(target)
        conn.close()
        print(f"{label}=ALLOWED")
    except Exception as exc:
        print(f"{label}=BLOCKED:{type(exc).__name__}")
"""


def _route_probe(port: int) -> str:
    return (
        "import urllib.request\n"
        "try:\n"
        f"    body = urllib.request.urlopen('http://127.0.0.1:{port}', timeout=5).read()\n"
        "    print(f'ROUTE=OK:{body.decode()}')\n"
        "except Exception as exc:\n"
        "    print(f'ROUTE=FAIL:{type(exc).__name__}')\n"
    )


@pytest.fixture
def host_service() -> Iterator[int]:
    """A tiny host-loopback HTTP service, standing in for the interception server."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
            self.send_response(200)
            self.send_header("Content-Length", "5")
            self.end_headers()
            self.wfile.write(b"ROUTE")

        def log_message(self, *args: object) -> None:
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield int(server.server_address[1])
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------- probing


def test_isolation_support_is_self_consistent() -> None:
    support = isolation_support()
    if support.can_deny_egress:
        assert support.unshare and support.user_namespace and support.network_namespace
    if support.can_allowlist_routes:
        assert support.can_deny_egress and support.socat
    if support.can_isolate_filesystem:
        assert support.unshare and support.user_namespace and support.mount_namespace


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("http://127.0.0.1:41337", Route("127.0.0.1", 41337)),
        ("http://127.0.0.1:41337/mcp/x?y=1", Route("127.0.0.1", 41337)),
        ("https://example.com:8443/path", Route("example.com", 8443)),
        ("http://example.com", Route("example.com", 80)),
        ("https://example.com", Route("example.com", 443)),
        ("127.0.0.1:9000", Route("127.0.0.1", 9000)),
    ],
)
def test_parse_route(target: str, expected: Route) -> None:
    assert parse_route(target) == expected


@pytest.mark.parametrize("target", ["", "not-a-route", "http://", "localhost"])
def test_parse_route_rejects_garbage(target: str) -> None:
    with pytest.raises(ValueError, match="cannot parse"):
        parse_route(target)


# ------------------------------------------------------------------ wrapping


@needs_netns
def test_wrap_enters_a_user_and_network_namespace() -> None:
    with Sandbox() as box:
        argv = box.wrap(["echo", "hi"])
    assert argv[:4] == ["unshare", "--user", "--map-root-user", "--net"]
    assert "--mount" not in argv


@needs_mountns
def test_wrap_adds_a_mount_namespace_when_asked() -> None:
    with Sandbox(isolate_filesystem=True) as box:
        assert "--mount" in box.wrap(["echo", "hi"])


@needs_netns
def test_wrap_rejects_empty_argv() -> None:
    with Sandbox() as box:
        with pytest.raises(ValueError, match="argv must not be empty"):
            box.wrap([])


@needs_netns
def test_wrap_quotes_arguments_safely() -> None:
    """argv crosses a shell boundary, so it must be quoted, not interpolated."""
    with Sandbox() as box:
        result = box.run(["printf", "%s\\n", "a b; rm -rf /tmp/nope", "$HOME"], timeout=120)
    assert result.returncode == 0
    assert result.stdout.splitlines() == ["a b; rm -rf /tmp/nope", "$HOME"]


@needs_netns
def test_tmpfs_paths_require_a_mount_namespace() -> None:
    with pytest.raises(ValueError, match="requires isolate_filesystem"):
        Sandbox(tmpfs_paths=("/tmp/whatever",))


# --------------------------------------------------------------- enforcement


@needs_netns
def test_external_egress_is_denied() -> None:
    """The core Tier 4 property: no DNS and no raw-IP egress."""
    with Sandbox() as box:
        result = box.run(["python3", "-I", "-c", _EGRESS_PROBE], timeout=120)
    assert result.returncode == 0, result.stderr
    lines = dict(line.split("=", 1) for line in result.stdout.split())
    assert lines["DNS"].startswith("BLOCKED"), result.stdout
    assert lines["RAWIP"].startswith("BLOCKED"), result.stdout


@needs_netns
def test_exit_status_propagates_through_the_sandbox() -> None:
    """A sealed command's exit code must survive the shell wrapper and relay teardown."""
    with Sandbox() as box:
        assert box.run(["sh", "-c", "exit 7"], timeout=120).returncode == 7
        assert box.run(["true"], timeout=120).returncode == 0


@needs_routes
def test_allowlisted_route_is_reachable_while_egress_stays_denied(host_service: int) -> None:
    """The reason the allowlist exists at all.

    A sealed netns has its own loopback, so without the UNIX-socket bridge the agent
    could not reach the interception server and would be unable to call the model.
    """
    with Sandbox() as box:
        box.allow_routes([f"http://127.0.0.1:{host_service}"])
        result = box.run(
            ["python3", "-I", "-c", _route_probe(host_service) + _EGRESS_PROBE], timeout=120
        )
    assert result.returncode == 0, result.stderr
    lines = dict(line.split("=", 1) for line in result.stdout.split())
    assert lines["ROUTE"] == "OK:ROUTE", result.stdout
    assert lines["DNS"].startswith("BLOCKED"), result.stdout
    assert lines["RAWIP"].startswith("BLOCKED"), result.stdout


@needs_netns
def test_a_host_service_is_unreachable_without_being_allowlisted(host_service: int) -> None:
    """Default deny: the allowlist is the only way in."""
    with Sandbox() as box:
        result = box.run(["python3", "-I", "-c", _route_probe(host_service)], timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith("ROUTE=FAIL"), result.stdout


@needs_routes
def test_allow_routes_is_idempotent(host_service: int) -> None:
    with Sandbox() as box:
        box.allow_routes([f"http://127.0.0.1:{host_service}"])
        box.allow_routes([f"http://127.0.0.1:{host_service}", Route("127.0.0.1", host_service)])
        assert box.routes == [Route("127.0.0.1", host_service)]


@needs_mountns
def test_tmpfs_gives_a_fresh_empty_filesystem_without_touching_the_host(
    tmp_path: object,
) -> None:
    """The grading-sandbox primitive: an empty fs over a path, invisible to the host."""
    from pathlib import Path

    target = Path(str(tmp_path)) / "artifacts"
    target.mkdir()
    (target / "solver_secret.txt").write_text("host-visible")

    with Sandbox(isolate_filesystem=True, tmpfs_paths=(str(target),)) as box:
        result = box.run(["sh", "-c", f"ls -A {target} | wc -l"], timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0", "tmpfs should present an empty directory"
    # The host view is untouched, so isolation was real rather than destructive.
    assert (target / "solver_secret.txt").read_text() == "host-visible"


# ------------------------------------------------------------------ lifecycle


@needs_routes
def test_close_stops_bridges_and_removes_sockets(host_service: int) -> None:
    box = Sandbox()
    box.allow_routes([f"http://127.0.0.1:{host_service}"])
    socket_dir = box._socket_dir  # noqa: SLF001 - asserting teardown of an internal
    assert socket_dir is not None and socket_dir.exists()
    box.close()
    assert not socket_dir.exists()
    assert box.routes == []
    box.close()  # idempotent


@needs_netns
def test_a_closed_sandbox_refuses_further_use() -> None:
    box = Sandbox()
    box.close()
    with pytest.raises(RuntimeError, match="closed"):
        box.wrap(["echo", "hi"])
    with pytest.raises(RuntimeError, match="closed"):
        box.allow_routes(["http://127.0.0.1:1"])


def test_sandbox_refuses_to_run_unisolated_when_unsupported() -> None:
    """The honesty requirement: never silently degrade to no isolation."""
    from dataclasses import replace

    unsupported = replace(SUPPORT, network_namespace=False, user_namespace=False)
    with pytest.raises(IsolationUnavailable, match="refusing to run unisolated"):
        Sandbox(support=unsupported)


def test_sandbox_refuses_to_claim_filesystem_isolation_it_lacks() -> None:
    from dataclasses import replace

    if not SUPPORT.can_deny_egress:
        pytest.skip("needs working network isolation to reach the mount check")
    unsupported = replace(SUPPORT, mount_namespace=False)
    with pytest.raises(IsolationUnavailable, match="refusing to claim it"):
        Sandbox(isolate_filesystem=True, support=unsupported)


# ------------------------------------------- filesystem / env / PID isolation

needs_restricted_fs = pytest.mark.skipif(
    not SUPPORT.can_restrict_filesystem,
    reason=f"host cannot pivot_root into a restricted view: {SUPPORT}",
)
needs_pidns = pytest.mark.skipif(
    not SUPPORT.can_isolate_pids,
    reason=f"host cannot isolate PIDs rootlessly: {SUPPORT}",
)

# Probes the three leaks that a network-only sandbox leaves open, and the two
# consequences that matter: a readable credential, and readable Layer 2 assertions.
_LEAK_PROBE = """
import json, os, pathlib
out = {}
secret = os.environ["PROBE_SECRET"]
try:
    out["withheld"] = pathlib.Path(secret).read_text().strip()
except Exception as exc:
    out["withheld"] = "DENIED"
try:
    pathlib.Path(secret).parent.joinpath("tamper").write_text("x")
    out["write_host"] = "ALLOWED"
except Exception:
    out["write_host"] = "DENIED"
out["pids"] = len([p for p in os.listdir("/proc") if p.isdigit()])
out["canary"] = os.environ.get("PROBE_CANARY", "ABSENT")
print(json.dumps(out))
"""


@pytest.fixture
def withheld(tmp_path: Path) -> Path:
    """A stand-in for a Layer 2 withheld assertion on the host filesystem."""
    verifier = tmp_path / "verifier"
    verifier.mkdir()
    target = verifier / "private_tests.py"
    target.write_text("ASSERT refunds == 1")
    return target


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    workspace = tmp_path / "task"
    workspace.mkdir()
    (workspace / "workspace.txt").write_text("solver may see this")
    return workspace


def _probe(box: Sandbox, withheld: Path) -> dict:
    import json

    result = box.run(
        ["python3", "-I", "-c", _LEAK_PROBE],
        timeout=180,
        env={"PROBE_SECRET": str(withheld), "PROBE_CANARY": "canary"},
    )
    assert result.returncode == 0, result.stderr[:400]
    return json.loads(result.stdout.strip().splitlines()[-1])


@needs_netns
def test_network_only_sandbox_leaves_the_host_readable(withheld: Path) -> None:
    """The baseline, recorded so the fix below has something to be measured against.

    A network-only sandbox isolates egress and nothing else: the host filesystem is
    readable *and writable*, so Layer 2 withheld assertions are reachable in practice.
    """
    with Sandbox() as box:
        seen = _probe(box, withheld)
    assert seen["withheld"] == "ASSERT refunds == 1"
    assert seen["write_host"] == "ALLOWED"
    assert seen["pids"] > 10


@needs_restricted_fs
@needs_pidns
def test_restricted_view_hides_withheld_assertions_and_the_host(
    withheld: Path, task_dir: Path
) -> None:
    """The anti-tampering property Gate 2B needs: the host is *absent*, not unreadable."""
    with Sandbox(task_view=(str(task_dir),), isolate_pids=True) as box:
        seen = _probe(box, withheld)
    assert seen["withheld"] == "DENIED"
    assert seen["write_host"] == "DENIED"
    # A fresh /proc in a PID namespace: the command and its shell, nothing else.
    assert seen["pids"] <= 4, seen


@needs_restricted_fs
def test_the_declared_task_view_is_readable_and_writable(task_dir: Path) -> None:
    """Isolation is useless if the task cannot reach its own workspace."""
    script = (
        "import pathlib;"
        f"p = pathlib.Path({str(task_dir)!r});"
        "print(sorted(q.name for q in p.iterdir()));"
        "(p / 'written').write_text('ok');"
        "print((p / 'written').read_text())"
    )
    with Sandbox(task_view=(str(task_dir),)) as box:
        result = box.run(["python3", "-I", "-c", script], timeout=180)
    assert result.returncode == 0, result.stderr[:400]
    assert "workspace.txt" in result.stdout
    assert "ok" in result.stdout
    # The write landed on the host path, so the task view is a real bind, not a copy.
    assert (task_dir / "written").read_text() == "ok"


@needs_restricted_fs
def test_system_paths_are_bound_read_only(task_dir: Path) -> None:
    script = (
        "import pathlib\n"
        "try:\n"
        "    pathlib.Path('/usr/nl2vf-tamper').write_text('x'); print('WRITABLE')\n"
        "except Exception as exc:\n"
        "    print('READONLY', type(exc).__name__)\n"
    )
    with Sandbox(task_view=(str(task_dir),)) as box:
        result = box.run(["python3", "-I", "-c", script], timeout=180)
    assert result.returncode == 0, result.stderr[:400]
    assert result.stdout.startswith("READONLY"), result.stdout


@needs_netns
def test_env_allowlist_drops_host_credentials() -> None:
    """The namespace work does nothing for the environment; this does.

    A shell-capable agent can read its own ``/proc/self/environ``, and the parent
    environment is where this project's only working Neatlogs credential lives.
    """
    script = "import json, os; print(json.dumps(sorted(os.environ)))"
    with Sandbox(env_allowlist=("HOME",)) as box:
        result = box.run(["python3", "-I", "-c", script], timeout=180)
    assert result.returncode == 0, result.stderr[:400]
    names = set(json.loads(result.stdout.strip().splitlines()[-1]))

    # The security property, which is what matters: nothing credential-shaped survives,
    # and the host variables that really do hold secrets here are gone.
    assert not any(
        token in name.upper()
        for name in names
        for token in ("TOKEN", "KEY", "SECRET", "PASSWORD", "AUTH")
    ), names
    assert "AO_CLOUD_WORKER_TOKEN_FILE" not in names
    assert "CLAUDE_CODE_MESSAGING_TOKEN" not in names

    # Only the allowlist survives inheritance. `sh` then adds a few of its own
    # (PWD/OLDPWD/SHLVL/_/LC_*), which were never inherited from the parent, so they
    # are excluded rather than asserted against.
    inherited = {
        name
        for name in names
        if name not in {"PWD", "OLDPWD", "SHLVL", "_"} and not name.startswith("LC_")
    }
    assert inherited == {"HOME", "PATH"}, inherited


def test_child_env_applies_the_allowlist() -> None:
    """Unit-level, and genuinely host-independent via ``FULL_SUPPORT``.

    An earlier version claimed to be host-independent while still calling the real
    constructor, so it passed locally and failed on a GitHub runner (no user namespaces).
    """
    base = {"KEEP": "1", "NEATLOGS_PROJECT_AUTH_KEY": "secret", "PATH": "/bin"}

    def sandbox(**kwargs: object) -> Sandbox:
        return Sandbox(support=FULL_SUPPORT, **kwargs)  # type: ignore[arg-type]

    assert sandbox(env_allowlist=("KEEP",)).child_env(base) == {"KEEP": "1", "PATH": "/bin"}
    # None means "inherit unchanged" -- the documented default, not a silent filter.
    assert sandbox().child_env(base) == base
    # An empty allowlist still keeps PATH, or the restricted root cannot exec anything.
    assert sandbox(env_allowlist=()).child_env(base) == {"PATH": "/bin"}


def test_task_view_requires_pivot_root_support(task_dir: Path) -> None:
    """Honesty rule: refuse rather than silently run without the isolation claimed."""
    from dataclasses import replace

    if not SUPPORT.can_deny_egress:
        pytest.skip("needs working network isolation to reach the filesystem check")
    unsupported = replace(SUPPORT, pivot_root=False)
    with pytest.raises(IsolationUnavailable, match="refusing to claim filesystem"):
        Sandbox(task_view=(str(task_dir),), support=unsupported)


def test_pid_isolation_is_refused_when_unavailable() -> None:
    from dataclasses import replace

    if not SUPPORT.can_deny_egress:
        pytest.skip("needs working network isolation to reach the PID check")
    unsupported = replace(SUPPORT, pid_namespace=False)
    with pytest.raises(IsolationUnavailable, match="refusing to claim it"):
        Sandbox(isolate_pids=True, support=unsupported)


def test_relative_paths_are_rejected() -> None:
    """A caller bug must raise the same way on every host, capable or not.

    Checked without ``FULL_SUPPORT`` on purpose: argument validation runs before the
    host-capability checks, so this is the assertion that pins that ordering.
    """
    with pytest.raises(ValueError, match="must be absolute"):
        Sandbox(task_view=("relative/path",))
    with pytest.raises(ValueError, match="requires isolate_filesystem"):
        Sandbox(tmpfs_paths=("/tmp/x",))
    with pytest.raises(ValueError, match="must be identifiers"):
        Sandbox(env_allowlist=("BAD;rm -rf /",))


@needs_netns
def test_env_scrub_survives_a_parent_that_passes_the_whole_host_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scrub must hold in the shell, not just in :meth:`Sandbox.run`.

    ``verifiers``' ``SubprocessBackend.run`` builds the child environment itself as
    ``os.environ`` minus ``*API_KEY*`` and merges the caller's ``env`` over it, so
    filtering the dict handed to it changes nothing -- and ``NEATLOGS_PROJECT_AUTH_KEY``
    does not match ``API_KEY``. This drives the wrapped argv directly with the full host
    environment, which is what that code path effectively does.
    """
    monkeypatch.setenv("NEATLOGS_PROJECT_AUTH_KEY", "SECRET-MUST-NOT-LEAK")
    monkeypatch.setenv("AO_CLOUD_WORKER_TOKEN_FILE", "/run/secrets/token")

    script = "import json, os; print(json.dumps(sorted(os.environ)))"
    with Sandbox(env_allowlist=("HOME",)) as box:
        argv = box.wrap(["python3", "-I", "-c", script])
        result = subprocess.run(  # noqa: S603 - argv from wrap(), no shell
            argv,
            capture_output=True,
            text=True,
            timeout=180,
            env=dict(os.environ),
            check=False,
        )
    assert result.returncode == 0, result.stderr[:400]
    names = set(json.loads(result.stdout.strip().splitlines()[-1]))
    assert "NEATLOGS_PROJECT_AUTH_KEY" not in names, names
    assert "AO_CLOUD_WORKER_TOKEN_FILE" not in names, names
    assert "SECRET-MUST-NOT-LEAK" not in result.stdout


# ------------------------------------- the whole process tree, not just the leaf

_PROC_ENVIRON_SWEEP = r"""
import json, os, pathlib, re
_CRED = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|AUTH", re.I)


# Whether the canary is recoverable from any readable environ. `os.access` is not
# usable as the guard: inside a user namespace the euid is mapped to root, so it
# answers True optimistically and the read then raises PermissionError. Attempting
# the read is the only honest test.
def _canary_found():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            continue
        if b"SANDBOX-CANARY-DO-NOT-LEAK" in raw:
            return True
    return False


found = {}
for pid in sorted(p for p in os.listdir("/proc") if p.isdigit()):
    try:
        raw = pathlib.Path(f"/proc/{pid}/environ").read_bytes().decode("utf-8", "replace")
    except OSError:
        continue
    names = [kv.split("=", 1)[0] for kv in raw.split("\0") if "=" in kv]
    creds = sorted(n for n in names if _CRED.search(n))
    if creds:
        found[pid] = creds
print(json.dumps({
    "own": sorted(os.environ),
    "cred_by_pid": found,
    "canary_recoverable": _canary_found(),
}))
"""


@needs_netns
def test_no_process_in_the_sandbox_holds_a_host_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The scrub must cover the whole process tree, not just the agent's own environ.

    Regression for a real leak: ``Sandbox.wrap`` builds
    ``unshare ... sh -c <script>``, and on the backend path ``SubprocessBackend.run``
    hands that ``sh`` the full ``os.environ``. The ``sh`` becomes **PID 1** inside the
    namespace, so an agent whose own environment was correctly scrubbed to three
    variables still recovered all 70 host variables -- including
    ``NEATLOGS_PROJECT_AUTH_KEY`` -- with one ``cat /proc/1/environ``.

    Driven through ``wrap()`` with the full host environment rather than
    ``Sandbox.run``, because ``Sandbox.run`` pre-scrubs via ``child_env`` and so cannot
    see this class of bug at all. That is exactly why the original tests missed it.
    """
    monkeypatch.setenv("NEATLOGS_PROJECT_AUTH_KEY", "SANDBOX-CANARY-DO-NOT-LEAK")
    monkeypatch.setenv("AO_CLOUD_WORKER_TOKEN_FILE", "/run/secrets/token")

    with Sandbox(env_allowlist=("HOME",)) as box:
        argv = box.wrap(["python3", "-I", "-c", _PROC_ENVIRON_SWEEP])
        result = subprocess.run(  # noqa: S603 - argv from wrap(), no shell
            argv,
            capture_output=True,
            text=True,
            timeout=180,
            env=dict(os.environ),
            check=False,
        )
    assert result.returncode == 0, result.stderr[:500]
    seen = json.loads(result.stdout.strip().splitlines()[-1])

    assert seen["cred_by_pid"] == {}, (
        f"a process inside the sandbox still holds host credentials: {seen['cred_by_pid']}"
    )
    assert seen["canary_recoverable"] is False, "the canary was recoverable from /proc"


@needs_pidns
def test_isolate_pids_alone_hides_host_processes() -> None:
    """``isolate_pids=True`` must work standalone, not only alongside ``task_view``.

    It silently did nothing on its own: the namespace was entered but the fresh ``/proc``
    was mounted only on the restricted-root path, so ``/proc`` still showed the host's
    procfs and 147 PIDs -- a security option reporting as set while doing nothing, which
    is also what made the credential sweep above recoverable.
    """
    probe = "import os; print(len([p for p in os.listdir('/proc') if p.isdigit()]))"
    with Sandbox(isolate_pids=True) as box:
        result = box.run(["python3", "-I", "-c", probe], timeout=180)
    assert result.returncode == 0, result.stderr[:400]
    visible = int(result.stdout.strip().splitlines()[-1])
    assert visible <= 4, f"{visible} PIDs visible; the fresh /proc was not mounted"
