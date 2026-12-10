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
import socketserver
import threading
from collections.abc import Iterator

import pytest

from nl2vf.runtime.sandbox import (
    IsolationUnavailable,
    Route,
    Sandbox,
    isolation_support,
    parse_route,
)

SUPPORT = isolation_support()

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
