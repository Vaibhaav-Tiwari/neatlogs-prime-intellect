"""The custom rootless ``verifiers`` runtime: honest flags, real enforcement.

Needs the ``verifiers`` extra (``uv sync --extra verifiers``); skipped otherwise. The
isolation mechanism itself is covered dependency-free in ``test_sandbox.py``.

The point of these tests is the *honesty* of the capability declaration. A backend that
claims ``SUPPORTS_TASK_IMAGES`` would make ``ScoringConfig(mode="isolated")`` appear to
work while the "fresh" grading sandbox silently shared the solver's filesystem, voiding
the Layer 2 anti-tampering guarantee (SPEC.md §5 Subsystem D). So the flags are asserted
here as deliberate contract, not incidental defaults.
"""

from __future__ import annotations

import asyncio
import importlib.util

import pytest

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None

NEEDS_VF = "needs `verifiers` installed: uv sync --locked (PREFLIGHT 12.9a)"
"""Why a test skipped. `verifiers` installs under a bare sync since #7 put it in
`[tool.uv] default-groups`, so in CI this reason should never appear."""
pytestmark = pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)

if HAS_VERIFIERS:
    import verifiers.v1 as vf
    from verifiers.v1.configs.runtime import NetworkPolicyConfig
    from verifiers.v1.runtimes import backend_cls

    from nl2vf.runtime.backend import RootlessBackend, RootlessRuntimeConfig
    from nl2vf.runtime.sandbox import isolation_support

IMPORT_PATH = "nl2vf.runtime.backend.RootlessBackend"


def _config(**kwargs: object) -> RootlessRuntimeConfig:
    return RootlessRuntimeConfig(import_path=IMPORT_PATH, **kwargs)


# ----------------------------------------------------------------- honest flags


def test_capability_flags_are_honest() -> None:
    """Each False is load-bearing; see the module docstring."""
    # Cannot materialize an arbitrary OCI image -> isolated grading stays unavailable
    # rather than silently unisolated.
    assert RootlessBackend.SUPPORTS_TASK_IMAGES is False
    # No container engine, so no Compose services.
    assert RootlessBackend.SUPPORTS_COMPOSE is False
    # A sealed netns hides inner ports from the host.
    assert RootlessBackend.SUPPORTS_PORT_EXPOSURE is False
    assert RootlessBackend.is_local is True


def test_the_config_is_a_network_policy_so_the_policy_is_real() -> None:
    """``verifiers`` decides a runtime can enforce policies by this isinstance check."""
    config = _config()
    assert isinstance(config, NetworkPolicyConfig)
    # The flag that makes the framework route a task's policy here at all.
    assert hasattr(config, "allow") and hasattr(config, "block")
    assert _config(block=["*"]).network_restricted is True
    assert _config().network_restricted is False


def test_the_backend_resolves_through_the_custom_runtime_loader() -> None:
    """``--runtime.type custom --runtime.import-path ...`` must actually resolve."""
    assert backend_cls(_config()) is RootlessBackend


def test_the_config_declares_no_image_or_workdir() -> None:
    """``verifiers`` only requires those fields from backends that run task images.

    Declaring them would imply a capability this backend does not have.
    """
    assert "image" not in RootlessRuntimeConfig.model_fields
    assert "workdir" not in RootlessRuntimeConfig.model_fields


# ------------------------------------------------------------- loud failures


def test_an_image_pinned_task_fails_loudly() -> None:
    """Requirement: an image-pinned task must refuse, never run unisolated."""
    from verifiers.v1.utils.compile import resolve_runtime_config

    class _Task(vf.Task[vf.TaskData]):
        pass

    task = _Task(vf.TaskData(idx=0, prompt="x", image="python:3.12-slim"))
    with pytest.raises(ValueError, match="cannot run images"):
        resolve_runtime_config(_config(), task)


def test_a_policy_task_is_accepted_by_this_runtime() -> None:
    """The counterpart: a network-restricted task resolves here, where it is enforced.

    The same task on the subprocess runtime raises "does not enforce network policies"
    (docs/PREFLIGHT.md §12.2); accepting it is only legitimate because this backend
    really does enforce it.
    """
    from verifiers.v1.utils.compile import resolve_runtime_config

    class _Task(vf.Task[vf.TaskData]):
        pass

    task = _Task(vf.TaskData(idx=0, prompt="x", network=NetworkPolicyConfig(allow=[], block=["*"])))
    resolved = resolve_runtime_config(_config(block=["*"]), task)
    assert isinstance(resolved, NetworkPolicyConfig)
    assert resolved.network_restricted is True


def test_tmpfs_paths_without_filesystem_isolation_is_rejected() -> None:
    backend = RootlessBackend(_config(tmpfs_paths=["/logs/artifacts"]))
    support = isolation_support()
    if not support.can_deny_egress:
        pytest.skip(f"host cannot deny egress rootlessly: {support}")
    with pytest.raises(ValueError, match="requires isolate_filesystem"):
        asyncio.run(backend.prepare_execution(["http://127.0.0.1:1"], _config(block=["*"])))


# ----------------------------------------------------------------- the seal


def test_the_runtime_is_unsealed_before_the_agent_phase() -> None:
    """Setup and harness install need the network; the seal goes up at agent start."""
    backend = RootlessBackend(_config(block=["*"]))
    assert backend.sealed is False
    # routes=None means "unrestricted for another trusted setup phase".
    asyncio.run(backend.prepare_execution(None))
    assert backend.sealed is False


def test_an_unrestricted_policy_leaves_the_runtime_unsealed() -> None:
    backend = RootlessBackend(_config())
    asyncio.run(backend.prepare_execution([], _config()))
    assert backend.sealed is False
    # Unsealed, argv passes through untouched -- identical to the subprocess runtime.
    assert backend._wrap(["echo", "hi"]) == ["echo", "hi"]  # noqa: SLF001


def test_a_restrictive_policy_seals_the_runtime_and_wraps_argv() -> None:
    support = isolation_support()
    if not support.can_allowlist_routes:
        pytest.skip(f"host cannot allowlist routes: {support}")
    backend = RootlessBackend(_config(block=["*"]))
    try:
        asyncio.run(backend.prepare_execution([], _config(block=["*"])))
        assert backend.sealed is True
        wrapped = backend._wrap(["echo", "hi"])  # noqa: SLF001 - asserting the seal
        assert wrapped[:4] == ["unshare", "--user", "--map-root-user", "--net"]
    finally:
        backend.cleanup()
    assert backend.sealed is False


def test_dropping_the_seal_is_idempotent() -> None:
    backend = RootlessBackend(_config())
    backend.cleanup()
    backend.cleanup()
    assert backend.sealed is False


def test_expose_refuses_while_sealed() -> None:
    """Better a clear error than a URL the host cannot reach."""
    from nl2vf.runtime.sandbox import IsolationUnavailable

    support = isolation_support()
    if not support.can_allowlist_routes:
        pytest.skip(f"host cannot allowlist routes: {support}")
    backend = RootlessBackend(_config(block=["*"]))
    try:
        asyncio.run(backend.prepare_execution([], _config(block=["*"])))
        with pytest.raises(IsolationUnavailable, match="sealed in a network namespace"):
            asyncio.run(backend.expose(8080))
    finally:
        backend.cleanup()


# ------------------------------------------- policy honesty (audit item 2)


@pytest.mark.parametrize(
    ("allow", "block", "honourable"),
    [
        (["*"], [], True),  # unrestricted: no seal needed
        ([], ["*"], True),  # deny-all: exactly what the seal implements
        ([], [], True),  # also deny-all (permits() needs a matching allow rule)
        (["api.example.com"], [], False),  # concrete allowlist: needs per-destination egress
        (["api.example.com:443"], [], False),
        (["*"], ["evil.com"], False),  # blocklist over open egress: needs filtering
        # NB: a concrete `allow` together with a non-empty `block` is not a shape that can
        # occur -- verifiers rejects it as "mutually exclusive" at config validation.
    ],
)
def test_only_honourable_policies_are_accepted(
    allow: list[str], block: list[str], honourable: bool
) -> None:
    """A policy this backend cannot apply must raise, not be reported as enforced."""
    from nl2vf.runtime.backend import unenforceable_reason

    reason = unenforceable_reason(NetworkPolicyConfig(allow=allow, block=block))
    assert (reason is None) is honourable, f"allow={allow} block={block} -> {reason}"


def test_a_concrete_allowlist_raises_instead_of_over_enforcing() -> None:
    """The audit finding: previously this sealed down to framework-only egress while
    ``active_network`` reported the allowlist as applied. It failed closed, so it leaked
    nothing -- but it reported an enforcement it was not performing."""
    from nl2vf.runtime.sandbox import IsolationUnavailable

    backend = RootlessBackend(_config(allow=["api.example.com"]))
    with pytest.raises(IsolationUnavailable, match="cannot honour this network policy"):
        asyncio.run(backend.prepare_execution([], NetworkPolicyConfig(allow=["api.example.com"])))
    # Nothing was sealed and nothing was claimed.
    assert backend.sealed is False
    assert backend.active_network is None


def test_a_blocklist_over_open_egress_raises() -> None:
    from nl2vf.runtime.sandbox import IsolationUnavailable

    backend = RootlessBackend(_config())
    with pytest.raises(IsolationUnavailable, match="blocklist over otherwise-open egress"):
        asyncio.run(
            backend.prepare_execution([], NetworkPolicyConfig(allow=["*"], block=["evil.com"]))
        )
    assert backend.sealed is False


def test_active_network_reports_only_what_is_applied() -> None:
    """``active_network`` must describe the policy actually in force, never more."""
    support = isolation_support()
    if not support.can_allowlist_routes:
        pytest.skip(f"host cannot allowlist routes: {support}")

    # Unrestricted: reported as unrestricted.
    unsealed = RootlessBackend(_config())
    asyncio.run(unsealed.prepare_execution([], NetworkPolicyConfig(allow=["*"])))
    assert unsealed.active_network is not None
    assert unsealed.active_network.network_restricted is False

    # Deny-all: sealed, and reported as the deny-all policy we really apply.
    sealed = RootlessBackend(_config(block=["*"]))
    try:
        deny_all = NetworkPolicyConfig(allow=[], block=["*"])
        asyncio.run(sealed.prepare_execution([], deny_all))
        assert sealed.sealed is True
        assert sealed.active_network is not None
        assert sealed.active_network.network_restricted is True
        assert sealed.active_network.allow == []
    finally:
        sealed.cleanup()
