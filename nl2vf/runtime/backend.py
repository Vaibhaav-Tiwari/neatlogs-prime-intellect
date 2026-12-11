"""A ``verifiers`` custom runtime that enforces Tier 4 without a container.

Select it with::

    --runtime.type custom --runtime.import-path nl2vf.runtime.backend.RootlessBackend \
        --runtime.block '*'

or in TOML::

    [env.agent.runtime]
    type = "custom"
    import_path = "nl2vf.runtime.backend.RootlessBackend"
    block = ["*"]

Background. SPEC.md §5 Subsystem C Tier 4 requires compiled tasks to run with no
external network leakage, and the spec reaches for ``vf.NetworkPolicyConfig`` to get it.
That only works on a container runtime: ``SubprocessConfig`` has a single field
(``type``) and does not inherit ``NetworkPolicyConfig``, so on the subprocess runtime a
task declaring a policy is *refused outright* and a task without one runs with wide-open
egress. In an AO sandbox there is no usable container runtime at all, so Tier 4 was
simply unenforced. ``docs/PREFLIGHT.md`` §12 has the measurements.

This backend closes that gap honestly. It is a thin shell over ``verifiers``'
``SubprocessBackend`` -- same process model, same ``uv`` script cache -- that wraps each
command in :class:`nl2vf.runtime.sandbox.Sandbox`, i.e. an unprivileged
``unshare --user --map-root-user --net`` with an explicit allowlist of the framework's
own routes bridged in over UNIX sockets.

Honest capability declaration, which is the whole point of the exercise:

=========================  =======  ==========================================
flag                       value    reason
=========================  =======  ==========================================
``SUPPORTS_TASK_IMAGES``   False    cannot materialize an arbitrary OCI image
``SUPPORTS_COMPOSE``       False    no container engine to run services
``SUPPORTS_PORT_EXPOSURE`` False    a sealed netns hides inner ports from the host
``SUPPORTS_USER_SWITCHING``False    inherited; no user mapping beyond the userns root
``SUPPORTS_MEMORY_LIMIT``  False    no cgroup delegation
network policy             **True** enforced, via netns + route allowlist
=========================  =======  ==========================================

``SUPPORTS_TASK_IMAGES = False`` has a deliberate consequence: isolated grading
(``ScoringConfig(mode="isolated")``) stays unavailable here, because ``verifiers`` gates
the fresh verifier sandbox on that same flag. Declaring it ``True`` would make isolated
grading *appear* to work while the "fresh" sandbox shared the solver's filesystem --
silently voiding the Layer 2 anti-tampering guarantee. An image-pinned task fails loudly
instead, with ``verifiers``' own error ("requires image ..., but the custom runtime
cannot run images").

Isolation is **not** network-only, as it was in the first revision. ``task_view``,
``isolate_pids`` and ``env_allowlist`` close the three gaps that made the seal
anti-cheat-irrelevant -- a solver could read Layer 2 withheld assertions and the `.env`
credential off the host, and see every host process. All three default to *off*, so a
config that does not set them keeps the old, weaker behaviour; `docs/PREFLIGHT.md` §12.9
has the before/after measurements and the settings a compiled task should use.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar

from nl2vf.runtime.sandbox import IsolationUnavailable, Sandbox, isolation_support

if TYPE_CHECKING:  # pragma: no cover - typing only
    from verifiers.v1.configs.runtime import NetworkPolicyConfig

__all__ = ["RootlessBackend", "RootlessRuntimeConfig", "unenforceable_reason"]


def unenforceable_reason(policy: NetworkPolicyConfig) -> str | None:
    """Why this backend cannot honour ``policy``, or ``None`` if it can.

    The namespace seals egress all-or-nothing. There is no DNS and no router inside it,
    so there is nothing to express "reach ``api.example.com:443`` but nothing else" with:
    only destinations explicitly bridged in as framework routes are reachable, and those
    are host ``host:port`` pairs the framework supplies, not policy rules.

    Exactly two shapes are honourable:

    * **Unrestricted** (``network_restricted`` is False) -- no seal is applied.
    * **Deny-all** (``allow`` is empty) -- ``NetworkPolicyConfig.permits`` requires some
      ``allow`` rule to match, so an empty ``allow`` permits nothing regardless of
      ``block``. The seal implements precisely that.

    Anything else -- a concrete allowlist, or ``allow=["*"]`` with a ``block`` list --
    needs per-destination filtering this backend does not have. Previously such a policy
    was silently over-enforced down to framework routes only while ``active_network``
    reported it as applied: it failed closed, so it leaked nothing, but it reported an
    enforcement it was not performing, which is the dishonest-signal class this project
    treats as a defect. Now it raises.
    """
    if not policy.network_restricted:
        return None
    if not policy.allow:
        return None
    if "*" in policy.allow:
        return (
            "a blocklist over otherwise-open egress needs per-destination filtering; "
            "this runtime can only deny all egress or none"
        )
    return (
        "a concrete allowlist needs per-destination egress, which a sealed network "
        "namespace cannot provide (it has no DNS and no route off the host)"
    )


_MISSING_VERIFIERS = (
    "nl2vf.runtime.backend needs the `verifiers` extra: uv sync --extra verifiers "
    "(the rest of nl2vf does not depend on it)"
)

try:
    from verifiers.v1.configs.runtime import CustomRuntimeConfig, NetworkPolicyConfig
    from verifiers.v1.configs.runtime import SubprocessConfig as _SubprocessConfig
    from verifiers.v1.runtimes.backends.custom import CustomRuntimeInfo
    from verifiers.v1.runtimes.backends.subprocess import SubprocessBackend
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the extra being absent
    raise ModuleNotFoundError(_MISSING_VERIFIERS) from exc


class RootlessRuntimeConfig(CustomRuntimeConfig, NetworkPolicyConfig):
    """Config for :class:`RootlessBackend`.

    Inheriting :class:`NetworkPolicyConfig` is what makes the policy real rather than
    decorative: ``verifiers`` decides a runtime can enforce network policies by checking
    ``isinstance(config, NetworkPolicyConfig)``, then calls ``prepare_execution`` with
    the policy to apply. ``allow``/``block`` come from that base, but **this backend
    honours only two shapes**: unrestricted, and deny-all (an empty ``allow``, which
    ``NetworkPolicyConfig.permits`` treats as permitting nothing whatever ``block``
    says). A concrete ``allow`` list is *not* a set of exceptions here -- the seal is
    all-or-nothing, so such a policy raises rather than being silently narrowed to the
    framework routes. :func:`unenforceable_reason` is the decision function.

    ``image`` and ``workdir`` are intentionally absent -- ``verifiers``' custom-runtime
    loader only requires them when a backend declares it can run task images, and this
    one cannot.
    """

    isolate_filesystem: bool = False
    """Also enter a mount namespace, so ``tmpfs``/bind mounts do not touch the host."""
    tmpfs_paths: list[str] = []  # noqa: RUF012 - pydantic field, not a mutable class attr
    """Absolute paths to mount a fresh empty ``tmpfs`` over (needs ``isolate_filesystem``)."""

    task_view: list[str] = []  # noqa: RUF012 - pydantic field, not a mutable class attr
    """Host paths the agent may see, read-write; everything else becomes *absent*.

    Without this the seal is network-only: the host filesystem stays readable and
    writable, so a shell-capable solver can read Layer 2 withheld assertions and the
    `.env` credential straight off the host. Set it to the task's workspace (and
    nothing else) to close that. Measured in ``docs/PREFLIGHT.md`` §12.9."""

    isolate_pids: bool = False
    """Enter a PID namespace with a fresh ``/proc``, hiding host processes."""

    env_allowlist: list[str] | None = None
    """Environment names the agent program may inherit; ``None`` inherits everything.

    ``SubprocessBackend`` already drops names containing ``API_KEY``, which does not
    cover ``NEATLOGS_PROJECT_AUTH_KEY`` -- the only credential that works on this
    project. An explicit allowlist does."""


class RootlessBackend(SubprocessBackend):
    """Subprocess execution, sealed in a rootless network namespace.

    Everything about process lifetime, the ``uv`` script cache, file read/write and
    teardown is inherited unchanged from ``SubprocessBackend``; the only behavioural
    difference is that ``run``/``exec`` argv is rewritten through an active
    :class:`Sandbox` once ``prepare_execution`` has applied a restrictive policy.

    Before the agent phase the runtime is deliberately *unsealed*: task setup and
    harness installation need to fetch packages. ``verifiers`` calls
    ``prepare_execution`` immediately before the agent starts, which is the point the
    seal goes up -- matching how the container backends behave.
    """

    config_class: ClassVar[type[RootlessRuntimeConfig]] = RootlessRuntimeConfig

    # Honest flags; see the module docstring for why each is what it is.
    SUPPORTS_TASK_IMAGES: ClassVar[bool] = False
    SUPPORTS_COMPOSE: ClassVar[bool] = False
    SUPPORTS_PORT_EXPOSURE: ClassVar[bool] = False
    is_local: ClassVar[bool] = True

    def __init__(self, config: RootlessRuntimeConfig, name: str | None = None) -> None:
        # Reuse SubprocessBackend's setup (uv caches, workdir, child tracking) and then
        # swap in this backend's own config/info, which carry the network policy.
        super().__init__(_SubprocessConfig(), name)
        self.config: RootlessRuntimeConfig = config
        self.info = CustomRuntimeInfo(**config.model_dump())
        self._sandbox: Sandbox | None = None

    # ------------------------------------------------------------------ the seal

    async def prepare_execution(
        self,
        routes: list[str] | None,
        network: NetworkPolicyConfig | None = None,
    ) -> None:
        """Apply the effective network policy right before the agent runs.

        ``routes`` are the framework's own endpoints (the interception server and MCP
        tool servers). They are allowlisted through the namespace, because a sealed netns
        has its own loopback and the agent would otherwise be unable to reach the model
        at all. ``routes=None`` means "unrestricted for another trusted setup phase", so
        the seal is dropped.

        Raises:
            IsolationUnavailable: if the policy is one this backend cannot honour (see
                :func:`unenforceable_reason`). It is better to refuse the run than to
                set ``active_network`` to a policy we are not actually applying.
        """
        policy: NetworkPolicyConfig | None = network if network is not None else self.config
        if routes is None or policy is None or not policy.network_restricted:
            self._drop_seal()
            self.active_network = NetworkPolicyConfig()
            return

        if (reason := unenforceable_reason(policy)) is not None:
            raise IsolationUnavailable(
                f"the custom rootless runtime cannot honour this network policy: {reason} "
                f"(allow={policy.allow!r}, block={policy.block!r}). Refusing rather than "
                "reporting an enforcement it is not performing. Use "
                "--runtime.type docker|prime for selective egress, or express the policy "
                "as deny-all (allow=[]) which this runtime does enforce."
            )

        support = isolation_support()
        if not support.can_deny_egress:
            raise IsolationUnavailable(
                "this task requires a network policy and the custom rootless runtime "
                f"cannot enforce one here (unshare={support.unshare}, "
                f"user_ns={support.user_namespace}, net_ns={support.network_namespace}). "
                "Refusing to run the task unisolated; use --runtime.type docker|prime, or "
                "remove the policy and accept documented Tier 4 degradation."
            )

        self._drop_seal()
        sandbox = Sandbox(
            isolate_filesystem=self.config.isolate_filesystem,
            tmpfs_paths=tuple(self.config.tmpfs_paths),
            task_view=tuple(self.config.task_view),
            isolate_pids=self.config.isolate_pids,
            env_allowlist=(
                None if self.config.env_allowlist is None else tuple(self.config.env_allowlist)
            ),
            support=support,
        )
        try:
            sandbox.allow_routes(routes)
        except Exception:
            sandbox.close()
            raise
        self._sandbox = sandbox
        self.active_network = policy

    def _drop_seal(self) -> None:
        if self._sandbox is not None:
            self._sandbox.close()
            self._sandbox = None

    @property
    def sealed(self) -> bool:
        """Whether commands are currently rewritten through a namespace."""
        return self._sandbox is not None

    def _wrap(self, argv: Sequence[str]) -> list[str]:
        if self._sandbox is None:
            return list(argv)
        return self._sandbox.wrap(argv)

    # ------------------------------------------------------------- execution ---

    # `env` is passed through untouched on purpose: `SubprocessBackend.run` merges
    # `os.environ` into the child environment itself, so filtering this dict would
    # change nothing. `Sandbox.wrap` scrubs with `env -i` inside the namespace instead,
    # which holds whatever the parent passes. See Sandbox._command_line.
    async def run(self, runtime: Any, argv: list[str], env: dict[str, str]) -> Any:
        return await super().run(runtime, self._wrap(argv), env)

    async def exec(self, runtime: Any, argv: list[str], env: dict[str, str]) -> Any:
        return await super().exec(runtime, self._wrap(argv), env)

    async def expose(self, port: int) -> str:
        """Refuse rather than hand back a URL the host cannot actually reach.

        ``SUPPORTS_PORT_EXPOSURE`` is False so ``verifiers`` will not ask, but a direct
        caller gets a clear error instead of a silently broken endpoint.
        """
        if self._sandbox is not None:
            raise IsolationUnavailable(
                f"cannot expose port {port}: this runtime is sealed in a network namespace, "
                "so a server inside it is unreachable from the host. Place tool servers in "
                "their own (subprocess) runtime and let prepare_execution allowlist them."
            )
        return await super().expose(port)

    # -------------------------------------------------------------- teardown ---

    async def teardown(self) -> None:
        self._drop_seal()
        await super().teardown()

    def cleanup(self) -> None:
        self._drop_seal()
        super().cleanup()
