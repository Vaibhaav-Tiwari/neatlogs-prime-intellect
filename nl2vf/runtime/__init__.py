"""Container-free execution surfaces for nl2vf (SPEC.md §3 invariant 1, §5 Tier 4).

Two halves, kept apart on purpose:

* **Dependency-free** -- :mod:`nl2vf.runtime.spec_adapter` (``harness_spec.yaml`` ->
  prompt / tools / retries / boundary guard) and :mod:`nl2vf.runtime.sandbox` (rootless
  namespace isolation). These import nothing beyond the standard library and
  ``nl2vf.contracts``, so they are tested in CI with no container, no inference and no
  optional extras. They are re-exported here.

* **``verifiers`` glue** -- :mod:`nl2vf.runtime.harness` (``Nl2vfHarness``) and
  :mod:`nl2vf.runtime.backend` (``RootlessBackend``). These need the optional extra
  (``uv sync --extra verifiers``) and are **not** imported here, so
  ``import nl2vf.runtime`` keeps working without it. Import them by module path, or use
  the harness id ``nl2vf-harness`` / the runtime import path
  ``nl2vf.runtime.backend.RootlessBackend``.
"""

from __future__ import annotations

from nl2vf.runtime.sandbox import (
    IsolationSupport,
    IsolationUnavailable,
    Route,
    Sandbox,
    isolation_support,
    parse_route,
)
from nl2vf.runtime.spec_adapter import (
    BoundaryGuard,
    GuardOutcome,
    RetryPlan,
    exemplar_messages,
    initial_messages,
    openai_tools,
    system_prompt,
    validators_for_tool,
)

__all__ = [
    "BoundaryGuard",
    "GuardOutcome",
    "IsolationSupport",
    "IsolationUnavailable",
    "RetryPlan",
    "Route",
    "Sandbox",
    "exemplar_messages",
    "initial_messages",
    "isolation_support",
    "openai_tools",
    "parse_route",
    "system_prompt",
    "validators_for_tool",
]
