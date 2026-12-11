"""[Agent 5] Rollout backends: how a candidate harness actually gets evaluated.

Three, behind one protocol (:class:`~nl2vf.optimize.backends.base.RolloutBackend`):

* :mod:`nl2vf.optimize.backends.workload1` -- drives Workload 1's real agent loop
  (``workloads.ops_sql_agent``) against the seeded chaos corpus. Runs today, with either the
  deterministic reference agents (zero inference, zero network, auditable from a clean clone)
  or a live cheap model.
* :mod:`nl2vf.optimize.backends.vf_run` -- drives a compiled ``verifiers`` taskset through
  ``uv run vf-run --runtime.type subprocess``. The path the §6 holdout evaluation uses; needs
  compiled tasksets and the optional ``verifiers`` extra, so its argv construction is unit
  tested independently of whether either is installed.

Importing this package pulls in neither ``verifiers`` nor the ``anthropic`` SDK.
"""

from __future__ import annotations

from nl2vf.optimize.backends.base import (
    BackendCapabilities,
    ObservableSignals,
    Rollout,
    RolloutBackend,
    RolloutBatch,
    TrajectoryView,
    observable_view,
)

__all__ = [
    "BackendCapabilities",
    "ObservableSignals",
    "Rollout",
    "RolloutBackend",
    "RolloutBatch",
    "TrajectoryView",
    "observable_view",
]
