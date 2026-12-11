"""Shared plumbing for the six gates: report construction and per-rollout world roots."""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import AdversaryId, GateId, GateReport, GateStatus

__all__ = [
    "GateExecutionError",
    "gate_report",
    "rollout_roots",
    "worlds_dir",
]


class GateExecutionError(RuntimeError):
    """A gate could not run at all -- distinct from a gate that ran and failed.

    Kept separate because conflating them is how a broken gauntlet reads as a clean taskset.
    The gate records :attr:`~nl2vf.contracts.GateStatus.ERRORED`, which the funnel counts in
    its own bucket and never as a pass.
    """


def gate_report(
    *,
    task_id: str,
    gate: GateId,
    status: GateStatus,
    attempt: int,
    reason: str,
    measurements: Mapping[str, float] | None = None,
    adversary_scores: Mapping[AdversaryId, float] | None = None,
) -> GateReport:
    """Build a :class:`~nl2vf.contracts.GateReport` with a real timestamp."""
    return GateReport(
        task_id=task_id,
        gate=gate,
        status=status,
        attempt=attempt,
        reason=reason,
        measurements=dict(measurements or {}),
        adversary_scores=dict(adversary_scores or {}),
        ran_at=datetime.now(UTC),
    )


@contextmanager
def worlds_dir(prefix: str = "nl2vf-gate-") -> Iterator[Path]:
    """A temporary directory for this gate's hermetic worlds, removed on exit."""
    with tempfile.TemporaryDirectory(prefix=prefix) as handle:
        yield Path(handle)


def rollout_roots(base: Path, label: str) -> Path:
    """A fresh, never-reused world root under ``base``.

    Fresh per rollout, always. A world reused across rollouts carries the previous
    trajectory's rows, so the second run of an identical trajectory would grade a different
    world -- which Gate 5 would then report as the *task* being nondeterministic. Sharing a
    world root is the cheapest way to manufacture a false Gate 5 failure.
    """
    index = 0
    while True:
        candidate = base / (f"{label}" if index == 0 else f"{label}-{index}")
        if not candidate.exists():
            return candidate
        index += 1
