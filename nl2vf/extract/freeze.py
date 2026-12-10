"""Freezing the holdout into a Neatlogs Dataset (SPEC.md §3 invariant 2, §9.9).

**This path cannot run in this sandbox, by design, and that is not a bug to work around.**

``neatlogs datasets from-traces`` authenticates with a **human OAuth CLI login**
(``neatlogs local connect``). Service-account tokens and project API keys are rejected for
Datasets and Experiments (§9.9). The OAuth credential lives in the keychain of whichever
machine performed the login, so *every* authenticated Dataset operation must run in the
session that holds that login -- it cannot be delegated to a fresh sandbox, and no agent can
freeze a Dataset on the human's behalf.

So this module **builds and validates the command, and does not execute it**. The holdout is
already cryptographically frozen the moment ``holdout_lock.json`` is written: the lock plus
``nl2vf.firewall.assert_no_leakage`` is what actually enforces invariant 2 at every compiler
and optimizer entrypoint. The Neatlogs Dataset is a second, human-held receipt of the same
partition, and ``HoldoutLock.neatlogs_dataset_id`` is the field that records it once it exists.

Limits enforced here rather than discovered at the CLI (invariant 4, §9.19 -- both documented
verbatim and the Python SDK enforces the 500 cap client-side too):

* **max 500 traces per capture** -> the holdout is split into batches of 500;
* **64 KiB dataset payload body** -> each batch's serialized id list is measured, and a batch
  that would exceed the limit is split further rather than being sent to fail.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field

from nl2vf.contracts import HoldoutLock

__all__ = [
    "DATASET_PAYLOAD_LIMIT_BYTES",
    "FreezePlan",
    "MAX_TRACES_PER_CAPTURE",
    "FreezeBatch",
    "plan_dataset_freeze",
]

MAX_TRACES_PER_CAPTURE = 500
"""``neatlogs datasets from-traces`` accepts at most 500 traces per capture (invariant 4)."""

DATASET_PAYLOAD_LIMIT_BYTES = 64 * 1024
"""Public API dataset create/version payload body limit, 64 KiB (invariant 4)."""


@dataclass(slots=True)
class FreezeBatch:
    """One ``datasets from-traces`` capture."""

    index: int
    trace_ids: list[str]
    dataset_name: str
    idempotency_key: str

    @property
    def payload_bytes(self) -> int:
        """Size of the serialized trace-id payload, the quantity the 64 KiB limit applies to."""
        return len(json.dumps({"trace_ids": self.trace_ids}, separators=(",", ":")).encode())

    def command(self) -> list[str]:
        """The exact argv to run, once a human OAuth login is present in the session."""
        return [
            "neatlogs",
            "datasets",
            "from-traces",
            "--name",
            self.dataset_name,
            "--idempotency-key",
            self.idempotency_key,
            *[arg for trace_id in self.trace_ids for arg in ("--trace-id", trace_id)],
        ]

    def shell_command(self) -> str:
        """The command as a copy-pasteable shell line."""
        return shlex.join(self.command())


@dataclass(slots=True)
class FreezePlan:
    """Everything needed to freeze a holdout, pending a human OAuth login."""

    batches: list[FreezeBatch] = field(default_factory=list)
    digest: str = ""
    requires_human_oauth: bool = True
    preflight: list[str] = field(default_factory=list)

    @property
    def trace_count(self) -> int:
        return sum(len(batch.trace_ids) for batch in self.batches)

    def as_record(self) -> dict[str, object]:
        return {
            "requires_human_oauth": self.requires_human_oauth,
            "preflight": list(self.preflight),
            "digest": self.digest,
            "trace_count": self.trace_count,
            "batch_count": len(self.batches),
            "batches": [
                {
                    "index": b.index,
                    "trace_count": len(b.trace_ids),
                    "payload_bytes": b.payload_bytes,
                    "dataset_name": b.dataset_name,
                    "idempotency_key": b.idempotency_key,
                    "command": b.shell_command(),
                }
                for b in self.batches
            ],
        }


def _batch(trace_ids: Sequence[str], max_size: int) -> list[list[str]]:
    """Chunk ids under both the 500-trace cap and the 64 KiB payload limit."""
    batches: list[list[str]] = []
    current: list[str] = []
    for trace_id in trace_ids:
        candidate = [*current, trace_id]
        oversize = (
            len(candidate) > max_size
            or len(json.dumps({"trace_ids": candidate}, separators=(",", ":")).encode())
            > DATASET_PAYLOAD_LIMIT_BYTES
        )
        if oversize and current:
            batches.append(current)
            current = [trace_id]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def plan_dataset_freeze(
    lock: HoldoutLock,
    *,
    dataset_name: str = "nl2vf-holdout",
    max_traces_per_capture: int = MAX_TRACES_PER_CAPTURE,
) -> FreezePlan:
    """Plan the Dataset freeze for a sealed lock. Does not execute anything.

    The lock's ``digest`` is woven into every batch's ``--idempotency-key``, so re-running the
    freeze for the *same* sealed split is idempotent, while a re-sealed (different) split
    produces different keys and therefore a visibly different Dataset rather than silently
    appending to the old one.

    Raises:
        ValueError: if ``max_traces_per_capture`` exceeds the documented 500 cap. The limit is
            not a tunable; raising it just moves the failure to the server.
    """
    if max_traces_per_capture > MAX_TRACES_PER_CAPTURE:
        raise ValueError(
            f"max_traces_per_capture={max_traces_per_capture} exceeds the documented cap of "
            f"{MAX_TRACES_PER_CAPTURE} traces per capture (SPEC.md §3 invariant 4)"
        )
    if max_traces_per_capture < 1:
        raise ValueError("max_traces_per_capture must be at least 1")

    short_digest = lock.digest[:12]
    chunks = _batch(lock.holdout_trace_ids, max_traces_per_capture)
    batches = [
        FreezeBatch(
            index=index,
            trace_ids=list(chunk),
            dataset_name=(
                dataset_name if len(chunks) == 1 else f"{dataset_name}-part{index + 1}"
            ),
            idempotency_key=f"{short_digest}-{index + 1}of{len(chunks)}",
        )
        for index, chunk in enumerate(chunks)
    ]
    return FreezePlan(
        batches=batches,
        digest=lock.digest,
        requires_human_oauth=True,
        preflight=[
            "Run in the session that holds the human OAuth login; a project API key and an "
            "nlsa_ service-account token are both rejected for Datasets (SPEC.md §9.9).",
            "neatlogs local connect   # long-lived, in its own terminal",
            "neatlogs whoami          # confirm the OAuth identity, not a project key",
            f"Then run the {len(batches)} capture command(s) below, in order.",
            "Finally record the returned dataset id in holdout_lock.json's "
            "neatlogs_dataset_id field (provenance only -- it is NOT covered by the digest, "
            "so adding it does not invalidate the seal).",
        ],
    )
