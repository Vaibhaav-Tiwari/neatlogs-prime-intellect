"""The optimizer-side holdout chokepoint (SPEC.md §3 invariant 2).

Invariant 2 says every optimizer entrypoint must call
:func:`nl2vf.firewall.assert_no_leakage` on the full set of trace ids it is about to read,
*before* reading any of them. A convention like that is only as good as the discipline of the
next person to add an entrypoint, and the failure is silent: an optimizer that forgot the call
produces entirely normal-looking numbers, and the holdout is already burned by the time anyone
notices.

So the call is not a convention here. It is **structural**:

* No optimizer takes raw task ids. Every one of them takes an :class:`AdmittedInputs`.
* :class:`AdmittedInputs` cannot be constructed directly -- its ``__init__`` refuses without
  a private token -- and the only thing holding that token is :func:`admit`.
* :func:`admit` calls ``assert_no_leakage`` before it returns.

An optimizer therefore cannot obtain inputs without the firewall having run on them. A new
entrypoint that tries to bypass this has to either accept raw ids (which
``tests/test_optimize_admission.py`` fails on, by reflection over the package's public
callables) or forge the token (which is a deliberate act, not an oversight).

Two further properties, both deliberate:

* **Optimizers train on the compile split only.** :func:`admit` refuses
  ``split=SplitName.HOLDOUT`` outright. The holdout is evaluation-only; an optimizer that
  wanted to *measure* on it would not be an optimizer.
* **Second layer at the subprocess boundary.** :func:`selection_id_files` emits the two
  files that ``vf-run``/``vf-validate`` accept for ``--select.include.files.ids`` and
  ``--select.exclude.files.ids`` (SPEC.md §9.4, PREFLIGHT §2.2). The in-process check above
  stays mandatory; this is an independent check at the process edge, where a bug in *our*
  task plumbing cannot reach.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import HoldoutLock, SplitName, TraceClass, WorkloadId, trace_id_violation
from nl2vf.firewall import (
    DEFAULT_HOLDOUT_LOCK_PATH,
    assert_no_leakage,
    load_holdout_lock,
)

__all__ = [
    "AdmissionError",
    "AdmittedInputs",
    "OptimizationTask",
    "SelectionIdFiles",
    "admit",
    "selection_id_files",
]


class AdmissionError(RuntimeError):
    """Raised when inputs cannot be admitted to an optimizer for a reason other than leakage.

    Leakage itself raises :class:`nl2vf.firewall.HoldoutLeakageError`, which is a different
    and far more serious condition: this class is for "you asked for the wrong split" or
    "this task id cannot be firewalled", both of which are caller errors.
    """


@dataclass(frozen=True, slots=True)
class OptimizationTask:
    """One unit of work an optimizer can evaluate a candidate harness on.

    The two halves matter for different reasons. :attr:`task_id` is what a backend runs;
    :attr:`source_trace_ids` are the Neatlogs receipts the holdout lock is written in terms
    of. Both are passed to the firewall, because either one leaking is a leak: a compiled
    task carries ``source_neatlogs_trace_id`` and is therefore as holdout-bearing as the
    trace itself.

    :attr:`chaos` is the first of :class:`~nl2vf.contracts.TraceClass`'s two defining
    booleans -- "was a fault injected" -- and is a property of the task, not of any run. The
    second boolean comes from the rollout, so a task plus a rollout yields a ``TraceClass``
    via :meth:`classify`. Incident Fix Rate is measured over the chaos tasks and Control
    Retention over the rest, so getting this wrong silently swaps the two headline metrics of
    SPEC.md §6.
    """

    task_id: str
    chaos: bool
    source_trace_ids: tuple[str, ...] = ()
    scenario_id: str | None = None
    """The **readable** scenario name, e.g. ``refund_window_boundary_day_31``.

    Stays readable because the backend resolves the scenario with it
    (``get_scenario(task.scenario_id)``) and the opaque key has deliberately no reverse
    lookup. Never use it as a join key or put it on an optimizer-visible surface -- it states
    the failure mode. :attr:`opaque_scenario_id` is the key.
    """

    seed: int | None = None
    workload: WorkloadId | None = None
    opaque_scenario_id: str | None = None
    """The opaque Gate 6 join key, **carried rather than derived**.

    Derived once by the component that owns the scenario-name mapping -- the workload's own
    catalogue, via ``Scenario.opaque_scenario_id`` -- and carried from there. Nothing under
    ``nl2vf/`` derives it: ``tests/test_gate6_scenario_carrier.py`` enforces that, because a
    second derivation that disagreed with the first would produce a join matching nothing
    while looking exactly like an un-extracted corpus.
    """

    def __post_init__(self) -> None:
        problem = trace_id_violation(self.task_id)
        if problem is not None:
            raise AdmissionError(
                f"OptimizationTask.task_id is not firewall-checkable: {problem}. Task ids are "
                f"compared against holdout_lock.json, so they must be drawn from the same "
                f"character allowlist as trace ids -- a task id the firewall cannot canonicalize "
                f"is a task the firewall cannot protect (SPEC.md §3 invariant 2)."
            )
        for trace_id in self.source_trace_ids:
            problem = trace_id_violation(trace_id)
            if problem is not None:
                raise AdmissionError(
                    f"OptimizationTask({self.task_id}).source_trace_ids is not "
                    f"firewall-checkable: {problem}"
                )

    @property
    def firewall_ids(self) -> tuple[str, ...]:
        """Every id this task would cause to be read. The exact set handed to the firewall."""
        return (self.task_id, *self.source_trace_ids)

    @property
    def is_control(self) -> bool:
        """True for the healthy paired controls that measure over-refusal / silent regression."""
        return not self.chaos

    def classify(self, *, passed: bool) -> TraceClass:
        """The 2x2 class for one rollout of this task, through the sanctioned constructor."""
        return TraceClass.classify(chaos=self.chaos, agent_passed=passed)


_ADMIT_TOKEN = object()
"""Private capability token. Holding it means :func:`admit` ran the firewall."""


@dataclass(frozen=True, slots=True)
class AdmittedInputs:
    """Task inputs that have passed the holdout firewall. Constructible only via :func:`admit`.

    Carrying the lock's :attr:`lock_digest` means a result can be audited back to the exact
    frozen split it was produced under: a split resealed mid-experiment changes the digest,
    so two runs that claim to be comparable can be shown to be.
    """

    tasks: tuple[OptimizationTask, ...]
    split: SplitName
    context: str
    lock_digest: str
    admitted_at: datetime
    lock: HoldoutLock = field(repr=False)
    _token: object = field(repr=False, default=None)

    def __post_init__(self) -> None:
        if self._token is not _ADMIT_TOKEN:
            raise AdmissionError(
                "AdmittedInputs() cannot be constructed directly: it is the proof that "
                "nl2vf.optimize.admission.admit() ran nl2vf.firewall.assert_no_leakage over "
                "these ids first (SPEC.md §3 invariant 2). Call admit(tasks, context=...) "
                "instead -- the indirection exists because an optimizer that skipped the "
                "firewall would produce plausible numbers and silently invalidate every "
                "holdout result that followed."
            )

    def __len__(self) -> int:
        return len(self.tasks)

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks)

    @property
    def chaos_tasks(self) -> tuple[OptimizationTask, ...]:
        """The incident-bearing tasks: the Incident Fix Rate denominator."""
        return tuple(task for task in self.tasks if task.chaos)

    @property
    def control_tasks(self) -> tuple[OptimizationTask, ...]:
        """The healthy paired controls: the Control Retention denominator."""
        return tuple(task for task in self.tasks if task.is_control)

    def subset(self, task_ids: Iterable[str]) -> AdmittedInputs:
        """Narrow to ``task_ids`` without re-running the firewall.

        Safe by construction: a subset of an admitted set is admitted. Used by the
        evolutionary loops, which evaluate minibatches of an already-checked population.

        Raises:
            AdmissionError: if an id is not already in this admitted set. Widening is not a
                subset operation and must go back through :func:`admit`.
        """
        wanted = list(dict.fromkeys(task_ids))
        known = {task.task_id: task for task in self.tasks}
        unknown = [task_id for task_id in wanted if task_id not in known]
        if unknown:
            raise AdmissionError(
                f"subset() asked for task id(s) not in the admitted set: {unknown}. Adding "
                f"inputs requires a fresh admit() call so the firewall sees them "
                f"(SPEC.md §3 invariant 2)."
            )
        return AdmittedInputs(
            tasks=tuple(known[task_id] for task_id in wanted),
            split=self.split,
            context=self.context,
            lock_digest=self.lock_digest,
            admitted_at=self.admitted_at,
            lock=self.lock,
            _token=_ADMIT_TOKEN,
        )


def admit(
    tasks: Sequence[OptimizationTask],
    *,
    context: str,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    split: SplitName = SplitName.COMPILE,
    now: datetime | None = None,
) -> AdmittedInputs:
    """Run the holdout firewall over ``tasks`` and return admitted inputs.

    The only way to obtain an :class:`AdmittedInputs`. Call this at the top of every
    optimizer entrypoint, before reading anything.

    Args:
        tasks: every task the optimizer is about to read or run.
        context: human-readable description of the calling entrypoint, e.g.
            ``"nl2vf optimize --mode b3_harness_coevo"``. It appears in the leakage error.
        lock: an already-verified lock, to avoid re-reading the file in a loop.
        lock_path: location of ``holdout_lock.json``; used only when ``lock`` is ``None``.
        split: which split these tasks come from. Only ``COMPILE`` is accepted.
        now: admission timestamp; defaults to ``datetime.now(UTC)``.

    Raises:
        AdmissionError: if ``split`` is not the compile split, or ``tasks`` is empty.
        nl2vf.firewall.HoldoutLeakageError: if any id is in the frozen holdout.
        nl2vf.firewall.HoldoutLockMissingError: if no lock exists. The firewall fails closed,
            which is intended: "no lock file" never means "no holdout to protect".
        nl2vf.firewall.HoldoutLockIntegrityError: if the lock does not verify.
    """
    if split is not SplitName.COMPILE:
        raise AdmissionError(
            f"optimizers train on the compile split only; refusing split={split.value!r} "
            f"(SPEC.md §3 invariant 2). The 40% holdout is evaluation-only -- it is measured "
            f"by the §6 matrix, never optimized against. If you want to evaluate on the "
            f"holdout, that is bench/ (Agent 6), not an optimizer."
        )
    if not tasks:
        raise AdmissionError(
            "refusing to admit an empty task set: an optimizer with no inputs would report a "
            "vacuous improvement rather than failing, and 0 of 0 tasks fixed is 'no evidence', "
            "not 'nothing to fix'."
        )

    verified = lock if lock is not None else load_holdout_lock(lock_path)
    candidate_ids: list[str] = []
    for task in tasks:
        candidate_ids.extend(task.firewall_ids)

    # The one call invariant 2 is about. Everything above this line is argument checking;
    # nothing below it reads a task's contents.
    assert_no_leakage(candidate_ids, lock=verified, context=context)

    return AdmittedInputs(
        tasks=tuple(tasks),
        split=split,
        context=context,
        lock_digest=verified.digest,
        admitted_at=now if now is not None else datetime.now(UTC),
        lock=verified,
        _token=_ADMIT_TOKEN,
    )


@dataclass(frozen=True, slots=True)
class SelectionIdFiles:
    """Paths of the two id files handed to ``--select.{include,exclude}.files.ids``."""

    include: Path
    """Positive allowlist: the compile-split ids. Strictly stronger than excluding holdout ids."""

    exclude: Path
    """Negative list: the frozen holdout ids. Redundant with ``include``, and kept anyway."""

    def argv(self) -> list[str]:
        """The flags, in the order the CLI documents them (PREFLIGHT §2.2)."""
        return [
            "--select.include.files.ids",
            str(self.include),
            "--select.exclude.files.ids",
            str(self.exclude),
        ]


def selection_id_files(inputs: AdmittedInputs, directory: Path | str) -> SelectionIdFiles:
    """Write the compile-allow and holdout-deny id files for the ``vf-*`` CLI boundary.

    SPEC.md §9.4: ``--select.include.files.ids PATH`` reads ids from a file, which is a
    supported mechanism for enforcing ``holdout_lock.json`` at the subprocess boundary. This
    is the *second* firewall layer -- the in-process :func:`admit` check is not optional, and
    neither is this. They fail independently: a bug in our task plumbing cannot reach the
    include file (it is written from the lock, not from the tasks), and a bug in the lock
    cannot reach :func:`admit` (which compares against the same lock but on different ids).

    Both files get one id per line, sorted, newline-terminated.

    Returns:
        The two paths, ready for :meth:`SelectionIdFiles.argv`.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    include = target / "select_include_ids.txt"
    exclude = target / "select_exclude_holdout_ids.txt"
    include.write_text(
        "".join(f"{trace_id}\n" for trace_id in sorted(inputs.lock.compile_trace_ids)),
        encoding="utf-8",
    )
    exclude.write_text(
        "".join(f"{trace_id}\n" for trace_id in sorted(inputs.lock.holdout_trace_ids)),
        encoding="utf-8",
    )
    return SelectionIdFiles(include=include, exclude=exclude)
