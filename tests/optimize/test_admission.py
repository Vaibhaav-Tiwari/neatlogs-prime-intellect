"""Invariant 2, enforced structurally rather than by convention.

Invariant 2 says every optimizer entrypoint must call ``assert_no_leakage`` before reading its
inputs. The failure mode is silent -- an optimizer that forgot produces plausible numbers and
the holdout is already burned -- so these tests check the *mechanism*, not the habit:

* an :class:`AdmittedInputs` cannot be built without :func:`admit` having run the firewall;
* :func:`admit` refuses the holdout split outright;
* a holdout id reaching a task raises, by task id and by trace receipt alike;
* the firewall fails closed with no lock;
* and the reflection test at the bottom goes red when a **new public optimizer entrypoint
  appears that does not take admitted inputs** -- copied from Agent 3's pattern, because the
  next entrypoint is the one most likely to forget.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path

import pytest

import nl2vf.optimize
from nl2vf.contracts import SplitName
from nl2vf.firewall import (
    HoldoutLeakageError,
    HoldoutLockMissingError,
    write_holdout_lock,
)
from nl2vf.optimize.admission import (
    AdmissionError,
    AdmittedInputs,
    OptimizationTask,
    admit,
    selection_id_files,
)

HELD_OUT_TASK_ID = "ops_sql_agent:held_back_scenario:seed99"
"""Mirrors ``tests/optimize/conftest.py``; the ``held_out_task_id`` fixture asserts they agree."""


def test_the_held_out_id_matches_the_fixture(held_out_task_id: str) -> None:
    """Guard against this module and the lock fixture drifting onto different ids.

    If they drift, every leakage test below would be asserting that a *non*-holdout id is
    rejected, which passes for the wrong reason and proves nothing.
    """
    assert HELD_OUT_TASK_ID == held_out_task_id


def test_admitted_inputs_cannot_be_constructed_directly(corpus: AdmittedInputs) -> None:
    """The capability token is the whole mechanism. Without it there is only a convention."""
    with pytest.raises(AdmissionError, match="cannot be constructed directly"):
        AdmittedInputs(
            tasks=corpus.tasks,
            split=SplitName.COMPILE,
            context="forged",
            lock_digest="0" * 64,
            admitted_at=corpus.admitted_at,
            lock=corpus.lock,
        )


def test_admit_refuses_the_holdout_split(lock_path: Path) -> None:
    """Optimizers train on the compile split only; the holdout is evaluation-only."""
    tasks = [OptimizationTask(task_id="ops_sql_agent:x:seed1", chaos=True)]
    with pytest.raises(AdmissionError, match="compile split only"):
        admit(tasks, context="t", lock_path=lock_path, split=SplitName.HOLDOUT)


def test_a_holdout_task_id_raises(lock_path: Path) -> None:
    tasks = [
        OptimizationTask(task_id="ops_sql_agent:fine:seed1", chaos=True),
        OptimizationTask(task_id=HELD_OUT_TASK_ID, chaos=True),
    ]
    with pytest.raises(HoldoutLeakageError) as excinfo:
        admit(tasks, context="nl2vf optimize --mode b3_harness_coevo", lock_path=lock_path)
    assert HELD_OUT_TASK_ID in excinfo.value.leaked_trace_ids
    assert "b3_harness_coevo" in str(excinfo.value)


def test_a_holdout_trace_receipt_raises_even_when_the_task_id_is_clean(lock_path: Path) -> None:
    """A compiled task carries ``source_neatlogs_trace_id``, so its receipts leak too.

    Checking only the task id would miss this entirely: the task is named innocuously and the
    holdout trace rides along in its provenance.
    """
    tasks = [
        OptimizationTask(
            task_id="ops_sql_agent:innocuous:seed1",
            chaos=True,
            source_trace_ids=(HELD_OUT_TASK_ID,),
        )
    ]
    with pytest.raises(HoldoutLeakageError):
        admit(tasks, context="t", lock_path=lock_path)


def test_the_firewall_fails_closed_with_no_lock(tmp_path: Path) -> None:
    """"No lock file" never means "no holdout to protect"."""
    with pytest.raises(HoldoutLockMissingError):
        admit(
            [OptimizationTask(task_id="ops_sql_agent:x:seed1", chaos=True)],
            context="t",
            lock_path=tmp_path / "absent.json",
        )


def test_admit_refuses_an_empty_task_set(lock_path: Path) -> None:
    """0 of 0 tasks fixed is "no evidence", not "nothing to fix"."""
    with pytest.raises(AdmissionError, match="empty task set"):
        admit([], context="t", lock_path=lock_path)


def test_a_task_id_the_firewall_cannot_canonicalize_is_refused() -> None:
    """A near-miss id that stops comparing equal to its holdout id is how a holdout leaks."""
    with pytest.raises(AdmissionError, match="not firewall-checkable"):
        OptimizationTask(task_id="ops_sql_agent:bad id:seed1", chaos=True)


def test_subset_cannot_widen(corpus: AdmittedInputs) -> None:
    """A subset of an admitted set is admitted; adding to it must go back through admit()."""
    narrowed = corpus.subset([corpus.tasks[0].task_id])
    assert len(narrowed) == 1
    with pytest.raises(AdmissionError, match="not in the admitted set"):
        corpus.subset([HELD_OUT_TASK_ID])


def test_selection_id_files_carry_the_lock_not_the_tasks(
    corpus: AdmittedInputs, tmp_path: Path
) -> None:
    """The second firewall layer is written from the lock, so our task plumbing cannot reach it.

    That independence is the point: a bug that corrupted the task list would still leave the
    subprocess boundary enforcing the real split.
    """
    files = selection_id_files(corpus, tmp_path / "sel")
    include = files.include.read_text(encoding="utf-8").splitlines()
    exclude = files.exclude.read_text(encoding="utf-8").splitlines()

    assert include == sorted(corpus.lock.compile_trace_ids)
    assert exclude == sorted(corpus.lock.holdout_trace_ids)
    assert HELD_OUT_TASK_ID in exclude
    assert HELD_OUT_TASK_ID not in include
    assert files.argv() == [
        "--select.include.files.ids",
        str(files.include),
        "--select.exclude.files.ids",
        str(files.exclude),
    ]


def test_chaos_and_control_partitions_are_disjoint_and_total(corpus: AdmittedInputs) -> None:
    """Incident Fix Rate and Control Retention denominators must not overlap or lose a task."""
    chaos = {task.task_id for task in corpus.chaos_tasks}
    control = {task.task_id for task in corpus.control_tasks}
    assert not chaos & control
    assert chaos | control == set(corpus.task_ids)
    assert chaos and control


def test_lock_digest_is_recorded_so_two_runs_can_be_shown_comparable(
    corpus: AdmittedInputs, tmp_path: Path
) -> None:
    """A split resealed mid-experiment changes the digest, which is how it gets noticed."""
    other = tmp_path / "other_lock.json"
    write_holdout_lock(
        [HELD_OUT_TASK_ID, "ops_sql_agent:also_held:seed98"],
        other,
        compile_trace_ids=list(corpus.task_ids),
    )
    reseal = admit(list(corpus.tasks), context="t", lock_path=other)
    assert reseal.lock_digest != corpus.lock_digest


# --------------------------------------------------------------------------------------
# The reflection test: a new unguarded public entrypoint turns this red.
# --------------------------------------------------------------------------------------

ENTRYPOINT_PREFIX = "run_"
"""Public optimizer entrypoints are named ``run_*``. The convention this test enforces."""

EXEMPT_ENTRYPOINTS: frozenset[str] = frozenset(
    {
        # Command bodies: they CALL admit() themselves, from flags, and so cannot take an
        # AdmittedInputs as a parameter. Each is covered by tests/optimize/test_cli.py.
        "nl2vf.optimize.cli_impl.run_optimize",
        "nl2vf.optimize.cli_impl.run_export_rl",
        # export-rl reads emitted packages and already-produced rollouts; it runs no rollout
        # and reads no trace, so there is no input for the firewall to check.
        "nl2vf.optimize.export_rl.export_rl",
    }
)
"""Entrypoints that legitimately do not take admitted inputs, each with the reason stated.

The exemption list is the honest shape for this check: a blanket rule would either fail on
the CLI bodies forever or be loosened until it caught nothing. Adding a name here is a
visible act in review -- which is exactly the property wanted, since the next entrypoint is
the one most likely to forget the firewall.
"""


def _public_entrypoints() -> list[tuple[str, object]]:
    found: list[tuple[str, object]] = []
    for module_info in pkgutil.walk_packages(
        nl2vf.optimize.__path__, prefix="nl2vf.optimize."
    ):
        module = importlib.import_module(module_info.name)
        for name, obj in vars(module).items():
            if not name.startswith(ENTRYPOINT_PREFIX) or not inspect.isfunction(obj):
                continue
            if obj.__module__ != module_info.name:
                continue
            found.append((f"{module_info.name}.{name}", obj))
    return sorted(found)


def test_there_are_public_entrypoints_to_check() -> None:
    """Guard the guard: a reflection test that finds nothing passes vacuously."""
    names = [name for name, _ in _public_entrypoints()]
    assert len(names) >= 4, names
    for arm in ("run_b1", "run_b2", "run_b3", "run_b4"):
        assert any(name.endswith(arm) for name in names), f"{arm} not discovered: {names}"


def test_every_public_entrypoint_takes_admitted_inputs() -> None:
    """The structural form of invariant 2: no entrypoint can obtain unchecked task inputs.

    Goes red when someone adds a ``run_*`` function that takes raw ids or raw tasks, which is
    precisely the shape an optimizer that skipped the firewall would have.
    """
    offenders: list[str] = []
    for qualified, function in _public_entrypoints():
        if qualified in EXEMPT_ENTRYPOINTS:
            continue
        annotations = {
            parameter.annotation
            for parameter in inspect.signature(function).parameters.values()
        }
        takes_admitted = any(
            "AdmittedInputs" in str(annotation) for annotation in annotations
        )
        if not takes_admitted:
            offenders.append(qualified)
    assert not offenders, (
        f"public optimizer entrypoint(s) {offenders} do not take AdmittedInputs, so they can "
        f"be called with task inputs the holdout firewall never saw (SPEC.md §3 invariant 2). "
        f"Either take AdmittedInputs, or add the name to EXEMPT_ENTRYPOINTS with the reason "
        f"it reads no task input."
    )


def test_exemptions_still_exist() -> None:
    """A stale exemption is as bad as a missing check: it hides the next real offender."""
    known = {name for name, _ in _public_entrypoints()}
    known |= {
        f"{module}.{attr}"
        for module in ("nl2vf.optimize.cli_impl", "nl2vf.optimize.export_rl")
        for attr in vars(importlib.import_module(module))
    }
    stale = sorted(EXEMPT_ENTRYPOINTS - known)
    assert not stale, f"EXEMPT_ENTRYPOINTS names functions that no longer exist: {stale}"
