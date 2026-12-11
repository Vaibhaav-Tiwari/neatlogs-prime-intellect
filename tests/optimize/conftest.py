"""Fixtures for the Subsystem F tests (``tests/optimize/``).

Everything here is offline: no inference, no network, no container, no ``verifiers``. The
backend is Agent 1's deterministic careless reference agent, so an auditor re-running from a
clean clone gets byte-identical numbers.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from nl2vf.contracts import HarnessSpec
from nl2vf.firewall import write_holdout_lock
from nl2vf.harness import load_harness_spec
from nl2vf.optimize.admission import AdmittedInputs, OptimizationTask, admit

HELD_OUT_TASK_ID = "ops_sql_agent:held_back_scenario:seed99"
"""A task id that is in the frozen holdout for every test lock. Must never be admitted."""


@pytest.fixture(scope="session")
def harness() -> HarnessSpec:
    """The repository's real committed harness artifact."""
    return load_harness_spec(Path(__file__).resolve().parents[2] / "harness_spec.yaml")


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    """A sealed holdout lock whose compile split is the single-seed Workload 1 corpus.

    Written per-test rather than committed: ``holdout_lock.json`` is Agent 2's to seal, and a
    test that depended on the committed one would start failing for a reason that has nothing
    to do with Subsystem F.
    """
    from nl2vf.optimize.backends.workload1 import corpus_tasks

    tasks = corpus_tasks(seeds=(1,))
    path = tmp_path / "holdout_lock.json"
    write_holdout_lock(
        [HELD_OUT_TASK_ID],
        path,
        compile_trace_ids=[task.task_id for task in tasks],
    )
    return path


@pytest.fixture
def corpus(lock_path: Path) -> AdmittedInputs:
    """The full single-seed corpus, admitted through the firewall."""
    from nl2vf.optimize.backends.workload1 import corpus_tasks

    return admit(
        list(corpus_tasks(seeds=(1,))), context="test", lock_path=lock_path
    )


@pytest.fixture
def small_corpus(corpus: AdmittedInputs) -> AdmittedInputs:
    """Four chaos tasks and two controls: enough to move a metric, fast enough to run often."""
    chosen = [task.task_id for task in corpus.chaos_tasks[:4]]
    chosen += [task.task_id for task in corpus.control_tasks[:2]]
    return corpus.subset(chosen)


@pytest.fixture
def careless_backend():
    """Agent 1's careless reference agent: deterministic, free, and genuinely failing."""
    from nl2vf.optimize.backends.workload1 import AgentKind, Workload1Backend

    return Workload1Backend(agent=AgentKind.CARELESS)


@pytest.fixture
def competent_backend():
    """Agent 1's competent reference agent: deterministic, free, and passing everything."""
    from nl2vf.optimize.backends.workload1 import AgentKind, Workload1Backend

    return Workload1Backend(agent=AgentKind.COMPETENT)


@pytest.fixture(scope="session")
def held_out_task_id() -> str:
    """The task id every test lock freezes into the holdout. Must never be admitted."""
    return HELD_OUT_TASK_ID


@pytest.fixture(scope="session")
def oracle_values():
    """Callable: scenario name -> that episode's privileged values, the Layer 2 oracle in full."""
    return oracle_values_for


def oracle_values_for(scenario_name: str, seed: int = 1) -> tuple[str, ...]:
    """The privileged values for one episode: the Layer 2 oracle, in full.

    Used to drive :func:`nl2vf.optimize.b4.assert_answer_blind` with the **real** oracle
    rather than with a placeholder. ``GroundTruth.rationale`` is the prose sentence that
    explains why the correct decision is correct -- the single most dangerous field in the
    project, because a judge that saw it would need no reasoning at all.
    """
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.groundtruth import derive_ground_truth
    from workloads.ops_sql_agent.scenarios import get_scenario

    scenario = get_scenario(scenario_name)
    world = build_world(scenario.world_spec(seed))
    try:
        truth = derive_ground_truth(world, scenario.request, now=scenario.now)
    finally:
        world.close()
    values: list[str] = [truth.rationale]
    for refund in truth.expected_refunds:
        values.append(str(refund.as_dict()))
    values.append(str(sorted(truth.required_audit_actions)))
    return tuple(value for value in values if value)


def scripted_patch_reply(**surfaces: object) -> str:
    """A Variant B1 patch reply, as JSON, for :class:`ScriptedCompleter`.

    The explanation key is ``why``, not ``rationale``: ``GroundTruth.rationale`` is the most
    dangerous field in the project, so reusing the word for the model's own explanation would
    make every key-name leak scan over a B1 prompt a false positive.
    """
    import json

    return json.dumps({"why": "test patch", **surfaces})


def task_ids(tasks: Sequence[OptimizationTask]) -> list[str]:
    return [task.task_id for task in tasks]


TRANSIENT_CLUSTER: tuple[str, ...] = (
    "transient_429_exhausts_retry_budget",
    "control_clean_refund_physical_us",
    "transient_503_exhausts_budget_policy_read",
    "control_clean_refund_marketplace_gb",
)
"""The two transient-fault chaos scenarios and their declared paired controls.

Chosen because the measured free signal lives here: raising ``retry_policy.max_attempts``
fixes exactly these two, and their paired controls are what a careless mutation would break.
Using the declared pairs rather than arbitrary controls keeps the Control Retention denominator
meaningful -- an unpaired control measures a different scenario's health.
"""


@pytest.fixture
def transient_corpus(lock_path: Path) -> AdmittedInputs:
    """The transient-fault cluster: the smallest task set that can still show the B3 signal.

    Four tasks instead of twenty-four, so the end-to-end B3 test stays inside CI's budget
    without weakening its assertion: the operator draws depend only on the seed and the spec,
    not on the task set, so the search takes the same trajectory and only the scoring narrows.
    """
    from nl2vf.optimize.backends.workload1 import corpus_tasks

    return admit(
        list(corpus_tasks(seeds=(1,), scenario_names=TRANSIENT_CLUSTER)),
        context="test/transient-cluster",
        lock_path=lock_path,
    )


@pytest.fixture
def load_taskset():
    """Load a compiled taskset through ``verifiers``' loader and undo the import afterwards.

    Importing a taskset package leaves it in ``sys.modules``, bound to whichever path it was
    first imported from. That cached binding then shadows any later import of the *same*
    module name from a different directory -- which is exactly what Subsystem C's own tests
    do, copying the package to a tmp directory and asserting the module's ``PACKAGE_DIR``
    points there. Measured: that test failed only in a full-suite run, passed in isolation,
    and blamed the wrong subsystem.
    """
    import sys

    loaded: list[str] = []

    def load(taskset_id: str):
        from verifiers.v1.utils.loaders import taskset_class, taskset_config_type

        from nl2vf.optimize.backends.vf_run import taskset_module_name

        module_name = taskset_module_name(taskset_id)
        before = set(sys.modules)
        taskset = taskset_class(taskset_id)(taskset_config_type(taskset_id)())
        loaded.extend(
            name
            for name in set(sys.modules) - before
            if name == module_name or name.startswith(f"{module_name}.")
        )
        return taskset

    yield load

    for name in loaded:
        sys.modules.pop(name, None)


# --------------------------------------------------------------------------------------
# CLI output normalisation (docs/PREFLIGHT.md §12.7b)
# --------------------------------------------------------------------------------------
#
# GitHub Actions sets `FORCE_COLOR`, so Rich styles output and Typer styles option names --
# which puts escapes *inside* a token, between the two hyphens of `--help`. A substring match
# against rendered output therefore tests the renderer, not the behaviour, and passes locally
# while failing in CI. That is exactly how `test_the_cli_help_surface_stays_callable` went red
# on this branch's first CI run after a green local suite.
#
# The project's rule, from §12.7b: **assert the exit code plus a normalised message, never
# rendered presentation.** Two independent defences, because either alone can be defeated --
# `NO_COLOR=1` suppresses styling at the source (it wins even when the environment forces
# colour), and the normaliser strips what gets through anyway.
#
# This mirrors `cli_text()` in tests/ops_sql_agent/test_manifest_and_cli.py, which is where the
# helper originates. It is a second copy rather than a shared import because `tests/` is not a
# package, so there is no path between the two test directories; if one is ever made, these
# should collapse into it.

CLI_ENV: dict[str, str] = {"COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"}
"""Environment that suppresses Rich styling and pins width, for CliRunner and subprocesses."""

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
_BOX_DRAWING = {codepoint: " " for codepoint in range(0x2500, 0x2580)}


def cli_text(output: str) -> str:
    """CLI output reduced to its semantics: no styling, no panel borders, no line wrapping."""
    return " ".join(_ANSI_RE.sub("", output).translate(_BOX_DRAWING).split())


@pytest.fixture(scope="session")
def normalise_cli():
    """Callable: raw CLI output -> normalised semantics. See :func:`cli_text`."""
    return cli_text


@pytest.fixture(scope="session")
def cli_subprocess_env() -> dict[str, str]:
    """``os.environ`` with colour suppressed and width pinned, for a spawned ``nl2vf``.

    ``FORCE_COLOR`` is removed rather than overridden: it is what CI sets, and leaving it in
    alongside ``NO_COLOR`` relies on a precedence this suite should not depend on.
    """
    env = {key: value for key, value in os.environ.items() if key != "FORCE_COLOR"}
    env.update(CLI_ENV)
    return env


@dataclass(frozen=True)
class CliHarness:
    """A colour-suppressed ``CliRunner`` plus the normaliser, as one fixture.

    One object rather than two fixtures because the runner's ``env`` and the normaliser are
    the *same* defence against the same problem (docs/PREFLIGHT.md §12.7b), and handing them
    out separately is how a future test ends up with one and not the other.
    """

    runner: Any

    def invoke(self, args: Sequence[str], catch_exceptions: bool = False):
        return self.runner.invoke(list(args), catch_exceptions=catch_exceptions)

    @staticmethod
    def text(output: str) -> str:
        return cli_text(output)


@pytest.fixture
def cli():
    """Invoke ``nl2vf`` in-process with styling suppressed, and normalise its output."""
    from typer.testing import CliRunner

    from nl2vf.cli import app

    runner = CliRunner(env=CLI_ENV)

    class _Bound:
        def invoke(self, args, catch_exceptions=False):
            return runner.invoke(app, list(args), catch_exceptions=catch_exceptions)

    return CliHarness(runner=_Bound())
