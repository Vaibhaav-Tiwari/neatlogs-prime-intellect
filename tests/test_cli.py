"""CLI surface tests: help works everywhere, and unimplemented bodies name their owner.

``compile`` and ``validate`` are no longer in ``INVOCATIONS``: Agents 3 and 4 implemented
them, so they have bodies and no longer raise. Their behaviour is covered by
``tests/test_compiler_pipeline.py`` and ``tests/test_validation_gauntlet.py``; what is
checked here is that they still parse their arguments and that their help text works, which
the ``COMMANDS`` tests above already do for every command.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from nl2vf.cli import app
from nl2vf.contracts import SCHEMA_VERSION

runner = CliRunner()

COMMANDS = ["extract", "compile", "validate", "optimize", "export-rl", "report"]

# One minimal, real invocation per command, plus the agent that owns the body.
# `report` is absent: Agent 6 has implemented it, so it no longer defers to anyone. Its
# behaviour is covered by tests/test_bench_matrix_and_plots.py and asserted below.
INVOCATIONS = [
    (["extract", "--workload", "ops_sql_agent"], "Agent 2"),
    # `compile` (Agent 3), `validate` (Agent 4) and `report` (Agent 6) are implemented and
    # so are deliberately absent from this list.
    (["optimize", "--mode", "b2_vf_gepa"], "Agent 5"),
    (["export-rl", "compiled_tasksets/inc_0001"], "Agent 5"),
]


def test_root_help_lists_every_command() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.output


@pytest.mark.parametrize("command", COMMANDS)
def test_each_command_help_works(command: str) -> None:
    result = runner.invoke(app, [command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


def test_bare_invocation_shows_help_instead_of_failing() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_version_command_reports_the_contract_schema_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert SCHEMA_VERSION in result.output


@pytest.mark.parametrize(("argv", "owner"), INVOCATIONS, ids=[a[0] for a, _ in INVOCATIONS])
def test_command_parses_its_arguments_then_defers_to_its_owner(argv: list[str], owner: str) -> None:
    result = runner.invoke(app, argv)
    assert isinstance(result.exception, NotImplementedError), result.output
    message = str(result.exception)
    assert owner in message
    assert "SPEC.md" in message


def test_compile_is_implemented_and_no_longer_defers() -> None:
    """The `compile` body exists, so it must not raise NotImplementedError any more.

    It still fails on a nonexistent bundle path -- which is the point: argument parsing and
    the holdout firewall both run before anything is compiled.
    """
    result = runner.invoke(app, ["compile", "artifacts/incidents/does-not-exist.json"])
    assert result.exit_code != 0
    assert not isinstance(result.exception, NotImplementedError)


def test_validate_is_implemented_and_no_longer_defers() -> None:
    """The `validate` body exists, so it must not raise NotImplementedError any more.

    It still fails on a nonexistent taskset path -- which is the point: argument parsing and
    the holdout firewall both run before any gate does, and the firewall fails closed when
    `holdout_lock.json` is absent (which it is, at the repository root, by design).
    """
    result = runner.invoke(app, ["validate", "compiled_tasksets/does-not-exist"])
    assert result.exit_code != 0
    assert not isinstance(result.exception, NotImplementedError)

def test_report_is_implemented_and_reads_a_matrix_report() -> None:
    """`report` is Agent 6's and is no longer a stub.

    It takes a MatrixReport JSON -- which already records the denominator policy, baseline
    and provenance that produced its numbers -- so rendering never re-decides any of them.
    A missing file is a FileNotFoundError, not a NotImplementedError.
    """
    result = runner.invoke(app, ["report", "artifacts/report/does-not-exist.json"])
    assert not isinstance(result.exception, NotImplementedError)
    assert isinstance(result.exception, FileNotFoundError)


def test_unknown_option_is_rejected_before_the_body_runs() -> None:
    result = runner.invoke(app, ["extract", "--workload", "ops_sql_agent", "--nonsense", "1"])
    assert result.exit_code != 0
    assert not isinstance(result.exception, NotImplementedError)


def test_enum_options_are_validated() -> None:
    result = runner.invoke(app, ["extract", "--workload", "not_a_workload"])
    assert result.exit_code != 0
    result = runner.invoke(app, ["optimize", "--mode", "b9_nonexistent"])
    assert result.exit_code != 0


def test_numeric_option_ranges_are_enforced() -> None:
    result = runner.invoke(app, ["validate", "compiled_tasksets/inc_0001", "--max-attempts", "4"])
    assert result.exit_code != 0
    assert not isinstance(result.exception, NotImplementedError)
