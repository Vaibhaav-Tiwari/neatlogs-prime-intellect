"""CLI surface tests: help works everywhere, and unimplemented bodies name their owner."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from nl2vf.cli import app
from nl2vf.contracts import SCHEMA_VERSION

runner = CliRunner()

COMMANDS = ["extract", "compile", "validate", "optimize", "export-rl", "report"]

# One minimal, real invocation per command, plus the agent that owns the body.
INVOCATIONS = [
    (["extract", "--workload", "ops_sql_agent"], "Agent 2"),
    (["compile", "artifacts/incidents/INC-0001.json"], "Agent 3"),
    (["validate", "compiled_tasksets/inc_0001"], "Agent 4"),
    (["optimize", "--mode", "b2_vf_gepa"], "Agent 5"),
    (["export-rl", "compiled_tasksets/inc_0001"], "Agent 5"),
    (["report", "artifacts/report/rollouts.jsonl"], "Agent 6"),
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
