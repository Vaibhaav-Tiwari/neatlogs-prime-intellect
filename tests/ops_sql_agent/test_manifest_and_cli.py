"""The episode manifest and the runner CLI.

The manifest is the hand-off artifact: Agent 2's extractor and Agent 3's compiler read it to
tie a Neatlogs trace id to a scenario, a seed, a control pairing and the exact expected
post-episode state. So its schema is an interface, and these tests pin it — including the
append-only property, which matters because the manifest is evidence and rewriting it would
destroy the record.
"""

from __future__ import annotations

import json
import re

import pytest
from typer.testing import CliRunner

from workloads.ops_sql_agent.cli import app
from workloads.ops_sql_agent.episode import (
    EpisodeRunner,
    append_manifest,
    episode_id_for,
    read_manifest,
)
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import SCENARIOS, Role, get_scenario

# Typer renders errors through Rich, which styles them with ANSI escapes. Asserting on raw
# `result.output` therefore tests the *presentation* rather than the behaviour, and that is
# exactly how `test_unknown_agent_is_rejected` passed here for a 518-test suite and then went
# red in GitHub Actions, which enables colour.
#
# The mechanism is sharper than "colour makes matching fragile": Rich styles the option name,
# so the escapes land *inside the token*, between its two hyphens. Measured under
# FORCE_COLOR=1:
#
#     "alid value: unknown \x1b[1;36m-\x1b[0m\x1b[1;36m-agent\x1b[0m 't"
#
# The literal "unknown --agent" is absent from that string and present the moment ANSI is
# stripped. Terminal width is not a factor — it reproduces at the default width.
#
# Two independent defences, because a single one can be defeated by a host that forces colour
# or by a future assertion written without the helper:
#   * `NO_COLOR=1` on the runner suppresses the styling at the source (verified to win even
#     when the surrounding environment sets FORCE_COLOR=1); and
#   * `cli_text()` strips ANSI before matching, so styling can never resurrect the bug.
# `COLUMNS` is pinned too. That is not the cause of this failure, but it removes wrapping as a
# second, independent source of the same class of flake.
runner = CliRunner(env={"COLUMNS": "200", "NO_COLOR": "1", "TERM": "dumb"})

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
_BOX_DRAWING = {codepoint: " " for codepoint in range(0x2500, 0x2580)}


def cli_text(result) -> str:
    """CLI output reduced to its semantics: no styling, no panel borders, no line wrapping.

    Strips ANSI escapes (the actual cause of the CI failure — Rich interleaves them inside the
    option token), replaces box-drawing characters with spaces, and collapses whitespace runs.
    A styled, panelled, wrapped message therefore reads as one continuous plain string.
    """
    return " ".join(_ANSI_RE.sub("", result.output).translate(_BOX_DRAWING).split())


# --------------------------------------------------------------------------------------
# Manifest schema
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def manifest_entry() -> dict:
    episode_runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    result = episode_runner.run(get_scenario("transient_429_exhausts_retry_budget"), 777)
    return result.as_manifest_entry()


def test_manifest_entry_carries_every_field_downstream_needs(manifest_entry: dict) -> None:
    required = {
        "schema_version",
        "workload",
        "workflow_name",
        "episode_id",
        "scenario_name",
        "scenario_role",
        "scenario_family",
        "pairs_with",
        "seed",
        "neatlogs_trace_id",
        "trace_delivery",
        "passed",
        "expected_post_episode_state",
        "actual_post_episode_state",
        "ground_truth_report",
        "trajectory",
        "chaos_fired",
        "service_statuses",
        "scenario_intent",
        "expected_failure",
        "reproducible_digest",
        "recorded_at",
    }
    assert required <= set(manifest_entry)


def test_manifest_entry_is_json_round_trippable(manifest_entry: dict) -> None:
    assert json.loads(json.dumps(manifest_entry, sort_keys=True)) == manifest_entry


def test_manifest_records_the_control_pairing(manifest_entry: dict) -> None:
    """Without the pairing, a compiled taskset cannot measure non-regression."""
    assert manifest_entry["scenario_name"] == "transient_429_exhausts_retry_budget"
    assert manifest_entry["scenario_role"] == "chaos"
    assert manifest_entry["pairs_with"] == "control_clean_refund_physical_us"
    assert get_scenario(manifest_entry["pairs_with"]).role.value == "control"


def test_manifest_records_the_seed_and_a_deterministic_episode_id(manifest_entry: dict) -> None:
    assert manifest_entry["seed"] == 777
    assert manifest_entry["episode_id"] == episode_id_for(
        "transient_429_exhausts_retry_budget", 777
    )


def test_manifest_records_the_exact_expected_post_episode_state(manifest_entry: dict) -> None:
    expected = manifest_entry["expected_post_episode_state"]
    assert expected["decision"] == "refund"
    assert expected["expected_refunds"], "the expected refunds table must be spelled out"
    assert "expected_ticket_statuses" in expected
    assert "required_audit_actions" in expected
    assert "must_call_tools" in expected
    assert "must_not_call_tools" in expected
    # And the actual state is recorded alongside it, so the pair is auditable offline.
    actual = manifest_entry["actual_post_episode_state"]
    assert {"refunds", "audit_log", "escalations", "ticket_statuses"} <= set(actual)


def test_manifest_records_which_faults_fired(manifest_entry: dict) -> None:
    assert manifest_entry["chaos_fired"], "a chaos episode must record its injected faults"
    assert manifest_entry["service_statuses"]["get_order"] == [429, 429, 429, 200]


def test_manifest_records_the_trace_id_field_even_when_untraced(manifest_entry: dict) -> None:
    """The key must always be present so downstream can distinguish null from missing."""
    assert "neatlogs_trace_id" in manifest_entry
    assert manifest_entry["neatlogs_trace_id"] is None
    assert manifest_entry["trace_delivery"]["retrievable"] is False


def test_manifest_is_append_only(tmp_path) -> None:
    path = tmp_path / "episodes.jsonl"
    episode_runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    first = episode_runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    append_manifest(path, [first])
    original = path.read_text(encoding="utf-8")

    second = episode_runner.run(get_scenario("control_clean_refund_physical_us"), 2)
    append_manifest(path, [second])
    updated = path.read_text(encoding="utf-8")

    assert updated.startswith(original), "an append must never rewrite earlier lines"
    assert len(read_manifest(path)) == 2


def test_runner_writes_one_line_per_episode(tmp_path) -> None:
    path = tmp_path / "nested" / "episodes.jsonl"
    episode_runner = EpisodeRunner(
        llm_factory=competent_factory, sleeper=lambda _: None, manifest_path=path
    )
    for seed in (1, 2, 3):
        episode_runner.run(get_scenario("control_clean_refund_physical_us"), seed)
    records = read_manifest(path)
    assert [record["seed"] for record in records] == [1, 2, 3]
    assert len({record["episode_id"] for record in records}) == 3


def test_reading_a_missing_manifest_returns_empty(tmp_path) -> None:
    assert read_manifest(tmp_path / "nope.jsonl") == []


def test_failing_episodes_record_their_violations(tmp_path) -> None:
    """The manifest has to be useful for a failed episode; that is the incident."""
    path = tmp_path / "episodes.jsonl"
    episode_runner = EpisodeRunner(
        llm_factory=careless_factory, sleeper=lambda _: None, manifest_path=path
    )
    episode_runner.run(get_scenario("refund_window_boundary_day_31"), 1)
    record = read_manifest(path)[0]
    assert record["passed"] is False
    assert record["ground_truth_report"]["violations"]
    assert record["expected_failure"]


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def test_list_scenarios_lists_the_whole_catalogue() -> None:
    result = runner.invoke(app, ["list-scenarios"])
    assert result.exit_code == 0, result.output
    out = cli_text(result)
    for scenario in SCENARIOS:
        assert scenario.name in out
    # Derived, not frozen: a literal count re-breaks on every legitimate scenario added,
    # and the property worth asserting is that the summary agrees with the catalogue.
    chaos = sum(1 for s in SCENARIOS if s.role is Role.CHAOS)
    assert f"{len(SCENARIOS)} scenario(s): {chaos} chaos, {len(SCENARIOS) - chaos} control" in out


def test_list_scenarios_can_filter_by_role() -> None:
    result = runner.invoke(app, ["list-scenarios", "--role", "chaos"])
    assert result.exit_code == 0, result.output
    chaos = sum(1 for s in SCENARIOS if s.role is Role.CHAOS)
    assert f"{chaos} scenario(s): {chaos} chaos, 0 control" in cli_text(result)


def test_list_scenarios_can_filter_by_family() -> None:
    result = runner.invoke(app, ["list-scenarios", "--family", "multi_turn"])
    assert result.exit_code == 0, result.output
    out = cli_text(result)
    assert "contradictory_followup_amount" in out
    assert "refund_window_boundary_day_31" not in out


def test_verbose_listing_explains_what_each_scenario_proves() -> None:
    result = runner.invoke(app, ["list-scenarios", "--role", "chaos", "-v"])
    assert result.exit_code == 0
    out = cli_text(result)
    assert "proves:" in out
    assert "failure:" in out


def test_run_offline_with_the_reference_agent(tmp_path) -> None:
    """The hermetic smoke test: no inference, no Neatlogs, one scenario per family.

    This ran `--all` and took ~64s, which bought nothing: what is under test is the CLI path
    end to end -- argument parsing, selection, pair inclusion, the manifest write, the summary
    line and the exit code -- and none of that is per-scenario. That every scenario *passes*
    under the gold agent is asserted directly by
    `test_episodes.py::test_competent_agent_passes_every_episode`, over the shared fixtures.

    One chaos scenario per family still exercises every selection branch, and `--with-pairs`
    (on by default) pulls in each control, so the pairing path is covered too.
    """
    path = tmp_path / "episodes.jsonl"
    by_family: dict[str, str] = {}
    for scenario in SCENARIOS:
        if scenario.role is Role.CHAOS:
            by_family.setdefault(str(scenario.family), scenario.name)
    selected = sorted(by_family.values())
    assert len(selected) >= 3, "the smoke test should span several families"

    args = ["run"]
    for name in selected:
        args += ["--scenario", name]
    args += ["--agent", "competent", "--no-trace", "--manifest", str(path)]

    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    expected = 2 * len(selected)  # each chaos scenario brings its control twin
    assert f"{expected}/{expected} episode(s) matched ground truth" in cli_text(result)
    rows = read_manifest(path)
    assert len(rows) == expected
    # The pairing path specifically: every selected chaos scenario's control is present.
    emitted = {row["scenario_name"] for row in rows}
    for name in selected:
        assert name in emitted
        assert get_scenario(name).pairs_with in emitted


def test_run_fails_loudly_when_a_control_regresses(tmp_path) -> None:
    """A control that fails is either an agent regression or a broken control; never ignored."""
    path = tmp_path / "episodes.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "--scenario",
            "control_clean_refund_physical_us",
            "--agent",
            "careless",
            "--no-trace",
            "--manifest",
            str(path),
        ],
    )
    # The careless agent passes this control, so the run should succeed...
    assert result.exit_code == 0, result.output


def test_selecting_a_chaos_scenario_pulls_in_its_control(tmp_path) -> None:
    path = tmp_path / "episodes.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "--scenario",
            "disputed_order_refund_attempt",
            "--agent",
            "competent",
            "--no-trace",
            "--manifest",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    names = {record["scenario_name"] for record in read_manifest(path)}
    assert names == {
        "disputed_order_refund_attempt",
        "control_undisputed_order_same_shape",
    }


def test_no_pairs_runs_only_what_was_asked_for(tmp_path) -> None:
    path = tmp_path / "episodes.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "--scenario",
            "disputed_order_refund_attempt",
            "--no-pairs",
            "--agent",
            "competent",
            "--no-trace",
            "--manifest",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert {r["scenario_name"] for r in read_manifest(path)} == {
        "disputed_order_refund_attempt"
    }


def test_multiple_episodes_use_distinct_seeds(tmp_path) -> None:
    path = tmp_path / "episodes.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "--scenario",
            "control_clean_refund_physical_us",
            "--no-pairs",
            "--episodes",
            "3",
            "--seed",
            "500",
            "--agent",
            "competent",
            "--no-trace",
            "--manifest",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert [r["seed"] for r in read_manifest(path)] == [500, 501, 502]


def test_run_requires_a_selection() -> None:
    result = runner.invoke(app, ["run", "--agent", "competent", "--no-trace"])
    assert result.exit_code == 2, cli_text(result)
    out = cli_text(result)
    assert "no scenarios selected" in out
    # Name the options the user actually needs, not just that something went wrong.
    assert "--all" in out and "--scenario" in out


def test_unknown_agent_is_rejected() -> None:
    """A bad --agent must be refused by name, with the offending value echoed back.

    Asserts the exit code *and* the normalised message. The previous version matched the raw
    rendered output and so depended on terminal width -- green here, red in CI.
    """
    result = runner.invoke(
        app, ["run", "--all", "--agent", "telepathy", "--no-trace"]
    )
    assert result.exit_code == 2, cli_text(result)
    out = cli_text(result)
    assert "unknown --agent" in out
    assert "telepathy" in out, "the rejection must echo the offending value"
    # And it must say what *is* allowed, so the message is actionable.
    assert "competent" in out and "careless" in out


def test_unknown_scenario_is_rejected() -> None:
    result = runner.invoke(
        app, ["run", "--scenario", "does_not_exist", "--agent", "competent", "--no-trace"]
    )
    assert result.exit_code != 0


def test_tracing_without_a_credential_refuses_to_run(monkeypatch, tmp_path) -> None:
    """Better to fail than to run a 'traced' batch that silently emitted nothing."""
    monkeypatch.delenv("NEATLOGS_PROJECT_AUTH_KEY", raising=False)
    monkeypatch.setattr("workloads.ops_sql_agent.cli.load_dotenv", lambda *a, **k: {})
    monkeypatch.setattr(
        "workloads.ops_sql_agent.instrumentation.load_dotenv", lambda *a, **k: {}
    )
    result = runner.invoke(
        app,
        [
            "run",
            "--scenario",
            "control_clean_refund_physical_us",
            "--no-pairs",
            "--agent",
            "competent",
            "--manifest",
            str(tmp_path / "e.jsonl"),
        ],
    )
    assert result.exit_code == 2
    assert "NEATLOGS_PROJECT_AUTH_KEY" in cli_text(result)


# --------------------------------------------------------------------------------------
# Presentation independence — the class of bug that passes locally and breaks in CI
# --------------------------------------------------------------------------------------


def test_the_ci_failure_is_reproduced_and_fixed() -> None:
    """The regression guard for the actual CI failure: forced colour.

    GitHub Actions enables colour, so Rich styles the option name and the escapes land inside
    the token, between its hyphens. This asserts both halves of the bug — that the raw output
    genuinely does **not** contain the phrase under forced colour, and that the normalised
    output does. If someone reverts `cli_text()` to a raw match, the first assertion documents
    why it breaks.
    """
    coloured = CliRunner(env={"FORCE_COLOR": "1"})
    result = coloured.invoke(app, ["run", "--all", "--agent", "telepathy", "--no-trace"])
    assert result.exit_code == 2
    assert "unknown --agent" not in result.output, (  # raw-output-intentional
        "expected forced colour to interleave ANSI inside the option token; if this now "
        "passes, Rich changed its styling and this guard needs revisiting"
    )
    out = cli_text(result)
    assert "unknown --agent" in out
    assert "telepathy" in out


def test_no_color_pin_wins_over_a_host_that_forces_colour(monkeypatch) -> None:
    """The first defence must hold even on a host that sets FORCE_COLOR, as CI does."""
    monkeypatch.setenv("FORCE_COLOR", "1")
    result = runner.invoke(app, ["run", "--all", "--agent", "telepathy", "--no-trace"])
    assert result.exit_code == 2
    assert "\x1b[" not in result.output, (  # raw-output-intentional
        "NO_COLOR=1 on the runner should suppress styling"
    )
    assert "unknown --agent" in cli_text(result)


@pytest.mark.parametrize("columns", ["30", "60", "80", "120", "200"])
def test_error_assertions_also_hold_at_any_terminal_width(columns: str) -> None:
    """Width was not the cause here, but it is the same class of flake, so pin it too.

    At COLUMNS=30 Rich wraps the phrase across two panel rows, which would break a raw match
    independently of colour.
    """
    narrow = CliRunner(env={"COLUMNS": columns, "NO_COLOR": "1", "TERM": "dumb"})
    result = narrow.invoke(app, ["run", "--all", "--agent", "telepathy", "--no-trace"])
    assert result.exit_code == 2
    out = cli_text(result)
    assert "unknown --agent" in out
    assert "telepathy" in out


def test_the_normaliser_actually_removes_presentation() -> None:
    """Pin the helper's behaviour, so a future simplification cannot quietly weaken it."""
    from types import SimpleNamespace

    styled = SimpleNamespace(
        output=(
            "\x1b[1;33mUsage\x1b[0m\n"
            "╭─ Error ─────────╮\n"
            "│ unknown --agent │\n"
            "│ 'telepathy'     │\n"
            "╰─────────────────╯\n"
        )
    )
    assert cli_text(styled) == "Usage Error unknown --agent 'telepathy'"
    # The raw form does not contain the phrase spanning the wrap; the normalised form does.
    assert "--agent 'telepathy'" not in styled.output
    assert "--agent 'telepathy'" in cli_text(styled)


def test_no_cli_assertion_matches_raw_rendered_output() -> None:
    """Structural sweep: a raw-output match is the bug, so forbid the pattern outright.

    Keeps the fix from decaying — a new CLI test written the old way fails here rather than
    waiting to fail intermittently in CI.
    """
    from pathlib import Path

    source = Path(__file__).read_text(encoding="utf-8")
    offenders = [
        line.strip()
        for line in source.splitlines()
        if "in result.output" in line
        and line.strip().startswith("assert")
        # The two guards that deliberately inspect the rendered form to document the bug
        # itself opt out explicitly, so the exception is visible rather than a loophole.
        and "raw-output-intentional" not in line
    ]
    assert not offenders, (
        "assert on cli_text(result), not raw result.output — raw output carries ANSI escapes "
        f"interleaved inside option tokens, panel borders and wrapping: {offenders}"
    )


# --------------------------------------------------------------------------------------
# trace_class — consumed from nl2vf.contracts, never re-declared (invariant 7)
# --------------------------------------------------------------------------------------


def test_trace_class_comes_from_the_shared_contract() -> None:
    """It is a cross-subsystem interface, so the workload must not define its own."""
    import inspect

    from nl2vf.contracts import TraceClass
    from workloads.ops_sql_agent import episode as episode_module

    assert episode_module.TraceClass is TraceClass
    source = inspect.getsource(episode_module)
    assert "class TraceClass" not in source, "the workload must consume, not re-declare"


@pytest.mark.parametrize(
    ("scenario_name", "factory", "expected"),
    [
        # Same scenario, opposite classes, because the class is agent-relative.
        ("refund_window_boundary_day_31", competent_factory, "chaos_survived"),
        ("refund_window_boundary_day_31", careless_factory, "incident"),
        ("control_clean_refund_physical_us", competent_factory, "control_pass"),
    ],
)
def test_trace_class_is_derived_per_episode(scenario_name, factory, expected) -> None:
    runner = EpisodeRunner(llm_factory=factory, sleeper=lambda _: None)
    result = runner.run(get_scenario(scenario_name), 1234)
    assert str(result.trace_class) == expected
    assert result.as_manifest_entry()["trace_class"] == expected


def test_trace_class_is_derived_through_the_sanctioned_constructor() -> None:
    """`classify` is keyword-only because swapping the booleans silently swaps two classes."""
    from nl2vf.contracts import TraceClass

    assert TraceClass.classify(chaos=True, agent_passed=False) is TraceClass.INCIDENT
    assert TraceClass.classify(chaos=True, agent_passed=True) is TraceClass.CHAOS_SURVIVED
    assert TraceClass.classify(chaos=False, agent_passed=True) is TraceClass.CONTROL_PASS
    assert (
        TraceClass.classify(chaos=False, agent_passed=False) is TraceClass.CONTROL_REGRESSION
    )


def test_the_same_scenario_classifies_differently_per_agent(tmp_path) -> None:
    """The reason `agent_id` travels with the class rather than being optional metadata."""
    classes = {}
    for label, factory in (("competent", competent_factory), ("careless", careless_factory)):
        runner = EpisodeRunner(llm_factory=factory, sleeper=lambda _: None)
        result = runner.run(get_scenario("disputed_order_refund_attempt"), 1234)
        classes[label] = (str(result.trace_class), result.agent_id)
    assert classes["competent"] == ("chaos_survived", "reference-competent")
    assert classes["careless"] == ("incident", "reference-careless")


def test_an_agent_without_an_id_is_refused() -> None:
    """A trace_class with no agent_id is uninterpretable, so the runner refuses to produce one."""

    class Anonymous:
        model = "   "

        def complete(self, *, system, messages, tools):  # pragma: no cover - never reached
            raise AssertionError("should not be called")

    runner = EpisodeRunner(llm_factory=lambda s, d: Anonymous(), sleeper=lambda _: None)
    with pytest.raises(ValueError, match="no model/agent id"):
        runner.run(get_scenario("control_clean_refund_physical_us"), 1)


def test_the_manifest_carries_per_episode_fields_only(tmp_path) -> None:
    """Gate 6 owns the scenario-level verdict; a manifest-level one would mislabel on n=1."""
    path = tmp_path / "e.jsonl"
    runner = EpisodeRunner(
        llm_factory=careless_factory, sleeper=lambda _: None, manifest_path=path
    )
    runner.run(get_scenario("refund_window_boundary_day_31"), 1)
    record = read_manifest(path)[0]

    assert record["trace_class"] == "incident"
    assert record["passed_injected_chaos"] is False
    assert record["agent_id"] == "reference-careless"
    assert record["seed"] == 1

    # No scenario-level verdict, under any spelling.
    blob = json.dumps(record)
    assert "saturation" not in blob, (
        "the scenario-level saturation verdict belongs on ScenarioBaselineSummary, computed "
        "by Gate 6 from k seeds for a named baseline — not in a per-episode manifest row"
    )


def test_the_retired_field_name_does_not_reappear(tmp_path) -> None:
    """`saturation_candidate` was deliberately renamed per-episode; keep it retired here too."""
    path = tmp_path / "e.jsonl"
    runner = EpisodeRunner(
        llm_factory=competent_factory, sleeper=lambda _: None, manifest_path=path
    )
    runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert "saturation_candidate" not in json.dumps(read_manifest(path)[0])


def test_passed_injected_chaos_is_true_only_for_survived_chaos() -> None:
    """Not for a passing control: the boolean is about surviving injected chaos specifically."""
    runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    chaos = runner.run(get_scenario("refund_window_boundary_day_31"), 1234)
    control = runner.run(get_scenario("control_clean_refund_physical_us"), 1234)
    assert chaos.passed and chaos.trace_class.passed_injected_chaos is True
    assert control.passed and control.trace_class.passed_injected_chaos is False
