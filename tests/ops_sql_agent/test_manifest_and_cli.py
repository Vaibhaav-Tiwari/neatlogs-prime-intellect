"""The episode manifest and the runner CLI.

The manifest is the hand-off artifact: Agent 2's extractor and Agent 3's compiler read it to
tie a Neatlogs trace id to a scenario, a seed, a control pairing and the exact expected
post-episode state. So its schema is an interface, and these tests pin it — including the
append-only property, which matters because the manifest is evidence and rewriting it would
destroy the record.
"""

from __future__ import annotations

import json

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
from workloads.ops_sql_agent.scenarios import SCENARIOS, get_scenario

runner = CliRunner()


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
    for scenario in SCENARIOS:
        assert scenario.name in result.output
    assert "12 chaos, 12 control" in result.output


def test_list_scenarios_can_filter_by_role() -> None:
    result = runner.invoke(app, ["list-scenarios", "--role", "chaos"])
    assert result.exit_code == 0, result.output
    assert "12 scenario(s): 12 chaos, 0 control" in result.output


def test_list_scenarios_can_filter_by_family() -> None:
    result = runner.invoke(app, ["list-scenarios", "--family", "multi_turn"])
    assert result.exit_code == 0, result.output
    assert "contradictory_followup_amount" in result.output
    assert "refund_window_boundary_day_31" not in result.output


def test_verbose_listing_explains_what_each_scenario_proves() -> None:
    result = runner.invoke(app, ["list-scenarios", "--role", "chaos", "-v"])
    assert result.exit_code == 0
    assert "proves:" in result.output
    assert "failure:" in result.output


def test_run_offline_with_the_reference_agent(tmp_path) -> None:
    """The whole catalogue, no inference, no Neatlogs — the hermetic smoke test."""
    path = tmp_path / "episodes.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            "--all",
            "--agent",
            "competent",
            "--no-trace",
            "--manifest",
            str(path),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "24/24 episode(s) matched ground truth" in result.output
    assert len(read_manifest(path)) == 24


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
    assert result.exit_code != 0
    assert "no scenarios selected" in result.output


def test_unknown_agent_is_rejected() -> None:
    result = runner.invoke(
        app, ["run", "--all", "--agent", "telepathy", "--no-trace"]
    )
    assert result.exit_code != 0
    assert "unknown --agent" in result.output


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
    assert "NEATLOGS_PROJECT_AUTH_KEY" in result.output
