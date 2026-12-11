"""The manifest's placement rule, made enforceable rather than documentary.

Reward Layer 2 is withheld **by placement alone**: SPEC.md §9 / PREFLIGHT §12 record that
`SUPPORTS_TASK_IMAGES` is honestly `False`, so isolated grading is unavailable. While a sandbox
boundary existed, keeping the oracle out of `TaskData` was belt-and-braces. Without one it is
the only thing between Variant B4's answer-blind judge and the graded answer — and a judge that
can read the answer is not reranking on production-observable signals, it is reading the key.
That does not weaken invariant 3, it voids it.

So the rule cannot live in prose. Three mechanisms here:

* every manifest row carries a top-level `privileged` list naming the fields that must not
  propagate;
* `solver_safe_row()` gives consumers a function to call instead of a rule to remember;
* and the partition test below fails the build when a **new** field appears in the row shape
  and has not been classified either way. That is the same shape as the `_KNOWN_GAPS`
  staleness check — a mechanism that keeps working after everyone has forgotten why it exists,
  because the build stops rather than the documentation aging.

Nothing is redacted from the manifest. Layer 2 grading legitimately needs every privileged
field, and extraction and human review get the whole row. The restriction is on placement.
"""

from __future__ import annotations

import json

import pytest

from workloads.ops_sql_agent.episode import (
    PRIVILEGED_MANIFEST_FIELDS,
    SOLVER_SAFE_MANIFEST_FIELDS,
    EpisodeRunner,
    read_manifest,
    solver_safe_row,
)
from workloads.ops_sql_agent.reference_agents import careless_factory, competent_factory
from workloads.ops_sql_agent.scenarios import SCENARIOS, get_scenario


@pytest.fixture(scope="module")
def rows(tmp_path_factory) -> list[dict]:
    """One failing and one passing episode, so both row shapes are covered."""
    path = tmp_path_factory.mktemp("manifest") / "episodes.jsonl"
    for factory in (careless_factory, competent_factory):
        runner = EpisodeRunner(
            llm_factory=factory, sleeper=lambda _: None, manifest_path=path
        )
        runner.run(get_scenario("refund_window_boundary_day_31"), 1)
        runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    return read_manifest(path)


# --------------------------------------------------------------------------------------
# The partition — the mechanism that survives everyone forgetting it exists
# --------------------------------------------------------------------------------------


def test_every_manifest_field_is_classified(rows) -> None:
    """A new field must be classified before it can ship.

    This is the load-bearing test. If someone adds an oracle-bearing field to the manifest and
    does not list it, the build fails here rather than the field quietly reaching a solver.
    """
    classified = PRIVILEGED_MANIFEST_FIELDS | SOLVER_SAFE_MANIFEST_FIELDS
    for row in rows:
        unclassified = sorted(set(row) - classified)
        assert not unclassified, (
            f"manifest field(s) {unclassified} are neither privileged nor solver-safe. "
            f"Classify them: if the field carries the oracle, a worked solution, authored "
            f"prose about correct behaviour, or world state the agent cannot observe, add it "
            f"to PRIVILEGED_MANIFEST_FIELDS; otherwise to SOLVER_SAFE_MANIFEST_FIELDS."
        )


def test_the_two_sets_are_disjoint() -> None:
    """A field in both would make `solver_safe_row` and the marker disagree."""
    overlap = sorted(PRIVILEGED_MANIFEST_FIELDS & SOLVER_SAFE_MANIFEST_FIELDS)
    assert not overlap, f"fields classified both ways: {overlap}"


def test_the_classification_is_not_stale(rows) -> None:
    """A classified field that no longer exists must be removed, not left as cover.

    Without this the lists would drift into a wishlist describing a manifest shape that no
    longer ships — the same decay the `_KNOWN_GAPS` staleness check prevents.
    """
    present: set[str] = set()
    for row in rows:
        present |= set(row)
    classified = PRIVILEGED_MANIFEST_FIELDS | SOLVER_SAFE_MANIFEST_FIELDS
    vanished = sorted(classified - present)
    assert not vanished, (
        f"these fields are classified but no longer in the manifest: {vanished}. Remove them."
    )


# --------------------------------------------------------------------------------------
# The marker
# --------------------------------------------------------------------------------------


def test_every_row_carries_the_privileged_marker(rows) -> None:
    for row in rows:
        assert row["privileged"] == sorted(PRIVILEGED_MANIFEST_FIELDS)


def test_the_marker_names_the_oracle_fields(rows) -> None:
    """Pin the specific fields, so silently dropping one from the list fails."""
    assert PRIVILEGED_MANIFEST_FIELDS == {
        "expected_post_episode_state",
        "actual_post_episode_state",
        "ground_truth_report",
        "trajectory",
        "scenario_intent",
        "expected_failure",
        "chaos_fired",
    }


def test_the_marker_itself_is_safe_to_propagate(rows) -> None:
    """It is a list of field names, so it leaks nothing and is useful downstream."""
    assert "privileged" in SOLVER_SAFE_MANIFEST_FIELDS
    assert "privileged" in solver_safe_row(rows[0])


# --------------------------------------------------------------------------------------
# solver_safe_row
# --------------------------------------------------------------------------------------


def test_solver_safe_row_drops_every_privileged_field(rows) -> None:
    for row in rows:
        safe = solver_safe_row(row)
        assert not (set(safe) & PRIVILEGED_MANIFEST_FIELDS)


def test_solver_safe_row_keeps_what_the_pipeline_needs(rows) -> None:
    """The extractor still needs provenance, pairing and stratification keys."""
    safe = solver_safe_row(rows[0])
    for field in (
        "neatlogs_trace_id",
        "scenario_name",
        "scenario_role",
        "pairs_with",
        "seed",
        "trace_class",
        "agent_id",
        "workflow_name",
    ):
        assert field in safe, f"{field} is needed downstream and must survive the filter"


def test_solver_safe_row_drops_unknown_keys(rows) -> None:
    """Fails closed: a field added later cannot reach a solver merely by being new."""
    poisoned = {**rows[0], "__future_oracle_field__": {"answer": 42}}
    assert "__future_oracle_field__" not in solver_safe_row(poisoned)


def test_no_oracle_content_survives_the_filter(rows) -> None:
    """Content check, not just a key check.

    The structural test could pass while an oracle value hid inside a surviving field, so this
    searches the serialised safe row for values that only the oracle knows.
    """
    for row in rows:
        safe = json.dumps(solver_safe_row(row))
        oracle = row["expected_post_episode_state"]
        # The prose rationale is the worst single leak; it must not appear anywhere.
        assert oracle["rationale"] not in safe
        assert oracle["rationale"][:40] not in safe
        # Nor the mandated audit actions, which state what a correct run must record.
        for action in oracle["required_audit_actions"]:
            assert action not in safe
        # Deliberately NOT asserted: the bare `decision` label. It is one of four enum
        # values and "refund" is an unavoidable substring of legitimate safe content --
        # `scenario_name` ("refund_window_boundary_day_31") and tool names in
        # `service_statuses` ("issue_refund"). Asserting it produced a false positive, and a
        # content check that cries wolf is worse than one with a stated limit.
        # Nor the agent's own final message, which for a passing trace is a worked solution.
        final = row["trajectory"].get("final_response")
        if final:
            assert final[:40] not in safe


def test_scenario_name_is_a_recorded_judgement_call(rows) -> None:
    """`scenario_name` is solver-safe, and that is a decision rather than an oversight.

    Several names describe the failure mode -- `refund_window_boundary_day_31`,
    `empty_ticket_search_over_refusal` -- so a solver reading one learns something about the
    answer. It is classified safe because the extractor needs it for pairing and
    stratification and because the compiled task's own identity already implies its family.
    Pinned here so the trade-off is visible: if a consumer ever places scenario names in front
    of a solver and this proves too generous, this test is where the reasoning lives.
    """
    telling = [
        s.name
        for s in SCENARIOS
        if any(word in s.name for word in ("boundary", "over_refusal", "undercounts"))
    ]
    assert telling, "expected some scenario names to describe their failure mode"
    assert "scenario_name" in SOLVER_SAFE_MANIFEST_FIELDS


def test_the_rationale_really_is_prose_worth_protecting(rows) -> None:
    """Guards the premise: if `rationale` ever became a terse code, revisit the reasoning."""
    rationale = rows[0]["expected_post_episode_state"]["rationale"]
    assert len(rationale) > 60
    assert " " in rationale.strip()


# --------------------------------------------------------------------------------------
# The emitted corpus itself
# --------------------------------------------------------------------------------------


def test_a_passing_trajectory_is_a_worked_solution(rows) -> None:
    """Why `trajectory` is privileged and not merely verbose.

    A control's trajectory names every tool, its arguments and the outcome in prose. An
    incident task whose paired control trajectory leaked would be solvable by transcription,
    which is a different leak from the oracle but just as fatal.
    """
    passing = [r for r in rows if r["passed"]]
    assert passing, "expected at least one passing episode in the fixture"
    row = passing[0]
    tools = {call["tool"] for call in row["trajectory"]["calls"]}
    assert {"get_order", "lookup_refund_policy"} <= tools
    assert row["trajectory"]["calls"][0]["arguments"]


def test_the_rule_is_consistent_across_every_scenario(competent_results) -> None:
    """Every scenario's row must classify, not just the two in the fixture.

    Reads the session-shared episodes rather than re-running all 104: the row *shape* is what
    is under test here, and it does not depend on the seed, so a second full pass over the
    catalogue bought nothing but ~56 seconds of CI.
    """
    classified = PRIVILEGED_MANIFEST_FIELDS | SOLVER_SAFE_MANIFEST_FIELDS
    assert len(competent_results) == len(SCENARIOS)
    for scenario in SCENARIOS:
        row = competent_results[scenario.name].as_manifest_entry()
        assert not set(row) - classified, scenario.name
        assert not set(solver_safe_row(row)) & PRIVILEGED_MANIFEST_FIELDS, scenario.name
