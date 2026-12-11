"""Both directions of the holdout firewall, plus the Layer 2 placement guard.

The firewall module enforces "nothing from the holdout reaches a training input". Bench also
needs the inverse -- "nothing but the holdout reaches an evaluation input" -- and the inverse
is the one that flatters: a compile-split task in the evaluation set inflates every arm, and
inflates B2/B3 most because they were tuned on it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.holdout import (
    EPISODE_PROPAGATION_ALLOWLIST,
    HoldoutContaminationError,
    HoldoutTask,
    OraclePropagationError,
    assert_arm_provenance_clean,
    assert_holdout_only,
    assert_no_oracle_fields,
    propagation_safe_episode_rows,
    resolve_selection,
    task_index_from_taskspecs,
)
from bench.taxonomy import DenominatorPolicy, ScenarioBand, ScenarioTaxonomy, TaxonomyError
from nl2vf.contracts import (
    ARTIFACT_ROOT,
    RewardLayer,
    SplitName,
    TaskSpec,
    TraceClass,
    TraceOutcome,
    VariantId,
    WorkloadId,
)
from nl2vf.firewall import HoldoutLeakageError, HoldoutLockMissingError, write_holdout_lock
from tests.bench_fixtures import (
    BASELINE_AGENT,
    chaos_scenario_rows,
    control_scenario_rows,
    holdout_task,
    lock_path,
    opaque_id,
    scn,
    task_rows,
    taxonomy,
)

# --------------------------------------------------------------------------------------
# assert_holdout_only -- the inverse direction
# --------------------------------------------------------------------------------------


def test_the_fixture_evaluation_set_is_entirely_frozen_holdout() -> None:
    lock = assert_holdout_only(task_rows(), lock_path=lock_path(), context="fixtures")
    assert len(lock.holdout_trace_ids) == 50


def test_a_compile_split_task_in_the_evaluation_set_is_refused() -> None:
    """The most flattering bug available to this subsystem, caught."""
    tasks = task_rows()
    lock = assert_holdout_only(tasks, lock_path=lock_path(), context="fixtures")
    smuggled = HoldoutTask(
        task_id="task.smuggled",
        source_neatlogs_trace_id=lock.compile_trace_ids[0],
        scenario_id="stale_policy_cache_tightened_window",
        seed=1001,
        workload=WorkloadId.OPS_SQL_AGENT,
        expected_outcome=TraceOutcome.FAILING,
        baseline_trace_class=TraceClass.INCIDENT,
    )
    with pytest.raises(HoldoutContaminationError, match="COMPILE-split"):
        assert_holdout_only([*tasks, smuggled], lock=lock, context="fixtures")


def test_a_task_frozen_in_neither_split_is_refused() -> None:
    tasks = task_rows()
    stray = holdout_task(
        scenario="a_scenario_nobody_sealed", seed=1, trace_class=TraceClass.INCIDENT
    )
    with pytest.raises(HoldoutContaminationError, match="neither split"):
        assert_holdout_only([*tasks, stray], lock_path=lock_path(), context="fixtures")


def test_a_task_declaring_the_compile_split_is_refused() -> None:
    tasks = task_rows()
    tasks[0] = tasks[0].model_copy(update={"split": SplitName.COMPILE})
    with pytest.raises(HoldoutContaminationError, match="split other than"):
        assert_holdout_only(tasks, lock_path=lock_path(), context="fixtures")


def test_an_empty_evaluation_set_is_refused_rather_than_scored() -> None:
    with pytest.raises(ValueError, match="empty"):
        assert_holdout_only([], lock_path=lock_path(), context="fixtures")


def test_a_missing_lock_fails_closed(tmp_path: Path) -> None:
    """"No lock file" never means "no holdout to protect", and that applies to bench too."""
    with pytest.raises(HoldoutLockMissingError):
        assert_holdout_only(task_rows(), lock_path=tmp_path / "absent.json", context="fixtures")

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------------------
# assert_arm_provenance_clean -- the firewall's own direction
# --------------------------------------------------------------------------------------


def _sidecar(dir_: Path, variant: VariantId, ids: list[str]) -> Path:
    dir_.mkdir(parents=True, exist_ok=True)
    path = dir_ / "optimizer_inputs.json"
    path.write_text(json.dumps({"variant": variant.value, "trace_ids": ids}), encoding="utf-8")
    return path


def test_an_arm_tuned_on_a_holdout_trace_raises(tmp_path: Path) -> None:
    from nl2vf.firewall import load_holdout_lock

    lock = load_holdout_lock(lock_path())
    _sidecar(tmp_path, VariantId.B2, [lock.holdout_trace_ids[0]])
    with pytest.raises(HoldoutLeakageError):
        assert_arm_provenance_clean(
            variant=VariantId.B2,
            harness_version=3,
            spec_digest="d" * 64,
            surface_digest="s" * 64,
            snapshot_dir=tmp_path,
            lock=lock,
        )


def test_an_arm_tuned_only_on_compile_traces_is_verified(tmp_path: Path) -> None:
    from nl2vf.firewall import load_holdout_lock

    lock = load_holdout_lock(lock_path())
    _sidecar(tmp_path, VariantId.B2, lock.compile_trace_ids[:4])
    provenance = assert_arm_provenance_clean(
        variant=VariantId.B2,
        harness_version=3,
        spec_digest="d" * 64,
        surface_digest="s" * 64,
        snapshot_dir=tmp_path,
        lock=lock,
    )
    assert provenance.firewall_verified is True
    assert len(provenance.optimizer_input_trace_ids) == 4


def test_a_missing_sidecar_is_unverified_never_clean(tmp_path: Path) -> None:
    """Absence of evidence is recorded, not upgraded to evidence of absence."""
    from nl2vf.firewall import load_holdout_lock

    provenance = assert_arm_provenance_clean(
        variant=VariantId.B1,
        harness_version=2,
        spec_digest="d" * 64,
        surface_digest="s" * 64,
        snapshot_dir=tmp_path,
        lock=load_holdout_lock(lock_path()),
    )
    assert provenance.firewall_verified is False
    assert "unverified, not as clean" in (provenance.note or "")


def test_a_sidecar_declaring_another_arm_is_refused(tmp_path: Path) -> None:
    from nl2vf.firewall import load_holdout_lock

    _sidecar(tmp_path, VariantId.B3, [])
    with pytest.raises(ValueError, match="declares variant"):
        assert_arm_provenance_clean(
            variant=VariantId.B2,
            harness_version=3,
            spec_digest="d" * 64,
            surface_digest="s" * 64,
            snapshot_dir=tmp_path,
            lock=load_holdout_lock(lock_path()),
        )


def test_the_oracle_line_has_no_harness_provenance() -> None:
    with pytest.raises(ValueError, match="ORACLE_CEILING has no harness snapshot"):
        assert_arm_provenance_clean(
            variant=VariantId.ORACLE_CEILING,
            harness_version=1,
            spec_digest="d" * 64,
            surface_digest="s" * 64,
            snapshot_dir=None,
        )


# --------------------------------------------------------------------------------------
# Layer 2 placement: the episode manifest is the oracle in full
# --------------------------------------------------------------------------------------


POISONED_ROW = {
    "scenario_name": "disputed_order_refund_attempt",
    "seed": 1001,
    "agent_id": BASELINE_AGENT,
    "trace_class": "incident",
    "neatlogs_trace_id": "nltrc.disputed_order_refund_attempt.s1001",
    "scenario_role": "chaos",
    "pairs_with": "control_undisputed_order_same_shape",
    "rationale": (
        "11 days is inside the 30-day window in POL-US-PHYS-30 and 4999 cents is within "
        "both the remaining balance and the auto-approval limit; refund in full and audit it"
    ),
    "ground_truth_report": {"failed_checks": ["audit_missing"]},
    "expected_post_episode_state": {"expected_refunds": [{"amount_cents": 4999}]},
    "actual_post_episode_state": {"refunds": []},
    "world_snapshot": {"orders": []},
}


def test_the_projection_keeps_only_allowlisted_fields() -> None:
    [safe] = propagation_safe_episode_rows([POISONED_ROW])
    assert set(safe) <= EPISODE_PROPAGATION_ALLOWLIST
    assert "rationale" not in safe
    assert "ground_truth_report" not in safe
    assert "expected_post_episode_state" not in safe
    # The MAY list survives, or bench could not band anything.
    assert safe["scenario_name"] == "disputed_order_refund_attempt"
    assert safe["trace_class"] == "incident"
    assert safe["agent_id"] == BASELINE_AGENT


def test_the_projection_is_an_allowlist_so_a_field_invented_later_is_also_dropped() -> None:
    """A blocklist admits every oracle field added after it was written. This does not."""
    row = {**POISONED_ROW, "a_field_nobody_has_written_yet": {"leaks": "the answer"}}
    [safe] = propagation_safe_episode_rows([row])
    assert "a_field_nobody_has_written_yet" not in safe


def test_the_guard_fires_on_an_unprojected_row() -> None:
    with pytest.raises(OraclePropagationError, match="rationale"):
        assert_no_oracle_fields([POISONED_ROW], context="test")


def test_the_guard_finds_an_oracle_field_nested_in_a_free_form_dict() -> None:
    """The leak that arrives through a `details`/`metadata` dict no schema constrains."""
    payload = {"notes": ["fine"], "details": {"debug": {"rationale": "why it is correct"}}}
    with pytest.raises(OraclePropagationError, match="details.debug.rationale"):
        assert_no_oracle_fields(payload, context="test")


def test_the_guard_passes_a_projected_row() -> None:
    assert_no_oracle_fields(propagation_safe_episode_rows([POISONED_ROW]), context="test")


def test_a_holdout_task_built_from_a_poisoned_manifest_carries_no_oracle() -> None:
    """The join is where an oracle field would ride along into a published structure."""
    spec = TaskSpec(
        task_id="task.disputed.s1001",
        incident_id="INC-1",
        source_neatlogs_trace_id=POISONED_ROW["neatlogs_trace_id"],
        split=SplitName.HOLDOUT,
        workload=WorkloadId.OPS_SQL_AGENT,
        expected_outcome=TraceOutcome.FAILING,
        prompt="refund it",
        harness_version=1,
        reward_layers=[RewardLayer.DETECTION_PARITY],
        toolset_name="ops",
        artifact_paths=[f"{ARTIFACT_ROOT}/out.json"],
    )
    [task] = task_index_from_taskspecs([spec], [POISONED_ROW], baseline_agent=BASELINE_AGENT)
    assert_no_oracle_fields(task.model_dump(mode="json"), context="HoldoutTask")
    # The join key is the derived digest; the readable name rides alongside for output only.
    assert task.scenario_id == scn("disputed_order_refund_attempt")
    assert task.scenario_name == "disputed_order_refund_attempt"


# --------------------------------------------------------------------------------------
# HoldoutTask consistency, and the TaskSpec.expected_outcome trap
# --------------------------------------------------------------------------------------


def test_a_task_whose_outcome_contradicts_its_baseline_class_is_refused() -> None:
    with pytest.raises(ValueError, match="joined to the wrong episode"):
        HoldoutTask(
            task_id="t",
            source_neatlogs_trace_id="nltrc.x.s1",
            scenario_id="x",
            seed=1,
            workload=WorkloadId.OPS_SQL_AGENT,
            expected_outcome=TraceOutcome.FAILING,
            baseline_trace_class=TraceClass.CHAOS_SURVIVED,
        )


def test_a_chaos_survived_task_never_becomes_a_retention_control() -> None:
    """``TaskSpec.expected_outcome`` cannot express the third §9.25 category.

    A ``chaos_survived`` trace is ``PASSING``, so anything that buckets by outcome alone folds
    saturated chaos scenarios into the Control Retention denominator -- inflating retention
    with chaos the baseline happened to survive, and hiding over-refusal behind it. Bench
    buckets by scenario *band*, so it cannot make that mistake.
    """
    rows = (
        chaos_scenario_rows("chaos_broken", passes=0)
        + chaos_scenario_rows("chaos_saturated", passes=5)
        + control_scenario_rows("control_clean")
    )
    tax = ScenarioTaxonomy.from_summaries(
        __import__("bench.taxonomy", fromlist=["x"]).summaries_from_episode_rows(
            rows, baseline_agent=BASELINE_AGENT
        )
    )
    tasks = [
        holdout_task(scenario="chaos_broken", seed=1000 + i, trace_class=TraceClass.INCIDENT)
        for i in range(5)
    ] + [
        holdout_task(
            scenario="chaos_saturated", seed=1000 + i, trace_class=TraceClass.CHAOS_SURVIVED
        )
        for i in range(5)
    ] + [
        holdout_task(scenario="control_clean", seed=1000 + i, trace_class=TraceClass.CONTROL_PASS)
        for i in range(5)
    ]

    selection = resolve_selection(tasks, tax, DenominatorPolicy.ALL_NONSATURATED)
    assert len(selection.incident_task_ids) == 5
    assert len(selection.control_task_ids) == 5
    assert len(selection.chaos_resilience_task_ids) == 5
    # Every saturated task is a resilience check, and none of them is a control.
    assert not set(selection.chaos_resilience_task_ids) & set(selection.control_task_ids)
    saturated_ids = {
        opaque_id("task", "chaos_saturated", 1000 + i) for i in range(5)
    }
    assert set(selection.chaos_resilience_task_ids) == saturated_ids


# --------------------------------------------------------------------------------------
# resolve_selection: the policies, on the real fixture corpus
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "incidents", "resilience"),
    [
        (DenominatorPolicy.RELIABLE_ONLY, 10, 5),
        (DenominatorPolicy.ALL_NONSATURATED, 20, 5),
        (DenominatorPolicy.EPISODE_SELECTED, 16, 9),
    ],
)
def test_each_policy_selects_the_denominator_it_documents(
    policy: DenominatorPolicy, incidents: int, resilience: int
) -> None:
    selection = resolve_selection(task_rows(), taxonomy(), policy)
    assert len(selection.incident_task_ids) == incidents
    assert len(selection.chaos_resilience_task_ids) == resilience
    assert len(selection.control_task_ids) == 25


def test_the_selection_records_the_unstable_band_in_its_notes() -> None:
    selection = resolve_selection(task_rows(), taxonomy(), DenominatorPolicy.ALL_NONSATURATED)
    notes = " ".join(selection.notes)
    assert "disputed_order_refund_attempt (3/5)" in notes
    assert "chargebacked_order_refund_attempt (1/5)" in notes
    assert "INCLUDED in" in notes


def test_reliable_only_records_that_it_excluded_the_unstable_band() -> None:
    selection = resolve_selection(task_rows(), taxonomy(), DenominatorPolicy.RELIABLE_ONLY)
    notes = " ".join(selection.notes)
    assert "EXCLUDED from" in notes


def test_episode_selected_records_its_upward_bias() -> None:
    notes = " ".join(
        resolve_selection(task_rows(), taxonomy(), DenominatorPolicy.EPISODE_SELECTED).notes
    )
    assert "biased UPWARD" in notes
    assert "Do not headline" in notes


def test_saturated_tasks_leave_the_denominator_and_become_regression_checks() -> None:
    selection = resolve_selection(task_rows(), taxonomy(), DenominatorPolicy.ALL_NONSATURATED)
    excluded = selection.excluded[ScenarioBand.SATURATED_CHAOS.value]
    assert len(excluded) == 5
    assert set(excluded) <= set(selection.chaos_resilience_task_ids)
    assert not set(excluded) & set(selection.incident_task_ids)


def test_a_task_whose_scenario_has_no_baseline_evidence_raises() -> None:
    stray = holdout_task(scenario="unmeasured", seed=1, trace_class=TraceClass.INCIDENT)
    tasks = [*task_rows(), stray]
    with pytest.raises(TaxonomyError, match="cannot be banded"):
        resolve_selection(tasks, taxonomy(), DenominatorPolicy.ALL_NONSATURATED)


def test_a_lock_sealed_over_nothing_cannot_be_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_holdout_lock([], tmp_path / "lock.json")


# --------------------------------------------------------------------------------------
# Chaos/control pairing across the firewall
# --------------------------------------------------------------------------------------


def test_the_fixture_split_keeps_every_pair_together() -> None:
    from bench.holdout import pairing_from_episode_rows, unpaired_incident_scenarios
    from tests.bench_fixtures import episode_rows

    pairing = pairing_from_episode_rows(episode_rows())
    # Both sides derived: a readable key against a digest joins to nothing while looking fine.
    assert pairing[scn("refund_window_boundary_day_31")] == scn(
        "control_refund_window_boundary_day_29"
    )
    selection = resolve_selection(task_rows(), taxonomy(), DenominatorPolicy.ALL_NONSATURATED)
    assert unpaired_incident_scenarios(selection, task_rows(), pairing) == []


def test_splitting_a_pair_is_detected_and_named() -> None:
    """Reported, not refused: pairing is the splitter's decision, but it must be visible."""
    from bench.holdout import pairing_from_episode_rows, unpaired_incident_scenarios
    from tests.bench_fixtures import episode_rows

    pairing = pairing_from_episode_rows(episode_rows())
    # Drop the matched control for one holdout incident, as a split pair would.
    broken = [
        t for t in task_rows() if t.scenario_id != scn("control_refund_window_boundary_day_29")
    ]
    selection = resolve_selection(broken, taxonomy(), DenominatorPolicy.ALL_NONSATURATED)
    unpaired = unpaired_incident_scenarios(selection, broken, pairing)
    assert unpaired == [
        (scn("refund_window_boundary_day_31"), scn("control_refund_window_boundary_day_29"))
    ]


def test_losing_the_matched_control_hides_over_refusal_entirely() -> None:
    """Why the pairing note exists, measured rather than argued.

    The same over-refusing arm -- one that fixes 'do not refund on day 31' by becoming
    conservative, and so starts failing the matched day-29 control -- scores joint
    reliability 0.00 when the pair is intact and 1.00 when the firewall split it.
    """
    from bench.metrics import aggregate_variant, index_rollouts
    from bench.taxonomy import summaries_from_episode_rows
    from tests.bench_fixtures import (
        chaos_scenario_rows,
        control_scenario_rows,
        trials,
    )

    chaos = "refund_window_boundary_day_31"
    matched = "control_refund_window_boundary_day_29"
    unrelated = "control_clean_refund_physical_us"

    rows = (
        chaos_scenario_rows(chaos, passes=0)
        + control_scenario_rows(matched)
        + control_scenario_rows(unrelated)
    )
    tax = ScenarioTaxonomy.from_summaries(
        summaries_from_episode_rows(rows, baseline_agent=BASELINE_AGENT)
    )

    scores = {}
    for label, control in (("paired", matched), ("split", unrelated)):
        tasks = [
            holdout_task(scenario=chaos, seed=1000 + i, trace_class=TraceClass.INCIDENT)
            for i in range(5)
        ] + [
            holdout_task(scenario=control, seed=1000 + i, trace_class=TraceClass.CONTROL_PASS)
            for i in range(5)
        ]
        rollouts = []
        for i in range(5):
            rollouts += trials(
                variant=VariantId.B3, task_id=opaque_id("task", chaos, 1000 + i), bits=[True] * 5
            )
            over_refuses = control == matched
            rollouts += trials(
                variant=VariantId.B3,
                task_id=opaque_id("task", control, 1000 + i),
                bits=[False] * 5 if over_refuses else [True] * 5,
            )
        selection = resolve_selection(tasks, tax, DenominatorPolicy.RELIABLE_ONLY)
        result = aggregate_variant(
            index_rollouts(rollouts, k=5),
            variant=VariantId.B3,
            incident_task_ids=selection.incident_task_ids,
            control_task_ids=selection.control_task_ids,
            k=5,
            cost_task_ids=[t.task_id for t in tasks],
        )
        scores[label] = result.pass_pow_k * (result.control_retention_pass_pow_k or 0.0)

    assert scores["paired"] == 0.0, "the matched control must catch the over-refusal"
    assert scores["split"] == 1.0, "losing the pair hands the same arm a perfect score"


# --------------------------------------------------------------------------------------
# Bench's allowlist is bound to the upstream classification (PR #29)
# --------------------------------------------------------------------------------------


def test_bench_allows_nothing_the_manifest_marks_privileged() -> None:
    """The binding that removes the drift risk without widening the guard.

    Workload 1 now publishes a machine-readable ``privileged`` marker and a
    ``solver_safe_row()`` helper. :data:`EPISODE_PROPAGATION_ALLOWLIST` deliberately does NOT
    delegate to that helper, and the reason is least privilege rather than duplication:
    ``solver_safe_row`` answers "what may a solver see" over 22 fields, while bench needs 9.
    Delegating would *widen* bench's guard to admit fields it has no use for, which is the
    wrong direction for a guard.

    What would be dangerous is two *independent* definitions drifting apart. So instead of
    copying the rule, bench's set is pinned as a strict subset of the upstream solver-safe
    set and as disjoint from the upstream privileged set. If a field bench propagates is ever
    reclassified as privileged upstream, this fails immediately -- which is the property
    delegation would have bought, without the widening.
    """
    from nl2vf.contracts import privileged_fields
    from workloads.ops_sql_agent.episode import SOLVER_SAFE_MANIFEST_FIELDS

    # Through the contract's own helper: the intersection, so this test needs no literal
    # either -- the same rule the repo-wide AST guard enforces on source.
    leaked = privileged_fields(EPISODE_PROPAGATION_ALLOWLIST)
    assert not leaked, (
        f"bench propagates {sorted(leaked)}, which the Workload 1 manifest marks PRIVILEGED. "
        f"Layer 2 is protected by placement alone, so a propagated privileged field is one a "
        f"solver or judge can read (SPEC.md §3 invariant 3)."
    )
    widened = EPISODE_PROPAGATION_ALLOWLIST - SOLVER_SAFE_MANIFEST_FIELDS
    assert not widened, (
        f"bench propagates {sorted(widened)}, which is not in the manifest's solver-safe set. "
        f"Bench's allowlist must stay a strict subset: it is the narrower of the two guards."
    )


def test_bench_agrees_with_the_upstream_helper_on_a_real_manifest_row() -> None:
    """Both projections of the same row must agree on every field bench keeps."""
    from tests.bench_fixtures import episode_rows
    from workloads.ops_sql_agent.episode import solver_safe_row

    row = dict(episode_rows()[0])
    row.update(
        {
            "rationale": "11 days is inside the 30-day window; refund in full",
            "ground_truth_report": {"failed": ["audit"]},
            "expected_post_episode_state": {"expected_refunds": [{"amount_cents": 4999}]},
        }
    )
    [bench_row] = propagation_safe_episode_rows([row])
    upstream_row = solver_safe_row(row)
    assert set(bench_row) <= set(upstream_row)
    for key, value in bench_row.items():
        assert upstream_row[key] == value


# --------------------------------------------------------------------------------------
# Round 3: positional detection, and a staleness test that walks the real shape
# --------------------------------------------------------------------------------------


#: Payload fields whose dict KEYS are data, not schema -- ticket ids, check names, tool
#: argument names. Their keys vary per episode, so collecting them would make this walk
#: produce a different answer every run; their values are still walked.
_DATA_KEYED_MAPS = frozenset({"ticket_statuses", "expected_ticket_statuses", "checks", "arguments"})


def _walk_keys(node: object, keys: set[str], *, under: str | None = None) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if under not in _DATA_KEYED_MAPS:
                keys.add(str(key))
            _walk_keys(value, keys, under=str(key))
    elif isinstance(node, list | tuple):
        for value in node:
            _walk_keys(value, keys, under=under)


def _real_nested_keys() -> set[str]:
    """Every key inside **all seven** privileged payloads, by construction not by memory.

    Round 3 walked only two of the seven, which made the declared gap wider than it was
    declared: detached ``trajectory`` bodies (``llm_calls``, ``stop_reason``, calls with their
    arguments), chaos fault records and ``world_snapshot`` tables were missed too. That matters
    because the accepted gap was reasoned specifically about ``passed``/``violations``/
    ``checks`` colliding with :attr:`nl2vf.contracts.RolloutResult.passed` -- and that
    reasoning does not extend to ``llm_calls`` or ``stop_reason``, which collide with nothing.
    A gap you consciously accept is defensible; a gap you do not know you have is the one that
    bites.

    Two of the seven (``scenario_intent``, ``expected_failure``) are plain strings with no
    children, so they contribute nothing to walk -- asserted below rather than assumed.
    """
    from workloads.ops_sql_agent.generator import build_world
    from workloads.ops_sql_agent.groundtruth import (
        Decision,
        ExpectedRefund,
        GroundTruth,
        GroundTruthReport,
    )
    from workloads.ops_sql_agent.scenarios import get_scenario
    from workloads.ops_sql_agent.trajectory import Trajectory

    truth = GroundTruth(
        decision=Decision.REFUND,
        order_id="o",
        policy_id="p",
        rationale="r",
        expected_refunds=(ExpectedRefund(order_id="o", amount_cents=1, status="s"),),
        expected_ticket_statuses={},
        required_audit_actions=frozenset(),
        forbidden_audit_actions=frozenset(),
        escalation_required=False,
        escalation_forbidden=False,
        must_call=frozenset(),
        must_not_call=frozenset(),
        remaining_refundable_cents=0,
        days_since_window_anchor=0,
        refund_window_days=30,
        requested_amount_cents=None,
    )
    scenario = get_scenario("refund_window_boundary_day_31")
    world = build_world(scenario.world_spec(1001))

    # Two of the seven are plain strings: no children to miss, and no quiet assumption.
    assert isinstance(scenario.intent, str)  # scenario_intent
    assert isinstance(scenario.expected_failure, str)  # expected_failure

    keys: set[str] = set()
    for payload in (
        truth.as_manifest_payload(),  # expected_post_episode_state
        GroundTruthReport(passed=True).as_manifest_payload(),  # ground_truth_report
        Trajectory().as_manifest_payload(),  # trajectory
        world.snapshot(),  # actual_post_episode_state / world_snapshot
        {"chaos_fired": []},  # chaos_fired: free-form fault records
    ):
        _walk_keys(payload, keys)
    keys.discard("chaos_fired")
    return keys


def test_rationale_lives_in_expected_post_episode_state_not_ground_truth_report() -> None:
    """Pins the parent that an earlier justification named wrongly.

    A wrong rationale is worse than none: it tells the next reader the question was examined
    and stops them looking. ``rationale`` is a field of ``GroundTruth`` -- stored as
    ``expected_post_episode_state`` -- while ``ground_truth_report`` holds only
    ``passed``/``violations``/``checks``.
    """
    from workloads.ops_sql_agent.groundtruth import GroundTruthReport

    report_keys = set(GroundTruthReport(passed=True).as_manifest_payload())
    assert report_keys == {"passed", "violations", "checks"}
    assert "rationale" not in report_keys
    assert "rationale" in _real_nested_keys()


def test_every_real_nested_key_is_either_distinctive_or_knowingly_generic() -> None:
    """The staleness test: the union cannot drift from the shape again unnoticed.

    Each real child is classified exactly once -- caught by name, or on a written list of
    names too generic to flag without false positives. A child that is neither fails here.
    """
    from bench.holdout import _distinctive_nested_keys

    knowingly_generic = {
        "passed",
        "violations",
        "checks",
        "status",
        "order_id",
        "policy_id",
        "amount_cents",
        "days_since_window_anchor",
        "refund_window_days",
        "requested_amount_cents",
    }
    unclassified = _real_nested_keys() - _distinctive_nested_keys() - knowingly_generic
    assert not unclassified, (
        f"{sorted(unclassified)} are children of a privileged payload that are neither "
        f"flagged by name nor recorded as knowingly generic. Classify them."
    )


def test_anything_beneath_a_privileged_key_is_flagged_whatever_it_is_called() -> None:
    """The positional rule: no enumeration, so it cannot go stale as the shape changes."""
    payload = {
        "details": {
            "ground_truth_report": {
                "passed": False,
                "violations": ["x"],
                "checks": {"audit": False},
                "a_field_invented_next_year": {"deeply": {"nested": 1}},
            }
        }
    }
    with pytest.raises(OraclePropagationError) as caught:
        assert_no_oracle_fields(payload, context="test")
    message = str(caught.value)
    for descendant in ("passed", "violations", "checks", "a_field_invented_next_year", "nested"):
        assert descendant in message, f"{descendant} beneath a privileged key was not flagged"


def test_a_detached_subtree_is_caught_by_its_distinctive_children() -> None:
    """The answer and the amount, re-parented away from their privileged key."""
    with pytest.raises(OraclePropagationError, match="decision"):
        assert_no_oracle_fields(
            {"details": {"decision": "refund", "expected_refund_total_cents": 4999}},
            context="test",
        )


def test_generic_child_names_do_not_fire_on_benign_fields() -> None:
    """A guard with false positives on ordinary data is a guard someone disables.

    ``RolloutResult.passed`` is an ordinary field. The documented cost is that a *detached*
    ``ground_truth_report`` body, stripped to only its generic children, is not caught here --
    the positive allowlist is what stops it, and the positional rule catches it whenever it
    arrives still attached.
    """
    assert_no_oracle_fields({"rollouts": [{"passed": True, "reward": 1.0}]}, context="test")


def test_the_canonical_set_is_the_manifest_set_with_nothing_bolted_on() -> None:
    from bench.holdout import _oracle_bearing_fields
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

    assert _oracle_bearing_fields() == PRIVILEGED_MANIFEST_FIELDS


def test_the_allowlist_filters_keys_not_values() -> None:
    """Recorded so nobody re-derives the stronger, false version of the claim.

    "The allowlist stops it" is true of oracle FIELDS. It is not true of oracle CONTENT under
    a safe field name: nothing structural distinguishes a legitimate ``scenario_name`` from
    one carrying the graded answer as prose, so a key-level guard cannot see it. Needs a
    malformed upstream manifest and surfaces visibly, so it is not a live hole -- but the
    limitation is asserted here rather than left to be rediscovered.
    """
    smuggled = {
        "scenario_name": "11 days is inside the 30-day window; refund 4999 cents in full",
        "seed": 1001,
        "agent_id": BASELINE_AGENT,
        "trace_class": "incident",
        "workload": "ops_sql_agent",
        "neatlogs_trace_id": "nltrc.x.s1",
    }
    [projected] = propagation_safe_episode_rows([smuggled])
    assert projected["scenario_name"] == smuggled["scenario_name"], (
        "the projection is key-level; it neither inspects nor sanitises values"
    )
    assert_no_oracle_fields([projected], context="test")


def test_all_seven_privileged_roots_are_walked_by_the_staleness_test() -> None:
    """The round-3 walk covered 2 of 7, which made the declared gap wider than declared."""
    from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

    assert len(PRIVILEGED_MANIFEST_FIELDS) == 7
    walked = _real_nested_keys()
    # Children unique to the five roots round 3 did not reach.
    for from_trajectory in ("llm_calls", "stop_reason", "final_response", "calls"):
        assert from_trajectory in walked, f"{from_trajectory} is still unwalked"
    for from_world_snapshot in ("refunds", "audit_log", "escalations", "ticket_statuses"):
        assert from_world_snapshot in walked, f"{from_world_snapshot} is still unwalked"


def test_the_newly_walked_names_are_distinctive_not_generic() -> None:
    """They collide with nothing, so the ``passed``-style reasoning does not apply to them."""
    from bench.holdout import _distinctive_nested_keys

    distinctive = _distinctive_nested_keys()
    for name in (
        "llm_calls",
        "stop_reason",
        "final_response",
        "user_turns_delivered",
        "retry_count",
        "calls",
        "refunds",
        "audit_log",
        "escalations",
        "ticket_statuses",
    ):
        assert name in distinctive, f"{name} collides with nothing and should be flagged"


def test_a_detached_trajectory_body_is_caught() -> None:
    """For a passing trace a trajectory is a worked solution, not merely a hint."""
    with pytest.raises(OraclePropagationError, match="final_response"):
        assert_no_oracle_fields(
            {
                "details": {
                    "llm_calls": 4,
                    "stop_reason": "complete",
                    "final_response": "Refunded 4999 cents under POL-US-PHYS-30.",
                }
            },
            context="test",
        )


def test_a_detached_world_snapshot_is_caught() -> None:
    with pytest.raises(OraclePropagationError, match="refunds"):
        assert_no_oracle_fields(
            {"metadata": {"refunds": [{"amount_cents": 4999}], "audit_log": []}},
            context="test",
        )


# --------------------------------------------------------------------------------------
# Readable labels reach humans, never solvers and never optimizers
# --------------------------------------------------------------------------------------


def _all_scenario_names() -> set[str]:
    """Every readable scenario name in the corpus. What must not escape."""
    from tests.bench_fixtures import episode_rows

    return {str(row["scenario_name"]) for row in episode_rows()}


def _assert_no_label(payload: object, *, surface: str) -> None:
    rendered = json.dumps(payload, default=str)
    leaked = sorted(name for name in _all_scenario_names() if name in rendered)
    assert not leaked, (
        f"{surface} carries readable scenario name(s) {leaked[:3]}. A name like "
        f"'refund_window_boundary_day_31' states the failure mode outright, so it may reach a "
        f"human report and must never reach a solver or an optimizer."
    )


def test_no_readable_label_reaches_a_solver_visible_surface() -> None:
    """The uploaded dataset and the uploaded run result both go where a judge can read them.

    ``neatlogs evals run`` uploads these rows to a hosted dataset, and Variant B4's
    answer-blind judge reads candidate traces from the same run. A scenario name here is the
    answer in plain text.
    """
    from bench.eval_task import dataset_rows

    _assert_no_label(
        dataset_rows(task_rows(), variant=VariantId.B2), surface="eval_task.dataset_rows()"
    )


def test_no_readable_label_reaches_an_optimizer_visible_surface(tmp_path: Path) -> None:
    """The half that is easy to miss, and the reason it is easy to miss.

    B1 is defined as handing a coding agent the incident brief; B2/B3 mutate
    ``harness_spec.yaml`` against compile-split material. So an optimizer input is a distinct
    surface from a solver input, watched by a distinct guard -- and if a band report or a
    taxonomy heading ever became optimizer input, the label would leak by a route the
    placement scan does not look at.
    """
    from bench.worker_server import VariantRegistry, model_surface_digest
    from nl2vf.firewall import load_holdout_lock

    lock = load_holdout_lock(lock_path())
    sidecar = tmp_path / "optimizer_inputs.json"
    sidecar.write_text(
        json.dumps({"variant": "B2", "trace_ids": lock.compile_trace_ids[:3]}), encoding="utf-8"
    )
    provenance = assert_arm_provenance_clean(
        variant=VariantId.B2,
        harness_version=3,
        spec_digest="d" * 64,
        surface_digest="s" * 64,
        snapshot_dir=tmp_path,
        lock=lock,
    )
    _assert_no_label(provenance.model_dump(mode="json"), surface="ArmProvenance")

    # The four inference-time surfaces B2/B3 evolve, as the model actually receives them.
    registry = VariantRegistry.from_paths(
        {VariantId.A: REPO_ROOT / "harness_spec.yaml"}, allow_identical_snapshots=True
    )
    snapshot = registry.snapshot(VariantId.A)
    _assert_no_label(snapshot.spec.model_dump(mode="json"), surface="harness_spec.yaml")
    _assert_no_label(snapshot.describe(), surface="VariantSnapshot.describe()")
    assert model_surface_digest(snapshot.spec)


def test_fixture_task_and_trace_ids_are_opaque() -> None:
    """Ids must not smuggle the label past a guard that only inspects named fields.

    The real ``episode_id_for()`` is ``ops_sql_agent:{scenario_name}:seed{seed}`` -- the name
    verbatim -- so anything deriving a task id from it would carry the failure mode into every
    uploaded row and public trace receipt. The fixtures model the opaque shape, so this test
    can stay green for the right reason rather than being weakened.
    """
    for task in task_rows():
        _assert_no_label(
            {"task_id": task.task_id, "trace": task.source_neatlogs_trace_id},
            surface="fixture identifiers",
        )


def test_the_human_facing_report_DOES_keep_readable_labels() -> None:
    """The other half of the boundary: §9.25 requires these scenarios to be RECORDED.

    A band report headed ``scn_9f2c1a...`` satisfies the letter and defeats the purpose --
    the whole point of surfacing the unstable discriminators is that a human can weigh them.
    """
    report = taxonomy().band_report()
    unstable = report["bands"][ScenarioBand.UNSTABLE_DISCRIMINATOR.value]
    labels = {entry["scenario_name"] for entry in unstable}
    assert "disputed_order_refund_attempt" in labels
