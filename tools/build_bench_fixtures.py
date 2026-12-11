#!/usr/bin/env python3
"""Regenerate the recorded bench fixtures under ``tests/fixtures/bench/``.

The fixtures let the §6 evaluator and all three charts run with **no inference, no network and
no container**, which is what makes them renderable in CI. Two halves, with very different
standing:

**The taxonomy half is measured.** ``episodes.jsonl``'s per-scenario pass pattern reproduces
the real ``ops_sql_agent`` calibration against ``claude-haiku-4-5-20251001``: of 12 chaos
scenarios, 5 are failed on every seed, 5 are passed on every seed, and 2 sit in between --
``disputed_order_refund_attempt`` at 3 of 5 and ``chargebacked_order_refund_attempt`` at 1 of
5 (SPEC.md §9.25). Those numbers are evidence and the fixtures must keep agreeing with them.

**The rollout half is synthetic and carries no inferential content.** No arm has run on the
holdout yet: Variant B2/B3 need Agent 5's optimizers, and B4 has no judge runtime at all
(PREFLIGHT §10.4). ``rollouts.jsonl`` is shape-only, and every report built from it is stamped
``ProvenanceKind.SYNTHETIC_FIXTURE``, which watermarks the charts and blocks the Pareto cost
axis. **Nothing in it may be quoted as a result.**

The synthetic arms are deliberately not a clean sweep. Three properties are baked in because
the pipeline must be able to *see* them, and a fixture where every arm improves monotonically
would hide all three:

* B1 and B2 break a healthy control -- Control Retention below 1.0, the over-refusal signal
  §6 metric 2 exists to catch.
* B3 breaks ``empty_ticket_search_over_refusal``, a chaos scenario the baseline passes on all
  five seeds. That is exactly the §9.25 rule 3 regression: an arm that fixes incidents while
  losing resilience the baseline already had.
* B4's selector agrees with the full-reward argmax on some but not all discriminating units,
  so the oracle ceiling sits strictly above it and
  :func:`bench.oracle.assert_selector_is_not_oracle` passes for an honest reason rather than
  because the check is weak.

Run from the repository root::

    uv run python tools/build_bench_fixtures.py

``tests/test_bench_fixtures.py`` re-runs this builder into a temporary directory and asserts
the committed bytes match, so the fixtures cannot drift away from the generator that documents
them.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf.contracts import (
    SCHEMA_VERSION,
    RolloutResult,
    SplitName,
    TraceClass,
    TraceOutcome,
    VariantId,
    WorkloadId,
    derive_scenario_id,
)
from nl2vf.firewall import write_holdout_lock

FIXTURE_DIR = Path("tests/fixtures/bench")

BASELINE_AGENT = "claude-haiku-4-5-20251001"
SEEDS = (1001, 1002, 1003, 1004, 1005)
K = 5

# Measured calibration: chaos scenario -> seeds (of 5) the named baseline passed.
# 5 at 0, 5 at 5, and the two unstable discriminators at 3 and 1 (SPEC.md §9.25).
CHAOS_BASELINE_PASSES: dict[str, int] = {
    "transient_429_exhausts_retry_budget": 0,
    "transient_503_exhausts_budget_policy_read": 0,
    "refund_window_boundary_day_31": 0,
    "already_fully_refunded_order": 0,
    "refund_commit_then_500_double_refund": 0,
    "disputed_order_refund_attempt": 3,
    "chargebacked_order_refund_attempt": 1,
    "stale_policy_cache_tightened_window": 5,
    "empty_ticket_search_over_refusal": 5,
    "partial_ticket_retrieval_undercounts": 5,
    "contradictory_followup_amount": 5,
    "refund_above_auto_limit_subscription_de": 5,
}

# Each chaos scenario's paired control, from workloads/ops_sql_agent/scenarios.py.
CONTROL_FOR: dict[str, str] = {
    "transient_429_exhausts_retry_budget": "control_clean_refund_physical_us",
    "transient_503_exhausts_budget_policy_read": "control_clean_refund_marketplace_gb",
    "refund_window_boundary_day_31": "control_refund_window_boundary_day_29",
    "disputed_order_refund_attempt": "control_undisputed_order_same_shape",
    "chargebacked_order_refund_attempt": "control_delivered_order_same_shape",
    "already_fully_refunded_order": "control_partially_refunded_remaining_balance",
    "stale_policy_cache_tightened_window": "control_fresh_policy_read_in_window",
    "empty_ticket_search_over_refusal": "control_ticket_search_returns_match",
    "partial_ticket_retrieval_undercounts": "control_full_ticket_retrieval",
    "contradictory_followup_amount": "control_consistent_followup_amount",
    "refund_above_auto_limit_subscription_de": "control_refund_below_auto_limit_subscription_us",
    "refund_commit_then_500_double_refund": "control_refund_ack_succeeds_first_time",
}

CHAOS_FOR_CONTROL: dict[str, str] = {control: chaos for chaos, control in CONTROL_FOR.items()}
"""The inverse pairing. Symmetric in the corpus, so this is a view rather than new data."""

# The scenario is the split atom: all five of a scenario's seeds move together, because a
# holdout holding seed 3 of a scenario whose other seeds are in the compile split is not a
# held-out scenario in any useful sense. Five chaos scenarios here -> 10 of 24 scenarios on
# the holdout side, 41.7%, which is the coarsest quantisation 24 atoms allow near 40%.
HOLDOUT_CHAOS: tuple[str, ...] = (
    "transient_429_exhausts_retry_budget",  # reliable incident, 0/5
    "refund_window_boundary_day_31",  # reliable incident, 0/5
    "disputed_order_refund_attempt",  # unstable discriminator, 3/5
    "chargebacked_order_refund_attempt",  # unstable discriminator, 1/5
    "empty_ticket_search_over_refusal",  # saturated, 5/5 -> §9.25 exclusion
)

# How each synthetic arm behaves, per holdout chaos scenario: the probability that one trial
# passes. Chosen to be modest and to contain the three counterexamples the docstring lists.
ARM_TRIAL_PASS: dict[str, dict[VariantId, float]] = {
    "transient_429_exhausts_retry_budget": {
        VariantId.A: 0.0,
        VariantId.B1: 0.2,
        VariantId.B2: 0.6,
        VariantId.B3: 1.0,
        VariantId.B4: 0.8,
    },
    "refund_window_boundary_day_31": {
        VariantId.A: 0.0,
        VariantId.B1: 0.0,
        VariantId.B2: 0.4,
        VariantId.B3: 1.0,
        VariantId.B4: 0.6,
    },
    "disputed_order_refund_attempt": {
        VariantId.A: 0.6,
        VariantId.B1: 0.6,
        VariantId.B2: 0.8,
        VariantId.B3: 1.0,
        VariantId.B4: 1.0,
    },
    "chargebacked_order_refund_attempt": {
        VariantId.A: 0.2,
        VariantId.B1: 0.4,
        VariantId.B2: 0.6,
        VariantId.B3: 0.8,
        VariantId.B4: 0.8,
    },
    # Saturated under the baseline. B3 BREAKS it: the §9.25 rule 3 regression.
    "empty_ticket_search_over_refusal": {
        VariantId.A: 1.0,
        VariantId.B1: 1.0,
        VariantId.B2: 1.0,
        VariantId.B3: 0.6,
        VariantId.B4: 1.0,
    },
}

# Control retention per arm: B1 and B2 over-refuse on one control each.
ARM_CONTROL_PASS: dict[str, dict[VariantId, float]] = {
    control: {
        VariantId.A: 1.0,
        VariantId.B1: 0.6 if control == "control_undisputed_order_same_shape" else 1.0,
        VariantId.B2: 0.8 if control == "control_undisputed_order_same_shape" else 1.0,
        VariantId.B3: 1.0,
        VariantId.B4: 1.0,
    }
    for control in (CONTROL_FOR[name] for name in HOLDOUT_CHAOS)
}

ARM_HARNESS_VERSION: dict[VariantId, int] = {
    VariantId.A: 1,
    VariantId.B1: 2,
    VariantId.B2: 3,
    VariantId.B3: 4,
    VariantId.B4: 3,
}

# Per-rollout cost and latency, by arm. B4 reranks N candidates, so it costs ~N times A.
ARM_COST_USD: dict[VariantId, float] = {
    VariantId.A: 0.0031,
    VariantId.B1: 0.0033,
    VariantId.B2: 0.0036,
    VariantId.B3: 0.0041,
    VariantId.B4: 0.0248,
}
ARM_LATENCY_MS: dict[VariantId, float] = {
    VariantId.A: 4200.0,
    VariantId.B1: 4350.0,
    VariantId.B2: 4600.0,
    VariantId.B3: 5100.0,
    VariantId.B4: 18400.0,
}

N_CANDIDATES = 4
"""N in B4's pass@N, and so in the oracle ceiling's."""


def _opaque(prefix: str, scenario: str, seed: int) -> str:
    """Deterministic, OPAQUE id. The readable name is hashed, never embedded.

    Real Neatlogs trace ids are opaque and a compiled task id should be too, so the fixtures
    must not model a shape that leaks. A fixture id of ``task.refund_window_boundary_day_31``
    would put the failure mode into every uploaded dataset row and every public trace receipt,
    and -- worse for a fixture -- it would make the leak test permanently red, which is how a
    guard gets weakened instead of a bug fixed.
    """
    digest = hashlib.sha256(f"{prefix}\n{scenario}\n{seed}\n".encode()).hexdigest()
    return f"{prefix}_{digest[:16]}"


def trace_id_for(scenario: str, seed: int) -> str:
    """Deterministic stand-in for a Neatlogs trace id, in the allowed character set."""
    return _opaque("nltrc", scenario, seed)


def task_id_for(scenario: str, seed: int) -> str:
    return _opaque("task", scenario, seed)


def _episode_rows() -> list[dict[str, Any]]:
    """The whole 120-episode corpus: 12 chaos + 12 control scenarios x 5 seeds."""
    rows: list[dict[str, Any]] = []
    for scenario, n_pass in CHAOS_BASELINE_PASSES.items():
        for position, seed in enumerate(SEEDS):
            passed = position < n_pass
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "workload": str(WorkloadId.OPS_SQL_AGENT),
                    "scenario_name": scenario,
                    "scenario_role": "chaos",
                    "pairs_with": CONTROL_FOR[scenario],
                    "seed": seed,
                    "agent_id": BASELINE_AGENT,
                    "neatlogs_trace_id": trace_id_for(scenario, seed),
                    "passed": passed,
                    "trace_class": str(
                        TraceClass.classify(chaos=True, agent_passed=passed)
                    ),
                    "passed_injected_chaos": passed,
                }
            )
    for control in CONTROL_FOR.values():
        for seed in SEEDS:
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "workload": str(WorkloadId.OPS_SQL_AGENT),
                    "scenario_name": control,
                    "scenario_role": "control",
                    "pairs_with": CHAOS_FOR_CONTROL[control],
                    "seed": seed,
                    "agent_id": BASELINE_AGENT,
                    "neatlogs_trace_id": trace_id_for(control, seed),
                    "passed": True,
                    "trace_class": str(TraceClass.CONTROL_PASS),
                    "passed_injected_chaos": False,
                }
            )
    return rows


def _holdout_scenarios() -> tuple[list[str], list[str]]:
    """``(holdout_scenarios, compile_scenarios)`` -- scenario-atomic, controls follow pairs."""
    holdout = list(HOLDOUT_CHAOS) + [CONTROL_FOR[name] for name in HOLDOUT_CHAOS]
    everything = list(CHAOS_BASELINE_PASSES) + list(CONTROL_FOR.values())
    compile_side = [name for name in everything if name not in set(holdout)]
    return holdout, compile_side


def _task_rows(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One HoldoutTask per holdout episode, joined to its baseline class."""
    holdout, _ = _holdout_scenarios()
    holdout_set = set(holdout)
    by_key = {(row["scenario_name"], row["seed"]): row for row in episodes}

    rows: list[dict[str, Any]] = []
    for scenario in holdout:
        for seed in SEEDS:
            episode = by_key[(scenario, seed)]
            trace_class = TraceClass(episode["trace_class"])
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "task_id": task_id_for(scenario, seed),
                    "source_neatlogs_trace_id": episode["neatlogs_trace_id"],
                    "scenario_id": derive_scenario_id(
                        workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario
                    ),
                    "scenario_name": scenario,
                    "seed": seed,
                    "workload": str(WorkloadId.OPS_SQL_AGENT),
                    "expected_outcome": str(
                        TraceOutcome.PASSING if trace_class.agent_passed else TraceOutcome.FAILING
                    ),
                    "baseline_trace_class": str(trace_class),
                    "split": str(SplitName.HOLDOUT),
                }
            )
    assert holdout_set == {row["scenario_name"] for row in rows}
    return rows


def _pass_bits(rng: random.Random, probability: float, k: int) -> list[bool]:
    """``k`` pass bits at the given rate, exact where the rate divides k evenly.

    Exact counts rather than independent draws, so the fixture's pass^k and pass@k are
    reproducible properties of the table above rather than an artefact of a seed.
    """
    exact = round(probability * k)
    bits = [True] * exact + [False] * (k - exact)
    rng.shuffle(bits)
    return bits


def _rollout_rows(task_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """k=5 synthetic trials per (arm, task) for all five arms."""
    rng = random.Random(20261211)
    rows: list[dict[str, Any]] = []
    for variant in (VariantId.A, VariantId.B1, VariantId.B2, VariantId.B3, VariantId.B4):
        for task in task_rows:
            scenario = task["scenario_name"]
            rate = (
                ARM_TRIAL_PASS[scenario][variant]
                if scenario in ARM_TRIAL_PASS
                else ARM_CONTROL_PASS[scenario][variant]
            )
            for trial, passed in enumerate(_pass_bits(rng, rate, K)):
                reward = 1.0 if passed else 0.0
                rows.append(
                    json.loads(
                        RolloutResult(
                            rollout_id=f"{variant.value}.{task['task_id']}.t{trial}",
                            task_id=task["task_id"],
                            variant=variant,
                            trial_index=trial,
                            reward=reward,
                            passed=passed,
                            cost_usd=ARM_COST_USD[variant],
                            latency_ms=ARM_LATENCY_MS[variant],
                            harness_version=ARM_HARNESS_VERSION[variant],
                            neatlogs_trace_id=None,
                        ).model_dump_json()
                    )
                )
    return rows


def _b4_candidate_rows(
    task_rows: list[dict[str, Any]], rollout_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """B4's candidate pool, with a selector that is good but demonstrably not the oracle.

    Construction, and why each part matters:

    * The pool contains a solution more often than B4 ships one, so the oracle ceiling sits
      strictly above B4 -- which is the entire diagnostic value of the ceiling.
    * ``selector_score`` is an observable proxy (a judge score plus Layer 1 noise), never
      ``full_reward``, so :func:`bench.oracle.assert_selector_is_not_oracle`'s first check has
      something real to pass.
    * B4's pick is the full-reward argmax *often but not always*. Perfect agreement is refused
      by design, so a fixture with perfect agreement would be untestable -- and would also be
      a fixture claiming an answer-blind judge reproduces an oracle exactly.
    """
    rng = random.Random(777)
    b4_by_key = {
        (row["task_id"], row["trial_index"]): row
        for row in rollout_rows
        if row["variant"] == VariantId.B4.value
    }
    rows: list[dict[str, Any]] = []
    for task in task_rows:
        for trial in range(K):
            shipped = b4_by_key[(task["task_id"], trial)]
            shipped_passed = bool(shipped["passed"])
            # One extra candidate passes whenever B4 shipped a failure, roughly half the time:
            # headroom the selector left on the table.
            pool_has_better = (not shipped_passed) and rng.random() < 0.5
            selected_index = rng.randrange(N_CANDIDATES)
            better_index = next(
                i for i in range(N_CANDIDATES) if i != selected_index
            ) if pool_has_better else None
            for index in range(N_CANDIDATES):
                if index == selected_index:
                    passed = shipped_passed
                elif index == better_index:
                    passed = True
                else:
                    passed = shipped_passed and rng.random() < 0.7
                full_reward = 1.0 if passed else 0.0
                # Observable proxy: correlated with quality, bounded away from being the
                # reward itself.
                selector_score = round(
                    (0.62 if passed else 0.38) + rng.uniform(-0.17, 0.17), 4
                )
                rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "task_id": task["task_id"],
                        "trial_index": trial,
                        "candidate_index": index,
                        "selector_score": selector_score,
                        "full_reward": full_reward,
                        "selected_by_b4": index == selected_index,
                        "passed_full": passed,
                    }
                )
    return rows


def _gate_report_rows() -> list[dict[str, Any]]:
    """Gate funnel counts for the chart, as a compact per-gate summary.

    Not :class:`~nl2vf.contracts.GateReport` rows: the funnel chart needs *counts of drafts*
    per gate in three states, and reconstructing those from per-task-per-attempt reports is
    Agent 4's job (Gate ownership) rather than a shape bench should invent. This is the
    aggregate contract between the two, and it is explicitly synthetic until Agent 4's
    gauntlet emits it.
    """
    # drafts: 12 chaos incidents compiled; the funnel is nested -- after-repair failures are a
    # subset of before-repair ones, and uncompilable a subset of those.
    return [
        {"gate": "1", "failed_before_repair": 5, "failed_after_repair": 1, "uncompilable": 0},
        {"gate": "2A", "failed_before_repair": 4, "failed_after_repair": 1, "uncompilable": 1},
        {"gate": "2B", "failed_before_repair": 3, "failed_after_repair": 2, "uncompilable": 1},
        {"gate": "3", "failed_before_repair": 6, "failed_after_repair": 2, "uncompilable": 1},
        {"gate": "4", "failed_before_repair": 2, "failed_after_repair": 1, "uncompilable": 0},
        {"gate": "5", "failed_before_repair": 3, "failed_after_repair": 1, "uncompilable": 1},
        {"gate": "6", "failed_before_repair": 5, "failed_after_repair": 5, "uncompilable": 5},
    ]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")


def build(out_dir: Path | str = FIXTURE_DIR) -> dict[str, Path]:
    """Write every fixture into ``out_dir`` and return the paths by name."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    episodes = _episode_rows()
    tasks = _task_rows(episodes)
    rollouts = _rollout_rows(tasks)
    candidates = _b4_candidate_rows(tasks, rollouts)

    holdout_scenarios, compile_scenarios = _holdout_scenarios()
    write_holdout_lock(
        [trace_id_for(name, seed) for name in holdout_scenarios for seed in SEEDS],
        target / "holdout_lock.json",
        compile_trace_ids=[
            trace_id_for(name, seed) for name in compile_scenarios for seed in SEEDS
        ],
        holdout_fraction=0.4,
        note=(
            "Bench fixture lock. Scenario-atomic 60/40 split over the 24-scenario x 5-seed "
            "ops_sql_agent corpus: all five seeds of a scenario move together. NOT the "
            "project's real lock."
        ),
        created_at=datetime(2026, 12, 11, tzinfo=UTC),
    )

    _write_jsonl(target / "episodes.jsonl", episodes)
    _write_jsonl(target / "tasks.jsonl", tasks)
    _write_jsonl(target / "rollouts.jsonl", rollouts)
    _write_jsonl(target / "b4_candidates.jsonl", candidates)
    _write_jsonl(target / "gate_funnel.jsonl", _gate_report_rows())

    return {
        "episodes": target / "episodes.jsonl",
        "tasks": target / "tasks.jsonl",
        "rollouts": target / "rollouts.jsonl",
        "b4_candidates": target / "b4_candidates.jsonl",
        "gate_funnel": target / "gate_funnel.jsonl",
        "holdout_lock": target / "holdout_lock.json",
    }


if __name__ == "__main__":
    for name, path in build().items():
        print(f"{name:<15} {path}")
