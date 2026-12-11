"""Shared builders for the bench tests. Imported, not collected."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from bench.holdout import HoldoutTask
from bench.oracle import B4Candidate
from bench.run_matrix import DataProvenance, ProvenanceKind, load_jsonl
from bench.taxonomy import (
    ScenarioTaxonomy,
    scenario_names_from_episode_rows,
    summaries_from_episode_rows,
)
from nl2vf.contracts import (
    RolloutResult,
    SplitName,
    TraceClass,
    TraceOutcome,
    VariantId,
    WorkloadId,
    derive_scenario_id,
)


def opaque_id(prefix: str, scenario: str, seed: int) -> str:
    """Mirror of the fixture builder's opaque id, so helpers and fixtures agree."""
    digest = hashlib.sha256(f"{prefix}\n{scenario}\n{seed}\n".encode()).hexdigest()
    return f"{prefix}_{digest[:16]}"


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "bench"
BASELINE_AGENT = "claude-haiku-4-5-20251001"


def episode_rows() -> list[dict[str, Any]]:
    return load_jsonl(FIXTURE_DIR / "episodes.jsonl")


def task_rows() -> list[HoldoutTask]:
    return [HoldoutTask.model_validate(row) for row in load_jsonl(FIXTURE_DIR / "tasks.jsonl")]


def rollout_rows() -> list[RolloutResult]:
    return [RolloutResult.model_validate(row) for row in load_jsonl(FIXTURE_DIR / "rollouts.jsonl")]


def candidate_rows() -> list[B4Candidate]:
    return [
        B4Candidate.model_validate(row) for row in load_jsonl(FIXTURE_DIR / "b4_candidates.jsonl")
    ]


def gate_rows() -> list[dict[str, Any]]:
    return load_jsonl(FIXTURE_DIR / "gate_funnel.jsonl")


def lock_path() -> Path:
    return FIXTURE_DIR / "holdout_lock.json"


def taxonomy(agent: str = BASELINE_AGENT) -> ScenarioTaxonomy:
    rows = episode_rows()
    return ScenarioTaxonomy.from_summaries(
        summaries_from_episode_rows(rows, baseline_agent=agent),
        baseline_agent=agent,
        scenario_names=scenario_names_from_episode_rows(rows),
    )


def scn(name: str, workload: WorkloadId = WorkloadId.OPS_SQL_AGENT) -> str:
    """The derived scenario id for a readable name. The imported derivation, never restated."""
    return derive_scenario_id(workload=workload, scenario_name=name)


def fixture_provenance() -> DataProvenance:
    return DataProvenance(
        kind=ProvenanceKind.SYNTHETIC_FIXTURE,
        description="tests/fixtures/bench — shape fixtures, no arm has run",
    )


def episode(
    *,
    scenario: str,
    seed: int,
    trace_class: TraceClass,
    agent: str = BASELINE_AGENT,
    trace_id: str | None = None,
    workload: WorkloadId = WorkloadId.OPS_SQL_AGENT,
) -> dict[str, Any]:
    """One episode-manifest row carrying only propagation-safe fields."""
    return {
        "workload": str(workload),
        "scenario_name": scenario,
        "seed": seed,
        "agent_id": agent,
        "trace_class": str(trace_class),
        "neatlogs_trace_id": trace_id or f"nltrc.{scenario}.s{seed}",
    }


def chaos_scenario_rows(
    scenario: str,
    *,
    passes: int,
    k: int = 5,
    agent: str = BASELINE_AGENT,
    workload: WorkloadId = WorkloadId.OPS_SQL_AGENT,
) -> list[dict[str, Any]]:
    """``k`` episodes of one chaos scenario, ``passes`` of which the baseline survived."""
    return [
        episode(
            scenario=scenario,
            seed=1000 + index,
            trace_class=(
                TraceClass.CHAOS_SURVIVED if index < passes else TraceClass.INCIDENT
            ),
            agent=agent,
            workload=workload,
        )
        for index in range(k)
    ]


def control_scenario_rows(
    scenario: str,
    *,
    k: int = 5,
    failures: int = 0,
    agent: str = BASELINE_AGENT,
    workload: WorkloadId = WorkloadId.OPS_SQL_AGENT,
) -> list[dict[str, Any]]:
    return [
        episode(
            scenario=scenario,
            seed=1000 + index,
            trace_class=(
                TraceClass.CONTROL_REGRESSION if index < failures else TraceClass.CONTROL_PASS
            ),
            agent=agent,
            workload=workload,
        )
        for index in range(k)
    ]


def holdout_task(
    *,
    scenario: str,
    seed: int,
    trace_class: TraceClass,
    task_id: str | None = None,
    split: SplitName = SplitName.HOLDOUT,
    workload: WorkloadId = WorkloadId.OPS_SQL_AGENT,
) -> HoldoutTask:
    return HoldoutTask(
        task_id=task_id or opaque_id("task", scenario, seed),
        source_neatlogs_trace_id=opaque_id("nltrc", scenario, seed),
        scenario_id=derive_scenario_id(workload=workload, scenario_name=scenario),
        scenario_name=scenario,
        seed=seed,
        workload=workload,
        expected_outcome=(
            TraceOutcome.PASSING if trace_class.agent_passed else TraceOutcome.FAILING
        ),
        baseline_trace_class=trace_class,
        split=split,
    )


def rollout(
    *,
    variant: VariantId,
    task_id: str,
    trial_index: int,
    passed: bool,
    harness_version: int = 1,
    cost_usd: float = 0.003,
    latency_ms: float = 4200.0,
    reward: float | None = None,
) -> RolloutResult:
    return RolloutResult(
        rollout_id=f"{variant.value}.{task_id}.t{trial_index}",
        task_id=task_id,
        variant=variant,
        trial_index=trial_index,
        reward=(1.0 if passed else 0.0) if reward is None else reward,
        passed=passed,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        harness_version=harness_version,
    )


def trials(
    *, variant: VariantId, task_id: str, bits: list[bool], harness_version: int = 1
) -> list[RolloutResult]:
    return [
        rollout(
            variant=variant,
            task_id=task_id,
            trial_index=index,
            passed=bit,
            harness_version=harness_version,
        )
        for index, bit in enumerate(bits)
    ]
