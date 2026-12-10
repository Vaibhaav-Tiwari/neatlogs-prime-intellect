"""Fixtures for the Workload 1 test suite.

Every test in this package runs with **no inference and no network**: the LLM is always one of
the deterministic reference agents, and the only socket involved is the loopback listener the
workload's own simulated REST services bind. Sleeps are replaced by a recorder so the declared
retry backoff can be asserted exactly without spending wall-clock time — the policy is never
weakened to make the suite fast.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from nl2vf.contracts import HarnessSpec
from nl2vf.harness import load_harness_spec
from workloads.ops_sql_agent.chaos import ChaosPlan
from workloads.ops_sql_agent.generator import FocusOrderSpec, WorldSpec, build_world
from workloads.ops_sql_agent.scenarios import EPISODE_NOW
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.world import World

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESS_SPEC_PATH = REPO_ROOT / "harness_spec.yaml"

FIXED_NOW = EPISODE_NOW
"""Tests pin the same instant the scenarios do, so test and episode arithmetic cannot drift."""


@pytest.fixture(scope="session")
def harness_spec_path() -> Path:
    """Path to the one real ``harness_spec.yaml`` at the repo root."""
    return HARNESS_SPEC_PATH


@pytest.fixture(scope="session")
def harness_spec() -> HarnessSpec:
    """The real shared harness artifact — never a copy (SPEC.md §3 invariant 1)."""
    return load_harness_spec(HARNESS_SPEC_PATH)


@pytest.fixture
def no_sleep() -> Callable[[float], None]:
    """A sleeper that records instead of sleeping."""

    def sleeper(seconds: float) -> None:
        recorded.append(seconds)

    recorded: list[float] = []
    sleeper.recorded = recorded  # type: ignore[attr-defined]
    return sleeper


@pytest.fixture
def simple_focus() -> FocusOrderSpec:
    """A plain refundable physical/US order: delivered 11 days into a 30-day window."""
    return FocusOrderSpec(
        order_id="ORD-100482",
        customer_id="CUS-41022",
        order_type="physical",
        region="US",
        status="delivered",
        total_cents=4_999,
        placed_days_ago=14,
        delivered_days_ago=11,
    )


@pytest.fixture
def world(simple_focus: FocusOrderSpec) -> World:
    built = build_world(WorldSpec(seed=7, now=FIXED_NOW, focus=simple_focus))
    yield built
    built.close()


@pytest.fixture
def services(world: World) -> OpsServices:
    with OpsServices(world, ChaosPlan(), seed=7) as running:
        yield running
