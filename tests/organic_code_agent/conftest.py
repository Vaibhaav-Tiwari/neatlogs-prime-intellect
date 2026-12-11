"""Shared fixtures for the Workload 2 tests.

These tests run **fully offline**: no inference, no Neatlogs, and no clone of the real
benchmark. They exercise the harness against a small polyglot-shaped fixture tree and two
recorded agent transcripts.

The fixture exercises under ``fixtures/benchmark`` are harness test material, **not**
benchmark episodes -- they exist to prove the runner materializes, scores and records
correctly. No number reported in the README comes from them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"

# The fixture exercises ship real `*_test.py` suites (that is the point -- the benchmark
# owns the success criterion). Without this, pytest would collect them as our own tests.
collect_ignore_glob = ["fixtures/*"]


@pytest.fixture
def fixture_checkout() -> Path:
    """A polyglot-shaped checkout: two exercises, one with a shared test helper."""
    return FIXTURES / "benchmark"


@pytest.fixture
def transcripts_dir() -> Path:
    return FIXTURES / "transcripts"


@pytest.fixture
def transcripts(transcripts_dir: Path) -> dict[str, dict]:
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(transcripts_dir.glob("*.json"))
    }


@pytest.fixture
def adder_task(fixture_checkout: Path):
    from workloads.organic_code_agent import benchmark as bench

    return bench.load_task(
        fixture_checkout / "python" / "exercises" / "practice" / "tiny-adder"
    )


@pytest.fixture
def multi_task(fixture_checkout: Path):
    from workloads.organic_code_agent import benchmark as bench

    return bench.load_task(
        fixture_checkout / "python" / "exercises" / "practice" / "tiny-multi"
    )
