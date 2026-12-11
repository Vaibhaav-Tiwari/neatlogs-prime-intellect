"""The committed band-input summary (`workloads/ops_sql_agent/corpus_v3_band_inputs.json`).

Why this file is in version control at all
------------------------------------------
`nl2vf/validation/corpus.py` bands every chaos scenario by how many of its k seeds the
baseline passed -- 0 of 5 is a reliable incident, 5 of 5 is saturated and leaves the Incident
Fix Rate denominator (SPEC.md §9.25), anything between is unstable. The thresholds are the
gauntlet's to own; the *measurement* behind them is Workload 1's, and it is obtainable only
from the emitted manifest.

It was first published as a per-sandbox session artifact, which is unreadable by any other
agent: there is no path out of a worker's artifact directory, so the consumer would have sat
blocked waiting for a human relay. Committed data removes the relay. This is the general
lesson, not a one-off -- anything another subsystem *consumes* belongs in the repo, and only
things a person reads belong in artifacts.

What this test can and cannot check
-----------------------------------
The emitted manifest lives under the gitignored `artifacts/`, so this cannot verify the
summary against the corpus it came from -- that check happens when `band-inputs` regenerates
it. What it can do is catch the summary going stale against the *catalogue*: a renamed or
deleted scenario, a band set that stops partitioning, or a readable scenario id. Those are the
failure modes that would silently drop a scenario out of every band, which is exactly the harm
`assert_scenarios_match_workload` exists to prevent one layer up.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.contracts import scenario_id_violation
from workloads.ops_sql_agent.prescreen import EMISSION_SEEDS, PILOT_SEEDS, RETIRED_SEEDS
from workloads.ops_sql_agent.scenarios import SCENARIOS_BY_NAME, Role

BAND_INPUTS = Path(__file__).resolve().parents[2] / (
    "workloads/ops_sql_agent/corpus_v3_band_inputs.json"
)


@pytest.fixture(scope="module")
def summary() -> dict:
    assert BAND_INPUTS.is_file(), (
        f"{BAND_INPUTS} is missing. Regenerate it with "
        f"`nl2vf-ops-sql-agent band-inputs` -- the gauntlet consumes it to band the corpus."
    )
    return json.loads(BAND_INPUTS.read_text(encoding="utf-8"))


def _banded(summary: dict) -> set[str]:
    return (
        set(summary["RELIABLE_INCIDENT_SCENARIOS"])
        | set(summary["SATURATED_SCENARIOS"])
        | set(summary["UNSTABLE_SCENARIOS"])
    )


# --------------------------------------------------------------------------------------
# The bands must partition
# --------------------------------------------------------------------------------------


def test_the_three_bands_are_disjoint(summary: dict) -> None:
    """A scenario in two bands would be counted twice in the denominator."""
    reliable = set(summary["RELIABLE_INCIDENT_SCENARIOS"])
    saturated = set(summary["SATURATED_SCENARIOS"])
    unstable = set(summary["UNSTABLE_SCENARIOS"])
    assert not reliable & saturated
    assert not reliable & unstable
    assert not saturated & unstable


def test_every_banded_scenario_still_exists(summary: dict) -> None:
    """Staleness guard: a renamed scenario must not linger here.

    This is the failure that drops a scenario out of every band "without any number changing
    name", which is the harm the gauntlet's own catalogue check is written against.
    """
    unknown = sorted(n for n in _banded(summary) if n not in SCENARIOS_BY_NAME)
    assert not unknown, (
        f"these banded scenarios are not in the catalogue: {unknown}. Regenerate with "
        f"`nl2vf-ops-sql-agent band-inputs`."
    )


def test_only_chaos_scenarios_are_banded(summary: dict) -> None:
    """Controls are not incidents and must never reach the Fix Rate denominator."""
    controls = sorted(
        n for n in _banded(summary) if SCENARIOS_BY_NAME[n].role is not Role.CHAOS
    )
    assert not controls, f"control scenarios appear in the bands: {controls}"


def test_the_unstable_band_is_strictly_between_the_others(summary: dict) -> None:
    """0 and k belong to the other two bands by definition, so neither may appear here."""
    k = len(summary["emission_seeds"])
    for name, seeds_passed in summary["UNSTABLE_SCENARIOS"].items():
        assert 0 < seeds_passed < k, f"{name} passed {seeds_passed}/{k} and is not unstable"


# --------------------------------------------------------------------------------------
# The seed guardrail, recorded rather than assumed
# --------------------------------------------------------------------------------------


def test_the_summary_records_the_disjoint_seed_blocks(summary: dict) -> None:
    """The guardrail is in the data, not only in a module constant.

    A consumer reading this file can verify for itself that screening and evaluation did not
    share a seed, instead of trusting that they did not.
    """
    assert summary["pilot_seeds"] == list(PILOT_SEEDS)
    assert summary["emission_seeds"] == list(EMISSION_SEEDS)
    assert summary["retired_seeds"] == list(RETIRED_SEEDS)
    assert not set(summary["pilot_seeds"]) & set(summary["emission_seeds"])
    assert not set(summary["emission_seeds"]) & set(summary["retired_seeds"])


def test_the_corpus_was_emitted_on_the_emission_seeds(summary: dict) -> None:
    """And on nothing else -- a stray pilot seed in the corpus is the contamination."""
    assert summary["seeds_observed"] == list(EMISSION_SEEDS)


# --------------------------------------------------------------------------------------
# Join keys
# --------------------------------------------------------------------------------------


def test_every_scenario_id_is_a_genuine_opaque_id(summary: dict) -> None:
    """Gate 6 joins on these, and a readable key would tell a solver the failure mode."""
    for name, scenario_id in summary["scenario_ids"].items():
        assert scenario_id_violation(scenario_id) is None, f"{name}: {scenario_id}"


def test_the_control_regressions_are_controls(summary: dict) -> None:
    """A `control_regression` is by definition a control, and is not a passing episode."""
    for name in summary["control_regressions"]:
        assert name in SCENARIOS_BY_NAME, name
        assert SCENARIOS_BY_NAME[name].role is Role.CONTROL, name


# --------------------------------------------------------------------------------------
# Self-describing: a band verdict is agent-relative AND seed-relative
# --------------------------------------------------------------------------------------


def test_the_summary_names_the_baseline_agent(summary: dict) -> None:
    """Without it the bands are uninterpretable.

    "0 of 5 seeds passed" is a statement about *an agent*. A summary that omits which one
    cannot be joined to anything, and worse, could be silently joined to the wrong arm.
    """
    assert summary["baseline_agent"] == "claude-haiku-4-5-20251001"


def test_every_scenario_records_its_outcome_on_exactly_the_emission_seeds(
    summary: dict,
) -> None:
    """The hazard this closes is a summary built with five distinct-but-WRONG seeds.

    That passes every structural validator -- k == 5, seeds distinct, length matches k -- and
    joins to nothing while looking correct. It is the divergent-but-well-formed failure the
    scenario-id checksum rejects, one layer up, and only the seeds being *in the file* lets a
    consumer check it.
    """
    expected = {str(seed) for seed in EMISSION_SEEDS}
    for name, entry in summary["scenarios"].items():
        if not entry["emitted"]:
            # Screened and rejected, so never run on these seeds. An empty measurement is a
            # fact; inventing one would be the hazard this whole file guards against.
            assert entry["per_seed_passed"] == {}, name
            assert entry["seeds_run"] == 0, name
            continue
        assert set(entry["per_seed_passed"]) == expected, name
        assert entry["seeds_run"] == len(EMISSION_SEEDS), name
    assert summary["k"] == len(EMISSION_SEEDS)


def test_seeds_passed_agrees_with_the_per_seed_outcomes(summary: dict) -> None:
    """The aggregate must be derivable from the detail, or one of them is stale."""
    for name, entry in summary["scenarios"].items():
        assert entry["seeds_passed"] == sum(entry["per_seed_passed"].values()), name


def test_the_band_lists_agree_with_the_per_scenario_detail(summary: dict) -> None:
    """Two views of the same measurement must not be able to disagree.

    The band lists are a convenience; the per-scenario detail is the source. Deriving the
    former from the latter here means a hand-edit to either is caught.
    """
    k = summary["k"]
    chaos = {
        name: entry["seeds_passed"]
        for name, entry in summary["scenarios"].items()
        if entry["role"] == "chaos" and entry["emitted"]
    }
    assert sorted(n for n, p in chaos.items() if p == 0) == sorted(
        summary["RELIABLE_INCIDENT_SCENARIOS"]
    )
    assert sorted(n for n, p in chaos.items() if p == k) == sorted(
        summary["SATURATED_SCENARIOS"]
    )
    assert {n: p for n, p in sorted(chaos.items()) if 0 < p < k} == summary[
        "UNSTABLE_SCENARIOS"
    ]


def test_only_chaos_scenarios_carry_a_screen_verdict(summary: dict) -> None:
    """Controls are kept or discarded with their twin, so they are never screened.

    A verdict on a control would imply it had been judged on the baseline-fails criterion,
    which is exactly backwards for something required to pass.
    """
    for name, entry in summary["scenarios"].items():
        if entry["role"] == "chaos":
            assert entry["screen_verdict"], f"{name} has no screening verdict"
            assert entry["screen_verdict"].startswith(("kept_", "rejected_")), name
        else:
            assert entry["screen_verdict"] is None, name


def test_emission_follows_the_screening_verdict_exactly(summary: dict) -> None:
    """A chaos scenario is emitted if and only if the screen kept it.

    Both directions matter. A rejected candidate in the corpus would put a scenario with no
    optimization signal into the denominator; a kept candidate missing from it would silently
    shrink the denominator instead. Stated as a biconditional so neither can pass alone.
    """
    for name, entry in summary["scenarios"].items():
        if entry["role"] != "chaos":
            continue
        kept = entry["screen_verdict"].startswith("kept_")
        assert kept == entry["emitted"], (
            f"{name}: verdict={entry['screen_verdict']} but emitted={entry['emitted']}"
        )


def test_the_trace_classes_match_the_per_seed_outcomes(summary: dict) -> None:
    """`control_regression` is the label for a control that failed, not a rounding of a pass.

    This is the taxonomy check: a control failing on some seeds must be labelled
    `control_regression` on exactly those seeds and `control_pass` on the rest.
    """
    for name, entry in summary["scenarios"].items():
        for seed, ok in entry["per_seed_passed"].items():
            cls = entry["trace_classes"][seed]
            if entry["role"] == "control":
                assert cls == ("control_pass" if ok else "control_regression"), (name, seed)
            else:
                assert cls == ("chaos_survived" if ok else "incident"), (name, seed)


def test_the_control_regression_list_is_exactly_the_controls_that_failed(
    summary: dict,
) -> None:
    derived = sorted(
        name
        for name, entry in summary["scenarios"].items()
        if entry["role"] == "control" and entry["seeds_passed"] < entry["seeds_run"]
    )
    assert derived == sorted(summary["control_regressions"])


def test_the_summary_describes_the_whole_catalogue(summary: dict) -> None:
    """Every catalogue scenario must appear, emitted or not.

    The gauntlet validates its classification against the **catalogue**, not the emitted
    corpus: an unclassified scenario "drops out of every band and out of the Incident Fix Rate
    denominator without any number changing name". A summary covering only emitted scenarios
    leaves a hole exactly the size of the rejected candidates -- 14 here, the 7 saturated chaos
    scenarios and their control twins -- and the consumer would have to come back and ask.
    """
    described = set(summary["scenarios"])
    missing = sorted(set(SCENARIOS_BY_NAME) - described)
    assert not missing, f"not described: {missing}. Re-run `band-inputs`."
    assert summary["catalogue_scenarios"] == len(SCENARIOS_BY_NAME) == len(described)


def test_a_control_twin_is_emitted_exactly_when_its_chaos_scenario_is(summary: dict) -> None:
    """Pairs are atomic: the split is scenario-atomic and a half-pair cannot be compiled."""
    for name, entry in summary["scenarios"].items():
        if entry["role"] != "control":
            continue
        twin = summary["scenarios"][entry["pairs_with"]]
        assert entry["emitted"] == twin["emitted"], (
            f"{name} emitted={entry['emitted']} but its twin {entry['pairs_with']} "
            f"emitted={twin['emitted']}"
        )
