"""The holdout split (SPEC.md §3 invariant 2).

This is the one place where a bug invalidates every number the project will report, so the
properties are tested as properties, not as examples: determinism across processes, per-stratum
coverage, disjointness, and the refusal to re-partition silently.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nl2vf.contracts import SplitName, TraceOutcome
from nl2vf.extract.split import (
    DEFAULT_SPLIT_SEED,
    LABEL_PROVENANCE_CAVEAT,
    SPLIT_ALGORITHM_ID,
    HoldoutLockExistsError,
    Stratum,
    plan_split,
    seal_split,
    strata_from_bundles,
)
from nl2vf.firewall import (
    HoldoutLeakageError,
    assert_no_leakage,
    compute_holdout_digest,
    load_holdout_lock,
)


def strata(spec: dict[str, int]) -> list[Stratum]:
    """Build strata from ``{"inc/outcome": n}``, with synthetic ids."""
    out = []
    for key, count in spec.items():
        incident, outcome = key.split("/")
        out.append(
            Stratum(
                incident,
                TraceOutcome(outcome),
                tuple(f"{incident}-{outcome}-{i:03d}" for i in range(count)),
            )
        )
    return out


# ---------------------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------------------


def test_same_seed_same_split():
    spec = {"i1/failing": 5, "i1/passing": 7, "i2/failing": 3, "i2/passing": 11}
    first = plan_split(strata(spec), seed=99)
    second = plan_split(strata(spec), seed=99)
    assert first.compile_trace_ids == second.compile_trace_ids
    assert first.holdout_trace_ids == second.holdout_trace_ids


def test_different_seed_gives_a_different_split():
    spec = {"i1/failing": 10, "i1/passing": 10}
    a = plan_split(strata(spec), seed=1)
    b = plan_split(strata(spec), seed=2)
    assert a.holdout_trace_ids != b.holdout_trace_ids


def test_input_order_does_not_affect_the_split():
    """A set-iteration or input-order dependency would make the split irreproducible."""
    spec = {"i1/failing": 6, "i2/passing": 6, "i3/failing": 6}
    forward = plan_split(strata(spec), seed=7)
    reversed_ = plan_split(list(reversed(strata(spec))), seed=7)
    assert forward.holdout_trace_ids == reversed_.holdout_trace_ids


def test_trace_id_order_within_a_stratum_does_not_matter():
    ids = tuple(f"t{i:03d}" for i in range(9))
    a = plan_split([Stratum("i", TraceOutcome.FAILING, ids)], seed=4)
    b = plan_split([Stratum("i", TraceOutcome.FAILING, tuple(reversed(ids)))], seed=4)
    assert a.holdout_trace_ids == b.holdout_trace_ids


def test_determinism_across_processes():
    """``hash()`` is salted per process; a split that used it would differ between runs.

    Run in two fresh interpreters with hash randomization explicitly on, so a future change
    that reaches for ``hash()`` or unordered ``set`` iteration is caught.
    """
    code = (
        "import json;"
        "from nl2vf.contracts import TraceOutcome;"
        "from nl2vf.extract.split import Stratum, plan_split;"
        "s=[Stratum('i',TraceOutcome.FAILING,tuple(f't{i:03d}' for i in range(25))),"
        " Stratum('i',TraceOutcome.PASSING,tuple(f'p{i:03d}' for i in range(25)))];"
        "p=plan_split(s,seed=20261210);"
        "print(json.dumps([p.compile_trace_ids,p.holdout_trace_ids]))"
    )
    runs = []
    for salt in ("1", "2"):
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={"PYTHONHASHSEED": salt, "PATH": "/usr/bin:/bin"},
            cwd=Path(__file__).parent.parent,
        )
        runs.append(json.loads(proc.stdout))
    assert runs[0] == runs[1]


def test_adding_a_stratum_does_not_reshuffle_an_existing_one():
    """Each stratum's permutation depends only on its own key.

    Otherwise a later extraction run would silently move already-frozen traces across the
    firewall, which is leakage with a clean conscience.
    """
    base = strata({"i1/failing": 8})
    grown = base + strata({"i2/passing": 8})
    first = plan_split(base, seed=5)
    second = plan_split(grown, seed=5)
    i1_before = {t for t in first.holdout_trace_ids if t.startswith("i1-")}
    i1_after = {t for t in second.holdout_trace_ids if t.startswith("i1-")}
    assert i1_before == i1_after


# ---------------------------------------------------------------------------------------
# Stratification and disjointness
# ---------------------------------------------------------------------------------------


def test_splits_are_disjoint_and_cover_everything():
    spec = {"i1/failing": 5, "i1/passing": 9, "i2/failing": 2, "i2/passing": 3}
    plan = plan_split(strata(spec), seed=11)
    assert not set(plan.compile_trace_ids) & set(plan.holdout_trace_ids)
    assert plan.total == sum(spec.values())


@pytest.mark.parametrize("n", range(2, 25))
def test_no_stratum_is_lost_by_either_split(n: int):
    """The explicit requirement: both sides keep at least one trace from every stratum."""
    ids = tuple(f"t{i}" for i in range(n))
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ids)], seed=3)
    assert len(plan.holdout_trace_ids) >= 1
    assert len(plan.compile_trace_ids) >= 1
    assert len(plan.holdout_trace_ids) + len(plan.compile_trace_ids) == n


def test_single_trace_stratum_goes_to_compile():
    """A one-trace stratum cannot be in both; holdout-only would make it untestable."""
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ("solo",))], seed=3)
    assert plan.compile_trace_ids == ["solo"]
    assert plan.holdout_trace_ids == []


def test_both_outcomes_are_stratified_per_incident():
    plan = plan_split(strata({"i1/failing": 4, "i1/passing": 4}), seed=8)
    keys = {(s["incident_id"], s["outcome"]) for s in plan.strata}
    assert keys == {("i1", "failing"), ("i1", "passing")}
    for stratum in plan.strata:
        assert stratum["compile"] and stratum["holdout"]


def test_holdout_fraction_is_approximately_honoured_on_large_strata():
    plan = plan_split(
        [Stratum("i", TraceOutcome.FAILING, tuple(f"t{i:03d}" for i in range(100)))], seed=2
    )
    assert len(plan.holdout_trace_ids) == 40


def test_achieved_fraction_exceeds_target_on_small_strata_and_says_so():
    """Forced, not a bug: a 2-trace stratum can only split 1/1."""
    plan = plan_split(strata({f"i{i}/failing": 2 for i in range(10)}), seed=6)
    assert plan.achieved_holdout_fraction == pytest.approx(0.5)
    assert "holdout_fraction_target=0.4" in plan.note()
    assert "holdout_fraction_achieved=0.5000" in plan.note()


def test_a_trace_in_two_strata_is_refused():
    duplicated = [
        Stratum("i1", TraceOutcome.FAILING, ("shared",)),
        Stratum("i2", TraceOutcome.FAILING, ("shared",)),
    ]
    with pytest.raises(ValueError, match="two strata"):
        plan_split(duplicated, seed=1)


def test_duplicate_ids_within_a_stratum_are_collapsed():
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ("a", "a", "b"))], seed=1)
    assert sorted(plan.compile_trace_ids + plan.holdout_trace_ids) == ["a", "b"]


def test_empty_stratum_is_recorded_not_silently_skipped():
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ())], seed=1)
    assert plan.strata[0]["size"] == 0
    assert "empty stratum" in plan.strata[0]["note"]


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1, 1.5])
def test_invalid_fraction_is_refused(fraction: float):
    with pytest.raises(ValueError, match="strictly between"):
        plan_split(strata({"i/failing": 4}), holdout_fraction=fraction)


def test_assignment_maps_every_trace_to_one_side():
    plan = plan_split(strata({"i/failing": 5, "i/passing": 5}), seed=1)
    assignment = plan.assignment()
    assert len(assignment) == 10
    assert set(assignment.values()) == {SplitName.COMPILE, SplitName.HOLDOUT}


def test_strata_from_bundles_builds_both_outcomes():
    built = strata_from_bundles(
        [{"incident_id": "i1", "failing_trace_ids": ["a"], "control_trace_ids": ["b", "c"]}]
    )
    assert {(s.incident_id, s.outcome, s.trace_ids) for s in built} == {
        ("i1", TraceOutcome.FAILING, ("a",)),
        ("i1", TraceOutcome.PASSING, ("b", "c")),
    }


# ---------------------------------------------------------------------------------------
# Sealing: run-once discipline, and the firewall it feeds
# ---------------------------------------------------------------------------------------


def test_seal_writes_a_lock_the_firewall_accepts(tmp_path: Path):
    plan = plan_split(strata({"i/failing": 5, "i/passing": 5}), seed=DEFAULT_SPLIT_SEED)
    lock_path = tmp_path / "holdout_lock.json"
    lock = seal_split(plan, path=lock_path)
    reloaded = load_holdout_lock(lock_path)
    assert reloaded.digest == lock.digest
    assert reloaded.holdout_trace_ids == sorted(plan.holdout_trace_ids)
    assert reloaded.compile_trace_ids == sorted(plan.compile_trace_ids)


def test_digest_is_the_firewalls_own_computation_not_a_reimplementation(tmp_path: Path):
    plan = plan_split(strata({"i/failing": 6, "i/passing": 6}), seed=1)
    lock = seal_split(plan, path=tmp_path / "lock.json")
    assert lock.digest == compute_holdout_digest(
        plan.holdout_trace_ids,
        compile_trace_ids=plan.compile_trace_ids,
        holdout_fraction=plan.holdout_fraction,
    )


def test_compiling_a_holdout_trace_raises(tmp_path: Path):
    """The end-to-end property invariant 2 exists for."""
    plan = plan_split(strata({"i/failing": 6, "i/passing": 6}), seed=1)
    lock_path = tmp_path / "lock.json"
    seal_split(plan, path=lock_path)
    assert_no_leakage(plan.compile_trace_ids, lock_path=lock_path)
    with pytest.raises(HoldoutLeakageError) as exc:
        assert_no_leakage(
            [plan.compile_trace_ids[0], plan.holdout_trace_ids[0]], lock_path=lock_path
        )
    assert plan.holdout_trace_ids[0] in exc.value.leaked_trace_ids


def test_resealing_requires_an_explicit_flag(tmp_path: Path):
    plan = plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=1)
    lock_path = tmp_path / "lock.json"
    seal_split(plan, path=lock_path)
    with pytest.raises(HoldoutLockExistsError, match="indistinguishable from leaking"):
        seal_split(plan, path=lock_path)


def test_deliberate_reseal_is_recorded_in_the_note(tmp_path: Path):
    lock_path = tmp_path / "lock.json"
    seal_split(plan_split(strata({"i/failing": 4}), seed=1), path=lock_path)
    lock = seal_split(
        plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=1),
        path=lock_path,
        reseal=True,
        note_suffix="corpus grew by one incident",
    )
    assert "RESEALED over a previous lock" in lock.note
    assert "corpus grew by one incident" in lock.note


def test_sealing_an_empty_holdout_is_refused(tmp_path: Path):
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ("solo",))], seed=1)
    assert plan.holdout_trace_ids == []
    with pytest.raises(ValueError, match="nothing to protect"):
        seal_split(plan, path=tmp_path / "lock.json")


def test_sealed_lock_carries_the_label_provenance_caveat(tmp_path: Path):
    """The caveat must live IN the lock file, not only in a report.

    ``holdout_lock.json`` is the artifact a later reader trusts absolutely, and the labels
    under it are arm labels rather than production verdicts. Measured on the live corpus, they
    are wrong in both directions, so the limitation has to travel with the file. ``note`` is
    not covered by the digest, so carrying it is free.
    """
    plan = plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=1)
    lock = seal_split(plan, path=tmp_path / "lock.json")
    assert LABEL_PROVENANCE_CAVEAT in lock.note
    # The three claims that must always travel with a lock, whatever the corpus. Asserted on
    # substance rather than on a sentence, because the caveat was v1-specific text until a
    # review caught it describing the wrong corpus in a v2 lock.
    assert "NOT Neatlogs Detection verdicts" in lock.note
    assert "AGENT-RELATIVE" in lock.note
    assert "chaos_survived" in lock.note, "a passed chaos episode must not read as a failure"
    assert "reward Layer 2" in lock.note
    on_disk = json.loads((tmp_path / "lock.json").read_text())
    assert LABEL_PROVENANCE_CAVEAT in on_disk["note"]


def test_label_caveat_does_not_affect_the_digest(tmp_path: Path):
    """Changing the note must never move the seal (CANONICALIZATION: note is not covered)."""
    plan_with = plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=1)
    plan_without = plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=1)
    plan_without.label_caveat = ""
    a = seal_split(plan_with, path=tmp_path / "a.json")
    b = seal_split(plan_without, path=tmp_path / "b.json")
    assert a.digest == b.digest
    assert LABEL_PROVENANCE_CAVEAT in a.note
    assert LABEL_PROVENANCE_CAVEAT not in b.note


def test_note_records_seed_and_algorithm(tmp_path: Path):
    plan = plan_split(strata({"i/failing": 4, "i/passing": 4}), seed=4242)
    lock = seal_split(plan, path=tmp_path / "lock.json")
    assert "seed=4242" in lock.note
    assert SPLIT_ALGORITHM_ID in lock.note
