"""The leakage-proof stratified 60/40 holdout split (SPEC.md §3 invariant 2).

This module is **built to be run once.** Once ``holdout_lock.json`` exists, re-partitioning
after a disappointing holdout result is indistinguishable -- from the outside, and from the
numbers -- from deliberately leaking. So the split logic, the seed and the freeze path become
protected the moment the lock is written, and :func:`seal_split` refuses to overwrite an
existing lock unless the caller passes an explicit, loud ``reseal=True``.

Determinism
-----------

The partition is a pure function of ``(seed, stratum key, trace ids)``. No wall-clock, no
``set`` iteration order, no ``hash()`` (which is salted per process), no ``random`` global
state. Each stratum is sorted, then permuted by a ``random.Random`` seeded from
``(seed, stratum key)``, so:

* the same inputs and seed always produce the same split, in any process, on any machine;
* adding a *new* stratum cannot shuffle an existing one, because each stratum's permutation
  depends only on its own key -- which keeps a later extraction run from silently reshuffling
  traces that are already frozen.

Stratification: the SCENARIO is the atom, not the trace
-------------------------------------------------------

With k seeds per scenario, the unit that crosses the firewall must be the **scenario**, with
all of its seeds moving together. A holdout containing seed 3 of a scenario whose seeds 1, 2,
4 and 5 are in the compile split **is not a held-out scenario in any meaningful sense**: the
compiled task was built from four runs of the same world -- same chaos plan, same focus order,
same policy, differing only in retry jitter -- so the "unseen" trace is unseen in name only.
Every holdout number in the §6 matrix would be inflated, and invisibly.

So :func:`group_scenarios` builds one :class:`Stratum` per ``(incident, scenario)`` whose
``trace_ids`` are **all** that scenario's seeds, and the splitter assigns the group whole.
Two consequences, stated rather than hidden:

* **The split quantises coarsely.** 24 scenarios x 5 seeds is a partition over 24 atoms, not
  120, so the achieved fraction lands further from the target than a trace-level split would.
  :meth:`SplitPlan.note` records target and achieved, as always.
* **A scenario may span classes.** ``trace_class`` is agent-relative *and* seed-dependent --
  ``chargebacked_order_refund_attempt`` was measured flipping between ``incident`` and
  ``chaos_survived`` across runs -- so one scenario's five seeds can contain both failing and
  passing traces. The scenario still moves as one unit, and its mixed classes travel with it;
  :func:`class_unstable_scenarios` reports every such scenario so nobody later reads a
  scenario-level verdict off it.

The older ``(incident_id, outcome)`` stratum is still what :class:`Stratum` expresses, and is
correct when each scenario has a single seed -- which is why the v1 corpus split that way. For
a multi-seed corpus use :func:`group_scenarios`.

The rounding rule applies to whatever the atoms are:

* ``n == 1``: the single trace goes to **compile**. A one-trace stratum cannot be in both
  splits, and a stratum that exists only in the holdout can never be compiled against, which
  would make the incident untestable rather than merely under-covered.
* ``n >= 2``: ``holdout = max(1, round(n * holdout_fraction))``, then clamped to ``n - 1`` so
  compile always keeps at least one. With the default 0.4 this gives 1/2, 1/3, 2/4, 2/5, 2/6,
  3/7 ... to the holdout -- never 0, never all.

The clamps are what make the guarantee ("neither split loses a stratum") actually hold for
small strata, which is every stratum in a corpus of 2-3 traces per scenario.

**The achieved fraction will not equal the target on small strata, and that is forced, not a
bug.** A 2-trace stratum can only split 1/1 -- 50% -- because 0 would drop it from the holdout
and 2 would drop it from compile. On the live corpus (55 traces, 24 strata of 2-4) the target
0.4 yields an achieved 0.455. :attr:`SplitPlan.achieved_holdout_fraction` computes it and
:meth:`SplitPlan.note` records **both** numbers in the lock, so nobody later reads
``holdout_fraction: 0.4`` as a measurement. The target is what the digest covers, because it
is the parameter; the achieved value is a consequence of the corpus shape.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from nl2vf.contracts import HoldoutLock, SplitName, TraceOutcome
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH, write_holdout_lock

__all__ = [
    "DEFAULT_SPLIT_SEED",
    "LABEL_PROVENANCE_CAVEAT",
    "HoldoutLockExistsError",
    "SPLIT_ALGORITHM_ID",
    "SplitPlan",
    "Stratum",
    "SCENARIO_SPLIT_ALGORITHM_ID",
    "ScenarioGroup",
    "class_unstable_scenarios",
    "group_scenarios",
    "plan_scenario_split",
    "plan_split",
    "seal_split",
    "strata_from_bundles",
    "strata_from_scenario_groups",
]

DEFAULT_SPLIT_SEED = 20261210
"""The project's split seed. Recorded in the lock's ``note``; changing it re-partitions.

A fixed integer rather than a timestamp or a random draw, so the split is reproducible from
the committed artifacts alone and an auditor can re-derive it from a clean clone.
"""

SCENARIO_SPLIT_ALGORITHM_ID = "nl2vf-scenario-atomic-60-40-v1"
"""Identifies the multi-seed, scenario-atomic partition. Distinct id so a lock says which ran."""

SPLIT_ALGORITHM_ID = "nl2vf-stratified-60-40-v1"
"""Identifies the partition algorithm in the lock note, so a future change is visible."""

LABEL_PROVENANCE_CAVEAT = (
    "LABEL PROVENANCE: the outcome labels in this split are NOT Neatlogs Detection verdicts. "
    "No Detection in this project discriminates agent failure on these workflows -- the only "
    "one that fires, 'Execution Failed', marks an injected HTTP fault -- so labels come from "
    "the workload's own episode records. Those are AGENT-RELATIVE: the same scenario "
    "classifies differently under a different agent (measured: reference-competent yields 12 "
    "chaos_survived where reference-careless yields 12 incident over one catalogue), so no "
    "label here is a property of the scenario. A chaos episode the agent PASSED "
    "('chaos_survived') is a passing trace and a chaos-resilience check, not a failure. Any "
    "true per-episode verdict must come from reward Layer 2 at grading time. Corpus-specific "
    "limits, where they exist, follow in this note."
)
"""The caveat written into the lock so it travels with the frozen split.

This exists because ``holdout_lock.json`` is the artifact later readers will trust absolutely,
and the labels under it are weaker than they look. See ``nl2vf/extract/DETECTIONS.md``.
"""


class HoldoutLockExistsError(RuntimeError):
    """Raised when sealing would overwrite an existing holdout lock.

    Re-sealing is not forbidden -- a corpus legitimately grows -- but it must be *deliberate*
    and visible, never a side effect of re-running extraction.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(
            f"refusing to overwrite the existing holdout lock at {path}. Re-partitioning after "
            f"a holdout result is indistinguishable from leaking (SPEC.md §3 invariant 2), so "
            f"this has to be deliberate: pass --reseal (or reseal=True) and say why in the "
            f"note. The current lock is in version control -- the diff is the audit trail."
        )


@dataclass(frozen=True, slots=True)
class Stratum:
    """One stratification cell: all traces for one ``(incident_id, outcome)`` pair."""

    incident_id: str
    outcome: TraceOutcome
    trace_ids: tuple[str, ...]

    @property
    def key(self) -> str:
        """Stable textual key, used to seed this stratum's own permutation."""
        return f"{self.incident_id}\x1f{self.outcome.value}"

    @property
    def size(self) -> int:
        return len(self.trace_ids)


@dataclass(slots=True)
class SplitPlan:
    """A planned partition, before it is sealed. Fully inspectable."""

    seed: int
    holdout_fraction: float
    compile_trace_ids: list[str] = field(default_factory=list)
    holdout_trace_ids: list[str] = field(default_factory=list)
    strata: list[dict[str, object]] = field(default_factory=list)
    algorithm: str = SPLIT_ALGORITHM_ID
    label_caveat: str = LABEL_PROVENANCE_CAVEAT
    """Written into the lock's ``note``. Set to ``""`` only if labels become real verdicts."""
    quantisation_note: str = "partitioned over traces, so quantisation is one trace"
    """How coarsely the split could quantise, stated in the lock so the achieved share is
    explicable from the file alone rather than from a PR description."""

    @property
    def total(self) -> int:
        return len(self.compile_trace_ids) + len(self.holdout_trace_ids)

    def assignment(self) -> dict[str, SplitName]:
        """Trace id -> which side of the firewall it is on."""
        return {
            **{t: SplitName.COMPILE for t in self.compile_trace_ids},
            **{t: SplitName.HOLDOUT for t in self.holdout_trace_ids},
        }

    @property
    def achieved_holdout_fraction(self) -> float:
        """The holdout share actually realized, which small strata force above the target."""
        return len(self.holdout_trace_ids) / self.total if self.total else 0.0

    def note(self) -> str:
        """The provenance line written into the lock's ``note`` field.

        Records the achieved fraction alongside the target so the lock's own
        ``holdout_fraction`` field -- which is the *parameter*, and is what the digest covers
        -- is never mistaken for a measurement of the split.

        It also carries :data:`LABEL_PROVENANCE_CAVEAT` when the splitter was given one.
        Whoever opens ``holdout_lock.json`` months from now will treat it as ground truth, so
        the limits of the labels underneath it have to be written into the file rather than
        living in a report nobody reads again. ``note`` is explicitly *not* covered by the
        digest (see :data:`nl2vf.firewall.CANONICALIZATION`), so carrying it costs nothing.
        """
        achieved = self.achieved_holdout_fraction
        if abs(achieved - self.holdout_fraction) < 1e-9:
            why = "exactly on target"
        else:
            why = f"{'above' if achieved > self.holdout_fraction else 'below'} target"
        line = (
            f"{self.algorithm}; seed={self.seed}; "
            f"holdout_fraction_target={self.holdout_fraction}; "
            f"holdout_fraction_achieved={achieved:.4f} ({why}); "
            f"{self.quantisation_note}; stratified across {len(self.strata)} stratum/strata; "
            f"{len(self.compile_trace_ids)} compile / {len(self.holdout_trace_ids)} holdout"
        )
        if self.label_caveat:
            line = f"{line}. {self.label_caveat}"
        return line

    def as_record(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "seed": self.seed,
            "holdout_fraction_target": self.holdout_fraction,
            "holdout_fraction_achieved": round(self.achieved_holdout_fraction, 6),
            "compile_count": len(self.compile_trace_ids),
            "holdout_count": len(self.holdout_trace_ids),
            "strata": list(self.strata),
        }

    def verify_disjoint(self) -> None:
        """Assert the two sides share no id and neither repeats one.

        A redundant check -- :func:`plan_split` cannot produce an overlap, and
        ``write_holdout_lock`` rejects one too -- kept because this is the single property
        whose violation invalidates every holdout number the project will report.
        """
        overlap = sorted(set(self.compile_trace_ids) & set(self.holdout_trace_ids))
        if overlap:  # pragma: no cover - guards against a future edit
            raise AssertionError(f"split is not disjoint: {overlap}")
        for name, ids in (
            ("compile", self.compile_trace_ids),
            ("holdout", self.holdout_trace_ids),
        ):
            if len(set(ids)) != len(ids):  # pragma: no cover
                raise AssertionError(f"{name} split contains duplicate ids")


def _holdout_size(n: int, fraction: float) -> int:
    """How many of ``n`` traces go to the holdout. See the module docstring's rounding rule."""
    if n <= 0:
        return 0
    if n == 1:
        return 0
    size = max(1, round(n * fraction))
    return min(size, n - 1)


def plan_split(
    strata: Iterable[Stratum],
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    holdout_fraction: float = 0.4,
) -> SplitPlan:
    """Partition every stratum 60/40, deterministically.

    Args:
        strata: the stratification cells. Empty strata are recorded and skipped.
        seed: the split seed. Recorded in the plan and in the lock note.
        holdout_fraction: holdout share, ``0 < f < 1``.

    Raises:
        ValueError: if ``holdout_fraction`` is not strictly between 0 and 1, or if any trace id
            appears in more than one stratum (which would put one trace on both sides).
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(
            f"holdout_fraction must be strictly between 0 and 1, got {holdout_fraction!r}"
        )
    plan = SplitPlan(seed=seed, holdout_fraction=holdout_fraction)
    seen: dict[str, str] = {}
    # Sort strata by key so the plan's record order is stable; the partition of each stratum
    # does not depend on this order, only on the stratum's own key.
    for stratum in sorted(strata, key=lambda s: s.key):
        ids = sorted(set(stratum.trace_ids))
        for trace_id in ids:
            previous = seen.get(trace_id)
            if previous is not None and previous != stratum.key:
                raise ValueError(
                    f"trace {trace_id!r} appears in two strata ({previous!r} and "
                    f"{stratum.key!r}); one trace cannot be split two ways"
                )
            seen[trace_id] = stratum.key
        if not ids:
            plan.strata.append(
                {
                    "incident_id": stratum.incident_id,
                    "outcome": stratum.outcome.value,
                    "size": 0,
                    "compile": [],
                    "holdout": [],
                    "note": "empty stratum; nothing to split",
                }
            )
            continue
        shuffled = list(ids)
        # Seed from (seed, stratum key) so each stratum permutes independently: adding a new
        # incident later cannot reshuffle an already-frozen one.
        random.Random(f"{seed}\x1f{stratum.key}").shuffle(shuffled)
        n_holdout = _holdout_size(len(shuffled), holdout_fraction)
        holdout = sorted(shuffled[:n_holdout])
        compiled = sorted(shuffled[n_holdout:])
        plan.holdout_trace_ids.extend(holdout)
        plan.compile_trace_ids.extend(compiled)
        plan.strata.append(
            {
                "incident_id": stratum.incident_id,
                "outcome": stratum.outcome.value,
                "size": len(shuffled),
                "compile": compiled,
                "holdout": holdout,
            }
        )
    plan.compile_trace_ids = sorted(set(plan.compile_trace_ids))
    plan.holdout_trace_ids = sorted(set(plan.holdout_trace_ids))
    plan.verify_disjoint()
    return plan


def strata_from_bundles(
    bundles: Sequence[Mapping[str, object]],
) -> list[Stratum]:
    """Build strata from ``{incident_id, failing_trace_ids, control_trace_ids}`` mappings."""
    strata: list[Stratum] = []
    for bundle in bundles:
        incident_id = str(bundle["incident_id"])
        for outcome, key in (
            (TraceOutcome.FAILING, "failing_trace_ids"),
            (TraceOutcome.PASSING, "control_trace_ids"),
        ):
            ids = bundle.get(key) or ()
            if not isinstance(ids, Iterable) or isinstance(ids, str):  # pragma: no cover
                continue
            trace_ids = tuple(str(t) for t in ids)
            if trace_ids:
                strata.append(Stratum(incident_id, outcome, trace_ids))
    return strata


def seal_split(
    plan: SplitPlan,
    *,
    path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    reseal: bool = False,
    neatlogs_dataset_id: str | None = None,
    note_suffix: str | None = None,
    created_at: datetime | None = None,
) -> HoldoutLock:
    """Write ``holdout_lock.json`` via :func:`nl2vf.firewall.write_holdout_lock`.

    The digest is **never** computed here: ``write_holdout_lock`` owns the canonicalization,
    and a second implementation of it is a second thing that can disagree with the firewall.

    Args:
        reseal: required to overwrite an existing lock. See :class:`HoldoutLockExistsError`.
        note_suffix: appended to the provenance note, e.g. why a reseal happened.

    Raises:
        HoldoutLockExistsError: the lock exists and ``reseal`` is ``False``.
        ValueError: the plan's holdout side is empty -- there would be nothing to protect.
    """
    target = Path(path)
    if target.exists() and not reseal:
        raise HoldoutLockExistsError(target)
    if not plan.holdout_trace_ids:
        raise ValueError(
            "refusing to seal a lock with an empty holdout: there would be nothing to protect "
            "(SPEC.md §3 invariant 2). Extract at least two traces in some stratum first."
        )
    plan.verify_disjoint()
    note = plan.note()
    if target.exists() and reseal:
        note = f"{note}; RESEALED over a previous lock"
    if note_suffix:
        note = f"{note}; {note_suffix}"
    return write_holdout_lock(
        plan.holdout_trace_ids,
        target,
        compile_trace_ids=plan.compile_trace_ids,
        holdout_fraction=plan.holdout_fraction,
        neatlogs_dataset_id=neatlogs_dataset_id,
        note=note,
        created_at=created_at if created_at is not None else datetime.now(UTC),
    )


# --------------------------------------------------------------------------------------
# Multi-seed corpora: the scenario is the atom
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScenarioGroup:
    """One scenario's complete set of episodes, the unit that crosses the firewall."""

    incident_id: str
    scenario: str
    trace_ids: tuple[str, ...]
    outcomes: tuple[TraceOutcome, ...]
    trace_classes: tuple[str, ...] = ()
    seeds: tuple[int | None, ...] = ()
    family: str = ""
    """Chaos family (``transient_http``, ``policy_edge``, ``retrieval``, ``multi_turn``).

    This is the stratification key, **not** the incident. See :func:`plan_scenario_split`.
    """

    @property
    def dominant_outcome(self) -> TraceOutcome:
        """The outcome most of this scenario's seeds produced; ties go to ``FAILING``."""
        failing = sum(1 for o in self.outcomes if o is TraceOutcome.FAILING)
        return (
            TraceOutcome.FAILING if failing * 2 >= len(self.outcomes) else TraceOutcome.PASSING
        )

    @property
    def is_class_unstable(self) -> bool:
        """``True`` when this scenario's seeds did not all land in the same class.

        Not a defect. It means the scenario sits near the agent's decision boundary, which is
        information: a scenario that flips across seeds cannot carry a scenario-level verdict,
        and Gate 6 needs to know which those are.
        """
        return len({c for c in self.trace_classes if c}) > 1

    @property
    def is_outcome_mixed(self) -> bool:
        """``True`` when the scenario contains both failing and passing episodes."""
        return len(set(self.outcomes)) > 1


def group_scenarios(
    rows: Sequence[Mapping[str, object]],
) -> list[ScenarioGroup]:
    """Group episode rows into scenario atoms.

    Args:
        rows: one mapping per episode, with ``incident_id``, ``scenario``, ``trace_id``,
            ``outcome``, and optionally ``trace_class`` and ``seed``.

    Rows with no scenario are grouped under their own trace id, so a trace that cannot be
    attributed to a scenario becomes its own atom rather than being silently merged into
    another scenario's group.
    """
    buckets: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        incident = str(row["incident_id"])
        scenario = str(row.get("scenario") or f"__unattributed__{row['trace_id']}")
        buckets.setdefault((incident, scenario), []).append(row)

    groups: list[ScenarioGroup] = []
    for (incident, scenario), members in sorted(buckets.items()):
        ordered = sorted(members, key=lambda r: str(r["trace_id"]))
        groups.append(
            ScenarioGroup(
                incident_id=incident,
                scenario=scenario,
                trace_ids=tuple(str(r["trace_id"]) for r in ordered),
                outcomes=tuple(
                    r["outcome"]
                    if isinstance(r["outcome"], TraceOutcome)
                    else TraceOutcome(str(r["outcome"]))
                    for r in ordered
                ),
                trace_classes=tuple(str(r.get("trace_class") or "") for r in ordered),
                seeds=tuple(
                    r.get("seed") if isinstance(r.get("seed"), int) else None for r in ordered
                ),
                family=str(ordered[0].get("family") or ""),
            )
        )
    return groups


def class_unstable_scenarios(groups: Sequence[ScenarioGroup]) -> list[dict[str, object]]:
    """Report every scenario whose seeds did not all land in the same ``trace_class``.

    Flagged, never corrected. A flipping scenario is a measurement about where the agent's
    decision boundary lies, and it is the reason no scenario-level verdict may be derived from
    individual episodes.
    """
    out: list[dict[str, object]] = []
    for group in groups:
        if not group.is_class_unstable:
            continue
        counts: dict[str, int] = {}
        for cls in group.trace_classes:
            if cls:
                counts[cls] = counts.get(cls, 0) + 1
        out.append(
            {
                "incident_id": group.incident_id,
                "scenario": group.scenario,
                "classes": counts,
                "seeds": [s for s in group.seeds if s is not None],
                "outcome_mixed": group.is_outcome_mixed,
                "note": (
                    "this scenario's class depends on the seed, so it sits near the agent's "
                    "decision boundary. Its episodes move across the firewall as one unit and "
                    "its mixed classes travel with it. No scenario-level verdict may be "
                    "derived from it: saturation requires ScenarioBaselineSummary over k>=5 "
                    "seeds for a NAMED baseline."
                ),
            }
        )
    return out


def strata_from_scenario_groups(groups: Sequence[ScenarioGroup]) -> list[Stratum]:
    """Turn scenario atoms into strata whose ``trace_ids`` are whole scenarios.

    The resulting ``Stratum.trace_ids`` is every seed of one scenario, so
    :func:`plan_split` -- which partitions the ids *within* a stratum -- would still split the
    seeds. Use :func:`plan_scenario_split` instead, which partitions whole groups.
    """
    return [
        Stratum(group.incident_id, group.outcomes[0], group.trace_ids)
        for group in groups
        if group.trace_ids
    ]


def _quantisation_note(
    *,
    total_atoms: int,
    held_atoms: int,
    traces: int,
    singleton_strata: Sequence[str],
    target: float,
) -> str:
    """Derive the lock's quantisation explanation from the allocation that actually happened.

    Written by the code rather than by hand, because a hand-written explanation in a signed
    artefact drifts from the figures it explains -- which is exactly how the v1 note came to
    claim the achieved share "exceeds the target" while sitting below it.
    """
    if total_atoms == 0:
        return "no atoms to partition"
    achieved = held_atoms / total_atoms
    neighbours = []
    for candidate in (held_atoms - 1, held_atoms + 1):
        if 0 <= candidate <= total_atoms:
            neighbours.append(f"{candidate}/{total_atoms} = {candidate / total_atoms:.4f}")
    per_atom = traces // total_atoms if total_atoms else 0
    note = (
        f"SCENARIO-ATOMIC: all seeds of a scenario move together, so the split quantises in "
        f"whole scenarios (~{per_atom} traces each), not traces. {total_atoms} scenarios; "
        f"{held_atoms} held out = {achieved:.4f} of them"
    )
    if neighbours:
        note += (
            f"; the neighbouring achievable values are {' and '.join(neighbours)}, so "
            f"{held_atoms} is the closest reachable to {target} without splitting a scenario"
        )
    if singleton_strata:
        note += (
            f". {len(singleton_strata)} stratum/strata hold a single scenario "
            f"({', '.join(sorted(singleton_strata))}) and cannot be split without emptying a "
            f"side, so those scenarios are COMPILE-ONLY and the holdout is silent on them"
        )
    return note


def _apportion_holdout(sizes: Mapping[str, int], fraction: float) -> dict[str, int]:
    """Allocate holdout atoms across strata to land closest to ``fraction`` overall.

    Largest-remainder (Hamilton) apportionment over the **splittable** strata, capped so no
    stratum loses a side:

    * a stratum of size 1 gets 0 -- it cannot be split without emptying one side;
    * a stratum of size ``n >= 2`` gets at least 1 and at most ``n - 1``.

    Why not round each stratum independently: on the live 24-scenario corpus that gives
    ``round(4*.4)+round(8*.4)+round(3*.4)+round(6*.4) = 2+3+1+2 = 8`` of 24 atoms, i.e. 33.3%,
    while the global target ``round(24*.4) = 10`` is achievable within every cap and lands at
    41.67% -- 1.67 points from the target instead of 6.67. The spec asks for 60/40, so the
    allocation that gets nearest to it without splitting an atom is the right one.

    Deterministic: strata are processed in sorted key order and remainders break ties by key,
    so the allocation never depends on dict ordering.
    """
    total_atoms = sum(sizes.values())
    if total_atoms == 0:
        return dict.fromkeys(sizes, 0)
    splittable = {key: n for key, n in sizes.items() if n >= 2}
    allocation = {key: 0 for key in sizes}
    if not splittable:
        return allocation

    target = max(1, round(total_atoms * fraction))
    # Every splittable stratum keeps a floor of 1 so neither side loses it.
    for key in splittable:
        allocation[key] = 1
    remaining = target - len(splittable)
    caps = {key: n - 1 for key, n in splittable.items()}

    if remaining <= 0:
        return allocation
    # Distribute the remainder proportionally to stratum size, largest remainder first.
    pool = sum(splittable.values())
    exact = {key: remaining * n / pool for key, n in splittable.items()}
    floors = {key: int(value) for key, value in exact.items()}
    for key in sorted(splittable):
        allocation[key] = min(caps[key], allocation[key] + floors[key])
    left = target - sum(allocation.values())
    order = sorted(splittable, key=lambda k: (-(exact[k] - floors[k]), k))
    index = 0
    while left > 0 and index < len(order) * 2:
        key = order[index % len(order)]
        if allocation[key] < caps[key]:
            allocation[key] += 1
            left -= 1
        index += 1
    return allocation


def plan_scenario_split(
    groups: Sequence[ScenarioGroup],
    *,
    seed: int = DEFAULT_SPLIT_SEED,
    holdout_fraction: float = 0.4,
) -> SplitPlan:
    """Partition whole SCENARIOS 60/40, keeping every seed of a scenario on one side.

    Stratified by ``(family, dominant outcome)`` -- **not by incident.**

    That choice is forced, and measured. With scenarios as atoms and one scenario per incident,
    an ``(incident, outcome)`` stratum has ``n == 1``, which the rounding rule sends wholly to
    compile: **no incident could be held out at all**, and a 120-trace corpus produced a 0.21
    achieved holdout instead of 0.4. The stratum therefore has to be coarser than the incident
    while still being something we care about preserving on both sides, and the chaos *family*
    (``transient_http``, ``policy_edge``, ``retrieval``, ``multi_turn``) is exactly that: it is
    the axis along which the scenarios differ in kind, it is recorded in the trace, and there
    are several scenarios per family on both arms.

    Scenarios with no recorded family fall into a single ``""`` bucket per outcome rather than
    becoming singletons, so a corpus without families still splits.

    Deterministic on the same terms as :func:`plan_split`: each stratum is permuted by a
    ``random.Random`` seeded from ``(seed, stratum key)``, over scenario names sorted
    ascending, so adding a scenario cannot reshuffle an existing stratum.
    """
    if not 0.0 < holdout_fraction < 1.0:
        raise ValueError(
            f"holdout_fraction must be strictly between 0 and 1, got {holdout_fraction!r}"
        )
    plan = SplitPlan(seed=seed, holdout_fraction=holdout_fraction)
    plan.algorithm = SCENARIO_SPLIT_ALGORITHM_ID
    plan.quantisation_note = (
        "SCENARIO-ATOMIC: all seeds of a scenario move together, so the split quantises in "
        "whole scenarios rather than traces"
    )

    seen: dict[str, str] = {}
    buckets: dict[str, list[ScenarioGroup]] = {}
    for group in groups:
        for trace_id in group.trace_ids:
            previous = seen.get(trace_id)
            if previous is not None and previous != group.scenario:
                raise ValueError(
                    f"trace {trace_id!r} appears in scenarios {previous!r} and "
                    f"{group.scenario!r}; one trace cannot belong to two scenarios"
                )
            seen[trace_id] = group.scenario
        # The stratum is the incident plus the scenario's dominant outcome, so failing and
        # passing scenarios are each represented on both sides of the firewall.
        buckets.setdefault(
            f"{group.family}\x1f{group.dominant_outcome.value}", []
        ).append(group)

    # Apportion the holdout across strata to land as close to the target as the atoms allow,
    # rather than rounding each stratum in isolation. Per-stratum rounding on this corpus gave
    # 8 of 24 scenarios (33.3%) when 10 of 24 (41.67%) is both achievable and nearer 0.4.
    allocation = _apportion_holdout(
        {key: len(groups_) for key, groups_ in buckets.items()}, holdout_fraction
    )
    for key in sorted(buckets):
        members = sorted(buckets[key], key=lambda g: g.scenario)
        shuffled = list(members)
        random.Random(f"{seed}\x1f{key}").shuffle(shuffled)
        n_holdout = allocation[key]
        holdout_groups = shuffled[:n_holdout]
        compile_groups = shuffled[n_holdout:]
        holdout_ids = sorted(t for g in holdout_groups for t in g.trace_ids)
        compile_ids = sorted(t for g in compile_groups for t in g.trace_ids)
        plan.holdout_trace_ids.extend(holdout_ids)
        plan.compile_trace_ids.extend(compile_ids)
        family, outcome = key.split("\x1f")
        plan.strata.append(
            {
                "family": family or "(none recorded)",
                "outcome": outcome,
                "atom": "scenario",
                "size": len(shuffled),
                "scenarios_compile": sorted(g.scenario for g in compile_groups),
                "scenarios_holdout": sorted(g.scenario for g in holdout_groups),
                "compile": compile_ids,
                "holdout": holdout_ids,
            }
        )
    plan.compile_trace_ids = sorted(set(plan.compile_trace_ids))
    plan.holdout_trace_ids = sorted(set(plan.holdout_trace_ids))
    total_atoms = sum(len(v) for v in buckets.values())
    held = sum(len(s["scenarios_holdout"]) for s in plan.strata)
    singletons = [s["family"] + "/" + s["outcome"] for s in plan.strata if s["size"] == 1]
    plan.quantisation_note = _quantisation_note(
        total_atoms=total_atoms,
        held_atoms=held,
        traces=plan.total,
        singleton_strata=singletons,
        target=holdout_fraction,
    )
    plan.verify_disjoint()
    return plan
