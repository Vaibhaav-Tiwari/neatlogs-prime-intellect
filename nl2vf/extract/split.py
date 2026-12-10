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

Stratification
--------------

The stratum is ``(incident_id, outcome)`` -- so **both** failing and passing traces are split
per incident, and neither split can lose a stratum. The rounding rule is the part that
matters:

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
    "plan_split",
    "seal_split",
    "strata_from_bundles",
]

DEFAULT_SPLIT_SEED = 20261210
"""The project's split seed. Recorded in the lock's ``note``; changing it re-partitions.

A fixed integer rather than a timestamp or a random draw, so the split is reproducible from
the committed artifacts alone and an auditor can re-derive it from a clean clone.
"""

SPLIT_ALGORITHM_ID = "nl2vf-stratified-60-40-v1"
"""Identifies the partition algorithm in the lock note, so a future change is visible."""

LABEL_PROVENANCE_CAVEAT = (
    "LABEL PROVENANCE: outcome labels in this split are ARM labels, not production verdicts. "
    "'failing' means the trace is a run of the scenario under which the incident's failure "
    "mode is reachable; 'passing' means it is the matched healthy run. No Neatlogs Detection "
    "discriminates agent failure on this workflow (the only one that fires, 'Execution "
    "Failed', marks an injected HTTP fault), and the traces carry no pass/fail verdict, so a "
    "true verdict must come from reward Layer 2 at grading time. Measured on the 55-trace "
    "live corpus: the arm labels are wrong in BOTH directions -- most 'failing' chaos traces "
    "contain correct agent behaviour, and at least one 'passing' control trace contains a "
    "genuine over-refusal. Do not read this split as 27 observed failures."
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
        line = (
            f"{self.algorithm}; seed={self.seed}; "
            f"holdout_fraction_target={self.holdout_fraction}; "
            f"holdout_fraction_achieved={self.achieved_holdout_fraction:.4f} "
            f"(small strata are clamped to keep both splits non-empty, so the achieved share "
            f"exceeds the target); stratified by (incident_id, outcome) across "
            f"{len(self.strata)} stratum/strata; {len(self.compile_trace_ids)} compile / "
            f"{len(self.holdout_trace_ids)} holdout"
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
