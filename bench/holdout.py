"""The holdout side of the firewall: what bench is allowed to evaluate, and what counts.

:mod:`nl2vf.firewall` enforces invariant 2 in one direction -- *nothing on the holdout may
reach a compile or optimization input*. Bench needs that direction **and its inverse**, and
conflating them is how a headline number quietly becomes a training-set number:

* :func:`assert_arm_provenance_clean` is the firewall's own direction. Each arm's
  ``harness_spec.yaml`` snapshot may carry a sidecar manifest naming the trace ids its
  optimizer consumed; those ids go through :func:`nl2vf.firewall.assert_no_leakage` before
  bench reads anything else. An arm with no sidecar is reported ``provenance_unverified``
  rather than assumed clean -- absence of evidence is recorded, never upgraded to evidence of
  absence.
* :func:`assert_holdout_only` is the inverse. Every task bench evaluates must have a source
  trace id that **is** in the frozen holdout list. ``assert_no_leakage`` cannot express this:
  it raises on exactly the ids bench is supposed to be using, so calling it on the evaluation
  set would be backwards, and *passing* it would mean the evaluation set contains no holdout
  data at all.

Why the inverse check earns its own function: a compile-split task that slips into the
evaluation set inflates every arm, and it inflates the optimized arms most, because they were
tuned on it. That is the single most flattering bug available to this subsystem, it produces
no error anywhere else in the pipeline, and the resulting chart looks like a win.

This module also resolves the three §6 denominators from the banded taxonomy down to concrete
task ids (:func:`resolve_selection`), which is where :class:`bench.taxonomy.DenominatorPolicy`
stops being a label and starts selecting data.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from bench.taxonomy import DenominatorPolicy, ScenarioBand, ScenarioTaxonomy, TaxonomyError
from nl2vf.contracts import (
    PRIVILEGED_MANIFEST_FIELDS,
    SCHEMA_VERSION,
    HoldoutLock,
    NL2VFModel,
    SplitName,
    TaskSpec,
    TraceClass,
    TraceOutcome,
    VariantId,
    WorkloadId,
    derive_scenario_id,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH, assert_no_leakage, load_holdout_lock

__all__ = [
    "EPISODE_PROPAGATION_ALLOWLIST",
    "ArmProvenance",
    "DenominatorSelection",
    "HoldoutContaminationError",
    "HoldoutTask",
    "OraclePropagationError",
    "assert_arm_provenance_clean",
    "assert_no_oracle_fields",
    "assert_holdout_only",
    "load_task_index",
    "pairing_from_episode_rows",
    "propagation_safe_episode_rows",
    "resolve_selection",
    "task_index_from_taskspecs",
    "unpaired_incident_scenarios",
]

EPISODE_PROPAGATION_ALLOWLIST: frozenset[str] = frozenset(
    {
        "neatlogs_trace_id",
        "scenario_name",
        "scenario_role",
        "scenario_family",
        "pairs_with",
        "seed",
        "trace_class",
        "agent_id",
        "workload",
    }
)
"""The only episode-manifest fields bench may carry past its input boundary.

**Layer 2 is protected by placement alone.** ``RootlessBackend.SUPPORTS_TASK_IMAGES`` is
honestly ``False``, so ``ScoringConfig(mode="isolated")`` is unavailable and there is no
sandbox boundary behind the withheld assertions: they are safe only while they stay outside
every ``task_view`` path and out of ``TaskData.artifacts``.

The Workload 1 episode manifest **is** the Layer 2 oracle in full. Per row it carries
``expected_post_episode_state`` (exact refund amounts and statuses, required and forbidden
audit actions, must-call and must-not-call tools, expected ticket statuses, escalation
required/forbidden), ``actual_post_episode_state``, ``ground_truth_report`` naming which
checks failed and why, and -- worst of all -- a natural-language ``rationale`` explaining why
the correct decision is correct.

``rationale`` is the most dangerous field in the project. Numbers in ``expected_refunds`` at
least require a judge to reason about them; a prose sentence requires nothing. Variant B4
reranks with an **answer-blind** judge, so a ``rationale`` reaching that judge means B4 is
reading the graded answer and its justification. That does not weaken invariant 3, it voids it.

Hence an **allowlist, not a blocklist**, for the same reason
:data:`nl2vf.contracts.TRACE_ID_ALLOWED_CHARS` is one: the set of oracle-bearing fields grows,
and a blocklist silently admits every field added after it was written. Everything not named
here is dropped at the boundary, including fields that do not exist yet.

**Relationship to the canonical classification.** ``nl2vf.contracts`` owns
:data:`~nl2vf.contracts.PRIVILEGED_MANIFEST_FIELDS` and its helpers (#33); Workload 1
publishes the per-row ``solver_safe_row()`` view over them. This allowlist deliberately does
**not** delegate to either, and the reason is least privilege rather than duplication: those
answer "what may a *solver* see" across 22 fields, while bench needs 9. Delegating would
*widen* this guard to admit fields bench has no use for, which is the wrong direction for a
guard to move.

What would genuinely be dangerous is two *independent* definitions drifting apart. So the two
are bound instead of merged: ``tests/test_bench_holdout.py`` pins this set as a strict subset
of the solver-safe set and as disjoint from the canonical privileged set, so a field
reclassified upstream fails the build here. That buys the property delegation would have
bought, without the widening -- and it is a *binding*, not a restatement: no privileged name
appears as a literal in this module, which is what the repo-wide AST guard checks.
"""

OPTIMIZER_INPUTS_SIDECAR = "optimizer_inputs.json"
"""Filename an arm's snapshot directory may carry, listing the trace ids it was tuned on.

Shape: ``{"variant": "B2", "trace_ids": [...], "note": "..."}``. Produced by Agent 5's
optimizers; consumed only by :func:`assert_arm_provenance_clean`.
"""


class OraclePropagationError(RuntimeError):
    """Raised when an oracle-bearing field would leave bench's input boundary.

    Distinct from :class:`HoldoutContaminationError`: that one is about *which episodes* were
    evaluated, this one is about *which fields of an episode* travelled. Both void the holdout
    comparison, and keeping the names apart keeps the log readable about which happened.
    """


def propagation_safe_episode_rows(
    rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Project episode-manifest rows down to :data:`EPISODE_PROPAGATION_ALLOWLIST`.

    Applied once, at the single point where bench reads a manifest, so that nothing
    downstream -- the taxonomy, the task index, the matrix report, the charts, or the Neatlogs
    bridge -- can read an oracle-bearing field even if someone later adds the lookup. The
    guard is structural on purpose: "remember not to read ``rationale``" is a rule that holds
    exactly as long as everyone remembers it, and this project ships the published numbers.

    Dropping is silent by design and the drops are not errors: a manifest row is *expected* to
    carry the oracle, and refusing one would just mean nobody could read a scenario id. What
    must never happen is the oracle travelling further.

    **The allowlist filters KEYS, not VALUES, and the distinction is the whole caveat.**
    "The allowlist stops it" is true of oracle *fields*; it is **not** true of oracle
    *content under a safe field name*. Oracle content smuggled as the VALUE of an allowlisted
    key -- a graded answer stringified into ``scenario_name``, say -- survives this projection
    and rides into the band report. That needs a malformed upstream manifest and it surfaces
    visibly rather than silently, so it is not a live hole; it is recorded here because this
    is where someone would otherwise re-derive the stronger, false version of the claim.

    Nothing structural distinguishes a legitimate ``scenario_name`` from one carrying prose
    that happens to be the answer, so a key-level guard cannot close it. The compiler's
    ``tests/test_withheld_placement.py`` scans emitted artifacts by content for the same
    reason. Bench's exposure is also narrower than the compiler's: its outputs are human
    artifacts -- a report, a chart, the research log -- not solver surfaces.

    Returns:
        New dicts containing only allowlisted keys, in manifest order.
    """
    return [
        {key: value for key, value in row.items() if key in EPISODE_PROPAGATION_ALLOWLIST}
        for row in rows
    ]



@cache
def _distinctive_nested_keys() -> frozenset[str]:
    """Child names of the privileged subtrees that are unambiguous enough to flag on sight.

    Only needed for a **detached** subtree -- one re-parented away from its privileged key,
    where the positional rule in :func:`assert_no_oracle_fields` has no ancestor to key off.

    **Derived from the real shape, not remembered.** An earlier version of this union was
    written from memory and got the parent wrong: it claimed ``rationale`` sits inside
    ``ground_truth_report`` when it is in fact a field of
    :class:`~workloads.ops_sql_agent.groundtruth.GroundTruth`, whose payload the manifest
    stores as ``expected_post_episode_state``. ``ground_truth_report`` is a different and much
    smaller structure (``passed`` / ``violations`` / ``checks``). A wrong justification is
    worse than none, because it tells the next reader the question was examined and stops them
    looking -- so ``tests/test_bench_holdout.py`` now constructs both real payloads, walks
    them, and fails if this set drifts from the shape again.

    **Deliberately a subset, and this is the interesting part.** Eight of the children are
    omitted because their names are generic -- ``passed``, ``violations``, ``checks``,
    ``status``, ``order_id``, ``policy_id``, ``amount_cents`` and the window integers. A
    detector that fired on the key ``passed`` would fire on
    :attr:`nl2vf.contracts.RolloutResult.passed`, and a guard with false positives on
    ordinary data is a guard someone disables. They are not unprotected: the positive
    allowlist drops them at the boundary, and the positional rule catches them whenever they
    arrive still attached to their parent.
    """
    return frozenset(
        {
            # GroundTruth -> stored as `expected_post_episode_state`
            "rationale",
            "decision",
            "expected_refunds",
            "expected_refund_total_cents",
            "expected_ticket_statuses",
            "required_audit_actions",
            "forbidden_audit_actions",
            "escalation_required",
            "escalation_forbidden",
            "must_call_tools",
            "must_not_call_tools",
            "remaining_refundable_cents",
            # Trajectory children. For a PASSING trace a trajectory is a worked solution --
            # every tool call with its arguments, plus a prose final_response -- so a detached
            # one is not "the judge learns something", it is the answer handed over.
            "llm_calls",
            "user_turns_delivered",
            "stop_reason",
            "retry_count",
            "final_response",
            "calls",
            # World-snapshot tables: the post-episode state the grader compares against.
            "refunds",
            "audit_log",
            "escalations",
            "ticket_statuses",
            # Layer 2 / compiled-task names that are privileged wherever they appear.
            "world_snapshot",
            "private_tests",
            "layer2_assertions",
            "gold_trajectory",
            "gold_final_reply",
        }
    )


def assert_no_oracle_fields(payload: Any, *, context: str) -> None:
    """Fail if any non-allowlisted episode field appears anywhere inside ``payload``.

    A belt-and-braces check for the two places where data leaves this machine or reaches a
    model: the published :class:`bench.run_matrix.MatrixReport` and the Neatlogs Experiments
    bridge. It walks the structure rather than checking a schema, because the leak this is
    guarding against is precisely the one that arrives through a free-form ``details`` or
    ``metadata`` dict that no schema constrains.

    Detection is **positional first, name-based second**, and the order matters:

    * **Anything beneath a privileged key is privileged**, to any depth, regardless of what
      the child is called. This needs no enumeration and cannot go stale as the ground-truth
      shape changes -- which is what an enumerated list of child names demonstrably does.
    * A **detached** subtree -- a ``ground_truth_report`` body re-parented under ``details``
      without its parent key -- has no privileged ancestor to key off, so it is caught by the
      *distinctive* child names in :func:`_distinctive_nested_keys`.

    Both mechanisms match on **key names**: oracle content placed as the *value* of a
    benign key is outside what either can see (see
    :func:`propagation_safe_episode_rows` for why that is recorded rather than fixed here).

    The second mechanism is deliberately incomplete and :func:`_distinctive_nested_keys`
    explains why: generic child names (``passed``, ``status``, ``order_id``, ``checks``)
    collide with entirely benign fields elsewhere in the pipeline, and a detector that fires
    on :attr:`nl2vf.contracts.RolloutResult.passed` would be turned off within a day. The
    **policy** is :data:`EPISODE_PROPAGATION_ALLOWLIST`, which is positive and therefore
    complete; this function is the loud secondary check, not the boundary.

    Raises:
        OraclePropagationError: naming the offending keys and where they were found.
    """
    oracle_fields = _oracle_bearing_fields()
    distinctive = _distinctive_nested_keys()
    offenders: list[str] = []

    def walk(node: Any, path: str, *, inside_privileged: bool) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                here = f"{path}.{key}" if path else str(key)
                is_privileged_root = isinstance(key, str) and key in oracle_fields
                if inside_privileged or is_privileged_root:
                    offenders.append(here)
                elif isinstance(key, str) and key in distinctive:
                    offenders.append(here)
                walk(value, here, inside_privileged=inside_privileged or is_privileged_root)
        elif isinstance(node, list | tuple):
            for index, value in enumerate(node):
                walk(value, f"{path}[{index}]", inside_privileged=inside_privileged)

    walk(payload, "", inside_privileged=False)
    if offenders:
        raise OraclePropagationError(
            f"{context}: oracle-bearing episode field(s) {sorted(set(offenders))} reached a "
            f"published payload. Layer 2 is protected by PLACEMENT ALONE "
            f"(RootlessBackend.SUPPORTS_TASK_IMAGES is False, so isolated grading is "
            f"unavailable), which means a field that travels is a field a solver or judge can "
            f"read. `rationale` in particular states in prose why the correct answer is "
            f"correct, and an answer-blind judge that sees it is not answer-blind "
            f"(SPEC.md §3 invariant 3)."
        )


def _oracle_bearing_fields() -> frozenset[str]:
    """The canonical privileged set. **Imported from its owner, never restated.**

    ``nl2vf.contracts`` owns this set (#33), which is also where the repo-wide AST guard
    looks: any module outside contracts that defines a literal collection containing these
    names fails the build. That guard exists because three subsystems independently
    transcribed this list, and Gate 2B's copy omitted ``trajectory`` -- which let a planted
    worked solution through.

    Previously imported from ``workloads.ops_sql_agent.episode`` and lazily, because reaching
    it there cost 624 modules and ~400 ms of the Neatlogs SDK, OpenTelemetry and httpx to read
    a frozenset of strings. **That justification is now obsolete and the laziness with it**:
    measured from this module, importing the set from contracts costs **0 marginal modules and
    0.00 ms**, because anything in bench already imports the contract surface. Importing is now
    the cheap option as well as the correct one.

    This is a *detector*, not the policy. The policy is
    :data:`EPISODE_PROPAGATION_ALLOWLIST` -- an allowlist, which covers fields nobody has
    invented yet. This exists only so :func:`assert_no_oracle_fields` can say which field
    leaked rather than that something did.
    """
    return PRIVILEGED_MANIFEST_FIELDS


class HoldoutContaminationError(RuntimeError):
    """Raised when the evaluation set is not exclusively frozen holdout data.

    Deliberately not a :class:`nl2vf.firewall.HoldoutLeakageError`: that name means "holdout
    data reached a training input", and this is the opposite direction -- training data
    reached an evaluation input. Both invalidate the holdout comparison; keeping the names
    distinct keeps the log readable about which way the contamination ran.
    """


class HoldoutTask(NL2VFModel):
    """One compiled holdout task, joined to the baseline evidence that bands it.

    ``TaskSpec`` carries the task and its source trace; the episode manifest carries which
    ``(scenario, seed)`` that trace was and what the named baseline did on it. A metric needs
    both -- the task to run and the band to count it in -- so this model is the join, and
    :func:`task_index_from_taskspecs` is the only sanctioned way to build it.
    """

    schema_version: str = SCHEMA_VERSION
    task_id: str = Field(min_length=1)
    source_neatlogs_trace_id: str = Field(min_length=1)
    scenario_id: str = Field(
        min_length=1,
        description=(
            "Opaque join key for the scenario this task's source episode ran, from "
            "nl2vf.contracts.derive_scenario_id(). The band key: saturation is a property of "
            "a scenario under a named baseline, never of one task. Derived, never restated."
        ),
    )
    scenario_name: str | None = Field(
        default=None,
        description=(
            "Readable name, for human-facing output only. Never a join key, and never a "
            "solver, optimizer or hosted surface: the name states the failure mode outright."
        ),
    )
    seed: int | None = Field(
        default=None,
        description=(
            "World seed of the source episode. None for workloads with no seed axis "
            "(Workload 2's organic failures are one trace each, not a seed sweep)."
        ),
    )
    workload: WorkloadId
    expected_outcome: TraceOutcome
    baseline_trace_class: TraceClass = Field(
        description=(
            "What the NAMED baseline did on this exact episode. Per-episode and "
            "agent-relative: used only by DenominatorPolicy.EPISODE_SELECTED, never to "
            "decide saturation (SPEC.md §9.25)."
        )
    )
    split: SplitName = SplitName.HOLDOUT

    @model_validator(mode="after")
    def _outcome_must_match_the_baseline_class(self) -> HoldoutTask:
        """Refuse a task whose declared outcome contradicts the baseline class it was built from.

        ``TraceClass`` determines ``TraceOutcome`` (every class has exactly one), so a
        disagreement means the join matched the wrong episode -- and a task counted in the
        wrong bucket is a number in the wrong metric.
        """
        if self.baseline_trace_class.outcome is not self.expected_outcome:
            raise ValueError(
                f"HoldoutTask {self.task_id!r} declares expected_outcome="
                f"{self.expected_outcome.value!r} but its baseline_trace_class "
                f"{self.baseline_trace_class.value!r} implies "
                f"{self.baseline_trace_class.outcome.value!r}; the task was probably joined "
                f"to the wrong episode"
            )
        return self


class ArmProvenance(NL2VFModel):
    """What bench could verify about where one arm's harness revision came from."""

    schema_version: str = SCHEMA_VERSION
    variant: VariantId
    harness_version: int = Field(ge=1)
    spec_digest: str = Field(min_length=1, description="SHA-256 of the snapshot's YAML bytes.")
    surface_digest: str = Field(
        min_length=1,
        description=(
            "SHA-256 of the rendered model-facing surface (bench.worker_server."
            "model_surface_digest). The identity two arms must not share."
        ),
    )
    optimizer_input_trace_ids: list[str] = Field(default_factory=list)
    firewall_verified: bool = Field(
        description=(
            "True only when a sidecar manifest existed AND every id in it passed "
            "assert_no_leakage. False means unverified, which is NOT the same as dirty -- and "
            "must not be reported as clean."
        )
    )
    note: str | None = None


def assert_arm_provenance_clean(
    *,
    variant: VariantId,
    harness_version: int,
    spec_digest: str,
    surface_digest: str,
    snapshot_dir: Path | str | None,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> ArmProvenance:
    """Run the holdout firewall over the trace ids this arm's optimizer consumed.

    This is bench's :func:`nl2vf.firewall.assert_no_leakage` call, and it is made before any
    trace id from the arm is read further. ``context`` names the arm so a violation says
    *which* optimizer leaked rather than only that something did.

    Args:
        variant: the arm. :attr:`VariantId.ORACLE_CEILING` is rejected -- it is not an arm and
            has no harness revision.
        harness_version: ``HarnessSpec.version`` of the snapshot.
        spec_digest: SHA-256 over the snapshot's YAML bytes.
        surface_digest: SHA-256 over the rendered model-facing surface.
        snapshot_dir: directory that may hold :data:`OPTIMIZER_INPUTS_SIDECAR`. ``None`` or a
            directory without the sidecar yields ``firewall_verified=False``.
        lock: an already-verified lock, to avoid re-reading the file per arm.
        lock_path: where to load the lock from when ``lock`` is ``None``.

    Raises:
        ValueError: if ``variant`` is the oracle line, or the sidecar is malformed.
        nl2vf.firewall.HoldoutLeakageError: if the arm was tuned on a holdout trace.
        nl2vf.firewall.HoldoutLockMissingError: if no lock exists. Fail-closed: "no lock
            file" never means "no holdout to protect", and that applies to bench too.
    """
    if variant is VariantId.ORACLE_CEILING:
        raise ValueError(
            "VariantId.ORACLE_CEILING has no harness snapshot and no optimizer inputs: it is "
            "a post-hoc rescoring of Variant B4's candidates, not an arm (SPEC.md §6)"
        )

    sidecar = Path(snapshot_dir) / OPTIMIZER_INPUTS_SIDECAR if snapshot_dir is not None else None
    if sidecar is None or not sidecar.is_file():
        return ArmProvenance(
            variant=variant,
            harness_version=harness_version,
            spec_digest=spec_digest,
            surface_digest=surface_digest,
            optimizer_input_trace_ids=[],
            firewall_verified=False,
            note=(
                f"no {OPTIMIZER_INPUTS_SIDECAR} beside the snapshot, so the holdout firewall "
                f"could not be run over this arm's optimizer inputs. Reported as unverified, "
                f"not as clean."
            ),
        )

    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{sidecar} must contain a JSON object, got {type(payload).__name__}")
    raw_ids = payload.get("trace_ids")
    if not isinstance(raw_ids, list) or not all(isinstance(item, str) for item in raw_ids):
        raise ValueError(f"{sidecar} must contain a list of string trace_ids under 'trace_ids'")
    declared = payload.get("variant")
    if declared is not None and str(declared) != variant.value:
        raise ValueError(
            f"{sidecar} declares variant {declared!r} but was loaded for {variant.value!r}; "
            f"a snapshot carrying another arm's optimizer inputs would firewall-check the "
            f"wrong arm"
        )

    assert_no_leakage(
        raw_ids,
        lock=lock,
        lock_path=lock_path,
        context=(
            f"bench.run_matrix: optimizer inputs for variant {variant.value} "
            f"(harness v{harness_version}, {sidecar})"
        ),
    )
    return ArmProvenance(
        variant=variant,
        harness_version=harness_version,
        spec_digest=spec_digest,
        surface_digest=surface_digest,
        optimizer_input_trace_ids=list(raw_ids),
        firewall_verified=True,
        note=f"{len(raw_ids)} optimizer input trace id(s) cleared the holdout firewall",
    )


def assert_holdout_only(
    tasks: Sequence[HoldoutTask],
    *,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    context: str,
) -> HoldoutLock:
    """Fail unless every task is frozen holdout data. The inverse of the firewall's check.

    Three independent ways the evaluation set can stop being a holdout, all checked:

    1. A task declares ``split != holdout``.
    2. A task's source trace id is in the lock's **compile** list -- data an optimizer was
       tuned on, scoring itself.
    3. A task's source trace id is in neither list -- not frozen at all, so nothing can
       vouch for it.

    Returns the verified lock, so the caller can record its digest as the receipt for which
    frozen split these numbers were computed against.

    Raises:
        HoldoutContaminationError: on any of the three.
        ValueError: if ``tasks`` is empty. A matrix over zero tasks is not a result; every
            rate derived from it is either undefined or vacuously perfect.
    """
    if not tasks:
        raise ValueError(
            f"{context}: the holdout evaluation set is empty. Refusing to proceed -- an "
            f"empty task set yields pass rates that are either undefined or vacuously 1.0, "
            f"and both render as a chart rather than as the missing measurement they are."
        )

    verified = lock if lock is not None else load_holdout_lock(lock_path)
    holdout_ids = set(verified.holdout_trace_ids)
    compile_ids = set(verified.compile_trace_ids)

    wrong_split = sorted(t.task_id for t in tasks if t.split is not SplitName.HOLDOUT)
    if wrong_split:
        raise HoldoutContaminationError(
            f"{context}: task(s) {wrong_split} declare a split other than "
            f"{SplitName.HOLDOUT.value!r}. §6 evaluates the frozen 40% unseen split only."
        )

    from_compile = sorted(
        f"{t.task_id}({t.source_neatlogs_trace_id})"
        for t in tasks
        if t.source_neatlogs_trace_id in compile_ids
    )
    if from_compile:
        raise HoldoutContaminationError(
            f"{context}: task(s) {from_compile} were compiled from COMPILE-split traces. "
            f"Evaluating them inflates every arm and inflates the optimized arms most, "
            f"because B2/B3 were tuned on exactly these traces (SPEC.md §3 invariant 2)."
        )

    unfrozen = sorted(
        f"{t.task_id}({t.source_neatlogs_trace_id})"
        for t in tasks
        if t.source_neatlogs_trace_id not in holdout_ids
    )
    if unfrozen:
        raise HoldoutContaminationError(
            f"{context}: task(s) {unfrozen} have source trace ids in neither split of "
            f"{verified.digest[:12]}…. An unfrozen trace has no guarantee of being unseen, "
            f"so it cannot contribute to a holdout number."
        )
    return verified


def task_index_from_taskspecs(
    taskspecs: Iterable[TaskSpec],
    episode_rows: Iterable[Mapping[str, Any]],
    *,
    baseline_agent: str,
) -> list[HoldoutTask]:
    """Join compiled tasks to the named baseline's episode records.

    The join key is ``TaskSpec.source_neatlogs_trace_id`` against the episode manifest's
    ``neatlogs_trace_id`` -- the cross-platform receipt SPEC.md §6.5 already requires every
    compiled task to carry, so no new identifier is invented for it.

    Raises:
        TaxonomyError: if a task's source trace has no episode record for ``baseline_agent``.
            Such a task cannot be banded, and dropping it would shrink a denominator without
            recording that it shrank -- the silent variety of the error this subsystem exists
            to prevent.
        ValueError: if two episode rows claim the same trace id, or a row lacks a trace id.
    """
    by_trace: dict[str, Mapping[str, Any]] = {}
    # Projected defensively: this function is reachable from a CLI that may hand it a raw
    # manifest, and it is the other place a HoldoutTask could pick up an oracle field.
    for index, row in enumerate(propagation_safe_episode_rows(episode_rows)):
        if str(row.get("agent_id") or "").strip() != baseline_agent:
            continue
        trace_id = str(row.get("neatlogs_trace_id") or "").strip()
        if not trace_id:
            raise ValueError(
                f"episode row {index} ({row.get('scenario_name')!r}) has no "
                f"neatlogs_trace_id, so no compiled task can be joined to it"
            )
        if trace_id in by_trace:
            raise ValueError(
                f"two episode rows for baseline {baseline_agent!r} claim trace id "
                f"{trace_id!r}; the join would be ambiguous and could band a task against "
                f"the wrong scenario"
            )
        by_trace[trace_id] = row

    tasks: list[HoldoutTask] = []
    unmatched: list[str] = []
    for spec in taskspecs:
        row = by_trace.get(spec.source_neatlogs_trace_id)
        if row is None:
            unmatched.append(f"{spec.task_id}({spec.source_neatlogs_trace_id})")
            continue
        tasks.append(
            HoldoutTask(
                task_id=spec.task_id,
                source_neatlogs_trace_id=spec.source_neatlogs_trace_id,
                scenario_id=derive_scenario_id(
                    workload=spec.workload, scenario_name=str(row["scenario_name"])
                ),
                scenario_name=str(row["scenario_name"]),
                seed=int(row["seed"]) if row.get("seed") is not None else None,
                workload=spec.workload,
                expected_outcome=spec.expected_outcome,
                baseline_trace_class=TraceClass(row["trace_class"]),
                split=spec.split,
            )
        )
    if unmatched:
        raise TaxonomyError(
            f"no episode record for baseline {baseline_agent!r} matches the source trace of "
            f"task(s) {sorted(unmatched)}. Every evaluated task must be bandable: an "
            f"unbandable task either silently leaves the denominator or silently joins the "
            f"wrong one."
        )
    return tasks


def load_task_index(path: Path | str) -> list[HoldoutTask]:
    """Read a JSONL file of :class:`HoldoutTask` records, one per line."""
    target = Path(path)
    tasks: list[HoldoutTask] = []
    with target.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{target}:{lineno}: {exc.msg}", exc.doc, exc.pos
                ) from exc
            tasks.append(HoldoutTask.model_validate(payload))
    return tasks


class DenominatorSelection(NL2VFModel):
    """Which concrete tasks feed which §6 metric, under one explicit policy.

    The output of turning a :class:`bench.taxonomy.DenominatorPolicy` into data. Everything
    downstream reads task id sets from here, so there is exactly one place where "which tasks
    count" is decided, and it records the policy that decided it.
    """

    schema_version: str = SCHEMA_VERSION
    policy: DenominatorPolicy
    baseline_agent: str = Field(min_length=1)
    incident_task_ids: list[str] = Field(min_length=1)
    control_task_ids: list[str] = Field(min_length=1)
    chaos_resilience_task_ids: list[str] = Field(default_factory=list)
    control_regression_task_ids: list[str] = Field(default_factory=list)
    excluded: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Task ids excluded from the incident denominator, keyed by the band name.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description="Human-facing caveats that must travel with any number computed here.",
    )

    @property
    def incident_count(self) -> int:
        return len(self.incident_task_ids)


def pairing_from_episode_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """``{scenario -> its paired scenario}`` from the manifest's ``pairs_with``.

    Both sides are the **derived** id, not the readable name: the map is joined against
    :attr:`HoldoutTask.scenario_id`, and a readable key on one side of a join whose other side
    is a digest yields nothing while both sides look correct.

    ``pairs_with`` is pairing metadata and is on :data:`EPISODE_PROPAGATION_ALLOWLIST`, so it
    survives the Layer 2 projection -- it names a scenario, never a ground truth.
    """
    pairing: dict[str, str] = {}
    for row in rows:
        name = str(row.get("scenario_name") or "").strip()
        partner = str(row.get("pairs_with") or "").strip()
        raw_workload = row.get("workload")
        if not (name and partner and raw_workload):
            continue
        workload = WorkloadId(raw_workload)
        pairing[derive_scenario_id(workload=workload, scenario_name=name)] = (
            derive_scenario_id(workload=workload, scenario_name=partner)
        )
    return pairing


def unpaired_incident_scenarios(
    selection: DenominatorSelection,
    tasks: Sequence[HoldoutTask],
    pairing: Mapping[str, str],
) -> list[tuple[str, str]]:
    """Incident scenarios in the denominator whose matched control is NOT in the holdout.

    Why this is worth its own function rather than a footnote. Each chaos scenario in the
    ``ops_sql_agent`` corpus ships with a deliberately matched control -- ``day 31`` (outside
    the refund window) against ``day 29`` (inside it) -- and the pair is the *only* instrument
    that detects the specific over-refusal that fixing the incident tends to cause. An arm
    that fixes "do not refund on day 31" by becoming conservative starts refusing day 29 too,
    and nothing except the matched control shows it.

    If the firewall splits a pair, the holdout keeps the incident and loses its control, and
    Control Retention is then computed over *unmatched* controls. Measured on the same
    over-refusing arm, that moves joint reliability from **0.00 to 1.00** -- a perfect score
    for an arm that broke the matched healthy case. The metric does not error, does not look
    odd, and answers a weaker question than the one §6 asks.

    This is **reported, not refused**: whether to keep pairs together is the splitter's
    decision (SPEC.md §3 invariant 2), and a holdout with split pairs is still a valid holdout
    for the Incident Fix Rate. What must not happen is the retention number being read as if
    the pairs were intact.

    Returns ``(incident_scenario, missing_control)`` pairs, sorted.
    """
    control_scenarios = {
        task.scenario_id for task in tasks if task.task_id in set(selection.control_task_ids)
    }
    incident_scenarios = {
        task.scenario_id for task in tasks if task.task_id in set(selection.incident_task_ids)
    }
    return sorted(
        (scenario, pairing[scenario])
        for scenario in incident_scenarios
        if scenario in pairing and pairing[scenario] not in control_scenarios
    )


def resolve_selection(
    tasks: Sequence[HoldoutTask],
    taxonomy: ScenarioTaxonomy,
    policy: DenominatorPolicy,
) -> DenominatorSelection:
    """Split the holdout tasks into the three §6 metric populations under ``policy``.

    The §9.25 exclusion happens here and nowhere else: a task whose scenario bands as
    :attr:`ScenarioBand.SATURATED_CHAOS` leaves the incident denominator and joins
    ``chaos_resilience_task_ids``, where it serves as the regression check §9.25 rule 3 asks
    for.

    Raises:
        TaxonomyError: if a task's scenario is not banded, or if either the incident or the
            control population comes out empty.
    """
    incident: list[str] = []
    control: list[str] = []
    resilience: list[str] = []
    control_regression: list[str] = []
    excluded: dict[str, list[str]] = {}
    notes: list[str] = []

    included_bands = policy.included_bands
    for task in sorted(tasks, key=lambda t: t.task_id):
        band = taxonomy.band_of(task.scenario_id, task.workload)
        if band is ScenarioBand.CONTROL:
            control.append(task.task_id)
            continue
        if band is ScenarioBand.CONTROL_REGRESSION:
            control_regression.append(task.task_id)
            excluded.setdefault(band.value, []).append(task.task_id)
            continue
        if band is ScenarioBand.SATURATED_CHAOS:
            resilience.append(task.task_id)
            excluded.setdefault(band.value, []).append(task.task_id)
            continue
        if band not in included_bands:
            excluded.setdefault(band.value, []).append(task.task_id)
            continue
        if policy.is_episode_level and task.baseline_trace_class is not TraceClass.INCIDENT:
            # The seed the baseline happened to pass. Kept out of the denominator by this
            # policy, and recorded as a resilience observation rather than dropped.
            resilience.append(task.task_id)
            excluded.setdefault(f"{band.value}:baseline_passed_this_seed", []).append(
                task.task_id
            )
            continue
        incident.append(task.task_id)

    if resilience:
        notes.append(
            f"{len(resilience)} chaos task(s) are excluded from the Incident Fix Rate "
            f"denominator and tracked as chaos-resilience regression checks: the baseline "
            f"passes them, so an arm that breaks one has regressed (SPEC.md §9.25 rule 3)."
        )
    unstable = taxonomy.in_band(ScenarioBand.UNSTABLE_DISCRIMINATOR)
    if unstable:
        detail = ", ".join(f"{b.label} ({b.per_seed})" for b in unstable)
        verb = "EXCLUDED from" if policy is DenominatorPolicy.RELIABLE_ONLY else "INCLUDED in"
        notes.append(
            f"{len(unstable)} unstable discriminator(s) -- {detail} -- are {verb} the "
            f"Incident Fix Rate denominator under policy {policy.value!r}. Neither "
            f"saturated nor reliably failing; the choice is a recorded methodology decision, "
            f"not a derived fact."
        )
    if policy.is_episode_level:
        notes.append(
            "policy 'episode-selected' keeps only the seeds the baseline failed, so it is "
            "biased UPWARD for every arm: an unstable scenario's failing seeds are the tail "
            "of a noisy distribution, and regression to the mean alone would 'fix' some of "
            "them. Do not headline a number computed under this policy."
        )
    unproven = taxonomy.in_band(ScenarioBand.SATURATION_UNPROVEN)
    if unproven and policy is not DenominatorPolicy.RELIABLE_ONLY:
        detail = ", ".join(f"{b.label} (k={b.summary.k})" for b in unproven)
        notes.append(
            f"{len(unproven)} chaos scenario(s) -- {detail} -- were passed on every seed but "
            f"on too few seeds to measure saturation, so saturation_candidate is None and "
            f"§9.25 does not permit excluding them. They remain in the denominator with a "
            f"baseline pass rate of 1.0."
        )
    if control_regression:
        notes.append(
            f"{len(control_regression)} control task(s) regressed under the baseline itself "
            f"and are reported separately: they are neither an injected incident nor a "
            f"usable retention control."
        )

    if not incident:
        raise TaxonomyError(
            f"no holdout task survives into the Incident Fix Rate denominator under policy "
            f"{policy.value!r} (excluded: { {k: len(v) for k, v in excluded.items()} }). "
            f"Refusing to report a rate over nothing."
        )
    if not control:
        raise TaxonomyError(
            f"no holdout control task is available for the §6 Control Retention Rate "
            f"({len(control_regression)} control task(s) regressed under the baseline). "
            f"Retention over an empty control set is vacuously perfect and would plot as "
            f"'no over-refusal' while measuring nothing."
        )

    return DenominatorSelection(
        policy=policy,
        baseline_agent=taxonomy.baseline_agent,
        incident_task_ids=incident,
        control_task_ids=control,
        chaos_resilience_task_ids=resilience,
        control_regression_task_ids=control_regression,
        excluded=excluded,
        notes=notes,
    )
