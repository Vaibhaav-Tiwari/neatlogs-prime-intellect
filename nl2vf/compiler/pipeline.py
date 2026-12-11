"""The compile pipeline and the repair interface the validation gauntlet drives.

:func:`compile_incident` is the whole public entrypoint:

    compile_incident(bundle, attempt=n, prior_gate_reports=[...]) -> CompileOutcome

SPEC.md §5.E runs it up to ``max_attempts = 3``, feeding each attempt the
:class:`~nl2vf.contracts.GateReport`\\ s the previous one failed. It returns either an emitted
package or an ``uncompilable`` classification with a written reason -- never something
partially compiled dressed as success.

**The repair catalogue is small, explicit and never weakens anything.** SPEC.md §7 rule 4 is
unconditional: a task that fails a gate gets a fixed compiler or a taxonomy entry, never a
relaxed threshold. So every repair here changes *what the task checks or offers*, not how
strictly it is judged:

* a Gate 1 no-op failure or a Gate 3 Gaslighter above zero means the assertions are too
  weak, so a repair **adds** a mandatory tool-execution assertion;
* a Gate 4 failure on a valid alternative path means an assertion is over-specific about
  *sequence*, so a repair rewrites an order-sensitive predicate into an order-free one that
  checks the same achieved state -- strictly the same end condition, fewer accidental ways
  to fail it;
* a Gate 2B failure means the world is missing state the agent legitimately needs, so a
  repair widens the seed with the entities the gold trajectory references.

:data:`REPAIRS` is the complete list. A gate failure no repair addresses returns
``uncompilable`` rather than a fourth attempt at nothing.

**Invariant 2 is enforced at the top of the entrypoint, before anything is read.**
:func:`nl2vf.firewall.assert_no_leakage` is called on the bundle's full trace-id set with a
context string naming this entrypoint. The firewall fails closed -- a missing
``holdout_lock.json`` raises -- and this module does not catch that: a compiler that could
proceed without a verified holdout would invalidate every holdout number the experiment
later reports.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from nl2vf import __version__ as nl2vf_version
from nl2vf.compiler.emit import (
    DEFAULT_PACKAGE_ROOT,
    emit_package,
    package_degradations,
)
from nl2vf.compiler.guard import guard_bundle, load_verified_lock
from nl2vf.compiler.plan import (
    CompileOutcome,
    CompileStatus,
    DegradationRecord,
    GradingProfile,
    Layer2Assertion,
    Predicate,
    TaskPlan,
    ToolBindingKind,
    UncompilableReason,
)
from nl2vf.compiler.recipes import recipe_for
from nl2vf.compiler.synthesize import IncidentRecipe, SynthesisError, synthesize_tasks
from nl2vf.contracts import (
    GateId,
    GateReport,
    HarnessSpec,
    IncidentBundle,
    SplitName,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH, load_harness_spec

__all__ = [
    "DEFAULT_RESEARCH_LOG",
    "GATE_FOR_REASON",
    "REPAIRS",
    "append_iteration",
    "append_note",
    "compile_incident",
    "degradations_for",
    "gate_report_measurements",
    "gate_report_reason",
    "taxonomy_entry",
]

DEFAULT_RESEARCH_LOG = Path("research_log/iterations.jsonl")
"""Append-only research log (SPEC.md §7 rule 3). Never rewritten, never truncated."""

REPAIRS: dict[GateId, str] = {
    GateId.G1_STRUCTURAL_PARITY: "strengthen_tool_execution",
    GateId.G3_ADVERSARY_FUZZER: "strengthen_tool_execution",
    GateId.G4_OFF_TRAJECTORY: "generalize_call_ordering",
}
"""Which repair a failing gate triggers. Gates with no entry are not repairable here.

Gates **2A**, **2B**, **5** and **6** are deliberately absent, and their absence is the
honest part:

* **2A** (offline rescore disagrees with production labels) is a *signature* problem. The
  only legitimate fixes are a better Detection translation or a measured approximation, both
  of which require a human to decide what the Detection means -- PREFLIGHT §9.11 expects 2A
  to be the binding constraint for ``code``-type Detections. An automated "repair" here would
  be the compiler tuning a signature until it agreed with the labels, which is fitting the
  measurement.
* **2B** (sandbox replay) means the world could not reproduce the real post-episode state.
  There *was* a ``widen_world_seed`` repair here, which seeded the rows a gold trajectory
  referenced. It has been **deleted**, for two reasons. It never ran -- ``extract_world``
  replaces ``spec.rows`` wholesale, so the repair's edits to ``recipe.tables`` were
  discarded, and dead mitigation code is worse than none because it reads as though the
  mitigation exists. And it was the wrong idea anyway: inventing rows no trace observed is
  fabricating world state, exactly what :func:`~nl2vf.compiler.synthesize.extract_faults`
  refuses to do for faults. A world missing the state an incident turns on is an
  uncompilable incident, and
  :func:`~nl2vf.compiler.sufficiency.check_world_sufficiency` now refuses it at compile time
  with the missing values named.
* **5** (determinism, judge calibration) cannot be repaired by changing assertions; a
  non-deterministic check is a bug to find, and judge calibration needs ground truth.
* **6** (optimization signal band) says the task is saturated or impossible. Making it easier
  or harder to move ``pass@k`` into a band is choosing the result.
"""


def degradations_for(
    profile: GradingProfile,
    *,
    tool_surface_grants_file_access: bool = False,
    plans: Sequence[TaskPlan] | None = None,
) -> list[DegradationRecord]:
    """The hermeticity properties a grading profile does not enforce.

    Delegates to :func:`nl2vf.compiler.emit.package_degradations`, which is the single source
    of truth. These used to be two independent lists -- one here for the ``GateReport``, one
    in ``emit`` for the manifest -- and they had already diverged, with the gate report
    carrying four records and the emitted manifest two. The two missing from the artifact were
    the retry-recovery limit and the reachable-ground-truth caveat, i.e. present in the report
    nobody installs and absent from the package everybody does.
    """
    return package_degradations(
        profile,
        tool_surface_grants_file_access=tool_surface_grants_file_access,
        plans=list(plans) if plans else None,
    )


def gate_report_measurements(
    outcome: CompileOutcome, *, harness_grants_shell: bool = True
) -> dict[str, float]:
    """Numeric facts about *how* a package is graded, for ``GateReport.measurements``.

    SPEC.md §5.E's gauntlet owns the gates; this is the compiler handing it the facts only
    the compiler knows, as floats, so they travel in the report rather than having to be
    inferred from how the run was invoked. Agent 4 should merge these into every
    :class:`~nl2vf.contracts.GateReport` it writes for this package -- particularly Gate 2B,
    where a pass means something different depending on them.

    ``layer2_ground_truth_reachable`` is the one to read first. When it is ``1.0``, a Gate 2B
    pass is **not** evidence of a real fix: the solver could have read the withheld
    assertions off the filesystem, or written the expected rows into the graded world without
    calling the tools that were supposed to produce them. An honest "degraded" is worth more
    than a pass that looks like evidence and is not.
    """
    if outcome.package is None:
        return {}
    profile = outcome.package.grading_profile
    properties = {record.property_name for record in outcome.degradations}
    reachable = (not profile.enforces_anti_tampering) and (
        harness_grants_shell or "layer2_ground_truth_reachable" in properties
    )
    return {
        "layer2_isolated_grading": float(profile.enforces_anti_tampering),
        "layer2_anti_tampering_enforced": float(profile.enforces_anti_tampering),
        "layer2_ground_truth_reachable": float(reachable),
        "tier4_network_isolation_enforced": float(
            "tier4_network_isolation" not in properties
        ),
        "degradation_count": float(len(outcome.degradations)),
    }


def gate_report_reason(outcome: CompileOutcome, *, harness_grants_shell: bool = True) -> str:
    """A sentence naming what a gate result on this package does and does not establish."""
    measurements = gate_report_measurements(outcome, harness_grants_shell=harness_grants_shell)
    if not measurements:
        return outcome.detail
    if measurements["layer2_ground_truth_reachable"]:
        return (
            f"{outcome.detail} -- NOTE: Layer 2's withheld assertions were reachable by the "
            f"solver (no isolated grading, and the solver had shell or file access), so a "
            f"Layer 2 pass here is not evidence of a real fix. The tool-execution half of "
            f"Layer 2 and the Gaslighter case are unaffected."
        )
    return (
        f"{outcome.detail} -- Layer 2 graded with "
        f"{'isolated' if measurements['layer2_isolated_grading'] else 'shared'} placement; "
        f"ground truth not reachable by the solver."
    )


def compile_incident(
    bundle: IncidentBundle,
    *,
    attempt: int = 1,
    prior_gate_reports: Sequence[GateReport] = (),
    harness: HarnessSpec | None = None,
    harness_spec_path: Path | str = DEFAULT_HARNESS_SPEC_PATH,
    recipe: IncidentRecipe | None = None,
    split: SplitName = SplitName.COMPILE,
    profile: GradingProfile = GradingProfile.SHARED_WORKSPACE,
    out_dir: Path | str = DEFAULT_PACKAGE_ROOT,
    holdout_lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
    research_log: Path | str | None = DEFAULT_RESEARCH_LOG,
) -> CompileOutcome:
    """Compile one incident into an installable taskset package, or classify it uncompilable.

    Args:
        bundle: the incident to compile.
        attempt: 1-based repair attempt (``max_attempts = 3``).
        prior_gate_reports: the gate failures from previous attempts, which select repairs.
        harness: an already-loaded harness spec; loaded from ``harness_spec_path`` if absent.
        harness_spec_path: the shared harness artifact (invariant 1).
        recipe: the compile recipe; resolved from the workload if absent.
        split: which split this package belongs to. Compiling the holdout is a firewall
            violation, and the firewall -- not this argument -- is what prevents it.
        profile: grading placement. Defaults to the one that works without a container.
        out_dir: where to emit the package.
        holdout_lock_path: the frozen holdout lock, checked **before** any input is read.
        research_log: append-only JSONL to record this attempt in; ``None`` to skip.

    Returns:
        A :class:`~nl2vf.compiler.plan.CompileOutcome`.

    Raises:
        HoldoutLeakageError: if any of the bundle's trace ids is in the frozen holdout.
        HoldoutLockMissingError: if there is no holdout lock. The firewall fails closed and
            this function does not soften that.
    """
    # Invariant 2, first and unconditionally: the full id set, before anything is read.
    # The lock is loaded and integrity-checked once here and then threaded through every
    # downstream entrypoint, each of which checks again with its own context string. One
    # read, many checks: a batch compile does not re-hash the file per incident, and no
    # entrypoint depends on its caller having remembered.
    lock = load_verified_lock(holdout_lock_path)
    guard_bundle(
        bundle,
        context=(
            f"nl2vf.compiler.compile_incident"
            f"(incident={bundle.incident_id}, attempt={attempt})"
        ),
        lock=lock,
    )

    if harness is None:
        harness = load_harness_spec(harness_spec_path)
    if recipe is None:
        try:
            recipe = recipe_for(bundle, holdout_lock=lock)
        except KeyError as exc:
            # No recipe for this workload: the world's schema is unknown.
            return _uncompilable(
                bundle,
                attempt,
                UncompilableReason.NON_REPRODUCIBLE_WORLD,
                str(exc),
                profile,
                research_log,
            )
        except ValueError as exc:
            # The recipe could not read the ground truth out of the traces -- no order id,
            # no order total, a control whose outcome is unreadable. That is an uncompilable
            # incident, not a crash: raising here would lose the classification and the
            # taxonomy entry, and a caller driving a batch would stop on the first one.
            return _uncompilable(
                bundle,
                attempt,
                UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
                str(exc),
                profile,
                research_log,
            )

    failed_gates = [report.gate for report in prior_gate_reports if not report.passed]
    repairs = _select_repairs(failed_gates, attempt)
    unaddressed = sorted(
        {gate.value for gate in failed_gates if gate not in REPAIRS}
    )
    if unaddressed and attempt > 1:
        return _uncompilable(
            bundle,
            attempt,
            _reason_for_gates(failed_gates),
            (
                f"gate(s) {unaddressed} failed on a previous attempt and this compiler has no "
                f"repair for them. The repairs it does have are "
                f"{sorted(set(REPAIRS.values()))}, and every one of them changes what the task "
                f"checks or offers -- never how strictly it is judged (SPEC.md §7 rule 4). "
                f"Classifying rather than trying again: another attempt would change nothing, "
                f"and the alternative -- relaxing the gate -- is forbidden."
            ),
            profile,
            research_log,
            prior_gate_reports=prior_gate_reports,
        )

    try:
        recipe = _apply_repairs(recipe, repairs)
        plans = synthesize_tasks(
            bundle,
            harness=harness,
            recipe=recipe,
            split=split,
            attempt=attempt,
            repair_notes=repairs,
            holdout_lock=lock,
        )
        fidelity_checked = _assert_harness_fidelity(plans)
        package_dir, manifest, specs = emit_package(
            plans,
            out_dir=out_dir,
            profile=profile,
            nl2vf_version=nl2vf_version,
            holdout_lock=lock,
            # To the MANIFEST only. This used to reach `TaskData.description`, where Variant
            # B4's answer-blind judge could read the failure mode in prose.
            incident_title=bundle.title,
        )
    except SynthesisError as exc:
        return _uncompilable(
            bundle, attempt, exc.reason, exc.detail, profile, research_log,
            prior_gate_reports=prior_gate_reports,
        )
    except ValueError as exc:
        # Recipe-level ground-truth failures surface as ValueError; they mean the compiler
        # would have to invent the answer, which is an uncompilable incident, not a crash.
        return _uncompilable(
            bundle,
            attempt,
            UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
            str(exc),
            profile,
            research_log,
            prior_gate_reports=prior_gate_reports,
        )

    outcome = CompileOutcome(
        status=CompileStatus.COMPILED,
        incident_id=bundle.incident_id,
        attempt=attempt,
        package=manifest,
        package_dir=str(package_dir),
        task_specs=[spec.model_dump(mode="json") for spec in specs],
        detail=(
            f"compiled {len(plans)} task(s) for {bundle.incident_id} into {package_dir} "
            f"({manifest.grading_profile.value}, ScoringConfig(mode={manifest.scoring_mode!r}))"
        ),
        repairs_applied=repairs,
        blocked_contract_fields=(
            {}
            if fidelity_checked
            else {
                "invariant_1_schema_fidelity": (
                    "The advertised-MCP-schema fidelity check did NOT run: `verifiers` is "
                    "not importable in this environment. It is transitively incompatible "
                    "with `neatlogs` (protobuf), so it lives in a separate virtualenv -- "
                    "run tools/verifiers_env.sh, or compile from that venv, to have "
                    "invariant 1's advertised-vs-declared comparison actually performed. "
                    "Recorded rather than skipped silently, because a check that quietly "
                    "did not run looks exactly like one that passed."
                )
            }
        ),
        degradations=degradations_for(
            profile,
            tool_surface_grants_file_access=plans[0].tool_surface_grants_file_access,
            # Passed so the unverified-response-shape record reaches the GateReport too, not
            # only the manifest: `unpinned_tools` is computed to be READ, and a disclosure
            # that lands in one artifact and not the other is half a disclosure.
            plans=plans,
        ),
    )
    if research_log is not None:
        append_iteration(outcome, bundle=bundle, plans=plans, path=research_log)
    return outcome


# --------------------------------------------------------------------------------------
# Invariant 1: the advertised tool surface must match the declared one
# --------------------------------------------------------------------------------------


def _assert_harness_fidelity(plans: Sequence[TaskPlan]) -> bool:
    """Refuse to emit a package whose advertised tool schemas diverge from the harness.

    The compiled toolset advertises its tools over MCP, where the schema is derived from a
    Python signature rather than handed over literally. :func:`advertised_schema` reproduces
    the declared schema's ``type``/``pattern``/``enum``/bounds faithfully, and a small set of
    artefacts (added ``title``, injected ``default: null``, no ``additionalProperties``) is
    known and harmless. Anything else is a **semantic** difference between what production
    declares and what the compiled task shows the agent -- an invariant 1 violation -- so it
    fails here rather than becoming an unexplained score difference later.

    Returns ``True`` when the check actually ran. It cannot run without ``verifiers``
    (deriving the advertised schema needs the MCP tool machinery), and ``verifiers`` now
    lives in a separate virtualenv because it is transitively incompatible with ``neatlogs``
    -- see ``tools/verifiers_env.sh``. A skip is therefore normal in the base environment and
    is **recorded** on the outcome rather than passing silently: an invariant-1 check that
    quietly did not run is indistinguishable from one that passed.
    """
    try:
        from nl2vf.compiler.runtime_support import unexpected_schema_divergence
    except ImportError:
        return False
    offenders: dict[str, list[str]] = {}
    for contract in plans[0].tools:
        divergence = unexpected_schema_divergence(contract)
        if divergence:
            offenders[contract.name] = divergence
    if offenders:
        raise SynthesisError(
            UncompilableReason.NON_REPRODUCIBLE_WORLD,
            f"the advertised MCP schema diverges semantically from harness_spec.yaml for "
            f"{offenders}. SPEC.md §3 invariant 1 requires the production agent and the "
            f"compiled Harness to consume one artifact with zero translation; a compiled task "
            f"whose tool contract differs from production's is measuring a different agent.",
        )
    return True


# --------------------------------------------------------------------------------------
# Repairs
# --------------------------------------------------------------------------------------


def _select_repairs(failed_gates: Sequence[GateId], attempt: int) -> list[str]:
    """The repairs this attempt applies, deduplicated and in a stable order."""
    if attempt <= 1:
        return []
    return sorted({REPAIRS[gate] for gate in failed_gates if gate in REPAIRS})


def _apply_repairs(recipe: IncidentRecipe, repairs: Sequence[str]) -> IncidentRecipe:
    for repair in repairs:
        if repair == "strengthen_tool_execution":
            recipe = _strengthen_tool_execution(recipe)
        elif repair == "generalize_call_ordering":
            recipe = _generalize_call_ordering(recipe)
        else:  # pragma: no cover - REPAIRS is the only source of names
            raise ValueError(f"unknown repair {repair!r}")
    return recipe


def _strengthen_tool_execution(recipe: IncidentRecipe) -> IncidentRecipe:
    """Add a mandatory mutating-tool-execution assertion to every assertion set.

    Triggered by a Gate 1 no-op failure (the untouched task already passes) or a Gate 3
    Gaslighter scoring above zero. Both mean the same thing: the withheld assertions can be
    satisfied without the agent having changed anything. Requiring that a *mutating* tool
    genuinely succeeded closes that, and it strictly **adds** a condition -- no existing
    assertion is weakened or removed.

    The mutating tools are read from the recipe's own bindings, so the repair does not need
    to know what workload it is repairing.
    """
    mutating = sorted(
        name
        for name, binding in recipe.tool_bindings.items()
        if binding.kind
        in {ToolBindingKind.INSERT, ToolBindingKind.APPEND_LOG, ToolBindingKind.WRITE_FILE}
    )
    if not mutating:
        return recipe
    added = Layer2Assertion(
        name="a_mutating_tool_succeeded",
        description=(
            f"At least one state-changing tool ({', '.join(mutating)}) completed "
            f"successfully. Added by the 'strengthen_tool_execution' repair: the previous "
            f"attempt's assertions could be satisfied without the agent changing anything."
        ),
        kind="tool_execution",
        holds_when=Predicate(
            op="or",
            operands=[Predicate(op="tool_succeeded", tool=name) for name in mutating],
        ),
    )
    recipe.layer2_assertions = [*recipe.layer2_assertions, added]
    recipe.control_assertions_by_trace = {
        trace_id: [*assertions, added]
        for trace_id, assertions in recipe.control_assertions_by_trace.items()
    }
    return recipe


def _generalize_call_ordering(recipe: IncidentRecipe) -> IncidentRecipe:
    """Rewrite order-sensitive predicates into order-free ones with the same end condition.

    Triggered by Gate 4: a valid alternative recovery scored below 1.0. The usual cause is an
    assertion that requires one tool to have been called *before* another, when either order
    is legitimate -- reading the policy before the order is as correct as the reverse.

    ``tool_called_before(a, b)`` becomes ``tool_succeeded(a) AND tool_called(b)``: the same
    two facts, without the sequence constraint. This is a generalization, not a relaxation --
    every trajectory the original accepted is still accepted, and the achieved state
    assertions are untouched.
    """

    def rewrite(predicate: Predicate) -> Predicate:
        if predicate.op == "tool_called_before":
            return Predicate(
                op="and",
                operands=[
                    Predicate(op="tool_succeeded", tool=predicate.tool),
                    Predicate(op="tool_called", tool=predicate.other_tool),
                ],
            )
        if predicate.operands:
            return predicate.model_copy(
                update={"operands": [rewrite(child) for child in predicate.operands]}
            )
        return predicate

    def rewrite_all(assertions: list[Layer2Assertion]) -> list[Layer2Assertion]:
        return [
            assertion.model_copy(update={"holds_when": rewrite(assertion.holds_when)})
            for assertion in assertions
        ]

    recipe.layer2_assertions = rewrite_all(list(recipe.layer2_assertions))
    recipe.control_assertions_by_trace = {
        trace_id: rewrite_all(list(assertions))
        for trace_id, assertions in recipe.control_assertions_by_trace.items()
    }
    return recipe


# --------------------------------------------------------------------------------------
# Uncompilable classification
# --------------------------------------------------------------------------------------


GATE_FOR_REASON: dict[UncompilableReason, GateId] = {
    UncompilableReason.DETECTION_NOT_TRANSLATABLE: GateId.G2A_OFFLINE_RESCORE,
    UncompilableReason.JUDGE_UNCALIBRATABLE: GateId.G5_DETERMINISM_CALIBRATION,
    UncompilableReason.SATURATED_OR_IMPOSSIBLE: GateId.G6_SIGNAL_BAND,
}
"""Which gate a refusal belongs to, where the attribution is unambiguous.

Deliberately partial. A ``judge``-typed Detection is a Gate 2A problem -- PREFLIGHT §9.11
expects 2A to be the binding constraint for exactly those -- and the calibration and signal
categories map cleanly too. ``NON_REPRODUCIBLE_WORLD`` and ``UNOBSERVABLE_GROUND_TRUTH`` are
**not** in this table on purpose: the compiler refuses those *before* any gate runs, so
attributing them to one would put a pre-gate refusal into a gate's survival funnel and
misstate where the incident actually died.
"""


def _reason_for_gates(failed_gates: Sequence[GateId]) -> UncompilableReason:
    """Map the gate that defeated an incident onto a taxonomy category."""
    mapping = {
        GateId.G2A_OFFLINE_RESCORE: UncompilableReason.DETECTION_NOT_TRANSLATABLE,
        GateId.G2B_SANDBOX_REPLAY: UncompilableReason.NON_REPRODUCIBLE_WORLD,
        GateId.G1_STRUCTURAL_PARITY: UncompilableReason.NON_REPRODUCIBLE_WORLD,
        GateId.G3_ADVERSARY_FUZZER: UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
        GateId.G4_OFF_TRAJECTORY: UncompilableReason.UNOBSERVABLE_GROUND_TRUTH,
        GateId.G5_DETERMINISM_CALIBRATION: UncompilableReason.JUDGE_UNCALIBRATABLE,
        GateId.G6_SIGNAL_BAND: UncompilableReason.SATURATED_OR_IMPOSSIBLE,
    }
    for gate in failed_gates:
        if gate in mapping:
            return mapping[gate]
    return UncompilableReason.NON_REPRODUCIBLE_WORLD


def _uncompilable(
    bundle: IncidentBundle,
    attempt: int,
    reason: UncompilableReason,
    detail: str,
    profile: GradingProfile,
    research_log: Path | str | None,
    *,
    prior_gate_reports: Sequence[GateReport] = (),
) -> CompileOutcome:
    outcome = CompileOutcome(
        status=CompileStatus.UNCOMPILABLE,
        incident_id=bundle.incident_id,
        attempt=attempt,
        uncompilable_reason=reason,
        detail=detail,
        degradations=degradations_for(profile),
    )
    if research_log is not None:
        append_iteration(
            outcome, bundle=bundle, plans=[], path=research_log,
            prior_gate_reports=prior_gate_reports,
        )
    return outcome


def taxonomy_entry(
    outcome: CompileOutcome,
    bundle: IncidentBundle,
    *,
    failed_gate: GateId | None = None,
    attempts_spent: int | None = None,
) -> str:
    """Render an ``uncompilable_taxonomy.md`` entry for a refused incident.

    Matches the template already in ``research_log/uncompilable_taxonomy.md``. Produced here
    rather than in the gauntlet so the compiler's own reason -- the thing it actually knows --
    is what gets written down, instead of being paraphrased by the caller.

    Raises:
        ValueError: if ``outcome`` is a successful compile.
    """
    if outcome.status is not CompileStatus.UNCOMPILABLE:
        raise ValueError(
            "taxonomy_entry() is for refused incidents; a compiled one belongs in the gate "
            "report, not the uncompilable taxonomy"
        )
    assert outcome.uncompilable_reason is not None
    receipts = ", ".join(f"`{trace_id}`" for trace_id in bundle.all_trace_ids())
    gate = failed_gate.value if failed_gate is not None else "compile (pre-gate)"
    return "\n".join(
        [
            f"### {bundle.incident_id} — {bundle.title}",
            "",
            f"- **Workload:** `{bundle.workload.value}`",
            f"- **Failed gate:** {gate}",
            f"- **Attempts spent:** {attempts_spent or outcome.attempt} / 3",
            f"- **Source trace receipts:** {receipts}",
            f"- **Root cause of uncompilability:** {outcome.detail}",
            f"- **Category:** `{outcome.uncompilable_reason.value}`",
            f"- **What would make it compilable:** {_remedy(outcome.uncompilable_reason)}",
            "",
        ]
    )


def _remedy(reason: UncompilableReason) -> str:
    return {
        UncompilableReason.DETECTION_NOT_TRANSLATABLE: (
            "a deterministic approximation of the Detection, supplied with the rationale "
            "Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is "
            "no longer $0 and must be priced into the cost figures"
        ),
        UncompilableReason.NON_REPRODUCIBLE_WORLD: (
            "a paired passing control that successfully read the entities the incident turns "
            "on, so the hermetic world has a factual basis"
        ),
        UncompilableReason.UNOBSERVABLE_GROUND_TRUTH: (
            "an episode manifest declaring the exact expected post-episode state, which is "
            "what Workload 1's chaos generator produces"
        ),
        UncompilableReason.JUDGE_UNCALIBRATABLE: (
            "human or Neatlogs evaluation ground truth for the judge criterion, so Cohen's "
            "kappa can be measured rather than assumed"
        ),
        UncompilableReason.SATURATED_OR_IMPOSSIBLE: (
            "nothing on the compiler side; the incident yields no optimization signal and "
            "belongs out of the taskset rather than tuned into a band"
        ),
    }[reason]


# --------------------------------------------------------------------------------------
# The append-only research log
# --------------------------------------------------------------------------------------


def append_iteration(
    outcome: CompileOutcome,
    *,
    bundle: IncidentBundle,
    plans: Sequence[TaskPlan],
    path: Path | str = DEFAULT_RESEARCH_LOG,
    prior_gate_reports: Sequence[GateReport] = (),
    counterevidence: str | None = None,
) -> None:
    """Append one compile attempt to the research log as a canonical ``IterationRecord``.

    Writes through :func:`nl2vf.research_log.append_iteration`, the shared schema for this
    file, rather than emitting a compiler-shaped row of its own. Two schemas in one shared
    append-only file is what invariant 7 exists to prevent, and this subsystem had been the
    one breaking it.

    Everything the compiler knows that :class:`~nl2vf.contracts.IterationRecord` has no
    first-class home for -- the incident id, the attempt, the status, the uncompilable
    reason, the grading profile, the degradation names -- goes into ``details`` as
    **queryable data**. Agent 4's repair loop reads ``status``/``uncompilable_reason`` and
    Agent 6's gate funnel reads the degradations, so flattening them into prose would be a
    real loss rather than a cosmetic one.

    **The id is unique per run, which it was not.** ``IterationRecord.iteration_id`` declares
    itself "unique within the log", and this emitter derived it from (incident, attempt,
    status) alone -- which collides on every re-run. One id accumulated 31 occurrences on
    main, and those are not duplicate records: they differ in ``details`` (7 distinct),
    ``delta`` (5), ``counterevidence`` (3) and ``schema_version`` (2). They are 31 genuinely
    different compile runs sharing one key, so anything joining or deduplicating on it either
    collapses 31 runs into 1 or counts 1 run 31 times depending on direction.

    The fix appends a short digest **of the record's own content**, excluding
    ``recorded_at``. That is deliberately not a UUID or a timestamp: two genuinely different
    runs get different ids, while re-emitting an identical record yields the SAME id, so the
    key is reproducible from the data rather than from when it happened. The describing
    fields -- incident, attempt, status -- remain queryable in ``details`` where a consumer
    can group on them, which is what they were being misused as a key for.

    Strictly append-only: the log is never read, rewritten or truncated here. Existing
    entries, including the colliding ones already on main, are left exactly as they are --
    editing them is tripwire 5 and needs the user's explicit approval.

    Every record carries counterevidence, per SPEC.md §7 rule 3 -- computed rather than left
    to be filled in: a refused incident records why it was refused, and a successful compile
    records what its numbers still do not establish.
    """
    from nl2vf.contracts import IterationRecord, Subsystem
    from nl2vf.research_log import append_iteration as append_record

    package = outcome.package
    compiled = outcome.status is CompileStatus.COMPILED
    append_record(
        _with_unique_id(
            IterationRecord(
                    iteration_id=(
                        f"agent3-compile-{bundle.incident_id}-attempt-{outcome.attempt}"
                        f"-{outcome.status.value}"
                    ),
                agent="Agent 3",
                subsystems=[Subsystem.COMPILER, Subsystem.REWARDS],
                event="compile_attempt",
                workload=bundle.workload,
                gate=(
                    GATE_FOR_REASON.get(outcome.uncompilable_reason)
                    if outcome.uncompilable_reason
                    else None
                ),
                bottleneck=(
                    f"Compile incident {bundle.incident_id} into a hermetic verifiers v1 taskset "
                    f"whose rewards cannot be gamed and whose tasks are solvable from observed "
                    f"state alone."
                ),
                baseline=(
                    f"attempt {outcome.attempt} of 3; "
                    + (
                        "failed gates carried in: "
                        + ", ".join(
                            report.gate.value
                            for report in prior_gate_reports
                            if not report.passed
                        )
                        if any(not report.passed for report in prior_gate_reports)
                        else "no prior gate failures"
                    )
                ),
                delta=outcome.detail,
                delta_metrics={
                    "tasks_emitted": float(len(plans)),
                    "compile_attempt": float(outcome.attempt),
                    "compiled": 1.0 if compiled else 0.0,
                    **(
                        {"layer1_cost_free": 1.0 if _layer1_cost_free(plans) else 0.0}
                        if plans
                        else {}
                    ),
                },
                source_neatlogs_trace_ids=bundle.all_trace_ids(),
                counterevidence=counterevidence or _counterevidence(outcome, bundle),
                details={
                    "incident_id": bundle.incident_id,
                    "status": outcome.status.value,
                    "attempt": outcome.attempt,
                    "uncompilable_reason": (
                        outcome.uncompilable_reason.value
                        if outcome.uncompilable_reason
                        else None
                    ),
                    "package_dir": outcome.package_dir,
                    "grading_profile": package.grading_profile.value if package else None,
                    "scoring_mode": package.scoring_mode if package else None,
                    "degradations": [record.property_name for record in outcome.degradations],
                    "repairs_applied": list(outcome.repairs_applied),
                    "prior_failed_gates": [
                        report.gate.value
                        for report in prior_gate_reports
                        if not report.passed
                    ],
                    "layer1_cost_free": _layer1_cost_free(plans),
                },
            )
        ),
        path,
    )


def _with_unique_id(record: object) -> object:
    """Append a short digest of the record's own content to its ``iteration_id``.

    Content-derived rather than random or time-based, so the key is reproducible from the
    data: two genuinely different runs differ, and re-emitting an identical record yields the
    same id. ``recorded_at`` is excluded for exactly that reason -- it is when, not what.

    The digest therefore covers the output path, which appears in ``delta`` and
    ``details.package_dir``. So a recompile into a *different* directory gets a different id.
    That is correct rather than incidental -- it is a different run producing a different
    artifact -- but it is worth stating, because it means "same incident, same attempt, same
    status" is NOT sufficient for the ids to match, and measuring that was what showed the
    historical collisions were 31 distinct runs rather than 31 duplicates.
    """
    import hashlib
    import json as _json

    payload = _json.loads(record.model_dump_json())  # type: ignore[attr-defined]
    base = str(payload.get("iteration_id", ""))
    payload.pop("recorded_at", None)
    payload.pop("iteration_id", None)
    digest = hashlib.sha256(
        _json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:12]
    return record.model_copy(update={"iteration_id": f"{base}-{digest}"})  # type: ignore[attr-defined]


def append_note(
    *,
    event: str,
    detail: str,
    counterevidence: str,
    bottleneck: str,
    baseline: str,
    path: Path | str = DEFAULT_RESEARCH_LOG,
    measurements: dict[str, float] | None = None,
    details: dict[str, object] | None = None,
    incident_id: str | None = None,
    workload: object | None = None,
) -> None:
    """Append a non-compile observation as a canonical ``IterationRecord``.

    For the things a compile record cannot carry: a validation run's result, a measured
    environment fact, a boundary the compiler hit. ``counterevidence``, ``bottleneck`` and
    ``baseline`` are all **required** -- the schema requires the first and SPEC.md §7 rules 1
    and 2 require the others, and a field that can be omitted gets omitted.

    The id is content-addressed by :func:`_with_unique_id`, as the compile record's now is.
    It used to carry a ``uuid4`` suffix, which is unique but not *reproducible*: appending the
    same observation twice -- a script re-run, a retried invocation -- produced two records
    that no consumer could tell were one note. Content-addressing makes a genuine duplicate
    collapse to one id while two different notes still differ, without the append path ever
    reading the log, which is what would risk tripwire 5.
    """
    from nl2vf.contracts import IterationRecord, Subsystem
    from nl2vf.research_log import append_iteration as append_record

    append_record(
        _with_unique_id(
            IterationRecord(
                iteration_id=f"agent3-{event}",
                agent="Agent 3",
                subsystems=[Subsystem.COMPILER, Subsystem.REWARDS],
                event=event,
                workload=workload,  # type: ignore[arg-type]
                bottleneck=bottleneck,
                baseline=baseline,
                delta=detail,
                delta_metrics=dict(measurements or {}),
                counterevidence=counterevidence,
                details={"incident_id": incident_id, **(details or {})},
            )
        ),
        path,
    )


def _layer1_cost_free(plans: Sequence[TaskPlan]) -> bool | None:
    """Whether every emitted task's Layer 1 is a genuinely $0 exact translation.

    Recorded per run rather than assumed, because SPEC.md §5.D's "$0 cost" claim does not
    hold for this project's Detections (PREFLIGHT §9.11) and a cost figure computed on the
    assumption that it does would be wrong.
    """
    if not plans:
        return None
    from nl2vf.rewards.layer1 import cost_free

    return all(cost_free(plan.withheld().layer1_signatures) for plan in plans)


def _counterevidence(outcome: CompileOutcome, bundle: IncidentBundle) -> str:
    if outcome.status is CompileStatus.UNCOMPILABLE:
        return (
            f"{bundle.incident_id} was REFUSED ({outcome.uncompilable_reason.value}): "
            f"{outcome.detail}"
        )
    degraded = ", ".join(record.property_name for record in outcome.degradations) or "none"
    return (
        f"{bundle.incident_id} compiled, but these properties are NOT enforced: {degraded}. "
        f"Compiled from hand-written fixture traces unless the bundle came from "
        f"`nl2vf extract`, so this run says the compiler's machinery works -- not that real "
        f"organic incidents compile. No gate in nl2vf/validation has run on this package "
        f"here; `vf-validate --only-setup/--only-gold/--only-noop` is Gate 1 only."
    )
