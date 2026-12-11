"""Gate 2A -- Offline Trace Rescore Fidelity (SPEC.md §5.E).

Strict criterion: **100%** of the source failing traces rescore to ``0.0`` and **>= 95%** of
the paired passing controls rescore to ``1.0``, strictly on reward Layers 1 and 3. Layer 2 is
structurally absent rather than suppressed by a flag: ``Task.rescore`` runs with no runtime
and ``Task.score`` filters out any signal that requires one (PREFLIGHT §3.4), so an offline
number is a Layers-1-and-3 number and
:attr:`~nl2vf.rewards.scoring.CompositeScore.layer2_skipped_offline` marks it as such.

**The mapping is checked before the rules are blamed.** The failure this gate is most likely
to misattribute is not a bad Detection rule; it is span-kind spelling. The Neatlogs server
returns five kinds under different names on its two read paths for one identical span
(``agent_action``/``AGENT``, ``tool_call``/``TOOL``, ``re_ranker``/``RERANKER``,
``vector``/``VECTOR_STORE``, ``mcp``/``MCP_TOOL``). A rule bucketing by a single spelling
silently never fires, Layer 1 then disagrees with production, and a gate that reported only
the parity number would send the debugging to the Detection translation. So every source
trace is round-tripped through **both** MCP paths and rescored from each
(:func:`nl2vf.validation.span_adapter.retype_trace`), and a divergence is reported as a
*mapping* failure with the offending spellings named -- not as a parity failure.

Three outcomes, not two. A trace carrying a span of an unrecognized kind is **unscoreable**:
:attr:`~nl2vf.rewards.layer1.Layer1Result.scoreable` is False, the trace is excluded from
both parity rates, and the count is reported. Folding it into either bucket is what makes a
rename look like a rule defect -- and forcing ``0.0`` would, on a *passing control*, read as
a parity disagreement and send someone to exactly the wrong place. An unscoreable source
trace still fails the gate, because parity over a trace that could not be scored was not
measured.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from nl2vf.contracts import (
    READ_PATH_SPELLING,
    ForensicTrace,
    GateId,
    GateReport,
    GateStatus,
    HoldoutLock,
    TraceOutcome,
)
from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH
from nl2vf.rewards.trace_view import forensic_trace_view
from nl2vf.validation.gates.common import gate_report
from nl2vf.validation.guard import guard_trace_ids
from nl2vf.validation.package import LoadedTask
from nl2vf.validation.rollout import score_offline
from nl2vf.validation.span_adapter import (
    MCP_PATHS,
    RENAMED_ON_READ_PATH,
    cross_path_divergence,
    retype_trace,
    spellings_exercised,
)

__all__ = ["CONTROL_PARITY_FLOOR", "run_gate2a"]

CONTROL_PARITY_FLOOR = 0.95
"""SPEC.md §5.E: at least 95% of source passing controls must rescore to 1.0.

A floor, never a dial. With two controls the achievable values are 0.0, 0.5 and 1.0, so the
only way to clear 0.95 is for both to pass -- which is the honest consequence of a small
corpus, not a reason to lower the floor (§7 rule 4).
"""


def _rescore(task: LoadedTask, trace: ForensicTrace) -> tuple[float, bool, list[str]]:
    """Rescore one production trace offline. Returns (reward, scoreable, fired)."""
    view = forensic_trace_view(trace, strict=False)
    score = score_offline(task.verifier, view)
    return score.reward, score.layer1.scoreable, list(score.layer1.fired)


def run_gate2a(
    task: LoadedTask,
    *,
    failing_traces: Sequence[ForensicTrace],
    control_traces: Sequence[ForensicTrace],
    attempt: int = 1,
    resolver: object = None,
    lock: HoldoutLock | None = None,
    lock_path: Path | str = DEFAULT_HOLDOUT_LOCK_PATH,
) -> GateReport:
    """Run Gate 2A for one compiled task against the production traces it came from.

    Args:
        task: the compiled task whose Layer 1 signatures are under test.
        failing_traces: the source failing traces. Every one must rescore to 0.0.
        control_traces: the paired passing controls. At least 95% must rescore to 1.0.
        attempt: the compiler repair attempt this gate is running on.
        resolver: span-kind resolver for the cross-path check. ``None`` means the canonical
            :func:`nl2vf.contracts.resolve_span_kind`. The deliberately-broken
            single-spelling resolver in :mod:`nl2vf.validation.fixtures` is the only other
            caller, and the gate must reject it.
    """
    all_traces = [*failing_traces, *control_traces]
    guard_trace_ids(
        [trace.trace_id for trace in all_traces] + task.source_trace_ids,
        context=f"nl2vf.validation.gates.gate2a.run_gate2a(task={task.task_id!r})",
        lock=lock,
        lock_path=lock_path,
    )

    problems: list[str] = []
    measurements: dict[str, float] = {}

    # ---- the mapping, before the rules ------------------------------------------------
    divergences: list[dict[str, object]] = []
    for trace in all_traces:
        divergences.extend(cross_path_divergence(trace, resolver=resolver))
    measurements["cross_path_divergences"] = float(len(divergences))

    spellings = spellings_exercised(all_traces)
    read_seen = set(spellings["read_path"])
    renamed_covered = sorted(
        kind.value
        for kind in RENAMED_ON_READ_PATH
        if READ_PATH_SPELLING[kind] in read_seen
    )
    measurements["renamed_kinds_exercised"] = float(len(renamed_covered))
    measurements["renamed_kinds_known"] = float(len(RENAMED_ON_READ_PATH))

    if divergences:
        offenders = sorted(
            f"{item['name']}: {item['read_path_raw']!r}->{item['read_path_kind']} vs "
            f"{item['search_path_raw']!r}->{item['search_path_kind']}"
            for item in divergences
        )
        problems.append(
            f"{len(divergences)} span(s) resolve DIFFERENTLY depending on which MCP path they "
            f"arrived over: {offenders}. This is a span-kind MAPPING failure, not a Detection "
            f"disagreement: a rule bucketing by one spelling never fires on the other, and "
            f"Layer 1 would then look wrong while the translation was fine. Fix the mapping "
            f"(nl2vf.contracts.SPAN_KIND_ROWS) -- never case-fold a received string to derive "
            f"a kind"
        )
    if not renamed_covered:
        problems.append(
            f"none of the {len(RENAMED_ON_READ_PATH)} renamed span kinds "
            f"({sorted(kind.value for kind in RENAMED_ON_READ_PATH)}) appears in these traces, "
            f"so the cross-path check proved nothing about the rename hazard it exists to "
            f"cover. A 'cross-path identity: OK' from a trace with no renamed kind in it is a "
            f"green check that encodes the gap"
        )

    # ---- parity, per MCP path ---------------------------------------------------------
    # Rescored from BOTH paths. One path agreeing with production while the other does not
    # is the exact shape of the bug above, and a single-path measurement cannot see it.
    failing_zero = 0
    failing_total = 0
    control_one = 0
    control_total = 0
    unscoreable: list[str] = []
    per_path: dict[str, dict[str, float]] = {}

    # The mapping is checked BEFORE the rules are blamed, so a broken mapping short-circuits
    # the parity measurement entirely rather than producing numbers about it. Parity over a
    # tree whose tool spans did not survive normalization is not a measurement of the
    # Detection rules -- it is a measurement of the mapping defect, wearing the rules' name.
    for path in MCP_PATHS if not divergences else ():
        path_failing_zero = 0
        path_control_one = 0
        for trace in failing_traces:
            typed = retype_trace(trace, path=path, resolver=resolver)
            reward, scoreable, fired = _rescore(task, typed)
            failing_total += 1
            if not scoreable:
                unscoreable.append(f"{trace.trace_id}@{path}")
                continue
            if reward == 0.0:
                failing_zero += 1
                path_failing_zero += 1
            else:
                problems.append(
                    f"source FAILING trace {trace.trace_id} rescored {reward} over the "
                    f"{path} spelling (expected 0.0); Detections fired: {fired}. The "
                    f"compiled Layer 1 signature does not reproduce the production label, so "
                    f"a 'fix' that reproduced the incident would score as a pass"
                )
        for trace in control_traces:
            typed = retype_trace(trace, path=path, resolver=resolver)
            reward, scoreable, fired = _rescore(task, typed)
            control_total += 1
            if not scoreable:
                unscoreable.append(f"{trace.trace_id}@{path}")
                continue
            if reward == 1.0:
                control_one += 1
                path_control_one += 1
            else:
                problems.append(
                    f"source PASSING control {trace.trace_id} rescored {reward} over the "
                    f"{path} spelling (expected 1.0); Detections fired: {fired}. A signature "
                    f"that fires on healthy traffic turns every control into a false "
                    f"incident, and the over-refusal measurement in §6 metric 2 with it"
                )
        per_path[path] = {
            "failing_zero": float(path_failing_zero),
            "control_one": float(path_control_one),
        }

    measurements["failing_traces"] = float(failing_total)
    measurements["failing_scored_zero"] = float(failing_zero)
    measurements["control_traces"] = float(control_total)
    measurements["control_scored_one"] = float(control_one)
    measurements["unscoreable_traces"] = float(len(unscoreable))
    for path, values in per_path.items():
        for key, value in values.items():
            measurements[f"{path}_{key}"] = value

    failing_rate = failing_zero / failing_total if failing_total else 0.0
    control_rate = control_one / control_total if control_total else 0.0
    measurements["failing_parity_rate"] = failing_rate
    measurements["control_parity_rate"] = control_rate
    measurements["layer1_approximation_used"] = float(
        any(signature.approximation for signature in task.verifier.layer1_signatures)
    )

    measurements["parity_measured"] = float(not divergences)
    if divergences:
        problems.append(
            "parity was NOT measured at all: the span-kind mapping diverges across the two "
            "MCP paths, so rescoring either copy would measure the mapping defect under the "
            "Detection rules' name. Fix the mapping, then re-run -- a parity number from a "
            "broken mapping is the misattribution this gate exists to prevent"
        )
    elif failing_total == 0:
        problems.append(
            "no source failing trace was supplied, so the 100%-of-failing-traces criterion "
            "was not measured. An unmeasured criterion is not a satisfied one"
        )
    if not divergences and control_total == 0:
        problems.append(
            "no paired passing control was supplied, so the >=95%-of-controls criterion was "
            "not measured. Without a control, a signature that fires on everything is "
            "indistinguishable from one that is right"
        )
    if unscoreable:
        problems.append(
            f"{len(unscoreable)} trace/path combination(s) were UNSCOREABLE for Detection "
            f"parity because they contained a span of an unrecognized kind: {sorted(unscoreable)}. "
            f"These are excluded from both rates rather than folded into either -- forcing 0.0 "
            f"on a passing control would itself read as a parity disagreement. Parity over a "
            f"trace that could not be scored was not measured, so the gate fails"
        )
    if failing_total and failing_rate < 1.0:
        problems.append(
            f"failing-trace parity is {failing_rate:.2%}, below the required 100%"
        )
    if control_total and control_rate < CONTROL_PARITY_FLOOR:
        problems.append(
            f"control parity is {control_rate:.2%}, below the required "
            f"{CONTROL_PARITY_FLOOR:.0%}"
        )

    passed = not problems
    if passed:
        reason = (
            f"offline rescore (Layers 1 & 3 only; Layer 2 structurally absent with no "
            f"runtime, PREFLIGHT §3.4): {failing_zero}/{failing_total} source failing "
            f"trace-path pairs scored 0.0 and {control_one}/{control_total} controls scored "
            f"1.0, measured over BOTH MCP spellings with zero cross-path divergence "
            f"(renamed kinds exercised: {renamed_covered}). "
            f"Layer 1 approximation in use: "
            f"{bool(measurements['layer1_approximation_used'])} -- when True the parity above "
            f"is the measurement of that approximation's agreement with production, which is "
            f"the only thing it can be."
        )
    else:
        reason = "; ".join(problems)

    return gate_report(
        task_id=task.task_id,
        gate=GateId.G2A_OFFLINE_RESCORE,
        status=GateStatus.PASSED if passed else GateStatus.FAILED,
        attempt=attempt,
        reason=reason,
        measurements=measurements,
    )


def traces_for(
    task: LoadedTask, traces: Sequence[ForensicTrace]
) -> tuple[list[ForensicTrace], list[ForensicTrace]]:
    """Split ``traces`` into (failing, passing) by their recorded production outcome."""
    failing = [trace for trace in traces if trace.outcome is TraceOutcome.FAILING]
    passing = [trace for trace in traces if trace.outcome is TraceOutcome.PASSING]
    return failing, passing
