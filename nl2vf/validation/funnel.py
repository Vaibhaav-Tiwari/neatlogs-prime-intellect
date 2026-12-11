"""The Gate Survival Funnel -- §6 chart 3's data, and an honest accounting of refusals.

SPEC.md §6 metric 3 asks for the "exact count of drafts failing each gate **before repair**
vs. **after repair** vs. **genuinely uncompilable**". Three numbers per gate, and the three
are not redundant: a gate with a high before-repair count and a zero after-repair count is
doing its job *and* the compiler is answering it; a gate with equal counts is a gate whose
failures nothing can fix, which is a finding about the repair catalogue rather than about the
tasks.

Two accounting rules, both of which exist because the easy version of this chart lies.

**An errored gate is never a pass.** :attr:`~nl2vf.contracts.GateStatus.ERRORED` gets its own
column. Folding it into "passed" is how a broken gauntlet reads as a clean taskset; folding
it into "failed" blames the task for a defect in the harness.

**A refusal is a result, and it is counted.** A task classified into
``research_log/uncompilable_taxonomy.md`` is a successful outcome of this subsystem
(SPEC.md §7 rule 4), not a gap in it. The funnel reports those counts alongside the passes
rather than quietly shrinking its own denominator -- a short taxonomy is a worse result than
an honest one.

Gate 6's saturated bucket is tracked separately from the uncompilable list even though §9.25
routes it there, because the same scenario is simultaneously (a) excluded from the Incident
Fix Rate denominator and (b) retained as a chaos-resilience regression check. One list cannot
express both, and collapsing them loses the second -- which is the half that catches an
optimizer that fixed seven incidents while breaking something the baseline already handled.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from nl2vf.contracts import SCHEMA_VERSION, GateId, GateReport, GateStatus

__all__ = [
    "FunnelReport",
    "GateFunnelRow",
    "UncompilableEntry",
    "build_funnel",
    "render_funnel_markdown",
]


class GateFunnelRow(BaseModel):
    """One gate's survival counts across the whole run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate: GateId
    tasks_attempted: int = Field(ge=0)
    failed_before_repair: int = Field(
        ge=0, description="Tasks this gate failed on attempt 1, before any compiler repair."
    )
    failed_after_repair: int = Field(
        ge=0,
        description=(
            "Tasks this gate still failed on their FINAL attempt. The number that matters: "
            "a before-repair failure the compiler fixed is the system working."
        ),
    )
    passed_final: int = Field(ge=0, description="Tasks this gate passed on their final attempt.")
    errored: int = Field(
        ge=0, description="Tasks where the gate could not run. Never counted as a pass."
    )
    skipped: int = Field(ge=0, description="Tasks where the gate was not selected to run.")

    @property
    def repaired(self) -> int:
        """Tasks that failed this gate before repair and passed it after.

        Can be negative only if the accounting is wrong, which is why it is derived here
        rather than stored: a stored field can disagree with the counts it summarizes.
        """
        return self.failed_before_repair - self.failed_after_repair


class UncompilableEntry(BaseModel):
    """One task or incident that did not survive, with the reason written down."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    subject: str = Field(min_length=1, description="Task id or incident id.")
    gate: GateId | None = Field(
        default=None, description="The gate that defeated it; None for a pre-gate refusal."
    )
    attempts_spent: int = Field(ge=1, le=3)
    reason: str = Field(min_length=1)


class FunnelReport(BaseModel):
    """The whole run's funnel, ready for §6 chart 3."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = SCHEMA_VERSION
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    packages: list[str] = Field(default_factory=list)
    tasks_total: int = Field(ge=0)
    tasks_passing_all_selected_gates: int = Field(ge=0)
    tasks_passing_all_blocking_gates: int = Field(
        default=0,
        ge=0,
        description=(
            "Tasks that passed every selected gate among 1-5. Reported ALONGSIDE "
            "`tasks_passing_all_selected_gates` rather than instead of it, because the two "
            "answer different questions and one number cannot. Gates 1-5 are what SPEC.md "
            "§5.E routes to the uncompilable taxonomy; Gate 6 is a reporting gate that is "
            "legitimately SKIPPED when a task is not in the measured corpus, and a SKIPPED "
            "gate must not be counted as passed -- so the all-gates figure reads 0 for a "
            "taskset that cleared every gate that could be measured."
        ),
    )
    tasks_uncompilable: int = Field(ge=0)
    rows: list[GateFunnelRow] = Field(default_factory=list)
    uncompilable: list[UncompilableEntry] = Field(default_factory=list)
    saturated_bucket: list[str] = Field(
        default_factory=list,
        description=(
            "Gate 6's saturated scenarios (§9.25 rule 2). Excluded from the Incident Fix Rate "
            "denominator AND retained as chaos-resilience regression checks -- both, which is "
            "why this is not merged into `uncompilable`."
        ),
    )
    chaos_resilience_regression_checks: list[str] = Field(
        default_factory=list,
        description="Scenarios the baseline passes, which an optimizer must not break.",
    )
    regression_checks_structurally_absent: bool = Field(
        default=False,
        description=(
            "True when the regression-check class is empty because nothing CAN qualify, as "
            "opposed to nothing having been measured yet. Pre-screening a corpus for "
            "'the baseline fails' removes, by construction, every scenario the baseline "
            "passes -- which IS §9.25 rule 3's chaos-resilience set. An empty list conflates "
            "that with 'not measured', and only one of the two is a problem."
        ),
    )
    denominator_policy: str = Field(
        default="undecided",
        description=(
            "Which unstable-band policy produced any Incident Fix Rate denominator in this "
            "report. Recorded because a denominator without its policy is irreproducible."
        ),
    )
    incident_fix_rate_denominator: int | None = Field(
        default=None,
        description="None under the refuse-to-decide default; the choice is the human's.",
    )
    notes: list[str] = Field(default_factory=list)

    def row(self, gate: GateId) -> GateFunnelRow:
        for candidate in self.rows:
            if candidate.gate is gate:
                return candidate
        raise KeyError(f"no funnel row for gate {gate.value!r}")


def _final_attempt_reports(reports: Sequence[GateReport]) -> dict[tuple[str, GateId], GateReport]:
    """The last report per (task, gate), which is the one that decides the outcome."""
    latest: dict[tuple[str, GateId], GateReport] = {}
    for report in reports:
        key = (report.task_id, report.gate)
        current = latest.get(key)
        if current is None or report.attempt >= current.attempt:
            latest[key] = report
    return latest


def build_funnel(
    reports: Iterable[GateReport],
    *,
    packages: Sequence[str] = (),
    selected_gates: Sequence[GateId] | None = None,
    uncompilable: Sequence[UncompilableEntry] = (),
    saturated_bucket: Sequence[str] = (),
    regression_checks: Sequence[str] = (),
    denominator_policy: str = "undecided",
    incident_fix_rate_denominator: int | None = None,
    regression_checks_structurally_absent: bool = False,
    notes: Sequence[str] = (),
) -> FunnelReport:
    """Aggregate every :class:`~nl2vf.contracts.GateReport` from a run into the funnel.

    ``selected_gates`` defaults to all six. A gate that was not selected is reported as
    ``skipped`` for every task rather than omitted: a missing row and a row of zeroes read
    identically in a chart, and only one of them means "this gate never ran".
    """
    reports = list(reports)
    gates = tuple(selected_gates) if selected_gates is not None else tuple(GateId)
    task_ids = sorted({report.task_id for report in reports})
    final = _final_attempt_reports(reports)

    rows: list[GateFunnelRow] = []
    for gate in GateId:
        if gate not in gates:
            rows.append(
                GateFunnelRow(
                    gate=gate,
                    tasks_attempted=0,
                    failed_before_repair=0,
                    failed_after_repair=0,
                    passed_final=0,
                    errored=0,
                    skipped=len(task_ids),
                )
            )
            continue
        first = [
            report
            for report in reports
            if report.gate is gate and report.attempt == 1
        ]
        finals = [
            report for (task_id, candidate), report in final.items() if candidate is gate
        ]
        rows.append(
            GateFunnelRow(
                gate=gate,
                tasks_attempted=len({report.task_id for report in reports if report.gate is gate}),
                failed_before_repair=sum(
                    1 for report in first if report.status is GateStatus.FAILED
                ),
                failed_after_repair=sum(
                    1 for report in finals if report.status is GateStatus.FAILED
                ),
                passed_final=sum(1 for report in finals if report.status is GateStatus.PASSED),
                errored=sum(1 for report in finals if report.status is GateStatus.ERRORED),
                skipped=sum(1 for report in finals if report.status is GateStatus.SKIPPED),
            )
        )

    blocking = {
        GateId.G1_STRUCTURAL_PARITY,
        GateId.G2A_OFFLINE_RESCORE,
        GateId.G2B_SANDBOX_REPLAY,
        GateId.G3_ADVERSARY_FUZZER,
        GateId.G4_OFF_TRAJECTORY,
        GateId.G5_DETERMINISM_CALIBRATION,
    }
    survivors = 0
    blocking_survivors = 0
    for task_id in task_ids:
        verdicts = [
            final[(task_id, gate)]
            for gate in gates
            if (task_id, gate) in final
        ]
        if verdicts and all(report.status is GateStatus.PASSED for report in verdicts):
            survivors += 1
        blocking_verdicts = [
            report for report in verdicts if report.gate in blocking
        ]
        if blocking_verdicts and all(
            report.status is GateStatus.PASSED for report in blocking_verdicts
        ):
            blocking_survivors += 1

    return FunnelReport(
        packages=list(packages),
        tasks_total=len(task_ids),
        tasks_passing_all_selected_gates=survivors,
        tasks_passing_all_blocking_gates=blocking_survivors,
        tasks_uncompilable=len(uncompilable),
        rows=rows,
        uncompilable=list(uncompilable),
        saturated_bucket=list(saturated_bucket),
        chaos_resilience_regression_checks=list(regression_checks),
        regression_checks_structurally_absent=regression_checks_structurally_absent,
        denominator_policy=denominator_policy,
        incident_fix_rate_denominator=incident_fix_rate_denominator,
        notes=list(notes),
    )


_GATE_TITLES: dict[GateId, str] = {
    GateId.G1_STRUCTURAL_PARITY: "Structural & Gold/No-Op Parity",
    GateId.G2A_OFFLINE_RESCORE: "Offline Trace Rescore Fidelity",
    GateId.G2B_SANDBOX_REPLAY: "Sandbox Replay Fidelity",
    GateId.G3_ADVERSARY_FUZZER: "5-Adversary Verifier Fuzzer",
    GateId.G4_OFF_TRAJECTORY: "Off-Trajectory Perturbation",
    GateId.G5_DETERMINISM_CALIBRATION: "Determinism & Judge Calibration",
    GateId.G6_SIGNAL_BAND: "Optimization Signal Band",
}


def _denominator_text(report: FunnelReport) -> str:
    """The denominator, or the words that must appear instead of a number.

    "NOT DECIDED" rather than a blank or a zero: a blank reads as an omission and a zero
    reads as a measurement, and this is neither -- it is a choice nobody has made yet.
    """
    value = report.incident_fix_rate_denominator
    return "NOT DECIDED" if value is None else str(value)


def render_funnel_markdown(report: FunnelReport) -> str:
    """Render the funnel as the markdown table §6 chart 3 is drawn from."""
    lines = [
        "# Compiler Gate Survival Funnel",
        "",
        f"Generated {report.generated_at.isoformat()} from {len(report.packages)} package(s): "
        f"{', '.join(report.packages) or '(none)'}.",
        "",
        f"- Tasks validated: **{report.tasks_total}**",
        f"- Tasks passing every **blocking** gate (1-5): "
        f"**{report.tasks_passing_all_blocking_gates}**",
        f"- Tasks passing every selected gate including 6: "
        f"**{report.tasks_passing_all_selected_gates}**",
        f"- Genuinely uncompilable after repair: **{report.tasks_uncompilable}**",
        "",
        "The two pass counts differ when Gate 6 is SKIPPED, which it legitimately is for a "
        "task that is not in the measured k>=5 corpus. A skipped gate is not a passed gate, "
        "so the all-gates figure is the conservative one and the blocking figure is the one "
        "SPEC.md §5.E's uncompilable routing is about.",
        "",
        "| Gate | Mechanism | Attempted | Failed before repair | Failed after repair "
        "| Repaired | Passed | Errored | Skipped |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for row in report.rows:
        lines.append(
            f"| **{row.gate.value}** | {_GATE_TITLES[row.gate]} | {row.tasks_attempted} "
            f"| {row.failed_before_repair} | {row.failed_after_repair} | {row.repaired} "
            f"| {row.passed_final} | {row.errored} | {row.skipped} |"
        )

    lines += [
        "",
        "`Errored` is its own column and is never counted as a pass: folding it into passes "
        "is how a broken gauntlet reads as a clean taskset, and folding it into failures "
        "blames the task for a defect in the harness.",
        "",
        "## Incident Fix Rate denominator",
        "",
        f"- Policy in force: **{report.denominator_policy}**",
        f"- Denominator: **{_denominator_text(report)}**",
        "",
    ]
    if report.incident_fix_rate_denominator is None:
        lines.append(
            "The default refuses to decide. Whether unstable discriminators belong in the "
            "denominator is a methodology decision reserved for the human (SPEC.md §9.25); "
            "the band is reported with its per-seed pass counts so the choice can be made on "
            "the evidence, and whichever choice is made is recorded alongside every number "
            "it produces."
        )
        lines.append("")

    if report.saturated_bucket:
        lines += [
            "## Gate 6 saturated bucket (§9.25)",
            "",
            "Excluded from the Incident Fix Rate denominator **and** retained as "
            "chaos-resilience regression checks. Both, which is why this is not merged into "
            "the uncompilable list: the baseline passes these, so an optimizer that breaks "
            "one has regressed, and tracking them separately is what makes that trade "
            "visible.",
            "",
        ]
        lines += [f"- `{name}`" for name in report.saturated_bucket]
        lines.append("")

    if report.chaos_resilience_regression_checks:
        lines += [
            "## Chaos-resilience regression checks",
            "",
        ]
        lines += [f"- `{name}`" for name in report.chaos_resilience_regression_checks]
        lines.append("")
    elif report.regression_checks_structurally_absent:
        lines += [
            "## Chaos-resilience regression checks: **STRUCTURALLY ABSENT**",
            "",
            "Not 'none measured yet' -- **none can qualify**. §9.25 rule 3 keeps saturated "
            "scenarios as the control that catches an optimizer which fixes several "
            "incidents while breaking one the baseline already handled. A corpus "
            "pre-screened for 'the baseline fails' removes every scenario the baseline "
            "passes, which is exactly that set, so the control class does not exist rather "
            "than being unpopulated.",
            "",
            "This is reported rather than printed as an empty list because the two facts call "
            "for different responses: 'not measured' is fixed by measuring, and "
            "'cannot exist' is fixed only by deliberately retaining scenarios the baseline "
            "passes.",
            "",
        ]

    if report.uncompilable:
        lines += [
            "## Genuinely uncompilable",
            "",
            "A refusal is a result (SPEC.md §7 rule 4), counted here rather than quietly "
            "removed from the denominator. Never softened into a pass.",
            "",
            "| Subject | Gate | Attempts | Reason |",
            "| :-- | :-- | --: | :-- |",
        ]
        for entry in report.uncompilable:
            reason = entry.reason.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{entry.subject}` | {entry.gate.value if entry.gate else 'compile (pre-gate)'} "
                f"| {entry.attempts_spent} | {reason} |"
            )
        lines.append("")

    if report.notes:
        lines += ["## Notes", ""]
        lines += [f"- {note}" for note in report.notes]
        lines.append("")

    return "\n".join(lines)
