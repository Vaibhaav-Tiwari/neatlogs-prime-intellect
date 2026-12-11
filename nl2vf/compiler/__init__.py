"""[Agent 3] 4-tier hermetic ``vf.Toolset`` synthesizer and package emitter (SPEC.md §5.C).

The public surface is deliberately one function plus the models it speaks:

    from nl2vf.compiler import compile_incident
    outcome = compile_incident(bundle, attempt=1, prior_gate_reports=reports)

That is the repair interface SPEC.md §5.E's gauntlet drives (``max_attempts = 3``). It
returns a :class:`~nl2vf.compiler.plan.CompileOutcome` carrying either an emitted package or
an ``uncompilable`` classification with a written reason.

The four tiers, and where each one lives:

* **Tier 1 — exact fault & latency replay** — :mod:`nl2vf.compiler.faults`. Scripts built
  from the errors a failing trace actually recorded; HTTP 429 on attempt 1, success on
  attempt 2, so the recovery production never made is reachable.
* **Tier 2 — synthesized stateful world** — :mod:`nl2vf.compiler.world`. A real SQLite
  database plus a file workspace, seeded from the failing trace **and** its paired passing
  controls, so an off-trajectory query runs real SQL instead of missing a recorded lookup.
* **Tier 3 — strict schema & boundary guard** — :mod:`nl2vf.compiler.schema_guard`.
  Validation against the verbatim ``harness_spec.yaml`` schema, answering with typed
  service-shaped errors and refusing at compile time any schema keyword it cannot enforce.
* **Tier 4 — network & multi-turn isolation** — enforced by the runtime where one can enforce
  it, and **by construction** always: no module on the tool path imports an HTTP client,
  resolves DNS, reads a credential or reads the wall clock. Where the runtime cannot enforce
  it, that is recorded as a :class:`~nl2vf.compiler.plan.DegradationRecord` rather than
  claimed.

:mod:`nl2vf.compiler.runtime_support` is the ``verifiers`` v1 interpreter the emitted packages
import; it is the only module here that imports ``verifiers``, so everything else is testable
offline without it.
"""

from nl2vf.compiler.pipeline import (
    REPAIRS,
    append_iteration,
    append_note,
    compile_incident,
    degradations_for,
    gate_report_measurements,
    gate_report_reason,
    taxonomy_entry,
)
from nl2vf.compiler.plan import (
    CompileOutcome,
    CompileStatus,
    DegradationRecord,
    GradingProfile,
    PackagePlan,
    TaskPlan,
    UncompilableReason,
    VerifierBundle,
    VerifierPlan,
)
from nl2vf.compiler.synthesize import IncidentRecipe, SynthesisError, synthesize_tasks

__all__ = [
    "REPAIRS",
    "CompileOutcome",
    "CompileStatus",
    "DegradationRecord",
    "GradingProfile",
    "IncidentRecipe",
    "PackagePlan",
    "SynthesisError",
    "TaskPlan",
    "UncompilableReason",
    "VerifierBundle",
    "VerifierPlan",
    "append_iteration",
    "append_note",
    "compile_incident",
    "degradations_for",
    "gate_report_measurements",
    "gate_report_reason",
    "synthesize_tasks",
    "taxonomy_entry",
]
