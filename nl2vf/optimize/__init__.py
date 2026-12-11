"""[Agent 5] Zero-GPU optimizers B1/B2/B3/B4 and the RL-readiness export (SPEC.md §5.F).

All four arms run on cheap API inference or on nothing at all -- no GPU, no container. The
module map, and the three invariants that shape it:

===============================  ==============================================================
Module                           Responsibility
===============================  ==============================================================
:mod:`.admission`                **Invariant 2**, made structural: no optimizer can obtain
                                 task inputs the holdout firewall has not seen.
:mod:`.writeback`                **Invariant 1**, verified: a mutation is written, re-read and
                                 asserted field by field.
:mod:`.surfaces`                 Does a mutation *reach* the evaluated harness?
:mod:`.sensitivity`              Can the evaluated *agent* act on it? (Not the same question.)
:mod:`.parity`                   The two renderings of the artifact, and every declared
                                 difference between them.
:mod:`.backends`                 Workload 1's real agent loop, and ``vf-run`` on subprocess.
:mod:`.metrics`, :mod:`.pareto`  Incident Fix Rate, Control Retention, and the acceptance rule.
:mod:`.brief`, :mod:`.b1`        Variant B1: the manual incident-brief baseline.
:mod:`.b2`                       Variant B2: prompt-only evolution via the external ``gepa``.
:mod:`.b3`                       Variant B3: co-evolution over all five surfaces.
:mod:`.b4`                       Variant B4: **invariant 3** -- production-observable test-time
                                 scaling, and the oracle ceiling it must never be.
:mod:`.export_rl`                ``nl2vf export-rl``.
:mod:`.budget`                   The spend ceiling, enforced before each billable call.
:mod:`.llm`                      The optimizer-side model surface, with an offline fake.
===============================  ==============================================================

Importing this package pulls in neither ``verifiers``, the ``anthropic`` SDK, nor the
workloads: every heavy import is inside a function body, so ``nl2vf --help`` stays fast and
the offline test suite needs no optional extra.

Two things this package deliberately refuses to do, because both would produce a plausible
number and no error:

* **Run an arm whose only mutation surface cannot change an outcome.** Reachability and
  sensitivity are different questions, and on a deterministic reference agent the prompt-shaped
  surfaces are reachable and inert -- so a prompt-only arm there has a ceiling of zero by
  construction. :mod:`.sensitivity` refuses it rather than reporting a measured zero.
* **Let Variant B4's selector see the graded verdict.** Its input is a type with no reward and
  no pass flag, its judge prompt is scanned against the real oracle before it is sent, and the
  only function that reads ``passed`` is the one that computes the dashed oracle ceiling.
"""

from __future__ import annotations

from nl2vf.optimize.admission import AdmittedInputs, OptimizationTask, admit
from nl2vf.optimize.budget import Budget, BudgetExceeded
from nl2vf.optimize.ids import B2_GEPA, optimizer_slug, variant_for_optimizer
from nl2vf.optimize.metrics import CandidateScore, score_candidate, variant_result
from nl2vf.optimize.pareto import AcceptanceRule, ParetoFrontier
from nl2vf.optimize.sensitivity import SensitivityReport, probe_sensitivity
from nl2vf.optimize.surfaces import B2_SURFACES, B3_SURFACES, Surface, probe_reachability
from nl2vf.optimize.writeback import SurfaceMutation, write_back

__all__ = [
    "AcceptanceRule",
    "AdmittedInputs",
    "B2_GEPA",
    "B2_SURFACES",
    "B3_SURFACES",
    "Budget",
    "BudgetExceeded",
    "CandidateScore",
    "OptimizationTask",
    "ParetoFrontier",
    "SensitivityReport",
    "Surface",
    "SurfaceMutation",
    "admit",
    "optimizer_slug",
    "probe_reachability",
    "probe_sensitivity",
    "score_candidate",
    "variant_for_optimizer",
    "variant_result",
    "write_back",
]
