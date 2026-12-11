"""The six gates (SPEC.md §5 Subsystem E), one module each.

Every gate is a function of the shape::

    run(task, *, attempt, ...) -> GateReport

and every gate obeys the same three rules:

1. **It must be able to fail.** Each gate ships at least one deliberately-broken fixture
   task in :mod:`nl2vf.validation.fixtures` that it is required to reject, and
   ``tests/test_gate*.py`` asserts the rejection. A gate nobody has watched fail is not yet
   known to be a gate, so the red observation is recorded in the PR alongside the green one.
2. **It never softens.** SPEC.md §7 rule 4 is unconditional: no threshold, adversary or
   criterion is relaxed to make a task pass. A gate that cannot be satisfied returns
   ``FAILED``, the repair loop asks the compiler for a fix, and a task that still fails is
   classified into ``research_log/uncompilable_taxonomy.md``.
3. **It says what its pass does not establish.** ``GateReport.reason`` carries the
   qualification, not a footnote somewhere else: Gate 1 is blind to world-sufficiency,
   Gate 2B ran without isolated grading, Gate 5's judge calibration had no judge to
   calibrate. A pass that reads stronger than it is, is worse than a fail.
"""

from __future__ import annotations

from nl2vf.validation.gates.gate1 import run_gate1
from nl2vf.validation.gates.gate2a import run_gate2a
from nl2vf.validation.gates.gate2b import run_gate2b
from nl2vf.validation.gates.gate3 import run_gate3
from nl2vf.validation.gates.gate4 import run_gate4
from nl2vf.validation.gates.gate5 import run_gate5
from nl2vf.validation.gates.gate6 import run_gate6

__all__ = [
    "run_gate1",
    "run_gate2a",
    "run_gate2b",
    "run_gate3",
    "run_gate4",
    "run_gate5",
    "run_gate6",
]
