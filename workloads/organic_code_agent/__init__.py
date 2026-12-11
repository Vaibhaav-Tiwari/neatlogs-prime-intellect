"""Workload 2: the organic, unscripted coding agent (SPEC.md §5 Subsystem A.2).

A real coding agent runs on an external benchmark with **zero injected traps**, and
genuine model failures produce Neatlogs traces organically. Nothing here injects a bug,
hints at a failure, or selects tasks after seeing results -- see
:data:`organic_code_agent.benchmark.SUBSET_RULE` for the rule declared up front.

**Results**, over all 34 declared tasks of the Aider polyglot Python track with Claude
Code on ``claude-haiku-4-5-20251001``:

===============================  ======  ===============  =========
Protocol                          Valid  Passed / failed  Pass rate
===============================  ======  ===============  =========
Tests withheld, 1 attempt            34           5 / 29      14.7%
Tests withheld, 2 (upstream)         28           21 / 7      75.0%
===============================  ======  ===============  =========

**29 organic failures, 7 of which survive both protocols** -- those 7 are the compilation
input for Subsystem C.

.. warning::

   The merge commit for this workload, ``c606fe7``, is titled "100% pass rate -- zero
   organic failures". **That is wrong.** It was this PR's original title, from when the
   harness still handed the agent the grading suite; the squash kept it while the work
   beneath was corrected twice. The 100% was a *protocol artefact*: upstream withholds the
   tests (``aider/benchmark/benchmark.py:744``) and this harness did not. Published history
   was not rewritten over a commit message, so the correction lives here and in README.md.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
