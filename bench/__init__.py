"""[Agent 6] Experimental validation matrix, Neatlogs Experiments bridge, charts (SPEC.md §6).

Four modules, in the order the data flows through them:

* :mod:`bench.taxonomy` -- which holdout scenarios are eligible for which metric. Owns the
  SPEC.md §9.25 denominator rule and the unstable-discriminator band.
* :mod:`bench.worker_server` -- the variant runner. Every arm is defined by its
  ``harness_spec.yaml`` snapshot (invariant 1), never by code that reimplements it.
* :mod:`bench.run_matrix` -- the ``k = 5`` repeated-trial holdout evaluator.
* :mod:`bench.plots` -- the three publication charts.

Plus :mod:`bench.oracle`, which computes the dashed oracle ``pass@N`` ceiling and -- more
importantly -- refuses inputs in which Variant B4's selector has been conflated with it.

Nothing here imports matplotlib at module scope, so ``nl2vf report --help`` works in an
environment with no plotting stack installed.
"""

from __future__ import annotations

__all__ = ["BENCH_SUBSYSTEM_OWNER"]

BENCH_SUBSYSTEM_OWNER = "Agent 6"
