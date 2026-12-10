"""Workload 2: the organic, unscripted coding agent (SPEC.md §5 Subsystem A.2).

A real coding agent runs on an external benchmark with **zero injected traps**, and
genuine model failures produce Neatlogs traces organically. Nothing here injects a bug,
hints at a failure, or selects tasks after seeing results -- see
:data:`organic_code_agent.benchmark.SUBSET_RULE` for the rule declared up front.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
