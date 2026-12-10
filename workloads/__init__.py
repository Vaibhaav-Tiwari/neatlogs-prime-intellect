"""Instrumented production workloads (SPEC.md §5 Subsystem A).

Two structurally distinct workloads feed the pipeline real Neatlogs traces:

* :mod:`workloads.ops_sql_agent` — Workload 1, a controlled stateful SQL/ops agent with
  seeded, reproducible production chaos and exact post-episode ground truth.
* ``workloads.organic_code_agent`` — Workload 2, an unscripted coding agent on an external
  benchmark with zero injected traps.
"""
