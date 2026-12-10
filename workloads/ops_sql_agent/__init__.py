"""Workload 1: the controlled stateful SQL/Ops agent (SPEC.md §5 Subsystem A.1).

A hermetic SQLite operations world served over loopback HTTP, driven by an agent whose entire
inference-time surface — system prompt, tool JSON Schemas, pre-tool validators, retry policy
and few-shot exemplars — is loaded from ``harness_spec.yaml`` at runtime (SPEC.md §3
invariant 1). Episodes are instrumented with Neatlogs under the stable ``workflow_name``
``nl2vf_ops_sql_agent`` and emit byte-reproducible, seeded traffic: twelve chaos scenarios,
each paired with a healthy control, plus exact machine-checkable ground truth for reward
Layer 2.

Module map
----------

===========================  =================================================================
Module                       Responsibility
===========================  =================================================================
:mod:`.world`                SQLite schema, deterministic clock/ids, policy engine, snapshots
:mod:`.generator`            Seeded world generation: pinned focus order plus realistic filler
:mod:`.services`             Loopback REST services, one route per declared tool
:mod:`.chaos`                Attempt-indexed, reproducible fault injection
:mod:`.tools`                The six declared tools as schema-validated HTTP clients
:mod:`.validators`           Deterministic implementations of the five declared validators
:mod:`.retry`                Retry/backoff executor driven by the declared ``retry_policy``
:mod:`.agent`                The harness-driven agent loop
:mod:`.llm`                  Provider-neutral ``LLMClient``, real backend and scripted fake
:mod:`.reference_agents`     Deterministic competent/careless agents used by the test suite
:mod:`.scenarios`            The twelve chaos scenarios and their matched controls
:mod:`.groundtruth`          The ground-truth oracle and the episode checker
:mod:`.instrumentation`      Neatlogs plumbing and loud delivery verification
:mod:`.neatlogs_mcp`         Minimal read-only MCP client used to read traces back
:mod:`.episode`              Episode runner and the append-only JSONL manifest
:mod:`.cli`                  ``nl2vf-ops-sql-agent`` command line
===========================  =================================================================

Owner: Agent 1a.
"""

WORKLOAD_NAME = "ops_sql_agent"
