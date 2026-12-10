# `nl2vf` — Neatlogs → Verifiers Compiler & Zero-GPU Agent Optimization Loop

`nl2vf` compiles clustered **production incidents** captured in [Neatlogs](https://neatlogs.com)
(traces, spans, Detections, Incidents, immutable Datasets) into hermetic, anti-cheat
[Prime Intellect `verifiers` v1](https://github.com/PrimeIntellect-ai/verifiers) tasksets,
then optimizes agents against those compiled verifiers **without training any weights**
(GEPA prompt evolution, full harness co-evolution, and production-observable test-time reranking).

The research question: on *unseen held-out* production failures, does optimizing against an
automatically compiled verifier beat handing a coding agent the raw Neatlogs incident brief —
while not regressing healthy traffic?

See [`SPEC.md`](./SPEC.md) for the full engineering specification, the seven non-negotiable
architectural invariants, and per-subsystem ownership.

```bash
uv sync
uv run nl2vf --help
```
