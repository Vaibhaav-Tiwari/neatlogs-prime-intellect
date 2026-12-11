# Subsystem B — Neatlogs ingestion, forensic span graph, control mining, holdout split

Owner: Agent 2. Spec: `SPEC.md` §5 Subsystem B, §3 invariant 2, §9.7–§9.9, §9.18.

```bash
uv run nl2vf extract --workload ops_sql_agent --out artifacts/incidents
```

Reads Neatlogs over MCP only. **Never** reads `workloads/` — those episode manifests are a
test oracle, not an input.

## For Agent 3 (reward Layer 1): the span-kind mapping lives here

```python
from nl2vf.extract.span_kinds import resolve_span_kind, SPAN_KIND_ROWS
```

`nl2vf/extract/span_kinds.py` is the single bidirectional span-kind table. Import it rather
than reimplementing the mapping — a second copy that disagrees is a silent Detection-parity
bug that surfaces at Gate 2A as "our Detection rules are wrong".

Neatlogs spells the same kind three ways, and the MCP read path **renames five of them**
server-side:

| SDK / `search_traces` | `get_trace_context` |
| :-- | :-- |
| `AGENT` | `agent_action` |
| `TOOL` | `tool_call` |
| `RERANKER` | `re_ranker` |
| `VECTOR_STORE` | `vector` |
| `MCP_TOOL` | `mcp` |

So normalization is a **lookup table, never a case fold**: `"tool_call".upper()` is
`TOOL_CALL`, which is not `TOOL`. Measured live on 2026-12-10 — trace
`1dadce094f8fd901829757aff3cdd5bb`, one span per kind, read through both paths and matched
span-id to span-id. The capture is committed at `tests/fixtures/mcp/span_kind_cross_path.json`
and replayed by `tests/test_extract_span_kinds.py`.

**Authoring vs normalized.** `@neatlogs.span(kind=...)` accepts 12 values and rejects `LLM`,
`TASK` and `LOG`. This module normalizes 15, because the server emits `llm` (from
`neatlogs.wrap`) and `log` (from `neatlogs.log()`) regardless. `contracts.SpanKind` is the
*normalized* enum, so `LLM` belongs in it — removing it would make 241 of the live corpus's
1170 spans unrepresentable.

### Known contract gap

`contracts.SpanKind` has 6 members; 9 of the 15 receivable kinds have no exact member, and
`CHAIN` + `LOG` alone are **594 of 1170 live spans (50.8%)**. Those spans carry a declared
projection in `SpanNode.kind`, flagged per span with
`attributes["nl2vf.span_kind_exact"] = False`, and the measured kind verbatim in
`attributes["nl2vf.span_kind"]`. No span is ever dropped. `test_extract_span_kinds.py` pins
the gap so it fails loudly when `SpanKind` is widened.

> **Neatlogs Public API auth.** This session is the project's Neatlogs gateway. The prepared
> (not started) device-flow login, its exact scopes, where the credential is stored and whether
> it survives a pause are in **[NEATLOGS_AUTH.md](NEATLOGS_AUTH.md)**. Invariant 6 is enforced
> in code by **[api_guard.py](api_guard.py)**: `PATCH /detections/{id}/status` and
> `POST /detection-authoring/{id}/commit` are refused outright, and mutations are allowlisted so
> any new write surface fails closed.

> **Incident push (additive, not a dependency).** `POST /incidents/external` would let `nl2vf`
> act as the external `incident_loop` and restore SPEC §5.B's `triage_list` entry point. Scoped
> in **[INCIDENT_PUSH.md](INCIDENT_PUSH.md)**, including the credential matrix for the
> consolidated Public API ask (it needs **two** credential types, not one). The pipeline already
> consumes pushed-incident-shaped cards unchanged — two tests prove it — but the path is
> explicitly **not** a dependency: the scenario-cluster path stays load-bearing.

> **The Detection gap.** No Neatlogs Detection discriminates agent failure on either of our
> workflows, which is why labels fall back to the scenario arm. The full investigation — what
> can author a Detection, what the human must confirm, that Detections **do** evaluate
> retroactively over existing traces (so the workloads need not re-emit), whether a firing
> Detection clusters an Incident, and seven drafted rules validated against the live corpus —
> is in **[DETECTIONS.md](DETECTIONS.md)**.

## Labelling: failing vs passing

The spec's criterion — "did the incident's Detections fire" — **inverts this corpus**, so it is
applied first and then falls through. Ordered policy, recorded per trace in
`attributes["nl2vf.label_provenance"]` and in `extraction_report.json`:

| Source | Rule |
| :-- | :-- |
| `incident_detections` | a Detection **the incident cites** fired → `failing` |
| `episode_role` | the workload's recorded `role=chaos\|control` → `failing`/`passing` |
| `unlabelled` | nothing identified it → excluded and reported, never guessed |

Why the fallback is needed: of 15 active Detections, 11 are bound by their own descriptions to
third-party workflows. Across all 55 live `nl2vf_ops_sql_agent` traces the only Detection that
ever fires is the project default `Execution Failed`, on 8 traces — and it marks the *injected*
HTTP fault, not an agent mistake. Trace `7c0510d6…` fires it while the agent behaves correctly.

**`episode_role` labels the arm, not a verdict.** `failing` means the incident's failure mode is
reachable in this world, not that the agent erred on this rollout. Neatlogs records no
pass/fail verdict for these traces; a real verdict must come from reward Layer 2 at grading
time. The caveat is attached to every such label.

## Control matching criteria

Hard gates — a candidate failing any one is rejected, with the reason recorded:

1. same `workflow_name`, confirmed on the candidate's own `get_trace_context.workflow`;
2. the candidate is labelled `passing`;
3. no Detection **cited by the incident** fired on it;
4. it is not one of the incident's own failing traces;
5. **the declared pairing** — if the incident's failing traces record a `pairs_with` scenario,
   the candidate's scenario must be one of those.

Then a candidate must meet at least one of `{declared_pairing, same_family}` — a structural
requirement, not a score threshold. Scores only *rank*:

| Criterion | Weight |
| :-- | --: |
| `declared_pairing` | 100 |
| `same_family` | 10 |
| `same_order_type` | 4 |
| `same_region` | 3 |
| `same_order_status` | 2 |
| `similar_shape` | 1 |

Two corrections worth knowing, both caught by measurement rather than review:

- Scoring the declared pairing instead of **gating** on it let `same_family` alone suffice, so
  each of the 6 `policy_edge` incidents accepted all 6 `policy_edge` control scenarios — 10
  controls where 2 were right.
- The circumstantial weights sum to exactly 10, the old floor, so a candidate sharing neither
  the pairing nor the family was accepted by arithmetic coincidence. Hence the structural
  requirement.

An incident with no acceptable candidate gets **zero** controls and says so. Padding with an
unmatched "healthy" trace would manufacture a non-regression number out of nothing.

Every verdict on every candidate is in `extraction_report.json` under `control_mining`.

## Corpus selection: v1 by workflow name, v2 by manifest id

```bash
# v1 (quarantined -- retained only so it can be recognized and refused)
uv run nl2vf extract --workload ops_sql_agent

# v2
uv run nl2vf extract --workload ops_sql_agent \
    --workflow-name nl2vf_ops_sql_agent_v2 \
    --manifest artifacts/ops_sql_agent/episodes_v2.jsonl
```

With `--manifest`, the manifest's `neatlogs_trace_id` values are the **selection allowlist**
and `--workflow-name` is a **narrowing filter only**. Name-based selection is unsafe for v2 on
two counts: v1 stays visible forever under the old name (nothing is deleted from Neatlogs) and
the clock cut lands mid-namespace, so v1 cannot be filtered into a usable corpus by name; and
the v2 namespace contains **orphan** traces by design, left by control-only clock retries and
deliberately absent from the manifest. Orphans are reported and **not** extracted; manifest
episodes with no visible trace are reported as `missing`, which is always a problem.

### The line this does not cross

Selecting by manifest id looks like it breaks Subsystem B's rule that the manifests are a test
oracle, not an input. The boundary is explicit:

- **Permitted — selection.** *Which* trace ids exist. No amount of trace reading can answer
  that, because an orphan is indistinguishable from an episode from inside the trace.
- **Still forbidden — interpretation.** Scenario, role, family, the control pairing and the
  failing/passing label are still derived from the traces' own spans. The manifest never
  supplies them.

`cross_check()` compares the manifest's own scenario/role against what was derived and
**reports disagreements without resolving them** — the derived value is always kept, because if
the two diverge that difference is the finding and preferring the manifest would erase it.

### `clock_observable=False` is valid, and never filtered on

Some failing episodes legitimately do not observe the world clock — in one scenario the failing
policy read *is* the injected chaos. A per-episode clock gate would have re-rolled 3 of 12
chaos scenarios, a quarter of the failure corpus, including both transient-HTTP failures and
the over-refusal. Whether the agent saw the clock is the behaviour under study.

The guarantee is at the **pair** level: for each `(pair, seed)`, the failing trace and its
paired control **together** expose `evaluated_as_of`. `assert_pair_level_clock()` checks exactly
that and nothing stronger, measuring it from the span payloads rather than trusting the
manifest's own flag, and reports any pair where neither side has it — those compile into tasks
that are unsolvable at a moving clock.

## Holdout split (invariant 2) — built to run once

Stratified by `(incident_id, outcome)`, so both failing and passing traces are split per
incident and neither side loses a stratum. Deterministic: a pure function of
`(seed, stratum key, trace ids)` — no wall clock, no `hash()`, no unordered iteration. Each
stratum is seeded from its own key, so adding an incident later cannot reshuffle an
already-frozen one.

Rounding: `n == 1` → compile; `n >= 2` → `max(1, round(n·f))` clamped to `n-1`. The clamps are
what make "neither split loses a stratum" true for the 2–4-trace strata this corpus actually
has — and they force the achieved fraction above the target (0.4545 vs 0.4 live). Both numbers
are written into the lock's `note`; the lock's `holdout_fraction` field is the *parameter*.

The sealed lock's `note` carries `LABEL_PROVENANCE_CAVEAT` verbatim, so a later reader of
`holdout_lock.json` sees that its labels are arm labels rather than production verdicts without
having to find this file. `note` is not covered by the digest, so carrying it does not change
the seal.

`seal_split()` refuses to overwrite an existing `holdout_lock.json` without an explicit
`--reseal`. Re-partitioning after a holdout result is indistinguishable from leaking. The
digest is always computed by `nl2vf.firewall.write_holdout_lock`, never here.

## Dataset freezing — implemented, not runnable here

`neatlogs datasets from-traces` needs a **human OAuth CLI login** (`neatlogs local connect`);
project keys and `nlsa_` service-account tokens are rejected (§9.9), and the credential is
sandbox-local. So `freeze.py` **builds and validates the command and does not execute it**,
honouring the 500-traces-per-capture and 64 KiB payload limits. `nl2vf extract` prints the
commands. The holdout is already cryptographically frozen by the lock plus
`assert_no_leakage`; the Dataset is a second, human-held receipt.

## Measured MCP behaviours this code exists to handle

All verified live on 2026-12-10; each one, unhandled, yields a silently short corpus.

- `triage_list` has **no pagination** and defaults to `status="open"`. The project's 11
  incidents are **all `draft`**, so the bare call returns `{"total": 0}`. Every status is swept.
- `search_traces` **requires** `query`, keyword mode is fuzzy, and its per-result
  `workflow_name` is the **root span name** (`ops_sql_episode`), not the workflow — so the
  filter is trusted and the workflow is confirmed on `get_trace_context.workflow`.
- `search_traces`' per-result `detections` array is **empty on all 55 traces**, including the 8
  that fired one. §9.8's client-side negation on that array cannot work.
- `get_trace_context` paginates spans; all pages are followed, and
  `span_tree_complete`/`span_payload_complete` are checked before compiling.
- The endpoint answers with either `application/json` or `text/event-stream`.
- Rate limiting is real (`"Too many requests, please try again later"`), retried with backoff
  and raised rather than returned as empty.
- Span payloads carry **no** `filepath`/`lineno` and no per-span tokens, so §5.B's code
  location is unavailable and token usage is trace-level (recorded on the root).
