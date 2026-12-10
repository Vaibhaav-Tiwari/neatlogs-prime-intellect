# Workload 2 — the organic, unscripted coding agent

SPEC.md §5 Subsystem A.2. This workload exists to defeat the "cooked synthetic benchmark"
critique. Workload 1 is a controlled agent with deliberately injected chaos; **this one
injects nothing**. A real coding agent runs on a real external benchmark, the benchmark's
own tests decide pass or fail, and whatever the model gets wrong becomes a Neatlogs trace.

> **The one thing not to break.** No injected bugs, no hints, no post-hoc task selection,
> no edits to the benchmark's tests. If any of those creep in, the workload is worthless
> and the project's central claim collapses. The job is to *observe* real failures, not to
> manufacture them.

---

## What actually runs

| Piece | Choice | Why |
| :-- | :-- | :-- |
| Agent | **Claude Code** via `claude_agent_sdk` 0.2.x, driving `/usr/bin/claude` 2.1.322 | A genuine unscripted agent: it picks its own tools, reads and edits real files, runs real commands |
| Model | `claude-haiku-4-5-20251001` | Current-generation ids are hard 429-throttled on this infrastructure (SPEC.md §9.17) |
| Benchmark | **Aider polyglot**, `Aider-AI/polyglot-benchmark` @ `7e0611e7`, Python track | 34 Exercism exercises, each shipping **its own** `unittest` suite. Offline, no container runtime |
| Tracing | Neatlogs Python SDK + its `claude_agent_sdk` instrumentation | Emits the nested `AGENT → LLM / TOOL` subtree natively |
| Workflow name | `nl2vf_organic_code_agent` | Stable, so the extractor can find these traces and mine matched controls |

### The declared subset rule

```
aider-polyglot@7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f:python/exercises/practice:all-tasks:sorted-by-slug
```

**All 34 Python exercises, lexicographic by slug.** "All tasks" is the strongest rule
available because it removes selection from the design entirely. It is recorded in
`benchmark.SUBSET_RULE`, stamped on every manifest row, and was ratified in SPEC.md §9.15
*before* any episode ran.

`discover()` takes exactly two arguments — the checkout and an optional `limit` that takes
a **prefix** of that fixed order. There is no way to select by outcome; post-hoc selection
is not representable. `tests/test_benchmark.py::TestNoPostHocSelection` asserts this.

### The episode protocol

1. A fresh directory per episode. It receives **only** the solution stub(s) and the
   benchmark's test file(s), taken from `.meta/config.json`'s own file manifest.
2. `.meta/` is **never** copied. It holds `example.py`, the reference solution — the oracle
   cannot leak no matter what the agent reads.
3. The prompt is the exercise's own `.docs/instructions*.md` verbatim, plus which file to
   edit and which suite will grade it. Nothing else. No hints, no failure modes, no
   partial solutions.
4. The agent gets `Read`, `Write`, `Edit`, `Glob`, `Grep`, `Bash`. `WebFetch`, `WebSearch`
   and `Task` are denied — not to make it harder, but because fetching a published
   Exercism solution would make a pass meaningless rather than organic.
5. One `query()` per episode. No harness-level retry loop, no second chance, no nudge.
6. Scoring happens in a **separate fresh sandbox**: pristine test files re-copied from the
   pinned checkout, plus only the exact filenames `files.solution` declares. The agent
   cannot gain anything by rewriting or deleting a test, because its copy is discarded.
   `pytest`'s exit code is the verdict.

The tests are given to the agent to read, as on Exercism and in Aider's own protocol.
Hiding them would mostly manufacture failures about unstated API details, which is the
kind of difficulty tuning this workload must not do.

---

## Results

Run of 2026-12-10, all 34 declared tasks, `claude-haiku-4-5-20251001`, Claude Code
`2.1.337` (the SDK's bundled CLI). Manifest: [`runs/episodes.jsonl`](runs/episodes.jsonl).

| | |
| :-- | :-- |
| Episodes | **34 / 34** attempted, 0 harness errors |
| **Pass rate** | **34 passed, 0 failed → 100 %** |
| Benchmark assertions | 584 passed, 0 failed |
| Traces verified retrievable | **34 / 34** |
| Spans recorded | 914 total; 22 / 26 / 50 per trace (min / median / max) |
| Agent turns | 7 / 9 / 21 per episode |
| Tool calls | 287 total (`Read` 123, `Bash` 111, `Edit` 53) |
| Wall clock | 2 914 s total; 57 s median, 511 s max per episode |
| Cost | **$3.35** total; $0.077 median per episode |
| Stop reason | `end_turn` for every episode — nothing hit the 40-turn cap |

### What the failures actually were: there were none

**This is a negative result and it is reported as one.** The observed pass rate is 100 %,
so **this run produced zero organic failures**. The 34 passing episodes are usable control
traces; there is nothing here for the compiler to compile.

`integrity_problems()` reports the episode set as a broken deliverable for exactly this
reason, and the run exits non-zero.

Everything checks out as a genuine result rather than a harness artefact:

- `gold-check` passes on all 34 — the harness scores these exercises correctly.
- The fixture-level tests prove a wrong answer *is* recorded as `failed` (an
  intentionally-wrong recorded transcript produces `outcome=failed` from the real test
  suite), so the harness can detect failure.
- `audit` found **no** reference-solution access across all 287 recorded tool calls, so the
  passes were not obtained by reading `example.py` out of the checkout.
- Network tools were denied, so they were not obtained by looking anything up.
- 584 real assertions from the benchmark's own suites ran and passed.

### Recommendation — for the orchestrator to decide

Per the hard constraint, **the tasks were not made harder and will not be.** The honest
options, with what was actually measured about each:

1. **Widen the subset to the other polyglot tracks.** This is the recommended path. The
   same pinned repo ships **JavaScript (49)**, **Go (39)** and **C++ (26)** tracks — 114
   more tasks — and the toolchains are present here (`node` v22.24.0, `go` 1.27.4,
   `g++` 13.3). The **Rust (30)** and **Java (47)** tracks are *not* runnable: `cargo`,
   `rustc`, `javac` and `java` are all missing. Adapting `benchmark.py` to a second track
   mostly means replacing the pytest invocation with that track's test command.
2. **A cheaper/weaker model is not available on this infrastructure.**
   `claude-haiku-4-5-20251001` is already the oldest and weakest model the relay serves
   (its model list runs from `claude-fable-5-2` down to exactly this id, and current-gen
   ids are 429-throttled anyway). This option is closed unless a different provider or key
   is supplied.
3. **Accept that this benchmark is saturated for this model** and source a harder external
   benchmark. The strong candidates — Terminal-Bench via Harbor, SWE-bench — are blocked on
   the missing container runtime (SPEC.md §9.16), so this needs the container question
   answered first.

Option 1 is cheap, keeps the "external benchmark, zero injected traps, declared up front"
property intact, and only needs a declared subset rule for the new tracks before any
episode runs.

> Note for Subsystem B: the 34 verified traces here are **controls**, not incidents. Until
> failures exist, Workload 1's injected-chaos traces are the only source of failing
> episodes, and the `nl2vf_organic_code_agent` workflow will contain passes only.

---

## The span tree

Verified live, read back over MCP (`get_trace_context`), not assumed:

```
workflow      episode:<episode_id>                       real wall-clock
├── log       episode … task=… agent=… model=… rule=…
├── chain     setup:workspace                            real wall-clock
│   └── log   materialized N file(s) for <slug>
├── agent_action  claude_agent.query                     real wall-clock  ← Neatlogs'
│   ├── tool_call Bash / Read / Edit / Write …              instrumentation, not ours
│   └── llm       claude-haiku-4-5-20251001
├── log       agent finished turns=… tools=… cost_usd=… ok=…
└── chain     score:benchmark_tests                      real wall-clock
    ├── tool_call pytest                                 real wall-clock
    └── log   benchmark verdict <verdict> for <slug>: <summary>
```

### Timing fidelity, stated honestly

The spans this runner creates (`WORKFLOW`, both `CHAIN`s, the scoring `TOOL`) carry **real
wall-clock**, because a `@neatlogs.span` lives exactly as long as the call it wraps. The
`AGENT` span's duration is real too.

Its `tool_call` and `llm` children are **event markers** (~0.1 ms), not intervals: the
instrumentation reconstructs them from the SDK's message objects and cannot see when a tool
really started or finished. Rather than leave that gap, the runner measures per-tool
wall-clock itself as messages arrive and records it in two places — the
`agent finished …` log span's `tool_timings_s` field, and the per-episode artifact. So
downstream has true timings regardless. Do not read a `0.1 ms` `llm` span as a latency.

### Only valid span kinds are emitted

`@neatlogs.span(kind=…)` accepts exactly seven values: `WORKFLOW`, `AGENT`, `CHAIN`,
`TOOL`, `RETRIEVER`, `EMBEDDING`, `MCP_TOOL`. **`LLM` and `GUARDRAIL` are not valid** —
real `llm` spans come from auto-instrumentation (SPEC.md §9.7). `tracing.VALID_SPAN_KINDS`
enforces this at the emit boundary and raises on `LLM`/`GUARDRAIL`.
`nl2vf.contracts.SpanKind` is the *read-side* normalized vocabulary and legitimately
includes both; `tests/test_tracing.py` pins the relationship so the two cannot drift
silently.

---

## Delivery verification — why `flush()` is not evidence

Three traps, each measured here, each with a failing-path test:

1. **`flush()` returns `True` even when every span was rejected.** Against the `nlw_`
   credential: `401 Unauthorized`, `span_export_failures: 3`, `flush() == True`. So
   `flush_and_check()` asserts on `get_delivery_diagnostics()` and raises if
   `span_export_failures`, `log_export_failures` or `span_queue_drops` is non-zero.
2. **A green flush still is not proof the trace is usable.** Every episode's trace is
   **read back** over MCP and must have our workflow name, exactly one root, at least 3
   spans, and `span_tree_complete` / `span_payload_complete` true. A flat single-span trace
   is useless to Subsystem B, so it is rejected as "not recorded".
3. **Verification must flush first and then retry.** Spans are batched and the backend
   finalizes asynchronously: read immediately and a perfectly good trace reports
   `span_count=0`, then reads back complete (22 spans) moments later. The runner flushes,
   then retries 6× at 5 s.

`trace_verification_attempted` is tracked separately from `trace_verified`, so
"verification was switched off" can never be mistaken for either a pass or a failure.

**Credential.** Only `NEATLOGS_PROJECT_AUTH_KEY` (32 chars) works for ingest *and* for the
MCP read path. The `nlw_` `NEATLOGS_INGEST_KEY` 401s on `/v1/traces` and `/v1/logs` despite
its name, and `config.py` rejects it explicitly with that explanation. The Neatlogs
**Public API** rejects every credential this project holds, so nothing here depends on it.
Keys live in a gitignored `.env` (see `.env.example`); none is committed.

### Neatlogs does **not** hook coding agents

SPEC.md's original claim that Claude Code / Codex / OpenCode are "natively supported by
Neatlogs developer-tool hooks" is false, and the correction is recorded in SPEC.md §9.14.
There is no hook that captures a coding agent's trajectory. What exists:

- the wizard's `mcp` subcommand only writes `.mcp.json` so an agent can *query* traces;
- `neatlogs coding-tools connect` is a Public-API **provider-credential registry**
  (`cursor | claude_code | codex`, no `opencode`) for agents Neatlogs runs server-side,
  gated on OAuth `configuration:write` we cannot reach;
- the wizard's `PreToolUse`/`PostToolUse` hooks are its own YARA safety guardrails.

**However**, the Neatlogs Python SDK does ship a first-class **`claude_agent_sdk`
instrumentation** (`neatlogs/claude_agent_sdk.py`), enabled with
`init(instrumentations=["claude_agent_sdk"])`. That is an in-process library
instrumentation rather than a hook, so §9.14's conclusion stands — but it means the runner
does not have to hand-parse `--output-format stream-json`, and the nested
`AGENT → LLM / TOOL` subtree above comes from Neatlogs rather than from us.

> **Ordering trap.** That instrumentation patches `claude_agent_sdk.query` at module level.
> If `claude_agent_sdk` is imported — or `query` bound to a local name — *before*
> `neatlogs.init()`, the patch misses and the run produces **zero spans with no error at
> all**. `init_tracing()` raises if `claude_agent_sdk` is already in `sys.modules`, and
> `agent.py` imports the SDK lazily and calls it as a module attribute.

---

## Why this workload does not consume `harness_spec.yaml`

SPEC.md §3 invariant 1 requires the production agent and the compiled `verifiers` `Harness`
to share one `harness_spec.yaml`. That binds the **controlled** workload. Workload 2's
agent is Claude Code: its system prompt is a vendor preset and its tools are its own
built-ins. `HarnessSpec` cannot express that — it requires a non-empty `system_prompt` and
JSON-schema `tools` — and the file currently in the repo is Workload 1's orders-and-refunds
ops agent.

Forcing it onto a coding agent would corrupt the harness *and* make this workload scripted,
destroying the single property it exists to provide. So the runner records the harness
revision that was current (`harness_spec_version`, read via `nl2vf.harness.load_harness_spec`)
as **provenance only**, and does not consume it. **This needs a human ruling** on whether
invariant 1 should be scoped to Workload 1 explicitly; it is flagged, not silently skipped.

---

## How to re-run

```bash
# 0. credentials (gitignored; never committed)
cp workloads/organic_code_agent/.env.example .env   # fill in NEATLOGS_PROJECT_AUTH_KEY

# 1. the declared subset, before anything runs
uv run organic-code-agent discover

# 2. harness self-test: score the benchmark's OWN reference solutions.
#    All 34 must pass. If one does not, the harness is scoring that exercise wrongly and
#    any "organic failure" it reports would be the harness's fault, not the model's.
uv run organic-code-agent gold-check

# 3. run every episode and trace it
uv run organic-code-agent run --output workloads/organic_code_agent/runs

# cheap smoke run (a prefix of the same fixed order)
uv run organic-code-agent run --limit 2 --output /tmp/smoke

# 4. summarize, audit for oracle access, and read one trace back
uv run organic-code-agent summary --manifest workloads/organic_code_agent/runs/episodes.jsonl
uv run organic-code-agent audit   --episodes workloads/organic_code_agent/runs/episodes
uv run organic-code-agent verify-trace <trace_id>
```

`audit` re-reads every recorded tool call and fails if the agent reached toward the
benchmark checkout (`.meta/`, `example.py`, `.benchmarks/`, `polyglot`). The agent's
workspace never contains the reference solution, but without a container runtime its
`Bash` is not jailed to that directory, so a pass obtained that way would not be organic.
An empty result is evidence rather than a proof — a sufficiently indirect command would
not match a substring — but it is the strongest check available without a sandbox, and it
runs over every episode.

The benchmark is cloned to `.benchmarks/polyglot` (gitignored) and `ensure_checkout`
refuses to proceed if HEAD is not the pinned commit, so a stale clone can never silently
change what the subset means. Run outputs go to `workloads/organic_code_agent/runs/`
(gitignored).

---

## Outputs

`runs/episodes.jsonl` — the **append-only** episode manifest, one JSON object per episode.
Rows are never rewritten, reordered or deleted (the file is opened `"a"` only; there is no
write/truncate path). Each row carries: `episode_id`, `task_id`, `task_slug`, `benchmark_id`
+ `benchmark_commit`, `subset_rule`, `agent_id` + `agent_version` + `model`, `outcome`,
the benchmark's own `tests_passed`/`tests_failed`/`failed_tests`, `trace_id` +
`trace_verified` + `trace_span_count`, `wall_clock_s`, `agent_duration_s`,
`scoring_duration_s`, `cost_usd`, `tokens` (the shared `nl2vf.contracts.TokenUsage`),
cache-token counts, and the agent's `turns`/`tool_calls`/`tool_counts`/`stop_reason`.

`runs/episodes/<episode_id>.json` — full per-episode detail: measured per-tool wall-clock,
the prompt's SHA-256, the workspace file list, and the benchmark's test output tail.

### `passed`, `failed`, `error` are three different things

- `passed` / `failed` — **the benchmark's verdict**. A `failed` episode is a successful
  observation: a genuine model failure, which is the product.
- `error` — the harness or the agent broke before a verdict existed. **Never** counted as
  an organic failure and excluded from the pass-rate denominator.

### Both arms are the deliverable

Passing episodes matter as much as failures: they are the **control** traces downstream
tasksets need to measure over-refusal and silent regressions. `integrity_problems()`
reports a one-sided episode set as a broken deliverable — no passes means no controls, no
failures means nothing organic to compile.

> If the pass rate is so high there are too few failures, the fix is a **larger subset** or
> a **cheaper/weaker model** — never harder tasks. That recommendation is written into the
> error message itself so nobody is tempted.

---

## Tests

```bash
uv run ruff check .
uv run pytest -q
```

The Workload 2 tests run **fully offline**: no inference, no Neatlogs, no clone of the real
benchmark. They use a small polyglot-shaped fixture tree (`tests/fixtures/benchmark`) and
two recorded agent transcripts (`tests/fixtures/transcripts`).

The fixture exercises are **harness test material, not benchmark episodes** — they exist to
prove the runner materializes, scores and records correctly. No number in the Results
section above comes from them.

Crucially, the replayed transcripts do **not** assert an outcome. They supply the agent's
behaviour and the files it wrote; the **real scorer runs the real fixture test suites** on
those files to decide pass or fail — the same property that makes a production failure
organic. `test_runner.py::test_the_verdict_is_not_taken_from_the_transcript` proves it: the
failing transcript reports `ok: true`, and the episode is still recorded as `failed`
because the tests said so.

What the suite deliberately covers beyond the happy path:

| Area | Failing paths tested |
| :-- | :-- |
| Oracle containment | `.meta/` excluded; reference-solution marker absent from every workspace file and from the prompt; stub not answer |
| Benchmark-owned tests | sabotaged suite discarded; deleted suite restored; stray `conftest.py`/`sitecustomize.py` never reach the score dir; missing solution scores as failure not crash; timeout reported not raised |
| Subset integrity | commit pin refused on mismatch; `limit < 1` rejected; `discover` has no outcome parameter |
| Span kinds | `LLM` and `GUARDRAIL` refused by both emitters; contract relationship pinned |
| Delivery | `flush()==True` with `span_export_failures=3` raises; log/queue failures raise; flush ordered before read-back; retry-until-finalized; exhausted retries report the count; rejecting exporter fails loudly **but still records the episode** |
| Trace usability | absent trace, wrong workflow, flat single-span trace, truncated tree, truncated payload, multiple roots |
| Ordering trap | `init_tracing` raises when `claude_agent_sdk` is pre-imported |
| Message parsing | unmatched tool result, error result, tool with no result recorded exactly once, `ResultMessage.usage` superseding per-turn sums |
| Manifest | append-only verified byte-wise; corrupt row names its line number; duplicate ids; one-sided sets; verification-off vs verification-failed kept distinct |
| Episodes | agent crash → `error` not `failed`; errored episode still recorded and still names its task and rule |
| Oracle audit | four distinct reach-for-`example.py` commands detected; unreadable artifact reported not skipped; artifact without an `agent_run` tolerated |

---

## Files

```
workloads/organic_code_agent/
├── README.md
├── .env.example
├── organic_code_agent/
│   ├── benchmark.py   # Aider polyglot adapter: discover, materialize, score
│   ├── agent.py       # Claude Code driver + offline ReplayAgent
│   ├── tracing.py     # Neatlogs init, span emission, delivery verification, MCP reader
│   ├── episode.py     # EpisodeRecord + append-only manifest + integrity checks
│   ├── runner.py      # episode orchestration and the span tree
│   ├── config.py      # .env / credential resolution
│   └── cli.py         # discover | gold-check | run | summary | audit | verify-trace
└── tests/             # fully offline: fixture benchmark + recorded transcripts
```

## Known limitations

- **These exercises are public and old.** A model may have memorized some. That is a
  property of the benchmark, not something this workload introduces, and it pushes the pass
  rate *up*, not down — so it cannot manufacture failures. Network tools are denied so the
  agent cannot look anything up during an episode.
- **Native `tool_call`/`llm` span durations are markers, not intervals** (see Timing
  fidelity). Real per-tool timings travel in the `agent finished …` log span and the
  episode artifact.
- **Parallel tool calls** are recorded in the order their `tool_use` blocks arrive. Each
  call's own measured start/end is exact; the nesting does not model concurrency.
- **`@neatlogs.span` ordering against real framework decorators** (`@function_tool`,
  `@tool`) remains unverified upstream (SPEC.md §9.7). This workload stacks no such
  decorators — `@neatlogs.span` is applied directly to an undecorated callable — so the
  question does not arise here.
- **No container runtime** on this infrastructure (SPEC.md §9.16), which is why Harbor and
  SWE-bench were rejected. Scoring is process isolation (`python -I`, whitelisted file
  copy, `sys.path` appended so the standard library wins) rather than a sandbox.
- **The agent's `Bash` is not jailed to its workspace.** Its `cwd` is the episode
  workspace and the file tools are confined there, but without a container a shell can
  reach the wider filesystem. Episodes observed here stayed inside their workspace and the
  repository was unchanged after the full run, but on untrusted tasks this would need a
  real sandbox. Only `collect_solution`'s whitelisted filenames ever reach scoring, so a
  stray file cannot influence a verdict either way.
