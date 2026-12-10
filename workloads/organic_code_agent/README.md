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

1. A fresh directory per episode containing **only the solution stub(s)** named by
   `.meta/config.json`'s `files.solution`.
2. **The grading suite is withheld.** So are `.meta/` (the reference solution) and
   `.docs/` (which reaches the agent as prompt text instead).
3. The prompt is the exercise's own `.docs/introduction.md` + `instructions.md` +
   `instructions.append.md`, verbatim and in that order, followed by upstream's
   `instructions_addendum` reproduced **verbatim** from `aider/benchmark/prompts.py`. The
   test files are not named or described. No hints, no failure modes, no partial solutions.
4. The agent gets exactly `Read`, `Write`, `Edit`, `Glob`, `Grep`, `Bash` — asserted, not
   assumed (see *Tool-schema isolation*). `WebFetch`, `WebSearch` and `Task` are denied:
   fetching a published Exercism solution would make a pass meaningless rather than organic.
5. **Up to two attempts**, matching upstream's `--tries 2` default
   (`aider/benchmark/benchmark.py:200`). Its loop
   (`benchmark.py:848-906`) runs the agent, runs the tests, **breaks on success**, and
   otherwise sets the next message to the test output followed by the `test_failures`
   template (`instructions = errors`, then
   `instructions += prompts.test_failures.format(...)`, lines 904-906). Both are
   reproduced verbatim. The retry runs in the **same workspace** so the agent sees the
   code it wrote, and **resumes the same session** — the equivalent of upstream continuing
   with one shared coder. Fed-back output goes through upstream's `cleanup_test_output`
   (`benchmark.py:1049-1054`): elapsed times stripped "to avoid randomizing the response",
   sandbox path shortened to its basename.
6. Scoring happens in a **separate fresh sandbox**: pristine test files copied from the
   pinned checkout, plus only the exact filenames `files.solution` declares. A pass needs
   **both** a zero exit status **and** the full set of the exercise's tests to have run.

### Correction: this is upstream's file-visibility rule, and it was wrong before

An earlier version of this workload copied the test files into the agent's workspace and
this README claimed that matched "Aider's own protocol". **That claim was false.**
`aider/benchmark/benchmark.py` builds an `ignore_files` set from `.meta/**`, `.docs/**`,
`files.test` and `files.example`, then does `solution_files.difference_update(ignore_files)`
— so only the stubs are ever handed to the model. Line 744 is literally
`ignore_files.update(test_files)`.

It mattered, and not marginally. Handing over the grading suite turns the task into
"iterate against a visible oracle until it goes green", which is a different and much
easier problem than "solve the task from its description" — and they differ *precisely* on
the failures this project exists to collect. The first run under the relaxed protocol
scored **34/34**; under the real protocol `beer-song` fails, and it is a task the agent had
"passed" before.

### Two corpora, deliberately

Both protocols are kept, because the delta between them is itself a result:

| Corpus | Protocol | Path |
| :-- | :-- | :-- |
| **Upstream parity** | `--tries 2` (one retry with the test output) | `runs/` |
| **Single attempt** | `tries = 1`, stricter than upstream | `runs-single-attempt/` |

Select with `--tries`. Neither overwrites the other. The difference measures how many
Exercism failures are **underspecification** (the agent could not have known the contract
without seeing the suite) rather than reasoning errors — which matters beyond leaderboard
comparability, because compiling an underspecified failure produces a task whose correct
behaviour is unknowable from the agent's own observations.

---

## Results

Run of 2026-12-10 under the corrected protocol (tests withheld), all 34 declared tasks,
`claude-haiku-4-5-20251001`, Claude Code `2.1.337`. Manifest:
[`runs/episodes.jsonl`](runs/episodes.jsonl); audit evidence:
[`runs/tool_calls.jsonl`](runs/tool_calls.jsonl).

| | |
| :-- | :-- |
| Episodes | **34 / 34** attempted, 0 harness errors |
| **Pass rate** | **5 passed, 29 failed → 14.7 %** |
| Traces verified retrievable | **34 / 34**, 0 inconclusive |
| Tool-schema contamination | **0 / 34** episodes (exactly the 6 declared tools throughout) |
| Reference-solution access | **none**, across all 195 recorded tool calls |
| Spans recorded | 764 total; 15 / 21 / 35 per trace (min / median / max) |
| Tool calls | 195 (`Read` 80, `Bash` 77, `Edit` 35, `Glob` 2, `Write` 1); 6 turns median |
| Cost | **$2.23** total; 38.7 min of episodes |

Passing (the control arm): `affine-cipher`, `pig-latin`, `scale-generator`, `two-bucket`,
`zebra-puzzle`.

### Before and after the protocol fix

| | Tests visible (wrong) | Tests withheld (upstream's rule) |
| :-- | --: | --: |
| Passed | 34 | 5 |
| Failed | **0** | **29** |
| Pass rate | 100 % | 14.7 % |
| Cost | $3.35 | $2.23 |

The first run's 100 % was an artifact of the relaxed protocol, not model strength. Showing
the agent the grading suite let it iterate to green; it was measuring "can the agent
converge against a visible oracle", not "can the agent solve the task". Both arms now
exist: 5 controls and 29 organic failures.

### What the failures actually were

| Count | Kind |
| --: | :-- |
| 15 | **partial** — most assertions pass, some fail (e.g. `bowling` 29/31, `list-ops` 22/24, `sgf-parsing` 21/23) |
| 6 | **all assertions failed** (`beer-song`, `bottle-song`, `food-chain`, `forth`, `grep`, `proverb`) |
| 3 | **contract: wrong signature/types** (`dot-dsl`, `rest-api`, `simple-linked-list`) |
| 3 | **contract: wrong object/method shape** (`paasio`, `phone-number`, `zipper`) |
| 1 | **contract: missing name the suite imports** (`go-counting`: `cannot import name 'WHITE'`) |
| 1 | **timeout** — a correct-looking but exponential solution (`book-store`, >300 s) |

The 15 partial failures are the most useful to Subsystem B: the agent's reasoning was
mostly right and failed on specific cases, which is what a compilable incident looks like.

### Honest caveat: single attempt is a real deviation, and it is doing work here

7 of the 29 failures are **contract-shape** mismatches, not reasoning errors — the agent
could not see the suite and guessed the API wrong (`grep` returned a list where a string
was wanted; `go-counting` never declared the `WHITE` constant the suite imports).

Upstream's default is `--tries 2`: one retry in which the test output is fed back through
aider's `test_failures` prompt, which is exactly how an agent discovers the contract it
guessed wrong. **This workload runs a single attempt**, which is stricter than upstream and
over-weights contract-guessing relative to published polyglot numbers.

This is flagged rather than fixed unilaterally, because adding the retry is a protocol
change with a cost (~$2–4 and ~40–60 min) and the previous mistake here was changing the
protocol and claiming parity without checking. **Recommendation for the orchestrator:**
implement upstream's one-retry loop so the numbers are comparable to the published
leaderboard, and expect the pass rate to rise and the failure mix to shift from
contract-shape toward genuine reasoning errors — which are the more valuable incidents.
The widening question (JS/Go/C++) is now **moot for failure supply**: 29 organic failures
from 34 Python exercises is already a working corpus.

> Note for Subsystem B: this episode set has both arms. The 5 passes are controls; the 29
> failures are compilable candidates. `book-store` (timeout) and `go-counting`
> (ImportError) are harness-visible failures rather than behavioural ones and may not
> compile into useful tasks.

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

### Tool-schema isolation

With `ClaudeAgentOptions` defaults on this infrastructure the agent came up with **24
tools, not 6**. The 18 extras were the *host's* AO orchestration tools — `CronCreate`,
`Monitor`, `SendMessage`, `TaskCreate`, `Workflow`, `ToolSearch`, … — plus the host's
artifacts directory on `additional_directories`, 44 host slash commands and 16 skills.
No host tool was ever invoked, but an episode recorded against that schema **is not
reproducible outside an AO sandbox**, and the contamination is invisible to anyone reading
the trace. This is the same class of leak that made the `verifiers` `claude-code` harness
unusable, arriving by a different route.

The fix is in `ClaudeAgentOptions`: `tools=` pins the built-in set, `setting_sources=[]`
drops user/project/local settings, and `extra_args` adds `disable-slash-commands` and
`strict-mcp-config`. Measured result: exactly 6 tools, 0 MCP servers, 0 slash commands,
0 skills, 0 extra directories. Claude Code's builtin `agents` and `plugins` remain listed
but are unreachable, because `Task` and `Skill` are not in the allowed tool list.

Prevention alone is not enough, since the failure is silent. So the effective environment
is **read back from the agent's own init message**, recorded on every episode
(`effective_tools`, `effective_mcp_servers`, `effective_additional_directories`,
`agent_cli_version`) and logged into the trace — and a mismatch against the declared set
raises `ToolSchemaContaminationError`, failing the episode. Reporting *no* tool list also
counts as contamination: silence must not read as cleanliness.

### Only valid span kinds are emitted

`VALID_SPAN_KINDS` is derived from `nl2vf.contracts.DECORATOR_ACCEPTED_KINDS` rather than
restated locally, so it cannot drift from the project's span-kind table: **twelve** of the
fifteen receivable kinds are emittable. `LLM` is the one that is not — real `llm` spans
come from auto-instrumentation, never from a `kind` you pass. Enforced at the emit
boundary.

> **Correction.** An earlier version of this workload hard-coded *seven* kinds and claimed
> `GUARDRAIL` was invalid. That was wrong, and it was my error: I read the decorator's
> **docstring**, which lists seven, instead of its runtime `valid_kinds` set
> (`neatlogs/decorators/orchestration.py:311-324`), which accepts twelve including
> `GUARDRAIL`. Retracted in SPEC.md §9.7 and §9.21. A test now asserts our set against the
> SDK's own source, so the docstring cannot mislead us again.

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

4. **A reader failure is not a verdict about the trace.** The MCP endpoint returned
   `429 Too Many Requests` mid-run, and the trace it flagged turned out to be perfectly
   complete (23 spans, `span_tree_complete=true`) when read again. That is a **false
   negative** — the exact mirror of the `flush()`-says-OK trap — so rate limits, 5xx,
   timeouts and transport errors raise `TraceVerificationInconclusive` ("status unknown"),
   kept deliberately un-catchable as `TraceNotRetrievableError`, and retried with
   exponential backoff. 401/403/404 remain real verdicts.

Three states are tracked separately, because collapsing any two of them produces a wrong
answer: `trace_verification_attempted` (did we look?), `trace_verified` (read back and
usable), `trace_verification_inconclusive` (the reader failed, so unknown). "Verification
was switched off", "the trace is bad" and "we could not check" are three different facts.

Because the manifest is append-only, an inconclusive row is resolved by
`organic-code-agent reverify`, which re-reads the traces and writes
`runs/trace_verification.json` alongside the manifest — not by rewriting history and not by
re-running episodes. It costs no inference.

### A pass needs more than exit status 0

Scoring requires **both** a zero exit status **and** that the exercise's full set of tests
actually ran. A submitted solution containing `os._exit(0)` terminates the interpreter
during collection, which pytest reports as success with **0 tests collected** — a false
PASS for code that ran no assertions at all. The expected count comes from scoring the
benchmark's own reference solution (no inference, ~0.02 s, cached per task), so the check
is "every test this exercise has ran", not merely "something ran". The comparison is on
*collected* tests, not passed ones, so an ordinary wrong answer is reported as a plain
failure rather than as missing tests.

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

**It exits non-zero when there is nothing to audit.** An audit that verified nothing is
not a pass — that is the same failure mode as `flush()` returning `True` after a total
export failure, and it manufactures confidence. Absent evidence, an empty file, a corrupt
row, or a mismatch against `--expect-episodes` all fail.

Its evidence is **committed** (`runs/tool_calls.jsonl`, written by `run`), so a third party
can re-run the check without re-running the episodes; `audit --rebuild-from <artifacts>`
regenerates it. An empty substring result is evidence rather than proof — a sufficiently
indirect command would not match — but it is the strongest check available without a
sandbox, and it covers every episode.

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
`scoring_duration_s`, `cost_usd`, `tokens` (the shared `nl2vf.contracts.TokenUsage`, cache fields included),
the agent's `turns`/`tool_calls`/`tool_counts`/`stop_reason`, the
`expected_tests` floor and `verdict_problems` (why it was not a pass — empty exactly when
it was), and the effective agent environment (`effective_tools`, `effective_mcp_servers`,
`effective_additional_directories`, `agent_cli_version`).

`runs/tool_calls.jsonl` — **committed** audit evidence: every recorded tool call with its
input, so a third party can re-run the reference-solution check without re-running the
episodes.

`runs/episodes/<episode_id>.json` — full per-episode detail (gitignored, bulky): measured
per-tool wall-clock, the prompt's SHA-256, the workspace file list, and the benchmark's
test output tail.

`runs/trace_verification.json` — written by `reverify`, resolving any trace whose first
read-back was inconclusive. The manifest is append-only, so a re-check is reported
alongside it rather than by rewriting a row.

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
>
> The first run hit exactly that situation (34/34) and the cause turned out to be neither:
> it was a **relaxed protocol**. Checking what the benchmark's own harness actually does
> was worth more than either remedy. Look for the measurement error before concluding the
> benchmark is saturated.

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
| Oracle audit | four distinct reach-for-`example.py` commands detected; **absent / empty / corrupt / incomplete evidence all fail rather than pass vacuously**; evidence rebuildable from artifacts |
| Tool-schema isolation | host tools, host directories, MCP servers, slash commands, skills and a missing tool all detected; **no init message at all is contamination, not cleanliness**; a contaminated schema fails the episode but still records it |
| Verdict floor | `os._exit(0)` scores FAIL despite exit 0 with 0 collected; a pass must match the reference assertion count; an ordinary wrong answer is *not* reported as missing tests |
| Reader vs trace | 429/500/503, timeouts and transport errors are *inconclusive*; 401/403/404 are real verdicts; the two exception types are not catchable as one another; a transient 429 resolves on retry |
| Withheld tests | workspace holds only the stub; no `.docs`, no `.meta`, no suite; prompt leaks no assertion text and never names the suite; upstream's addendum reproduced verbatim |

---

## Files

Laid out like `workloads/ops_sql_agent` (Workload 1): the package is
`workloads.organic_code_agent` and its tests live under `tests/`.

```
workloads/organic_code_agent/
├── README.md
├── .env.example
├── benchmark.py            # Aider polyglot adapter: discover, materialize, score
├── agent.py                # Claude Code driver + offline ReplayAgent
├── tracing.py              # Neatlogs init, spans, delivery verification, MCP reader
├── episode.py              # EpisodeRecord + append-only manifest + integrity checks
├── runner.py               # episode orchestration, the attempt loop, the span tree
├── config.py               # .env / credential resolution
├── cli.py                  # discover | gold-check | run | summary | audit | reverify
│                           #   | verify-trace
├── runs/                   # upstream-parity corpus (tries=2)
└── runs-single-attempt/    # stricter corpus (tries=1)

tests/organic_code_agent/   # fully offline: fixture benchmark + recorded transcripts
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
