# Workload 2 — the organic, unscripted coding agent

SPEC.md §5 Subsystem A.2. This workload exists to defeat the "cooked synthetic benchmark"
critique. Workload 1 is a controlled agent with deliberately injected chaos; **this one
injects nothing**. A real coding agent runs on a real external benchmark, the benchmark's
own tests decide pass or fail, and whatever the model gets wrong becomes a Neatlogs trace.

> **The one thing not to break.** No injected bugs, no hints, no post-hoc task selection,
> no edits to the benchmark's tests. If any of those creep in, the workload is worthless
> and the project's central claim collapses. The job is to *observe* real failures, not to
> manufacture them.

## How it turned out

| Protocol | Valid episodes | Passed / failed | Pass rate |
| :-- | --: | --: | --: |
| Tests withheld, 1 attempt (`--tries 1`) | 34 | 5 / 29 | **14.7 %** |
| Tests withheld, 2 attempts (upstream parity) | 28 | 21 / 7 | **75.0 %** |

**29 organic failures**, of which **7 survive both protocols** — those 7 are the
compilation input for Subsystem C.

> ### ⚠ The merge commit for this workload is mislabelled
>
> `c606fe7` on `main` reads *"100% pass rate — zero organic failures"*. **That is wrong.**
> It was the title of this PR's first version, when the harness still handed the agent the
> grading suite; the squash kept the original title while the work beneath it was corrected
> twice. The 100 % was a **protocol artefact**, not model strength — see
> [Correction](#correction-this-is-upstreams-file-visibility-rule-and-it-was-wrong-before)
> and [Results](#results). Published history was not rewritten over a commit message, so
> this note is here instead: a commit title is the one artefact nobody re-reads and
> everybody trusts.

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
| **Upstream parity**¹ | `--tries 2` (one retry with the test output) | `runs/` |
| **Single attempt** | `tries = 1`, stricter than upstream | `runs-single-attempt/` |

¹ "Parity" means the *procedure* matches upstream, not that the figures are directly
comparable: we diverge on the scoring-timeout ceiling and on what a timeout means. See
**Disclosure** below before quoting these rates next to aider's.

Select with `--tries`. Neither overwrites the other. The difference measures how many
Exercism failures are **underspecification** (the agent could not have known the contract
without seeing the suite) rather than reasoning errors — which matters beyond leaderboard
comparability, because compiling an underspecified failure produces a task whose correct
behaviour is unknowable from the agent's own observations.

---

## Results

Two corpora, both over all 34 declared tasks with `claude-haiku-4-5-20251001` and Claude
Code `2.1.337`. Manifests, audit evidence and audit verdicts are committed for each.

| | Single attempt (`--tries 1`) | Upstream parity (`--tries 2`)¹ |
| :-- | --: | --: |
| Path | `runs-single-attempt/` | `runs/` |
| Episodes | 34 | 34 |
| **Contaminated (excluded)** | **0** | **6** |
| Indeterminate (excluded) | 0 | 0 |
| Valid episodes | 34 | 28 |
| **Passed / failed** | **5 / 29** | **21 / 7** |
| **Pass rate** | **14.7 %** | **75.0 %** |
| Resolved on retry | — | 21 |
| Traces verified | 34 / 34 | 34 / 34 |
| Tool-schema contamination | 0 | 0 |
| Cost | $2.23 | $7.12 |

Spans in the parity corpus: 1 544 total, 23 / 43 / 93 per trace (min / median / max); 474
tool calls; 8.1 M cache-read tokens.

### The retry is what the 100 % looked like all along

| | Tests visible | Tests withheld, 1 attempt | Tests withheld, 2 attempts |
| :-- | --: | --: | --: |
| Pass rate | 100 % | 14.7 % | 75.0 % |

**22 of the 29 single-attempt failures pass once the test output is fed back** — so roughly
three quarters of them were **underspecification**, not reasoning errors: the agent could
not have known the contract without seeing the suite. That is the quantity the two corpora
exist to measure, and it is why compiling single-attempt failures would have produced tasks
whose correct behaviour is unknowable from the agent's own observations.

### The 7 failures that survive both protocols

These are the corpus worth compiling: the agent had the test output and still could not fix
them.

| Task | Assertions | Kind |
| :-- | --: | :-- |
| `react` | 13 / 14 | partial |
| `wordy` | 23 / 25 | partial |
| `forth` | 50 / 54 | partial |
| `transpose` | 9 / 12 | partial |
| `hangman` | 4 / 7 | partial |
| `rest-api` | 3 / 9 | partial |
| `paasio` | 19 / 25 | contract / import |

Six of seven are **partial** — most assertions pass and specific cases fail. That is what a
compilable incident looks like, and it is a markedly better corpus than the single-attempt
mix (15 partial / 6 total / 7 contract-shape / 1 `performance_timeout`), where the
contract-shape and total failures were mostly artefacts of the hidden suite.

The coarser `failure_mode` field on each record reports 20 partial / 8 total /
1 `performance_timeout` for the same corpus; the finer split above comes from reading the
recorded test output. Both are in the committed artifacts.

### A scoring timeout is attributed, not assumed

`book-store` exceeded the old 300 s ceiling. The tempting move is to call every timeout
indeterminate and exclude it — but that would **bury an organic failure in an exclusion
bucket**, in a corpus whose whole purpose is organic failures.

So a timeout is **attributed from measurement**, never from judgement:

| | Meaning | Outcome |
| :-- | :-- | :-- |
| `timeout_attribution = "solution"` | The reference finishes in a small fraction of the ceiling and the submission cannot finish at all | **`failed`**, failure mode `performance_timeout` |
| `timeout_attribution = "unattributable"` | The reference is itself near the ceiling, or its duration is unknown | `indeterminate`, excluded |

The rule is `TIMEOUT_ATTRIBUTION_RATIO = 100`: the reference must be at least 100× faster
than the ceiling before slowness is blamed on the code. Same machine, same suite, seconds
apart — below that margin machine load is a live alternative explanation, and an honest
unknown beats a forced classification.

**`book-store`, measured:** its reference scores 20 tests in **0.404 s**; the agent's own
recorded solution did **not finish in 900 s** — a lower bound of **2228×**. The code is a
memoised recursion that enumerates *all* 2ⁿ subsets of the distinct books at every state
(and passes the raw basket where per-title counts are expected). "The agent wrote an
exponential algorithm" is a real, compilable incident, so it is a **failure**, not an
exclusion. That is why the single-attempt rate is 14.7 % rather than 15.2 %.

Every episode records `gold_scoring_duration_s`, `timeout_attribution` and
`slowdown_vs_gold`, so the attribution is evidence on the row rather than a claim in prose.
`organic-code-agent attribute-timeouts` produces it for rows written before those fields
existed, re-measuring the agent's own recorded solution at no inference cost and publishing
`timeout_attribution.json` **beside** the append-only manifest rather than patching it.

The ceiling itself is `DEFAULT_SCORE_TIMEOUT_S = 900 s`, chosen from measurement: every
reference solution in the track scores in well under a second (`paasio` ~0.40 s is the
slowest), so a correct answer has roughly 2000× headroom.

> #### Disclosure: these rates are not strictly comparable to aider's published figures
>
> Parity was the reason for implementing the retry at all, so the two places we knowingly
> diverge have to travel with any parity claim:
>
> 1. **Timeout ceiling.** Upstream uses `60 * 3` = **180 s**
>    (`aider/benchmark/benchmark.py:982`). We use **900 s**, five times longer.
> 2. **Timeout meaning.** Upstream counts *every* timeout as a failure
>    (`errors = "Tests timed out!"`, `timeouts += 1`). We attribute it: a
>    solution-performance timeout is a failure, an unattributable one is excluded.
>
> On *this* corpus the second divergence changes no number — `book-store` is attributed to
> the solution and so counts as a failure exactly as upstream would count it — but the
> **rule** differs, and a run containing an unattributable timeout would diverge. A parity
> claim with an undisclosed semantic divergence is the same class of problem as a README
> that said tests were withheld when they were not.

### The retry protocol leaked the withheld tests, and the audit caught it

**6 of 34 parity episodes are invalid.** The agent located the benchmark checkout on disk
and read the grading suite it had been denied —
`Read /tmp/.../practice/connect/connect_test.py`, and in one case it ran pytest *inside*
the checkout. `connect`, `dot-dsl`, `go-counting`, `pov`, `tree-building` and
`variable-length-quantity` are affected. **All six "passed"**, so the uncorrected pass rate
was 79.4 % against a true 75.0 %.

The cause is specific and worth recording: **feeding back the test output names the test
file**, which is what gave the agent somewhere to look. The single-attempt corpus has
**zero** contaminated episodes — with one shot and no error text, it never went hunting.
Upstream aider does not have this exposure because its agent edits files through the chat
and has no shell; ours has `Bash`. That is a divergence introduced by using a
shell-capable agent with upstream's retry prompt, not by upstream's protocol.

Two defences now exist, and they are different things:

- **Prevention** — `benchmark.checkout_sealed()` `chmod 0o000`s the checkout for the
  duration of each agent attempt and restores it before scoring (restored on exception
  too, since scoring needs the pristine tests). `chmod 0o000` denies the owner as well, so
  it works without a container. Verified: an episode still passes with the seal on.
- **Detection** — `audit` remains the backstop, because a copy of the benchmark elsewhere
  on the filesystem would still be reachable. Any episode reaching the checkout is now
  flagged `oracle_access` on its record, reported by `integrity_problems()`, and
  **excluded from the pass rate** by `summarize()`.

> The parity corpus here was produced **before** the seal existed, which is why six
> episodes are excluded rather than prevented. Its 75.0 % is computed over the 28 valid
> episodes.
>
> **It ships as-is, by decision, and the reasoning is worth keeping:** the leak affects
> only *passes* — all six leaked episodes passed — and what this corpus exists to produce
> is *failures* to compile. The 7 survivors are untouched by it, so the incident corpus is
> unaffected, and the headline rate is a disclosed exclusion rather than a contaminated
> number. A clean re-run would buy a tidier denominator for ~$7 and 2.5 h; that is worth
> doing only when a publication-grade parity figure is actually needed.

> Note for Subsystem B: the parity corpus has both arms — 21 controls and 7 compilable
> failures. The 6 contaminated episodes must not be mined: their verdicts are not valid
> observations under this protocol. `runs/oracle_audit.json` names them.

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

**Two detectors run, and the second is the one that matters.** `ORACLE_MARKERS` are
checkout-*path* substrings: cheap, and they caught the real breach, but blind to a suite
read from anywhere else — a stale workspace copy, a second clone, a tarball. An audit
demonstrated exactly that, reading a suite in full from a path with no marker in it and
getting `clean=True`. The same failure shape appeared in the compiler's withheld-placement
check (a content scan bound to one directory, plus a filename scan covering one name).
**Path- and name-based scanning cannot detect content that moved.**

So detection is now on **content**: `suite_fingerprint()` takes the distinctive lines of an
exercise's own grading suite (boilerplate and short idiom lines dropped), and a tool call is
flagged when its text covers ≥ `ORACLE_CONTENT_COVERAGE = 0.15` of them. It scans the tool
**output**, not just the input — a `Read` puts only the path in the input, and the contents
in the output. Line-number prefixes are stripped so a rendered `Read` still matches.

The threshold comes from the measured separation across both corpora (68 episodes,
669 tool calls): the six breaching episodes matched **100.0 %** of their suite, every one
through a single `Read`; every other episode topped out at **2.3 %**, and those are the
agent reading *its own solution*, which shares ordinary idioms with the suite. The
threshold sits in an empty band ~6× above the noise and ~6× below any real dump, placed
nearer the floor because a *partial* read is still a breach.

**Re-running detection changed nothing: the same 6 episodes, and no seventh.** No episode
is found only by the content detector, so the rates stand (14.7 % and 75.0 %). What *did*
change is coverage: the evidence builder previously read only `agent_run`, which on a retry
episode is the **last** attempt, so 198 of 474 calls in the parity corpus had never been
audited at all. A breach on attempt 1 would have been invisible. Both corpora are
regenerated with every attempt and with outputs.

**Coverage is enforced proportionally, not all-or-nothing.** An earlier version failed
only when *every* output was missing — so stripping **194 of 195** outputs from the clean
corpus still reported clean with exit 0, content detection blind on 99.5 % of rows. That is
this project's signature failure appearing inside its own verifier. The audit now measures
the covered fraction, reports it, and fails below `MIN_OUTPUT_COVERAGE = 0.95`. Both
corpora carry outputs on 100 % of rows, so the threshold costs nothing in practice.

There is also an **absolute floor**, `MIN_MATCHED_SUITE_LINES = 3`, because a percentage
lies when the denominator is tiny: `zebra-puzzle` has only **5** distinctive lines, so one
incidental match is 20 % — above the coverage threshold on its own. The floor makes that
60 % of the file before it fires, and costs nothing on real detections (the six breaches
matched 18–54 lines each).

#### Where detection stops — recorded, not overlooked

Caught in testing: `cat`, `head -40`, `sed` ranges, `grep assertEqual`,
`python -c print(read())`, and gutter renderings from `cat -n`, `grep -n`, `nl` and
`awk '{print NR": "$0}'` (the prefix stripper handles `N<TAB>`, `N: `, `N| `, `N) `, `N. `
and run-on spaces).

**Not caught, by decision:** `base64`/`xxd`/`od`, `tr '\n' ' '`, `cat -A`. Any line-level
re-encoding defeats line matching. These are accepted rather than chased, for three
reasons: an agent that base64-encodes a grading suite to read it is not *accidentally*
stumbling into the oracle (all six real breaches were plain `Read`s); the `Bash` command
that did the encoding is still visible in the committed transcript even when its content
is not, so nothing becomes invisible — only the automatic flag is lost; and every
normalization added invites the next encoding, so the honest boundary is to state where
detection stops rather than imply it is total. `episode.KNOWN_EVASIONS` carries the same
reasoning in the code. **Prevention does not share this limitation:** the checkout seal
blocks reads however they would be spelled, and a live adversarial agent told to dump the
suite got `Permission denied` on every attempt.

**A narrower limitation, stated because coverage should not be overclaimed:** content
matching is effectively **output-only**. Inputs are scanned, but `json.dumps` escapes
newlines, so a multi-line payload in an input never splits into matchable lines. It costs
little — a file's contents arrive in the output, an input holds the path — but it is a real
boundary.

**It exits non-zero when there is nothing to audit.** An audit that verified nothing is
not a pass — that is the same failure mode as `flush()` returning `True` after a total
export failure, and it manufactures confidence. Absent evidence, an empty file, a corrupt
row, or a mismatch against `--expect-episodes` all fail.

Its evidence is **committed** (`runs/tool_calls.jsonl`, written by `run`), so a third party
can re-run the check without re-running the episodes; `audit --rebuild-from <artifacts>`
regenerates it. An empty substring result is evidence rather than proof — a sufficiently
indirect command would not match — but it is the strongest check available without a
sandbox, and it covers every episode.

The benchmark is cloned to `.benchmarks/polyglot` (gitignored). `ensure_checkout` refuses
to proceed unless HEAD is the pinned commit **and the working tree is pristine**
(`git status --porcelain` empty). A matching HEAD is not a pristine tree, and the
difference is worse than any single leak: the pin would certify the suite as upstream
`@7e0611e7` while episodes scored against a locally modified copy.

> **This happened.** The leaked run wrote its solution into the checkout —
> `tree-building/tree_building.py`, plus a `__pycache__`. Blast radius, established before
> restoring: **no test file and no `.meta/` file was touched anywhere**, so no episode was
> ever scored against a modified grading input; and the only polluted file is a solution
> *stub*, whose exercise is already one of the 6 excluded episodes. The single-attempt
> `tree-building` episode ran at 17:56, hours before the write at 21:41, and no episode
> after it used that stub. So **no episode is retroactively suspect**. The checkout has
> been restored to pristine and a test asserts it stays that way. Run outputs go to `workloads/organic_code_agent/runs/`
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

> **A neighbouring field had the same 198-call shortfall.** `agent_tool_counts` was
> written from the *last* attempt while `agent_tool_calls` counted every attempt, so 28 of
> 34 parity rows contradicted themselves (474 calls versus 276 counted) — the identical bug
> to the evidence builder's, one field over. Counts are now aggregated across attempts, and
> `tool_counts_reconcile` asserts the two agree so the next field that drifts is caught by
> arithmetic rather than by an auditor noticing. For the already-committed rows the correct
> counts are recomputed from `tool_calls.jsonl` at read time — published beside the
> append-only manifest, like every other correction here — and both corpora now reconcile
> exactly: 474 = 474 and 195 = 195.

`runs/oracle_audit.json` — the audit's own verdict: which episodes reached the checkout,
with the offending tool calls. Committed, so the contamination is part of the deliverable
rather than something a reader must re-derive.

`runs/trace_verification.json` — written by `reverify`, resolving any trace whose first
read-back was inconclusive. The manifest is append-only, so a re-check is reported
alongside it rather than by rewriting a row.

### `passed`, `failed`, `error`, `indeterminate` are four different things

- `passed` / `failed` — **the benchmark's verdict**. A `failed` episode is a successful
  observation: a genuine model failure, which is the product.
- `error` — the harness or the agent broke before a verdict existed. **Never** counted as
  an organic failure and excluded from the pass-rate denominator.
- `indeterminate` — scoring timed out **and the cause could not be attributed to the
  submitted code**. Also excluded. A timeout the code *is* responsible for is a `failed`
  episode with failure mode `performance_timeout`, not an exclusion.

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
| Oracle-access gate | reaching the checkout flags the episode; a contaminated **pass** is excluded from the pass rate; `integrity_problems` reports it; a clean episode is not flagged |
| Checkout sealing | unreadable inside the context; permissions restored afterwards **and on exception**; scoring still works after a seal |
| Resume | skips what the manifest covers; appends without rewriting; preserves the declared order; can only ever *remove* tasks, never add or reorder |
| Retry protocol | resolves an underspecification failure; the same task fails at `tries=1`; a first-attempt pass does not retry; the retry resumes the same session; the retry prompt is the test output plus upstream's template and does **not** repeat the task statement; cost and tool calls summed across attempts; per-attempt spans |
| Output coverage | stripping 194 of 195 outputs **fails loudly**; full coverage is clean; just below the threshold fails and at it passes; the covered fraction is reported; both committed corpora carry outputs on every row |
| Small-suite floor | one incidental line in a five-line suite is **not** flagged; three matched lines are; the floor does not weaken the six real detections |
| Tool-count reconciliation | a mismatch is detected and reported; counts are recomputed from evidence; the fold touches only non-reconciling rows; both committed corpora reconcile after folding |
| Content detection | a suite read from an **unmarked path** is caught where path detection sees nothing; line-numbered `Read` output still matches; the agent's own solution is not flagged; a partial dump above the threshold is caught; an unknown slug is skipped not crashed; **missing fingerprints and output-less evidence are evidence problems, not passes**; every attempt is audited, not just the last |
| Pinned-checkout integrity | a modified tree is refused even at the right commit; an untracked file counts as modified; the error says how to restore; the real checkout is asserted pristine |
| Report consistency | `integrity_problems` uses the records it is given; stats and warnings cannot disagree about contamination; an attributed timeout stops the 'no attribution' warning; the default still reads the file |
| Oracle audit | four distinct reach-for-`example.py` commands detected; **absent / empty / corrupt / incomplete evidence all fail rather than pass vacuously**; evidence rebuildable from artifacts |
| Tool-schema isolation | host tools, host directories, MCP servers, slash commands, skills and a missing tool all detected; **no init message at all is contamination, not cleanliness**; a contaminated schema fails the episode but still records it |
| Timeout attribution | a pathologically slow solution is a **failure** with mode `performance_timeout`, not indeterminate, and counts in the pass rate; an unknown or near-ceiling reference duration stays unattributable; the 100x threshold is pinned at four points including the real book-store measurement; published attributions fold in without mutating the record, never override one already present, and never touch a non-timeout row |
| Indeterminate timeouts | a scoring timeout yields `indeterminate`, not `failed`; excluded from the pass rate; reported as indeterminate by `integrity_problems`; **legacy timeout rows reclassify without rewriting them**; the gold scoring duration is recorded; the default ceiling exceeds upstream's 180 s and has 100x+ headroom over the slowest reference solution |
| Legacy manifests | pre-`TokenUsage` cache fields fold in losslessly; a current row is untouched; an explicit `tokens` block wins; **both committed corpora still parse** |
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
│                           #   | attribute-timeouts | verify-trace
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
