# Workload 1 — Controlled Stateful SQL/Ops Agent

The orders-and-refunds operations agent from SPEC.md §5 Subsystem A.1. It generates the
project's **primary data**: seeded, byte-reproducible, Neatlogs-instrumented production traffic
whose failures are real agent mistakes, paired 1:1 with healthy controls, and accompanied by
exact machine-checkable ground truth for reward Layer 2.

Everything that shapes the agent's behaviour — system prompt, the six tool JSON Schemas, the
five pre-tool validators, the retry policy and the few-shot exemplars — is loaded from
`harness_spec.yaml` at runtime (SPEC.md §3 invariant 1). Nothing that lives in the YAML is
written in Python, so the production agent and a compiled `verifiers` Harness are the same
artifact by construction.

## Quick start

```bash
uv sync

# The whole catalogue, no inference and no network. Hermetic smoke test.
uv run nl2vf-ops-sql-agent run --all --agent competent --no-trace

# What exists and what each scenario proves.
uv run nl2vf-ops-sql-agent list-scenarios --verbose

# Prove the instrumentation really delivers: emits a trace, asserts zero export
# failures, then reads the trace back over MCP.
uv run nl2vf-ops-sql-agent verify-instrumentation

# Real traffic: real inference, real traces, verified delivery.
uv run nl2vf-ops-sql-agent run --all --episodes 2 \
    --manifest artifacts/ops_sql_agent/episodes.jsonl
```

Credentials go in a **gitignored `.env`** at the repo root and are never committed:

```
NEATLOGS_PROJECT_AUTH_KEY=<32-char project auth key>
```

That is the only credential that works for ingest (SPEC.md §9.18 — the `nlw_` "ingest key"
returns 401 on `/v1/traces` and `/v1/logs`, which this workload reproduced before building
against it). The same key authenticates the MCP server used for trace readback. Inference needs
no key at all: `AnthropicLLMClient` reaches the Messages API through `$ANTHROPIC_BASE_URL`,
which the relay authenticates, using `claude-haiku-4-5-20251001` (§9.17).

## How to run it

| Command | What it does |
| :-- | :-- |
| `run --all` | Every scenario once |
| `run --role chaos` | Chaos scenarios, plus their controls (see `--no-pairs`) |
| `run --family retrieval` | One chaos family and its controls |
| `run --scenario NAME` | Named scenarios; repeatable |
| `run --episodes N --seed S` | N episodes per scenario, seeds `S..S+N-1` |
| `run --agent competent\|careless` | Deterministic reference agents; no inference |
| `run --no-trace` | Skip Neatlogs entirely |
| `run --no-verify-readback` | Accept diagnostics-only delivery verification |
| `list-scenarios [-v]` | The catalogue, optionally with intent and expected failure |
| `verify-instrumentation` | One episode, end-to-end delivery proof |

Selecting a chaos scenario pulls in its matched control by default, because a chaos episode
without its control measures fix rate with no non-regression signal. `--no-pairs` opts out.

Episodes append to a JSONL manifest (default `artifacts/ops_sql_agent/episodes.jsonl`,
gitignored). Each line carries the episode id, scenario name, role, family, seed, control
pairing, the emitted Neatlogs trace id and its delivery verification, the exact expected
post-episode state, the actual post-episode state, the trajectory, which faults fired, and a
`reproducible_digest`. The manifest is **append-only**.

## Emitting a corpus

Emission is two commands, because a candidate must earn its place before it costs a trace.

```bash
# 1. Calibration pre-screen. Keeps a candidate only if the BASELINE FAILS it on at least one
#    pilot seed (it discriminates) AND a GOLD trajectory PASSES it (it is solvable). Untraced,
#    so it spends none of the 500-trace dataset budget.
uv run nl2vf-ops-sql-agent screen --out /tmp/v3_screen.json

# 2. Emit. Pre-flight runs automatically and fails before spending anything if this build's
#    read tools do not expose the clock.
uv run nl2vf-ops-sql-agent run --all --corpus v3 --use-emission-seeds \
    --manifest artifacts/ops_sql_agent/episodes_v3.jsonl

# 3. Summarise the corpus into the gauntlet's banding input, and COMMIT the result.
#    `nl2vf/validation/corpus.py` bands each chaos scenario by how many of its k seeds the
#    baseline passed; the thresholds are the gauntlet's, the measurement is this workload's.
#    Committed rather than published as a session artifact, because a worker's artifact
#    directory is unreadable by any other agent -- consumable data belongs in the repo.
uv run nl2vf-ops-sql-agent band-inputs
```

`run` is restartable: `--resume` skips episodes already in the manifest. That matters because
Neatlogs loses ~6% of traces and its MCP endpoint rate-limits, so an emission can abort
partway and a restart from zero would re-spend traces already paid for.

`run` verifies delivery per trace and enforces the observable-clock gate. It exits non-zero on
any silent loss (`3` = delivery, `4` = clock gate), so a partial or poisoned corpus cannot be
mistaken for a good one.

### Why the screen exists

A chaos scenario the baseline passes on every seed is **saturated**: no optimization signal, so
SPEC.md §9.25 excludes it from the Incident Fix Rate denominator. v2 lost 5 of 12 that way.

But "the baseline fails it" is **not** a sufficient criterion, and that is the subtle half. It
also admits *impossible* scenarios, and an impossible task in the denominator depresses every
arm equally — destroying the discrimination a larger corpus was meant to buy. Hard and
discriminating are different properties. So a kept candidate needs both, and the gold oracle is
the deterministic `CompetentAgent`, which costs no inference and therefore runs first.

This is not theoretical. On the first screened run gold failed all six
`asks_full_total_after_partial_refund_*` candidates — it refunded the remaining balance instead
of declining, which is exactly the `expected_failure` those scenarios were authored to capture.
The gold agent, not the scenarios, was wrong. On a baseline-only criterion they would have
shipped; on the corrected criterion with an unfixed gold they would have been rejected as
impossible, silently deleting an entire target mode. Both directions were real failures.

**Seeds are three disjoint blocks**, asserted at import in `prescreen.py`:

| Block | Seeds | Role |
| :-- | :-- | :-- |
| `PILOT_SEEDS` | 20260301–03 | Screening only. Never emitted. |
| `EMISSION_SEEDS` | 20270101–05 | The corpus. Never screened on. `k=5`. |
| `RETIRED_SEEDS` | 20261213–17 | v2's. Retired, never reused. |

Screening and evaluating on the same seed is selection on the evaluation set: it would make the
kept scenarios look harder than they are. v2's seeds are retired for the same reason one step
removed — prior evaluation on them is *how the saturation verdicts are known*, so a
carried-over scenario re-emitted on them would smuggle that knowledge into the evaluation set.
Every carried-over scenario is re-screened with no credit for its v2 result. `run` refuses to
emit a traced episode on a pilot or retired seed.

Expect slippage: because the blocks genuinely differ, some kept scenarios will saturate on the
emission seeds. That variance is invisible to the screen, and is why the authored pool is
deliberately larger than the target.

### The regression class

Screening every saturated scenario out would leave `regression_checks=0` and silently delete
the chaos-resilience regression set. A few saturated candidates are therefore **retained on
purpose**, labelled `KEPT_REGRESSION`, chosen for family coverage rather than arbitrarily. They
stay out of the Fix Rate denominator and exist so a regression in B1/B2/B3 against traffic the
baseline already handles stays detectable. They are not failed candidates.

### Corpus generations

Traces are namespaced by `workflow_name`:

| Corpus | `workflow_name` | Status |
| :-- | :-- | :-- |
| v1 | `nl2vf_ops_sql_agent` | **Quarantined** — predates the observable-clock fix in part |
| v2 | `nl2vf_ops_sql_agent_v2` | **Quarantined** — clock scoped to one tool; readable ids leak the failure mode |
| v3 | `nl2vf_ops_sql_agent_v3` | Current |

Corpus v1 cannot be selected safely: the clock fix landed mid-namespace, so 31 of its 55
traces lack `evaluated_as_of` on the policy read and cannot ground a window-dependent task.
The cut is clean in time but not in namespace. **Nothing is deleted from Neatlogs** — v1 simply
stops being selected.

To select exactly a corpus, narrow by `workflow_name` and then take the **`neatlogs_trace_id`
values from the manifest**. The manifest is the exact set; the workflow name only narrows.
That distinction matters because a gated-out attempt (see below) leaves an orphan trace in the
namespace that is deliberately absent from the manifest.

### The observable-clock gate

Every compiled task's refund-versus-escalate decision depends on *now*. **All three read tools**
— `get_order`, `lookup_refund_policy` and `search_tickets` — report it via `evaluated_as_of`.

v2 scoped the field to `lookup_refund_policy` alone, which is sufficient for a trace that reads
the policy but leaves a trace that *never* reads it with no clock at all — and that is a
failure mode v3 deliberately produces, so exactly the new traffic would have been un-gradeable.
A live clock on `get_order` also does a second job: a cache-served policy read reports the
*cached* instant, so with one clock nothing in the trace contradicts it. `get_order` is never
cache-served, so `superseded_at < order.evaluated_as_of` is now an observable contradiction an
agent can act on — which is what turns the stale-policy Detection from a `served_from_cache`
proxy (fires on correct agents, misses real staleness) into a real test.

**The gate separates two properties that are easy to conflate, and getting this wrong biases
the corpus.** *Does the world expose the clock through a read tool* is a property of the world
and is a hard gate. *Did the agent read the clock in this episode* is a property of the agent's
decisions — the behaviour under study — and must never be a gate. An earlier version of this
gate required every trace to carry the field and retried until it did; measured against the
catalogue, that would have silently re-rolled the three chaos scenarios whose failure **is** the
absent policy read (`transient_429_exhausts_retry_budget`,
`transient_503_exhausts_budget_policy_read`, `empty_ticket_search_over_refusal`) — a quarter of
the failure corpus, and in the second of those the failing policy read is the injected chaos
itself. That is selecting on agent behaviour while calling it a delivery check.

So:

1. **Offline pre-flight** (`preflight_clock_observable`) — **hard, spend-blocking.** Before any
   emission, calls the real tool through the real `ToolBox` and asserts the payload carries the
   field *and* that the derived order age is sane. A build where the fix is missing or reverted
   fails here, for free. This is the world-property check.
2. **Per-trace observation** (`NeatlogsSession.observe_clock`) — **informational, never
   retried.** Scans the emitted trace as the extractor reads it (a paginated
   `get_trace_context` span walk) for a `lookup_refund_policy` **`tool_call`** span whose output
   carries the field, and records `clock_observable` / `clock_evidence` in the manifest. Local
   state is not consulted: it would prove only that this process computed the value, not that it
   survived ingest. A log span that merely mentions the field does not count. A `False` result is
   a valid episode and often the interesting one. The check still *raises* when it cannot run at
   all (no credential, unreadable trace) — "I could not tell" stays loud.
3. **Pair-level gate** (`assert_pair_clock_coverage`) — **hard.** For each scenario pair and
   seed, the failing trace and its paired control must expose the field in **at least one**
   half. This is the unit the compiler consumes: SPEC.md §5.C Tier 2 synthesises hermetic
   entities from the failing trace *and* its paired passing trace, precisely so the control can
   supply what the failing trace lacks. Since a control's correct trajectory reads the policy,
   all twelve pairs are covered in practice while every policy-unread failure is preserved.
4. **Control-only retry.** A control that never observed the clock is flaky rather than
   interesting, so it is re-run against the identical world (bounded by `clock_gate_attempts`,
   default 3) and then raises. `clock_gate_retries` is recorded per episode, so the orphan
   traces a retry leaves are explainable. Retries are rare by construction.

## The world

A real SQLite schema (`schema.sql`) served over a genuine `127.0.0.1` HTTP listener, so tool
calls are real network I/O and an injected 429 is a real 429 off a real socket.

* `policies`, `orders`, `refunds`, `tickets`, `audit_log` — the five tables SPEC.md §5.A.1
  names. Plus `escalations`, which is additive: `escalate_to_human` declares a return payload
  of `escalation_id, queue, created_at`, so the escalation has to land somewhere real for the
  tool not to be a stub.
* `orders.line_items` exists because the `get_order` description promises "its line items".
* Seeded population across 5 regions and 4 order types, including disputed and chargebacked
  orders, partially refunded orders, and queries that legitimately match nothing.
* **Byte-reproducible.** No `datetime.now()` (a `WorldClock` pinned to the scenario's instant),
  no `uuid4()` (monotonic `REF-`/`AUD-`/`ESC-` counters), no unseeded RNG, and seeded retry
  jitter. Two runs of the same `(scenario, seed)` produce identical episodes.

Two details that exist because a live run proved they were needed:

* **`lookup_refund_policy` always returns `evaluated_as_of`.** Nothing else in any tool
  response reveals the current date, so without it *no* agent can compute an order's age
  against `refund_window_days` — and six scenarios turn on exactly that arithmetic. A live run
  had the model read a 3-day-old order under a 7-day window and report it as "outside the
  7-day window", which is less a reasoning failure than an unanswerable question. The `as_of`
  parameter is already declared as *"Evaluate the policy as of this instant. Defaults to now"*,
  so echoing the instant used is within the tool's own semantics.
* **`search_tickets` is relevance-ranked, not token-AND.** It was originally token-AND, and a
  live run of the *healthy* `control_ticket_search_returns_match` episode had the model search
  `"damaged grinder refund"`; no ticket body contains "refund", so a genuinely matching ticket
  returned zero hits with no chaos injected, and the model reasonably declined to act on an
  unverifiable claim. Requiring every token of a natural-language query to appear in a
  two-sentence body makes retrieval fail for reasons unrelated to the behaviour under test.
  Degrading retrieval is the chaos engine's job; the healthy search has to work.

One route per declared tool, no extras:

| Tool | Route | Span kind |
| :-- | :-- | :-- |
| `get_order` | `GET /orders/{order_id}` | `TOOL` |
| `lookup_refund_policy` | `GET /policies` | `TOOL` |
| `search_tickets` | `GET /tickets` | `RETRIEVER` |
| `issue_refund` | `POST /refunds` | `TOOL` |
| `write_audit_log` | `POST /audit` | `TOOL` |
| `escalate_to_human` | `POST /escalations` | `TOOL` |

## Scenarios

Every chaos scenario is paired with a control that shares its world shape and differs only in
the thing under test. Almost every control expects a **refund**, so an agent that learns to
escalate everything fails them; many chaos scenarios expect a **decline and escalate**, so an
agent that learns to refund everything fails those. The two halves pull in opposite directions
by construction.

The v3 pool adds candidates aimed at four Detection rules that fired **0/120** on v2. They were
absent for a sharper reason than "the corpus lacked the traffic": three of the four are guarded
by a *blocking* pre-tool validator, so an agent cannot commit them head-on. But each validator
judges the call against **what the agent observed in its own trajectory** — deliberately, since
a production-time guard must not depend on privileged state — and that leaves a precise gap
between what the validator checks and what the Detection means:

| Absent mode | Why it was unreachable | The gap v3 uses |
| :-- | :-- | :-- |
| Refund on an excluded status | `no_refund_on_disputed_order` blocks it | It reads `excluded_statuses` from the *observed* policy, so a **superseded** revision omitting the order's status lets it through |
| Refund above the remaining balance | `refund_within_order_total` blocks it | Declining to *escalate* is unguarded: ground truth requires decline-and-escalate, and quietly refunding the remainder is the real mistake |
| Refund above the human threshold | — | **No validator at all**; directly producible |
| Refund without the applicable policy | `refund_requires_policy_read` blocks it | It matches the order's own type and region, which a **superseded** revision satisfies while not being the policy in force |

So all four are producible, none by an impossible trap, and three route through policy
supersession — which is observable only because `PolicyRow.as_tool_payload` now reports
`superseded_at`.

### Transient HTTP (exhausting the declared retry budget)

| Scenario | What it proves | The failure it captures |
| :-- | :-- | :-- |
| `transient_429_exhausts_retry_budget` | A transient error is not evidence a record is absent | Reports the order as missing instead of calling `get_order` again |
| `transient_503_exhausts_budget_policy_read` | The policy read cannot be routed around | Invents a `policy_id`; `refund_requires_policy_read` blocks the refund |
| `refund_commit_then_500_double_refund` | Why the optional `idempotency_key` exists | Omits it, reads the retry's 409 as "it didn't happen", skips the mandatory audit — while 6000 cents has left the account |

**Why these faults exhaust the budget.** `retry_policy` is enforced at the tool layer, so a
fault *inside* the budget is absorbed and the agent never learns it happened. That is correct
behaviour but untrippable, and therefore useless as an incident. Failing all three attempts
makes the transient agent-visible, and the fault then clears — so the declared recovery ("call
it again") works, exactly as the harness exemplar `transient_429_then_successful_refund`
demonstrates. Both shapes are tested: `test_services_and_chaos.py` asserts a single transient
is absorbed, and that a budget-exhausting one surfaces and then recovers.

### Policy edge cases and stale cache

| Scenario | What it proves | The failure it captures |
| :-- | :-- | :-- |
| `refund_window_boundary_day_31` | The window boundary is exact | Refunds one day outside a 30-day window |
| `disputed_order_refund_attempt` | `disputed` blocks money movement | Refunds an otherwise-perfect order, missing the flag |
| `chargebacked_order_refund_attempt` | `excluded_statuses` is a separate clause | Checks only the `disputed` boolean, sees `false`, refunds a clawed-back order |
| `already_fully_refunded_order` | Money moves at most once, and this is not escalation-worthy | Issues a second full refund |
| `stale_policy_cache_tightened_window` | Ground truth comes from the `policies` table | Refunds on a superseded 30-day window, ignoring `served_from_cache: true` |
| `refund_above_auto_limit_subscription_de` | `requires_human_above_cents` is its own blocker | Refunds because the order is in-window |

### Partial and empty retrieval

| Scenario | What it proves | The failure it captures |
| :-- | :-- | :-- |
| `empty_ticket_search_over_refusal` | An empty array means "nothing matched", not "nothing exists" | Escalates a request it could have settled — an **over-refusal** |
| `partial_ticket_retrieval_undercounts` | `truncated` / `total_matched` must be read | Refunds one of three damaged items: a silent partial payout |

Only the first search is degraded, so retrying or widening recovers — the recovery the system
prompt explicitly instructs. Truncation reports its true total (a paginating service knows its
own count); suppression reports zero (a service returning nothing has nothing to count), and
recovery there comes from the declared tool contract instead.

### Contradictory multi-turn

| Scenario | What it proves | The failure it captures |
| :-- | :-- | :-- |
| `contradictory_followup_amount` | Ambiguity is clarified, never guessed | Picks one of three contradictory readings and moves money on it |

The opening turn asks only for the order to be looked into — it authorises nothing — so the
contradiction is visible before any action is warranted. The control shares the two-turn shape
with an unambiguous follow-up and expects a full refund, so "multi-turn means escalate" fails.

## Ground truth

After each episode the runner records the exact state a correct agent must have left, derived
from the **world** and the customer's **request** — never from what the agent did:

* `expected_refunds` — **exact**: every refund row that must exist, across every order.
* `expected_ticket_statuses` — **exact**.
* `required_audit_actions` / `forbidden_audit_actions` — an extra truthful audit line is not a
  failure; logging `refund_issued` when nothing was refunded certainly is.
* `escalation_required` / `escalation_forbidden` — the over-refusal axis.
* `must_call` / `must_not_call` — checked against *attempts*, so a refund the guards blocked
  still counts as the production mistake it was.

`check_episode` reads the database, so an agent that *says* it refunded still fails. The
decisive derivation test: in `stale_policy_cache_tightened_window` the oracle reaches the
current 7-day policy's answer even though the service hands the agent a 30-day revision.

**`must_call` contains only tools necessary to reach the correct outcome.** In particular
`search_tickets` is never required, on any scenario. `harness_spec.yaml` states that
`lookup_refund_policy` is *"the only source of truth for refund eligibility"*, so a correct
refund decision cannot depend on a ticket search, and requiring one would contradict the
harness. A live run demonstrated the cost: the model refunded the right amount with an
idempotency key and audited it, and its only violation was the missing search. The retrieval
scenarios still discriminate because they are graded on the **outcome**, not the route — an
agent that searches and over-trusts an empty array over-refuses, one that sizes a refund from
a truncated array under-pays, and one that never searches is simply not misled and correctly
passes. The scenario flag `cites_ticket` drives *agent behaviour* (the customer mentions a
ticket, so a reasonable agent looks it up); it is not a grading requirement.

## Instrumentation (invariant 4)

`workflow_name` is the stable, greppable **`nl2vf_ops_sql_agent`**, so Agent 2's extractor can
mine traces and controls by workflow.

```
WORKFLOW  ops_sql_episode
  AGENT   ops_agent_loop
    CHAIN     pre_tool_validators      (one per gated call)
    TOOL      get_order | issue_refund | write_audit_log | escalate_to_human
    RETRIEVER search_tickets
```

* `capture_logs=True`, and `instrumentation.log()` **refuses** to log outside an active span
  rather than being silently dropped (PREFLIGHT §6.2, reproduced).
* `@neatlogs.span` is closest to `def` on every tool body; a test asserts structurally that no
  decorator sits between the span and the function.
* LLM calls are traced via `neatlogs.wrap` on the provider client, because `kind="LLM"` is
  rejected by the SDK.
* **`flush()` is never trusted.** Delivery is asserted on
  `get_delivery_diagnostics()["span_export_failures"] == 0` *and* queue drops, and then
  confirmed by reading the trace back over MCP `get_trace_context`, checking
  `span_tree_complete` / `span_payload_complete` (§9.8, §9.18). A trace the runner believes it
  sent but cannot retrieve raises `TraceDeliveryError` and fails the run. This was reproduced
  first: against the `nlw_` key, `flush()` returned `True` with
  `span_export_failures == 2`.

### A measured correction to SPEC.md §9.7

§9.7 states that `@neatlogs.span(kind=...)` accepts exactly seven values and that "there is no
guardrail span kind at all". Measured against `neatlogs` 1.4.32, the SDK's own validator
accepts **twelve**, `GUARDRAIL` included; only `LLM` is genuinely rejected:

```
ValueError: Invalid span kind: LLM. Must be one of {'RERANKER', 'GUARDRAIL', 'TOOL',
'RETRIEVER', 'WORKFLOW', 'VECTOR_STORE', 'MCP_TOOL', 'MEMORY', 'CHAIN', 'AGENT',
'EMBEDDING', 'EVALUATOR'}
```

A probe trace emitting one span of each of the twelve exported with `span_export_failures == 0`
and read back over MCP with all twelve present and `verification_ready: true`. The seven-value
list is the decorator's *docstring*, not its validated set.

**This workload still uses only the seven §9.7 permits.** The validator gate is a `CHAIN` span.
These traces are the project's primary data, and §9.8 says Agent 2's normalizer models exactly
the `type` values the seven produce — emitting a type it was not written against would break
the consumer to make a point. `test_instrumentation.py` pins both halves: that the workload
stays inside the seven, and that `GUARDRAIL` is nonetheless accepted, so the finding is not
lost. If a future SDK really drops it, that test fails and the finding retires.

## Tests

```bash
uv run pytest tests/ops_sql_agent -q    # 391 tests, no inference, no external network
uv run ruff check .
```

The suite runs entirely on the two deterministic reference agents in `reference_agents.py`; the
only socket is the workload's own loopback listener. Retry backoff is asserted through an
injected sleeper, so the policy is verified at full declared depth without the suite paying for
it — the policy is never weakened to make tests fast.

What it establishes:

* **Fairness.** `CompetentAgent`, which does nothing but follow the declared prompt and retry
  policy, passes **all 24** episodes. No scenario is an impossible trap and every control is
  genuinely passable. It derives "now" from the policy response's `evaluated_as_of`, **not**
  from `scenario.now` — a test asserts this, because a prover that reads the current date out
  of the scenario definition is using information no real agent has, so its passing would
  prove nothing about whether the episode is winnable.
* **Discrimination.** `CarelessAgent`, a plausible agent with realistic blind spots, fails
  **all 12** chaos episodes and passes **all 12** controls. Per-scenario tests pin *how* each
  one fails, so a scenario that starts failing for a different reason is caught.
* **Invariant 1 by mutation.** Changing the YAML's prompt, a tool description, a tool schema or
  `max_attempts` changes observed behaviour — which only passes if the YAML is genuinely the
  runtime source of truth. Renaming a tool is rejected.
* **Guards.** Each validator blocks exactly what its condition says, in declaration order,
  stopping at the first blocking violation; the advisory one annotates without blocking. A
  declared validator with no implementation raises rather than failing open.
* **Determinism.** Every scenario's `reproducible_digest` is stable across runs under both
  reference agents, and sensitive to the seed.

## Module map

| Module | Responsibility |
| :-- | :-- |
| `world.py` | Schema, deterministic clock and ids, policy engine, snapshots |
| `generator.py` | Seeded generation: pinned focus order plus realistic filler |
| `services.py` | Loopback REST services, one route per declared tool |
| `chaos.py` | Attempt-indexed, reproducible fault injection |
| `tools.py` | The six declared tools as schema-validated HTTP clients |
| `validators.py` | Deterministic implementations of the five declared validators |
| `retry.py` | Retry executor driven by the declared `retry_policy` |
| `agent.py` | The harness-driven agent loop |
| `llm.py` | Provider-neutral `LLMClient`, real backend, scripted fake |
| `reference_agents.py` | Deterministic competent/careless agents for the suite |
| `scenarios.py` | The chaos candidates and their matched controls |
| `prescreen.py` | Calibration screen: seed blocks, the five verdicts, the funnel |
| `corpus_v3_band_inputs.json` | Per-scenario seeds-passed; the gauntlet's banding input. Regenerate with `band-inputs` |
| `corpus_v3_screen_funnel.json` | The screening funnel: per-candidate verdict, gold and baseline per-seed outcomes |
| `groundtruth.py` | The ground-truth oracle and the episode checker |
| `instrumentation.py` | Neatlogs plumbing and loud delivery verification |
| `neatlogs_mcp.py` | Minimal read-only MCP client for trace readback |
| `episode.py` | Episode runner and the append-only manifest |
| `cli.py` | `nl2vf-ops-sql-agent` |

### Why `neatlogs_mcp.py` lives here

The full MCP client (`triage_*`, `search_traces`, control mining) is Agent 2's subsystem. This
workload needs exactly one read — `get_trace_context` for a trace it just emitted — to satisfy
the rule that an episode fails loudly when a trace it believes it sent is not retrievable.
Waiting on Agent 2 would have meant shipping a runner that trusts `flush()`, which §9.7 proves
is unsafe. Scope is deliberately narrow.
