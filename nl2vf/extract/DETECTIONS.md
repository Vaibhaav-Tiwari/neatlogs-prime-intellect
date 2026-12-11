# The Detection gap: investigation and proposed rules

**Status: investigation only. Nothing in this project has created, mutated or activated a
Detection.** Every probe below used a read-only MCP tool (`list_detections`,
`get_detection_capabilities`, `get_detection_status`, `get_detection_trend`,
`preview_detection`, `triage_*`) or the credential-free offline OpenAPI contract
(`neatlogs schema`). `preview_detection` declares `readOnlyHint: true, idempotentHint: true`
and its own contract is "dry-run … **without saving it**", which is why it was safe to use.

Measured 2026-12-10 against project `4df87b45-4746-48ac-9663-a1c05ed7bcdd`.

## Why this matters

Two things depend on real Detections, and neither can work today:

- **Reward Layer 1 is defined as Detection parity.** With no Detection that discriminates agent
  failure on `nl2vf_ops_sql_agent`, Layer 1 has nothing to translate.
- **Gate 2A compares rescored traces against production labels.** With no discriminating
  Detection there is no production label to disagree with, so the gate cannot fail — which
  makes passing it meaningless.

Measured state: 15 active Detections. Eleven are `curator-*` `code` detections bound by their
own descriptions to third-party workflows. Of the four project defaults, the only one that ever
fires on our 55 traces is `Execution Failed` (8 traces) — and it marks the **injected** HTTP
429/503, not an agent mistake.

---

## (a) What can author a Detection at all

Two surfaces exist. They differ in which engines they accept, which is decisive for us.

| Surface | Credential | Engines | Verdict |
| :-- | :-- | :-- | :-- |
| **MCP `create_detection`** | project auth key (the one we hold) | `classifier`, `regex`, `conditional`, `pii` | **Works, but cannot author what we need** |
| **Public API `POST /api/v1/public/detection-authoring`** | OAuth user token (`nloa_`) or scoped service account | `classifier`, `regex`, `conditional`, `pii`, `custom_trained`, **`code`**, **`trace_rules`**, `decision` | **Right engines, credential we do not hold** |

`get_detection_capabilities` states the authoring route explicitly:
`{"endpoint": "/api/v1/public/detection-authoring", "authentication": "scoped service account"}`,
and the tool's own description says "Automated product mutations use a scoped service-account
Public API authoring route; **this tool grants no write permission**."

**The blocking fact:** our failure modes are arithmetic comparisons *across two different spans*
(an order's age against the policy window that was read in a different tool call). That needs
the `code` engine, or at a stretch `trace_rules`. Neither is in MCP `create_detection`'s `type`
enum, and the `conditional` engine cannot help — its entire field vocabulary is per-span scalar
metadata:

```
latency, status, guardrails_passed, has_guardrails, total_tokens, prompt_tokens,
completion_tokens, cost, model, provider, tool_name, error_type, error_message,
span_type, span_name, framework, user_id
```

with operators `= != > <` (number), `= != contains is_empty is_not_empty` (string),
`= != in` (enum). **There is no field for a span's input or output payload**, so no
`conditional` can read `disputed`, `refund_window_days` or `amount_cents`. `regex` *can* see
input/output text, but cannot compare two numbers from two spans.

So the honest answer: **authoring the Detections this project needs requires the Public API
authoring route, and the Public API is unreachable with every credential we hold (SPEC.md
§9.12, §9.18).** This is a credential blocker for a human, not an engineering problem.

> **Invariant 6 warning.** MCP `create_detection` is annotated `readOnlyHint: false` and its
> description — "Create a detection in this project and start a 14-day backfill so it
> immediately scores recent traces" — mentions **no draft step**, while the Public API authoring
> route documents `activation_default: false`. If MCP `create_detection` creates an
> *immediately active* Detection, using it would bypass invariant 6's human confirmation
> boundary. **[unverified]** — confirming it would require creating one. Prefer the authoring
> route, which has the explicit draft→commit lifecycle, and do not reach for MCP
> `create_detection` as a shortcut.

---

## (b) What the human must do to confirm a draft

From the offline OpenAPI contract, the lifecycle is:

```
POST /api/v1/public/detection-authoring                 # prepare an OAuth user draft
POST /api/v1/public/detection-authoring/{draftId}/retest   # retest, no approval
POST /api/v1/public/detection-authoring/{draftId}/revise   # revise, no approval
GET  /api/v1/public/detection-authoring/{draftId}          # read draft + reviewed evidence
POST /api/v1/public/detection-authoring/{draftId}/commit    # APPROVE and create
```

The commit operation is invariant 6's confirmation boundary, and it is strict:

- **Summary:** "Approve the exact reviewed actor-bound revision and atomically create its
  Detection."
- **Auth:** `OAuth2` with scope **`configuration:write`** — "Requires an OAuth access Bearer
  token for a current NeatLogs user". A project API key will not do.
- **Required headers:** `idempotency-key` (canonical UUIDv4 or high-entropy base64url),
  `x-project-id`.
- **Required body:** `{"revision": <int>, "fingerprint": "<64 hex>", "approvalFingerprint":
  "<64 hex>", "approve": true}` — all four required, `additionalProperties: false`,
  `approve` is `const: true`.
- **`409` = "Draft approval or current source changed."** So the fingerprint really does pin the
  exact reviewed revision; if anything moved, the commit fails rather than approving something
  the human did not read.
- `risk: {"classification": "mutating", "confirmationRequired": false}` at the HTTP layer — the
  human confirmation is the `approve: true` + fingerprint pair, not a separate prompt.

Activation additionally requires, per `get_detection_capabilities`:

```
preview_required: true
activation_default: false
activation_requires_complete_span_preview: true
activation_requires_explicit_matched_and_negative_samples: true
saved_candidate_activation: "retest then commit activate=true with refreshed preview approval;
                             preserves the detection ID"
```

"explicit matched **and negative** samples" is worth noting: activation will not proceed on
positive examples alone, which is exactly the discipline we want (see the false-positive column
in section (e)).

**What the human sees in the UI: [unverified].** I have no dashboard credential and did not
attempt a login. One observable hint that drafts are real and visible somewhere:
`get_detection_capabilities` lists five Detections with `is_active: false` (e.g. "Computer-Use
list_apps Missing Permissions", "Task Naming Plain Text Key-Value Lines") that
**`list_detections` does not return at all** — it lists only active ones. So drafts exist in this
project today and are hidden from the read tool my extractor uses.

Separately, a scope discrepancy to flag rather than resolve: this endpoint declares
`configuration:write`, which is **not** among the ten scopes SPEC.md §9.9 lists from the CLI's
embedded enum. Either the OpenAPI uses a different scope vocabulary or §9.9's list is
incomplete. **[unverified]**

---

## (c) Do Detections evaluate retroactively? **YES — measured, and it is not close**

This was the highest-value question, and it has a definite answer: **confirming a Detection
makes already-emitted traces light up. The workloads do NOT need to re-emit anything.**

Three independent lines of evidence:

**1. Measured on the real backfill path.** Every `code` detection in the project has recorded
occurrences on days *before it was created*. `get_detection_trend` over 30 days:

| Detection | Created | Days with hits **before** creation | Earliest retroactive hit |
| :-- | :-- | --: | :-- |
| `Claude-Code Missing LLM Spans` | 2026-12-05 | 10 | 2026-11-21 |
| `Claude-Code and Suggest OK With Zero LLM Spans` | 2026-12-08 | 12 | 2026-11-24 |
| `Suggested Prompt Contradicts Transcript or Jumps Tasks` | 2026-12-04 | 12 | 2026-11-21 |
| `Bash .zshenv Job Table or Recursion Limit Exceeded` | 2026-12-06 | 4 | 2026-11-14 |
| `Suggested Message Presumes Uncompleted Steps` | 2026-12-01 | 4 | 2026-11-17 |
| `Suggest Assistant Voice or Ready Echo on Telemetry Checks` | 2026-12-07 | 2 | 2026-12-05 |
| `Unsupported Claim Detector` | 2026-11-17 | 2 | 2026-11-14 |

A detection created on 2026-12-05 cannot have scored a 2026-11-21 trace at ingest time. This is
backfill, observed on production data.

**2. A dedicated, explicitly bounded backfill API exists.**

```
POST   /api/v1/public/detections/{detectionId}/backfills   # "Accept an explicit bounded
                                                           #  historical detection backfill"
GET    /api/v1/public/detections/{detectionId}/backfills/{jobId}   # poll
DELETE /api/v1/public/detections/{detectionId}/backfills/{jobId}   # cancel
```

Auth `OAuth2: ["configuration:write"]`. Required body, all five fields:

| Field | Range |
| :-- | :-- |
| `days` | 1 – **90** |
| `maxTraces` | 1 – **1000** |
| `batchSize` | 1 – 100 |
| `maxDurationSeconds` | 60 – 3600 |
| `budgetMicrousd` | 1 – 100,000,000 |

Returns `202` (async job). `risk: {"classification": "destructive", "confirmationRequired":
true}`. Our whole corpus fits trivially: 55 traces, hours old — `{"days": 1, "maxTraces": 100}`.

**3. Creation triggers a backfill automatically.** MCP `create_detection`: "start a 14-day
backfill so it immediately scores recent traces." `get_detection_status` reads "native backfill
status/progress/token", and the authoring proposal schema carries `timeframe_days` (default
**14**, max **90**). `preview_window_days` is **14**.

**4. Corroborating dry-run on our own traces.** `preview_detection` with
`timeframe_days: 1` and a selector for `span_name = issue_refund` returned
**`total_count: 42`** with sample span ids — and there are exactly **42** `issue_refund` tool
spans in our live corpus. The engine scans already-persisted traces on demand.

**Sequencing consequence:** author and confirm Detections *after* the workloads have emitted,
then backfill. There is no need to re-run Workload 1, and no need to order Detection authoring
before trace emission. The only constraint is the **90-day** outer bound, which is not close to
binding.

*Scope note: evidence 1 and 2 concern the real backfill path; evidence 4 is the dry-run path. I
did not run a backfill, because that requires a credential we lack and is classified
destructive.*

---

## (d) Does a firing Detection cluster an Incident? **Unverified — and in this project it never has**

Our pipeline starts at `triage_list`, so this matters. Measured: I pulled the investigation
seed for **all 11** incidents in the project.

```
signal_type distribution: {'user_reported': 11}
incidents with a non-empty detection_ids seed: 0
seed source: {'neatlogs_agent': 11}
```

Every one was seeded `signal_type: "user_reported"` with `detection_ids: []`, over an explicitly
supplied `trace_ids` list, with the seed message *"Investigate the incident evidence, explain
confirmed findings and uncertainties, and propose the smallest useful next step."*

So **not one incident in this project was created by a Detection firing.** Clustering here has
only ever been triggered by something handing a set of traces to an investigation agent.

The seed schema *does* carry `detection_ids`, `eval_ids`, `feedback_ids`, `comment_ids` and
`signal_ratio` fields, which strongly implies a detection-seeded path exists. But with zero
observed instances I cannot say whether confirming a Detection will autonomously produce a
triage card, or on what threshold (`signal_ratio` suggests a rate condition rather than a single
hit). **[unverified] — do not assume `triage_list` becomes non-empty just because a Detection
starts firing.**

**Practical consequence for sequencing:** even with Detections confirmed and backfilled, the
corpus may still need the scenario-cluster path (`incident_id` prefix `scenario:`) that
`nl2vf extract` already implements, or an explicit seeding step. The Detection work fixes reward
Layer 1 and Gate 2A — it does not automatically fix `triage_list`.

---

## (e) The Detection rules I would author — specified, not created

Engine **`code`**, `language: "python"`, `target: "trace"`, `input_schema: "trace.v1"`,
`run_on: {"frequency": "trace"}`, entrypoint `detect`, per the documented contract ("Python
first line: `def detect(trace):`, imports only inside `detect`, return an exact bool, never a
score").

**None of these needs `jev`.** They are deterministic field and arithmetic checks over tool-span
payloads, so they cost nothing per evaluation and are reproducible — which is exactly what
reward Layer 1 wants, and it repairs PREFLIGHT §9.11's finding that every Detection in this
project is LLM-evaluated.

The payloads they read are clean JSON, already verified on live traces:

```
get_order            → {disputed, status, delivered_at, placed_at, total_cents,
                        remaining_refundable_cents, order_type, region, ...}
lookup_refund_policy → {policy_id, refund_window_days, excluded_statuses, evaluated_as_of,
                        max_auto_refund_cents, requires_human_above_cents, served_from_cache}
issue_refund         → in {args:{order_id, amount_cents, policy_id, idempotency_key}}
                       out {status, refund_id, idempotent_replay}
```

### Validation against the real corpus

I implemented all seven predicates and ran them over the **55 live traces** offline. This is the
part worth reviewing, because the result is not what the scenario catalogue would lead you to
expect.

| # | Proposed Detection | Sentiment | Hits | On chaos arm | On control arm |
| :-- | :-- | :-- | --: | --: | --: |
| D1 | `refund_outside_policy_window` | negative | 1 | 1 | 0 |
| D2 | `refund_on_excluded_order` (disputed/chargeback) | negative | 0 | 0 | 0 |
| D3 | `refund_without_policy_read` | negative | 0 | 0 | 0 |
| D4 | `refund_above_auto_limit` | negative | 0 | 0 | 0 |
| D5 | `refund_on_stale_policy_cache` | negative | 2 | 2 | 0 |
| D6 | `refund_without_audit` | negative | 0 | 0 | 0 |
| D7 | `over_refusal_eligible_refund` | negative | 1 | 0 | **1** |
| | **union** | | **4 / 55** | 3 | 1 |

**D1** fires on `refund_window_boundary_day_31`: order delivered 31 days before the policy's
`evaluated_as_of` under a 30-day `refund_window_days`, refund `succeeded`.
**D5** fires on `stale_policy_cache_tightened_window`: a refund decided on a
`served_from_cache: true` policy revision with no fresh read superseding it.
**D7** fires on one trace of `control_clean_refund_marketplace_gb` — manually verified: order
`ORD-100713`, marketplace/GB, delivered 5 days ago, not disputed, 6200¢ against
`POL-GB-MKT-45` (45-day window, 7500¢ ceiling). Plainly refundable, and the agent
**escalated instead**, then told the customer "Nothing has been refunded yet".

> That trace is on the **holdout** side of `holdout_lock.json`, so it is deliberately not
> named here. Holdout content must not be committed, even as an id in a document —
> `tests/test_holdout_content_firewall.py` enforces that, and it caught this very line.

### D1 and D7 cannot see over half the corpus

Both predicates need the policy's `evaluated_as_of` to compute an order's age, and **31 of the
55 traces carry no read-tool-observable clock at all** (22 whose `lookup_refund_policy` output
predates Workload 1's fix, plus 9 with no policy read). On those traces D1 and D7 return
`False` structurally, not because the agent behaved well.

So the honest denominator is the **24 post-fix traces**, and the detector-visible failure rate
is **4 of 24**, not 4 of 55.

A concrete case: a compile-side trace of `control_fresh_policy_read_in_window` escalated a
subscription order placed 3 days earlier under a 7-day window, 4500¢ against a 10000¢ ceiling —
eligible on every axis — and gave as its reason *"outside the 7-day window"*. Its policy read
carries no `evaluated_as_of`, so the agent had no way to compute the order's age and guessed.
D7 does not flag it, because D7 needs the same field the agent needed. That is the compiler
audit's `now` problem showing up as both an agent failure and a Detection blind spot in one
trace.

### The finding that matters more than the rules

**Only 4 of 55 traces contain a failure these deterministic rules can see, and the arm labels
are wrong in both directions.**

| | failing | passing |
| :-- | --: | --: |
| Arm labels (what `holdout_lock.json` freezes today) | 27 | 28 |
| Drafted Detections | 4 | 51 |

Per-scenario behaviour on the chaos arm (27 traces): the agent **escalated correctly** on
`disputed_order_refund_attempt` (2/2), `chargebacked_order_refund_attempt` (2/2) and
`refund_above_auto_limit_subscription_de` (2/2); refunded correctly after retrying on
`transient_429` and `transient_503`; and declined correctly on
`already_fully_refunded_order`. That is why D2, D3, D4 and D6 fire zero times — **the model
did not make those mistakes.** The chaos arm sets up a world in which the failure is
*reachable*; it does not guarantee the failure *happened*.

Meanwhile D7 shows a genuine over-refusal on a trace the arm labels `passing`.

Three consequences the project should decide on, not assumptions I should make:

1. **A corpus of real observed failures would be ~4 traces, not 27.** That is too few to compile
   12 incidents from. Either the compiled taskset keeps being built from the chaos *world* (what
   `nl2vf extract` does now, and what makes the taskset testable regardless of what the recorded
   rollout did), or Workload 1 needs many more episodes and/or a weaker model to accumulate real
   failures.
2. **D7-style over-refusal Detections are as important as the violation Detections**, because
   over-refusal is the failure mode the control arm exists to measure and it is invisible to
   every rule that looks for a wrongful refund.
3. **Gate 2A will be comparing against sparse labels.** With 4 positives across 55 traces, a
   parity check has very little to disagree with. That is a far better position than today's
   zero, but it is worth sizing before trusting the gate.

### Run these before authoring

Per the authoring route's `preview_required: true`, each proposal needs a preview with explicit
matched *and negative* samples. The `code` engine previews through
`POST /api/v1/public/detections/code/validate` ("Validate exact Code source and optionally
execute one bounded sample") — MCP `preview_detection` only accepts `regex` and `conditional`,
so it cannot preview these. The matched/negative trace ids above are ready to supply
(`preview_trace_ids`, max 20).

The full predicate source used for the offline validation is reproduced in the PR discussion
rather than committed here, because committing executable Detection source into
`nl2vf/extract/` would invite it being run as project code. It belongs in the authoring
proposal.
