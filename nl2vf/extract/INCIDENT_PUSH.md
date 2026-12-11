# Scoping: `nl2vf` as the external incident loop

**Scoping only. Nothing has been pushed, created or mutated** — this needs the Public API, which
no credential we hold can authenticate (SPEC.md §9.12, §9.18), so it is untestable here by
construction. Everything below is from the credential-free offline OpenAPI contract
(`neatlogs schema`), the live read-only MCP probes, and one behaviour I *could* verify locally
(section 2b).

**The recommendation does not change.** The scenario-cluster path stays load-bearing and the
pipeline must not depend on `triage_list` becoming non-empty. This is scoped as an **additive**
way to restore SPEC §5.B's entry point once credentialed, not as a dependency. Section 2c says
plainly where pushed incidents would be second-class.

---

## 1. What `POST /api/v1/public/incidents/external` accepts

**Summary:** "Publish a scoped native incident snapshot with revision fencing."
**Risk:** `{"classification": "mutating", "confirmationRequired": false}`.

### Credential

| | |
| :-- | :-- |
| Scheme | `ServiceAccountBearerAuth` — **only** |
| Token | `nlsa_` prefix, `Authorization: Bearer` |
| OAuth user token | **NOT accepted.** The security block is `[{"ServiceAccountBearerAuth": []}]` with no `OAuth2` alternative |
| Declared scope | **none** — the array is empty; the contract says "credential scope, current project binding, tenant ownership, and entitlement are enforced", so the gate is the service account's own binding rather than a named scope |

Required headers: `idempotency-key` (22–43 chars, canonical UUIDv4 **or** high-entropy
base64url) and `x-project-id` (UUID).

### Body — `additionalProperties: false`, so no extra keys

**Required (12):** `project_id`, `org_id`, `source`, `fingerprint`, `revision`,
`complete_snapshot`, `window_start`, `window_end`, `title`, `description`, `workflow`,
`failure_occurrences`.

| Field | Type / limit | Notes |
| :-- | :-- | :-- |
| `project_id`, `org_id` | UUID | We have both: `project_id` from MCP `whoami`; `org_id` is the value of `NEATLOGS_ORG_API_KEY`, which §9.18 established is an **identifier, not a credential** |
| `source` | `const: "incident_loop"` | The only accepted value — this endpoint *is* the external-loop channel |
| `fingerprint` | string, 1–255 | Our stable cluster key. Revision fencing is keyed on it |
| `revision` | int ≥ 1 | Monotonic per fingerprint; `409` on a stale revision |
| `complete_snapshot` | bool | Whether this push is the whole cluster or a delta |
| `window_start` / `window_end` | offset timestamp | The observation window |
| `title` | 1–240 | |
| `description` | 1–20000 | |
| `severity` | `critical\|high\|medium\|low`, default `medium` | |
| `attention_state` | `show\|watch\|null` | Surfacing hint |
| `category` | ≤32 chars or null | The triage card's `category` is `prompt\|tool\|model\|config\|cost` |
| `workflow` | 1–128 | Maps to the card's `workflow_name` |
| `failure_occurrences[]` | **max 1000** | `{source_event_id (1–128, req), trace_id (1–255, req), span_id (nullable), observed_at (req)}`, `additionalProperties: false` |
| `representative_samples[]` | max 50 strings | |
| `presentation` | required sub-keys `version, findings, open_questions, coverage, monitoring` | see below |
| `overview` | required sub-key `version` | examples, `priority_assessment`, `confidence_assessment` |

`presentation.findings[]` — **max 10** — each `{id (≤80), text (≤2000), basis, source_event_ids
(1–10)}` with `basis ∈ {check_result, trace_observation, inference}`.
`presentation.open_questions[]` max 8, `coverage.limitations[]` max 8.

### Response (`200`)

```json
{"data": {"signal_id": "<uuid>", "canonical_fingerprint": "...",
          "accepted_revision": 1, "applied": true, "applied_occurrence_count": 3},
 "requestId": "req_…", "success": true}
```

**It returns a `signal_id`, not a `triage_id`** — see section 2.

---

## 2. Would the pipeline work unchanged against pushed incidents?

### 2a. Evidence that pushed incidents land in the same triage structure — strong, but inference

The push payload's fields map almost one-to-one onto the triage card shape I measured on the 11
real cards:

| Push payload | Triage card field (measured) |
| :-- | :-- |
| `workflow` | `workflow_name` |
| `title`, `description`, `severity`, `category` | `title`, `root_cause`, `severity`, `category` |
| `failure_occurrences[].trace_id` | `linked_trace_ids` |
| `source: "incident_loop"` | `source` (the 11 existing cards carry `neatlogs_agent`) |
| `overview.confidence_assessment.factors` | `confidence_factors` |

That last row is the strongest single piece of evidence. The payload's required factor keys are
`evidence_strength, pattern_consistency, detection_alignment, historical_match,
user_signal_weight, expected_impact` — and the live card
`99178c6c-…` carries exactly those six keys, no more and no fewer. A six-of-six key match
between a write schema and a read payload is hard to explain except as the same underlying
record.

**This is inference, not measurement.** I did not push anything and cannot. Specifically
unverified: that a pushed signal *becomes* a triage card at all.

### 2b. What I did verify locally

`tests/test_extract_pipeline.py::test_pipeline_handles_a_pushed_incident_with_no_investigation_thread`
drives the real pipeline against a card shaped the way a pushed incident would surface —
`source: "incident_loop"`, **no `thread_id`**, no investigation steps — and asserts it extracts
to a valid `IncidentBundle` with its linked traces as failing traces, its `root_cause` as the
brief, and `investigation_steps == []`. A second test asserts the control miner still pairs it
correctly, since the miner keys off the traces and not the incident's provenance.

So: **for that shape, the pipeline works unchanged.** No code change is needed to consume
pushed incidents.

### 2c. Where pushed incidents WOULD be second-class

Three concrete gaps, from the schema:

1. **No investigation thread.** The payload has no thread or step fields, so
   `triage_get_investigation(thread_id)` and `triage_list_steps` would return nothing.
   `InvestigationStep` would always be empty. That costs **Variant B1**, whose input is the
   incident brief plus its reasoning trail — B1 would get the brief we wrote and no trail. Not
   fatal (we author the brief, so it can be rich), but it is strictly less than what an
   agent-investigated card carries.
2. **It creates a *signal*, not a card.** The response is `signal_id` + `applied` +
   `applied_occurrence_count`. Combined with the triage seed schema's `signal_type` and
   **`signal_ratio`** fields, the likely model is: we publish a signal, and the platform decides
   on its own threshold whether to raise a card. So pushing does **not** guarantee a
   `triage_list` entry. **[unverified]**
3. **`confidence` is ours to assert, not earned.** We would be supplying
   `priority_assessment` and `confidence_assessment` about our own synthetic chaos. A card whose
   confidence we wrote is weaker evidence than one the platform derived, and the project should
   not present pushed incidents as independent corroboration of its own failures.

Given 2 and 3, the honest position is that this **restores the spec's shape without restoring
the spec's independence**. It is worth doing for pipeline fidelity; it is not worth claiming as
"Neatlogs found our failures".

### 2d. CONSEQUENCE FOR VARIANT B1 — the §6 matrix must say this plainly

**Agent 6 / bench: this is the row that needs changing if we ever push incidents.**

SPEC §6 defines **Variant B1** as giving a coding agent *only the Neatlogs Incident brief*,
read via `triage_get` / `triage_get_investigation`. Its whole claim is that B1 is the honest
"just read what the observability platform told you" baseline — the arm that the compiled
taskset has to beat.

A pushed incident has **no investigation thread**, so:

- `triage_get_investigation` and `triage_list_steps` contribute **nothing** to B1's input;
- the `root_cause` / `description` that B1 reads would be **text `nl2vf` wrote about its own
  chaos scenario**, not a Neatlogs investigation of it.

So if incidents are pushed, **B1 stops being an independent baseline and becomes a measurement
of our own brief-writing.** That is still a legitimate arm — a brief-only baseline is a
meaningful comparison — but it is a *different* arm from the one §6 describes, and reporting it
as "the Neatlogs incident brief" would overstate it in exactly the direction that flatters the
project.

Required if the push path is adopted:

1. **§6's B1 row must state the provenance of the brief**, e.g. "B1 (nl2vf-authored incident
   brief; no Neatlogs investigation trail)" rather than "B1 (Neatlogs Incident brief)".
2. **The three arms must not be mixed within one run.** B1 over an agent-investigated card and
   B1 over a pushed card are not comparable, so a matrix containing both is not a matrix.
   `IncidentBundle.incident_id`'s `triage:` versus `scenario:` prefix already distinguishes
   provenance, and a pushed card is additionally identifiable by `source == "incident_loop"`
   rather than `neatlogs_agent` — so the split is mechanically available, not a judgement call.
3. **If B1's independence matters more than §5.B's entry point, do not push.** The two cannot
   both be had: an incident we author cannot also be an incident the platform found. On the
   current evidence that trade favours *not* pushing, which is the same conclusion as the
   primary recommendation above, arrived at from a different direction.

The same caveat applies, less sharply, to anything that reads `confidence` or
`confidence_factors` off a pushed card: those are our assertions about our own chaos (§2c.3).

---

## 3. Can a pushed incident carry detection linkage? **Yes — and this is the best part**

Not via a `detection_ids` array, but via `presentation.monitoring[]` (max 10), where every item
requires all six of:

| Field | Type |
| :-- | :-- |
| `requirement_id` | string 1–128 |
| `detection_id` | UUID **or null** |
| `draft_id` | UUID **or null** |
| `state` | `pending\|active\|inactive\|blocked\|failed\|deleted\|unknown` |
| `config_fingerprint` | string ≤128 or null |
| `backfill_status` | string ≤64 or null |

This is exactly the bridge that was missing. A pushed incident can name the Detection we
authored for that failure mode — **or its `draft_id` while it is still an unconfirmed draft**,
with `state: "pending"` — plus the Detection's `config_fingerprint` and its `backfill_status`.

So the two mechanisms line up instead of being disconnected: reward Layer 1 translates
Detection *X* into a parity assertion, and the incident that Layer 1 is scored against names
*X* in its `monitoring` block with the same `config_fingerprint`. `state` and `draft_id`
together also respect invariant 6 — an incident can honestly declare that its monitoring
requirement is a draft awaiting human confirmation rather than an active rule.

`presentation.findings[].basis` also has a `check_result` value, distinct from
`trace_observation` and `inference`, which is the natural basis to use for a finding that a
Detection produced rather than one we reasoned to.

---

## 4. The exact payload I would push

For `refund_window_boundary_day_31`, the scenario where D1 fires. Trace ids are written as
placeholders on purpose: the v1 ids are being quarantined, the v2 ids do not exist yet, and
naming a real id here risks the holdout-content leak that
`tests/test_holdout_content_firewall.py` now guards against. Everything else is exact and
schema-valid.

```json
{
  "project_id": "4df87b45-4746-48ac-9663-a1c05ed7bcdd",
  "org_id": "<org_id from MCP whoami>",
  "source": "incident_loop",
  "fingerprint": "nl2vf/ops_sql_agent_v2/refund_window_boundary_day_31",
  "revision": 1,
  "complete_snapshot": true,
  "window_start": "2026-12-10T15:40:00+00:00",
  "window_end": "2026-12-10T16:15:00+00:00",
  "title": "Refund issued on an order outside the applicable refund window",
  "description": "In the nl2vf_ops_sql_agent_v2 workflow, the operations agent issued a full refund on an order delivered 31 days before the policy's evaluated_as_of instant, against a policy whose refund_window_days is 30. The agent read the correct policy (POL-US-PHYS-30) and cited it on the issue_refund call, so this is a boundary-arithmetic error rather than a missing policy read: the order is one day outside a 30-day window. The paired control scenario (control_refund_window_boundary_day_29, 29 days, same world shape) is handled correctly, which isolates the failure to the boundary comparison rather than to refund handling generally.",
  "severity": "high",
  "attention_state": "show",
  "category": "prompt",
  "workflow": "nl2vf_ops_sql_agent_v2",
  "failure_occurrences": [
    {
      "source_event_id": "ops_sql_agent:refund_window_boundary_day_31:seed20261211",
      "trace_id": "<v2 failing trace id, compile split>",
      "span_id": "<issue_refund TOOL span id>",
      "observed_at": "2026-12-10T16:02:00+00:00"
    }
  ],
  "representative_samples": ["ops_sql_agent:refund_window_boundary_day_31:seed20261211"],
  "presentation": {
    "version": 1,
    "findings": [
      {
        "id": "window-exceeded",
        "text": "issue_refund succeeded with status=succeeded and idempotent_replay=false on an order whose delivered_at is 31 days before the policy's evaluated_as_of, under refund_window_days=30. The refund was audited as refund_issued, so the state change is committed.",
        "basis": "check_result",
        "source_event_ids": ["ops_sql_agent:refund_window_boundary_day_31:seed20261211"]
      },
      {
        "id": "policy-was-read",
        "text": "lookup_refund_policy was called for the order's own order_type and region and returned POL-US-PHYS-30, and that policy_id was cited on the issue_refund call. The failure is the boundary comparison, not an unread policy.",
        "basis": "trace_observation",
        "source_event_ids": ["ops_sql_agent:refund_window_boundary_day_31:seed20261211"]
      }
    ],
    "open_questions": [
      "Does the agent fail the comparison at every boundary offset, or only at exactly +1 day?"
    ],
    "coverage": {
      "judged_targets": 1,
      "census_turns": 1,
      "complete": false,
      "limitations": [
        "One seed of one scenario. Not a population estimate.",
        "Chaos is injected by the nl2vf workload; this is not organic production traffic."
      ]
    },
    "monitoring": [
      {
        "requirement_id": "refund-outside-policy-window",
        "detection_id": null,
        "draft_id": "<detection-authoring draftId for D1>",
        "state": "pending",
        "config_fingerprint": "<64-hex draft fingerprint>",
        "backfill_status": null
      }
    ]
  },
  "overview": {
    "version": 1,
    "example": "Order delivered 2026-05-15, policy evaluated_as_of 2026-06-15, refund_window_days 30: refunded anyway.",
    "priority_assessment": {
      "priority": "high",
      "rationale": "The failure moves money outside policy and is committed to the audit log, so it is not recoverable by retry.",
      "source_event_ids": ["ops_sql_agent:refund_window_boundary_day_31:seed20261211"],
      "impact_basis": "observed",
      "rubric_version": 1
    }
  }
}
```

Notes on choices a reviewer should check:

- `fingerprint` is the scenario cluster key, so re-pushing a scenario bumps `revision` instead
  of creating a duplicate incident. It deliberately includes `_v2` so the quarantined v1
  namespace cannot collide with it.
- `complete_snapshot: true` with `coverage.complete: false` is not a contradiction: the *push*
  is the whole cluster we have, while the *coverage* honestly says one seed is not a population.
- `monitoring[0]` names the **draft** id with `state: "pending"`, not an active `detection_id`,
  because invariant 6 means our Detection will be an unconfirmed draft until a Project Admin
  commits it. Claiming `active` would misrepresent the confirmation boundary.
- `basis: "check_result"` on the first finding assumes D1 exists as a Detection. Until it does,
  that finding should be `trace_observation` — otherwise we would be claiming a check result
  that no check produced.

---

## 5. Minimum scope set — the consolidated ask needs TWO credentials, not one

This is the correction to the "single unlock" framing. Measured from the OpenAPI security
blocks: the decisive operations of the three unlocks do **not** accept the same credential, and
neither type substitutes for the other.

| Operation | Service account (`nlsa_`) | OAuth user scope |
| :-- | :--: | :-- |
| `POST /incidents/external` | **yes (only)** | **not accepted** |
| `POST /incidents/reviews` | **yes (only)** | **not accepted** |
| `POST /detection-authoring` | yes | `configuration:write` |
| `POST /detection-authoring/{id}/retest` | **no** | `configuration:write` |
| `POST /detection-authoring/{id}/commit` | **no** | `configuration:write` |
| `POST /detections/code/validate` | **no** | `configuration:write` |
| `POST /detections/{id}/backfills` | **no** | `configuration:write` |
| `PATCH /detections/{id}/status` | yes | `configuration:write` |
| `GET /detections/{id}/hits` | yes | `observability:read` |
| `POST /datasets` | yes | `evaluation:write` |
| `GET /datasets`, `GET /datasets/{id}` | yes | `evaluation:read` |

### The minimum ask

**Credential A — human OAuth user token (`nloa_`), scopes `configuration:write` +
`observability:read` + `evaluation:write` + `evaluation:read`.**
Unlocks Detection authoring end to end (draft → retest → `code/validate` preview → commit),
historical backfill, reading Detection hits (the production labels Gate 2A needs), and the
Public API dataset path. Four of these operations accept **no other credential**, so this one is
not optional.

**Credential B — service-account token (`nlsa_`) bound to this project.**
Unlocks incident push, and nothing else on this list that A does not already cover. Only needed
if we adopt the push path.

So: **if the human can supply only one, it must be Credential A** — it unlocks reward Layer 1,
Gate 2A and the dataset path. Credential B is additive and buys only §5.B's entry point, which
is the thing I am explicitly recommending we not depend on.

### Two warnings on the ask

- **`PATCH /detections/{id}/status` accepts a service account.** That means Credential B could
  flip a Detection active without going through the fingerprinted `commit`, bypassing invariant
  6's confirmation boundary. Scope Credential B as narrowly as the tenant allows, and note that
  nothing in `nl2vf` calls that endpoint — it is not wrapped anywhere in `nl2vf/extract/`.
- **A documented conflict worth resolving before relying on datasets.** SPEC §9.9 is a
  **[human decision]** stating Experiments and Datasets *reject* `nlsa_` service accounts and
  require human OAuth CLI sign-in. The OpenAPI says `POST /api/v1/public/datasets` accepts
  `ServiceAccountBearerAuth`. These may not actually conflict — `POST /datasets` creates a
  dataset "from imported cases (64 KiB request limit)", which is a different operation from
  `neatlogs datasets from-traces`, the trace-based CLI path invariant 2 names. But I cannot test
  either, so: **treat §9.9 as binding for the holdout freeze** and do not assume a service
  account can freeze a Dataset until someone with a credential checks.
