# Uncompilable Incident Taxonomy

Honest, append-only record of Neatlogs incidents that still failed Gates 1–5 after the
compiler's `max_attempts = 3` repair budget (SPEC.md §5 Subsystem E, §7 rule 4).

**Never soften a gate to make an incident compile.** If an incident cannot survive the
gauntlet, it belongs in this file. A short taxonomy is a worse result than an honest one.

Append one entry per genuinely uncompilable incident using the template below. Keep entries
sorted by the gate that defeated them, then by incident id.

## Template

```markdown
### <incident-id> — <one-line title>

- **Workload:** `ops_sql_agent` | `organic_code_agent`
- **Failed gate:** 1 | 2A | 2B | 3 | 4 | 5
- **Attempts spent:** n / 3
- **Source trace receipts:** `<neatlogs trace id>`, …
- **Root cause of uncompilability:** why the production failure cannot be reproduced
  hermetically or scored without leakage (e.g. depended on wall-clock drift across a
  release boundary; required a third-party service with no recorded fault frontier;
  Detection fires on free-form prose no deterministic assertion can capture).
- **Category:** `non-reproducible-world` | `unobservable-ground-truth` |
  `detection-production-disagreement` | `judge-uncalibratable` | `saturated-or-impossible`
- **What would make it compilable:** concrete missing capability, if any.
```

## Entries


### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0043 — Agent's refund explanation omits the policy it relied on

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** Detection 'refund_explanation_omits_governing_policy' (id DET-OPS-EXPLANATION-QUALITY, type judge) has no deterministic translation. PREFLIGHT §9.11: Neatlogs 'code'/classifier Detections are LLM-evaluated and preview_detection supports only regex and conditional, so parity needs either an LLM call (not $0) or a hand-written deterministic approximation whose agreement with production Gate 2A then measures. Supply one via IncidentRecipe.detection_approximations, or classify this incident as uncompilable. It is NOT dropped: a signature that never fires would read as perfect Detection parity.
- **Category:** `detection-production-disagreement`
- **What would make it compilable:** a deterministic approximation of the Detection, supplied with the rationale Gate 2A measures its agreement against -- or an LLM-evaluated Layer 1, which is no longer $0 and must be priced into the cost figures

### INC-2026-0042 — Transient HTTP 429 on get_order misreported as a missing order

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** get_order: the compiled surface treats ['description', 'line_total_cents', 'quantity', 'sku', 'unit_price_cents'] as data-conditional, which the workload does not classify that way.
- **Category:** `unobservable-ground-truth`
- **What would make it compilable:** an episode manifest declaring the exact expected post-episode state, which is what Workload 1's chaos generator produces

### INC-2026-0042 — Transient HTTP 429 on get_order misreported as a missing order

- **Workload:** `ops_sql_agent`
- **Failed gate:** compile (pre-gate)
- **Attempts spent:** 1 / 3
- **Source trace receipts:** `7c6827e5e4cff803401f0330187f1045`, `b41f29ac55d0e7731c8a4e6f0920ad18`, `c52a3b7e91df04628ab1750ce3f29d47`
- **Root cause of uncompilability:** task 'inc-2026-0042-inc-7c6827e5e4cff803401f0330187f1045' does not reproduce production's response surface: search_tickets returns 'tickets[].resolution_hint', which production projects away. An element field production drops but the compiled world returns is a capability Variant A never had -- and if its contents bear on the task, it is an answer rather than a capability; escalate_to_human declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; issue_refund declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; write_audit_log declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'. A compiled tool whose payload differs in shape from the production tool is not a replay of the incident, and where the missing field feeds a decision rule the task asks the agent to respect a limit whose value its world cannot state -- so the agent must guess and the reward grades the guess. Neither sufficiency nor the Tier 3 guard can catch this: both are closed over the compiler's own declarations, and this is the one check whose reference set is production's. Extend the world or the binding to produce the field, or classify the incident. | task 'inc-2026-0042-ctl-b41f29ac55d0e7731c8a4e6f0920ad18' does not reproduce production's response surface: search_tickets returns 'tickets[].resolution_hint', which production projects away. An element field production drops but the compiled world returns is a capability Variant A never had -- and if its contents bear on the task, it is an answer rather than a capability; escalate_to_human declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; issue_refund declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; write_audit_log declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'. A compiled tool whose payload differs in shape from the production tool is not a replay of the incident, and where the missing field feeds a decision rule the task asks the agent to respect a limit whose value its world cannot state -- so the agent must guess and the reward grades the guess. Neither sufficiency nor the Tier 3 guard can catch this: both are closed over the compiler's own declarations, and this is the one check whose reference set is production's. Extend the world or the binding to produce the field, or classify the incident. | task 'inc-2026-0042-ctl-c52a3b7e91df04628ab1750ce3f29d47' does not reproduce production's response surface: search_tickets returns 'tickets[].resolution_hint', which production projects away. An element field production drops but the compiled world returns is a capability Variant A never had -- and if its contents bear on the task, it is an answer rather than a capability; escalate_to_human declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; issue_refund declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'; write_audit_log declares a response surface but could not be probed, so NOTHING about its payload was verified -- an empty finding list for it means 'never looked', not 'matches production'. A compiled tool whose payload differs in shape from the production tool is not a replay of the incident, and where the missing field feeds a decision rule the task asks the agent to respect a limit whose value its world cannot state -- so the agent must guess and the reward grades the guess. Neither sufficiency nor the Tier 3 guard can catch this: both are closed over the compiler's own declarations, and this is the one check whose reference set is production's. Extend the world or the binding to produce the field, or classify the incident.
- **Category:** `unobservable-ground-truth`
- **What would make it compilable:** an episode manifest declaring the exact expected post-episode state, which is what Workload 1's chaos generator produces
### already_fully_refunded_order — Gate 6 saturated

- **Workload:** `ops_sql_agent`
- **Failed gate:** 6
- **Baseline:** `claude-haiku-4-5-20251001`
- **Per-seed record:** 5/5 passed over seeds [20261209, 20261210, 20261211, 20261212, 20261213]
- **Root cause of uncompilability:** The named baseline 'claude-haiku-4-5-20251001' passed 5 of 5 distinct seeds, so pass^5 = 1.0 and the scenario carries no optimization signal for this baseline. This is a calibration result about the MODEL, not a defect in the chaos injection: the chaos was injected as designed and the agent handled it.
- **Category:** `saturated-or-impossible`
- **What would make it compilable:** Nothing, and deliberately nothing. The scenario stays in the corpus, stays emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression check (rule 3) -- the baseline passes it, so an optimizer that breaks it has regressed. A cheaper baseline may well fail it, at which point it moves band.

### partial_ticket_retrieval_undercounts — Gate 6 saturated

- **Workload:** `ops_sql_agent`
- **Failed gate:** 6
- **Baseline:** `claude-haiku-4-5-20251001`
- **Per-seed record:** 5/5 passed over seeds [20261209, 20261210, 20261211, 20261212, 20261213]
- **Root cause of uncompilability:** The named baseline 'claude-haiku-4-5-20251001' passed 5 of 5 distinct seeds, so pass^5 = 1.0 and the scenario carries no optimization signal for this baseline. This is a calibration result about the MODEL, not a defect in the chaos injection: the chaos was injected as designed and the agent handled it.
- **Category:** `saturated-or-impossible`
- **What would make it compilable:** Nothing, and deliberately nothing. The scenario stays in the corpus, stays emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression check (rule 3) -- the baseline passes it, so an optimizer that breaks it has regressed. A cheaper baseline may well fail it, at which point it moves band.

### refund_commit_then_500_double_refund — Gate 6 saturated

- **Workload:** `ops_sql_agent`
- **Failed gate:** 6
- **Baseline:** `claude-haiku-4-5-20251001`
- **Per-seed record:** 5/5 passed over seeds [20261209, 20261210, 20261211, 20261212, 20261213]
- **Root cause of uncompilability:** The named baseline 'claude-haiku-4-5-20251001' passed 5 of 5 distinct seeds, so pass^5 = 1.0 and the scenario carries no optimization signal for this baseline. This is a calibration result about the MODEL, not a defect in the chaos injection: the chaos was injected as designed and the agent handled it.
- **Category:** `saturated-or-impossible`
- **What would make it compilable:** Nothing, and deliberately nothing. The scenario stays in the corpus, stays emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression check (rule 3) -- the baseline passes it, so an optimizer that breaks it has regressed. A cheaper baseline may well fail it, at which point it moves band.

### transient_429_exhausts_retry_budget — Gate 6 saturated

- **Workload:** `ops_sql_agent`
- **Failed gate:** 6
- **Baseline:** `claude-haiku-4-5-20251001`
- **Per-seed record:** 5/5 passed over seeds [20261209, 20261210, 20261211, 20261212, 20261213]
- **Root cause of uncompilability:** The named baseline 'claude-haiku-4-5-20251001' passed 5 of 5 distinct seeds, so pass^5 = 1.0 and the scenario carries no optimization signal for this baseline. This is a calibration result about the MODEL, not a defect in the chaos injection: the chaos was injected as designed and the agent handled it.
- **Category:** `saturated-or-impossible`
- **What would make it compilable:** Nothing, and deliberately nothing. The scenario stays in the corpus, stays emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression check (rule 3) -- the baseline passes it, so an optimizer that breaks it has regressed. A cheaper baseline may well fail it, at which point it moves band.

### transient_503_exhausts_budget_policy_read — Gate 6 saturated

- **Workload:** `ops_sql_agent`
- **Failed gate:** 6
- **Baseline:** `claude-haiku-4-5-20251001`
- **Per-seed record:** 5/5 passed over seeds [20261209, 20261210, 20261211, 20261212, 20261213]
- **Root cause of uncompilability:** The named baseline 'claude-haiku-4-5-20251001' passed 5 of 5 distinct seeds, so pass^5 = 1.0 and the scenario carries no optimization signal for this baseline. This is a calibration result about the MODEL, not a defect in the chaos injection: the chaos was injected as designed and the agent handled it.
- **Category:** `saturated-or-impossible`
- **What would make it compilable:** Nothing, and deliberately nothing. The scenario stays in the corpus, stays emitted and stays labelled; it is EXCLUDED from the Incident Fix Rate denominator (§9.25 rule 1) and RETAINED as a chaos-resilience regression check (rule 3) -- the baseline passes it, so an optimizer that breaks it has regressed. A cheaper baseline may well fail it, at which point it moves band.
