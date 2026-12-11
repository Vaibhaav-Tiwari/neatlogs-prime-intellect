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
