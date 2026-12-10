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

_None yet — the compiler and validation gauntlet have not run (Agents 3 and 4)._
