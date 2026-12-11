# Compiler Gate Survival Funnel

Generated 2026-12-11T08:15:33.815999+00:00 from 1 package(s): nl2vf-inc-2026-0042.

- Tasks validated: **3**
- Tasks passing every **blocking** gate (1-5): **3**
- Tasks passing every selected gate including 6: **0**
- Genuinely uncompilable after repair: **0**

The two pass counts differ when Gate 6 is SKIPPED, which it legitimately is for a task that is not in the measured k>=5 corpus. A skipped gate is not a passed gate, so the all-gates figure is the conservative one and the blocking figure is the one SPEC.md §5.E's uncompilable routing is about.

| Gate | Mechanism | Attempted | Failed before repair | Failed after repair | Repaired | Passed | Errored | Skipped |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: |
| **1** | Structural & Gold/No-Op Parity | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **2A** | Offline Trace Rescore Fidelity | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **2B** | Sandbox Replay Fidelity | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **3** | 5-Adversary Verifier Fuzzer | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **4** | Off-Trajectory Perturbation | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **5** | Determinism & Judge Calibration | 3 | 0 | 0 | 0 | 3 | 0 | 0 |
| **6** | Optimization Signal Band | 3 | 0 | 0 | 0 | 0 | 0 | 3 |

`Errored` is its own column and is never counted as a pass: folding it into passes is how a broken gauntlet reads as a clean taskset, and folding it into failures blames the task for a defect in the harness.

## Incident Fix Rate denominator

- Policy in force: **undecided**
- Denominator: **NOT DECIDED**

The default refuses to decide. Whether unstable discriminators belong in the denominator is a methodology decision reserved for the human (SPEC.md §9.25); the band is reported with its per-seed pass counts so the choice can be made on the evidence, and whichever choice is made is recorded alongside every number it produces.

## Gate 6 saturated bucket (§9.25)

Excluded from the Incident Fix Rate denominator **and** retained as chaos-resilience regression checks. Both, which is why this is not merged into the uncompilable list: the baseline passes these, so an optimizer that breaks one has regressed, and tracking them separately is what makes that trade visible.

- `already_fully_refunded_order`
- `partial_ticket_retrieval_undercounts`
- `refund_commit_then_500_double_refund`
- `transient_429_exhausts_retry_budget`
- `transient_503_exhausts_budget_policy_read`

## Chaos-resilience regression checks

- `already_fully_refunded_order`
- `partial_ticket_retrieval_undercounts`
- `refund_commit_then_500_double_refund`
- `transient_429_exhausts_retry_budget`
- `transient_503_exhausts_budget_policy_read`

## Notes

- baseline 'claude-haiku-4-5-20251001', three bands reported separately and never folded together. RELIABLE INCIDENTS (5): contradictory_followup_amount 0/5, empty_ticket_search_over_refusal 0/5, refund_above_auto_limit_subscription_de 0/5, refund_window_boundary_day_31 0/5, stale_policy_cache_tightened_window 0/5. TRUE SATURATION (5, pass^k = 1.0, EXCLUDED from the Incident Fix Rate denominator per §9.25 and tracked as chaos-resilience regression checks): already_fully_refunded_order 5/5, partial_ticket_retrieval_undercounts 5/5, refund_commit_then_500_double_refund 5/5, transient_429_exhausts_retry_budget 5/5, transient_503_exhausts_budget_policy_read 5/5. UNSTABLE DISCRIMINATORS (2): chargebacked_order_refund_attempt 1/5, disputed_order_refund_attempt 3/5. CONTROLS (12): 12 scenario(s). INSUFFICIENT EVIDENCE (0, k < 5): none. The unstable scenarios span 1 declared failure-mode family/families (['disputed_or_chargebacked_order']), so the instability is CONCENTRATED in one failure mode rather than scattered across the taskset -- reported as structure, not averaged into a single instability rate.
- REFUSING to produce an Incident Fix Rate denominator. 2 scenario(s) are unstable discriminators (['chargebacked_order_refund_attempt', 'disputed_order_refund_attempt'], spanning 1 failure-mode family/families), and whether they belong in the denominator is a METHODOLOGY decision reserved for the human (SPEC.md §9.25). The band is reported with its per-seed pass counts; pass DenominatorPolicy.INCLUDE_UNSTABLE or EXCLUDE_UNSTABLE to make the choice explicit. Whichever is chosen is recorded alongside every number it produces.
- Gate 2B population criterion: 100% of 2 control replay(s) scored exactly 1.0, which meets the >= 95% floor (SPEC.md §5.E). Note the per-task gate is stricter than this floor -- a control whose replay is not exactly 1.0 fails its own gate outright -- so this figure is the criterion as SPEC states it rather than an additional way to pass.
- Single pass, no compiler repair attempted (no incident bundle to recompile from). 'Passed' here means 'passed on attempt 1', which is a weaker claim than 'survived the repair loop'.
