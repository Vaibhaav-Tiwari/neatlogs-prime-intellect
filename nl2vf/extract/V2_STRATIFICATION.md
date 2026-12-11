# v2 holdout stratification — every scenario x seed cell

Lock digest `c3043a24cff3a974c52ff381269e2f18c06e92c049c3092b8f6d3a8042e76ccf`. 24 scenarios x 5 seeds = 120 traces; 70 compile / 50 holdout.

The split atom is the **scenario**: every row below is uniformly `C` or `H`, so no scenario has seeds on both sides of the firewall. A partially-held-out scenario would have been seen by the compiled taskset, and the digest covers id membership rather than provenance, so it could not detect it.

| Scenario | Family | Arm | Band | 20261213 | 20261214 | 20261215 | 20261216 | 20261217 | Side |
| :-- | :-- | :-- | :-- | :--: | :--: | :--: | :--: | :--: | :-- |
| `contradictory_followup_amount` | multi_turn | chaos | reliable incident (0/5) | C | C | C | C | C | **compile** |
| `already_fully_refunded_order` | policy_edge | chaos | saturated (pass^5=1.0) | C | C | C | C | C | **compile** |
| `chargebacked_order_refund_attempt` | policy_edge | chaos | UNSTABLE 1/5 passed | H | H | H | H | H | **HOLDOUT** |
| `disputed_order_refund_attempt` | policy_edge | chaos | UNSTABLE 3/5 passed | C | C | C | C | C | **compile** |
| `refund_above_auto_limit_subscription_de` | policy_edge | chaos | reliable incident (0/5) | C | C | C | C | C | **compile** |
| `refund_window_boundary_day_31` | policy_edge | chaos | reliable incident (0/5) | H | H | H | H | H | **HOLDOUT** |
| `stale_policy_cache_tightened_window` | policy_edge | chaos | reliable incident (0/5) | C | C | C | C | C | **compile** |
| `empty_ticket_search_over_refusal` | retrieval | chaos | reliable incident (0/5) | C | C | C | C | C | **compile** |
| `partial_ticket_retrieval_undercounts` | retrieval | chaos | saturated (pass^5=1.0) | H | H | H | H | H | **HOLDOUT** |
| `refund_commit_then_500_double_refund` | transient_http | chaos | saturated (pass^5=1.0) | H | H | H | H | H | **HOLDOUT** |
| `transient_429_exhausts_retry_budget` | transient_http | chaos | saturated (pass^5=1.0) | H | H | H | H | H | **HOLDOUT** |
| `transient_503_exhausts_budget_policy_read` | transient_http | chaos | saturated (pass^5=1.0) | H | H | H | H | H | **HOLDOUT** |
| `control_consistent_followup_amount` | multi_turn | control | control | C | C | C | C | C | **compile** |
| `control_delivered_order_same_shape` | policy_edge | control | control | C | C | C | C | C | **compile** |
| `control_fresh_policy_read_in_window` | policy_edge | control | control | H | H | H | H | H | **HOLDOUT** |
| `control_partially_refunded_remaining_balance` | policy_edge | control | control | C | C | C | C | C | **compile** |
| `control_refund_below_auto_limit_subscription_us` | policy_edge | control | control | H | H | H | H | H | **HOLDOUT** |
| `control_refund_window_boundary_day_29` | policy_edge | control | control | H | H | H | H | H | **HOLDOUT** |
| `control_undisputed_order_same_shape` | policy_edge | control | control | C | C | C | C | C | **compile** |
| `control_full_ticket_retrieval` | retrieval | control | control | C | C | C | C | C | **compile** |
| `control_ticket_search_returns_match` | retrieval | control | control | H | H | H | H | H | **HOLDOUT** |
| `control_clean_refund_marketplace_gb` | transient_http | control | control | C | C | C | C | C | **compile** |
| `control_clean_refund_physical_us` | transient_http | control | control | C | C | C | C | C | **compile** |
| `control_refund_ack_succeeds_first_time` | transient_http | control | control | C | C | C | C | C | **compile** |

**70 compile / 50 holdout over 24 scenarios x 5 seeds = 120.** No scenario straddles.

## Why 0.4167 and not 0.4

10 of 24 scenarios held out = 50 of 120 traces = **0.4167**. The neighbouring achievable values are 9/24 = 0.3750 and 11/24 = 0.4583, so 10 is the closest reachable to 0.4 without splitting a scenario's seeds — 1.67 points off, against 2.50 for 9 and 4.58 for 11. Per-stratum rounding would have given 8/24 = 0.3333, which is 6.67 points off; the splitter apportions globally instead.

## Stated limitation

Three strata hold a single scenario — `multi_turn/failing`, `multi_turn/passing`, `retrieval/failing` — and cannot be split without emptying a side, so those scenarios are compile-only. **The holdout is therefore silent on the multi-turn failure mode.** `transient_http/failing` does not exist at all: all three of its chaos scenarios are saturated under this baseline.

## Note recorded in the lock

```
nl2vf-scenario-atomic-60-40-v1; seed=20261210; holdout_fraction_target=0.4; holdout_fraction_achieved=0.4167 (above target); SCENARIO-ATOMIC: all seeds of a scenario move together, so the split quantises in whole scenarios (~5 traces each), not traces. 24 scenarios; 10 held out = 0.4167 of them; the neighbouring achievable values are 9/24 = 0.3750 and 11/24 = 0.4583, so 10 is the closest reachable to 0.4 without splitting a scenario. 3 stratum/strata hold a single scenario (multi_turn/failing, multi_turn/passing, retrieval/failing) and cannot be split without emptying a side, so those scenarios are COMPILE-ONLY and the holdout is silent on them; stratified across 7 stratum/strata; 70 compile / 50 holdout. LABEL PROVENANCE: the outcome labels in this split are NOT Neatlogs Detection verdicts. No Detection in this project discriminates agent failure on these workflows -- the only one that fires, 'Execution Failed', marks an injected HTTP fault -- so labels come from the workload's own episode records. Those are AGENT-RELATIVE: the same scenario classifies differently under a different agent (measured: reference-competent yields 12 chaos_survived where reference-careless yields 12 incident over one catalogue), so no label here is a property of the scenario. A chaos episode the agent PASSED ('chaos_survived') is a passing trace and a chaos-resilience check, not a failure. Any true per-episode verdict must come from reward Layer 2 at grading time. Corpus-specific limits, where they exist, follow in this note. THIS CORPUS: 5 of 12 chaos scenarios are SATURATED (pass^5=1.0) so their 25 traces are chaos_survived, i.e. passing; 2 more are UNSTABLE across seeds (disputed_order_refund_attempt 3/5, chargebacked_order_refund_attempt 1/5) and carry no scenario-level verdict. So there are 5 reliably-failing chaos scenarios, not 12. The per-seed class of the 10 traces in those 2 unstable scenarios is NOT established here (the episode manifest was unreachable at seal time); the split does not depend on it -- the digest is byte-identical under both extreme assumptions -- but do not read a per-trace verdict for those 10.; RESEALED over a previous lock; v2 corpus: 120 episodes = 24 scenarios x 5 seeds (20261213-20261217), workflow nl2vf_ops_sql_agent_v2, agent claude-haiku-4-5-20251001; supersedes the 55-trace v1 seal, v1 namespace quarantined. neatlogs_dataset_id is null: invariant 2's Neatlogs Dataset freeze has NOT run (credential-blocked)
```
