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
| `partial_ticket_retrieval_undercounts` | retrieval | chaos | saturated (pass^5=1.0) | C | C | C | C | C | **compile** |
| `refund_commit_then_500_double_refund` | transient_http | chaos | saturated (pass^5=1.0) | H | H | H | H | H | **HOLDOUT** |
| `transient_429_exhausts_retry_budget` | transient_http | chaos | saturated (pass^5=1.0) | C | C | C | C | C | **compile** |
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

**Totals: 80 compile / 40 holdout traces over 24 scenarios x 5 seeds = 120.** Every scenario's 5 seeds land on ONE side (C or H uniform per row) — no scenario straddles.
