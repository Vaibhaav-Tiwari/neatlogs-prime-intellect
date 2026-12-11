# Two candidate splits for the human's decision — neither sealed

The currently sealed lock `c3043a24` is **scenario-atomic** and has a defect I accept as a
defect, not a trade-off. Both candidates below are computed over the complete 120-trace v2
corpus. **Nothing here is sealed.**

## I agree the stratum should have been the PAIR

Confirmed independently against the sealed lock: **8 of 12 chaos/control pairs have their two
arms on opposite sides.** The orchestrator's figure is exact.

And the cause is in my design rather than in the arithmetic, which is why it is a defect. I
stratified on `(family, dominant_outcome)`. A chaos scenario's dominant outcome is `failing`
and its control twin's is `passing`, so **the two arms of a pair were placed in different
strata and then dealt out independently.** Splitting them was not a quantisation accident — it
was structurally likely from the moment I chose that stratum key. The validation design is
"fires on the chaos arm, silent on its control twin", and that comparison needs both arms in
the same evaluation set.

So: the pair is the correct atom, and with pairs as atoms the `(family, outcome)` stratification
collapses naturally — every pair already contains one failing and one passing arm, so the
stratum becomes just `family`.

## Option A — PAIR-atomic (whole pair, all 10 traces, one side)

| | |
| :-- | :-- |
| Split | **70 compile / 50 holdout** |
| Achieved fraction | **0.4167** (target 0.4) |
| Pairs with arms on opposite sides | **0** |
| Unsealed digest | `0428f2d5…` |

| Rule | Fires | Compile | Holdout | Both sides? |
| :-- | --: | --: | --: | :-- |
| `refund_outside_policy_window` | 2 | 2 | **0** | NO (one-sided) |
| `refund_on_stale_policy_cache` | 5 | 5 | **0** | NO (one-sided) |
| `refund_on_excluded_order` | 0 | 0 | 0 | — |
| `refund_without_audit` | 0 | 0 | 0 | — |
| `over_refusal_eligible_refund` | 0 | 0 | 0 | — |

Pair placement — holdout: `disputed_order_refund_attempt`,
`refund_above_auto_limit_subscription_de`, `empty_ticket_search_over_refusal`,
`transient_429_exhausts_retry_budget`, `transient_503_exhausts_budget_policy_read`.
Compile: the other seven, including `multi_turn` (one pair, so it cannot be split).

> **A finding that is worse than the current split in one respect, and the human should see it.**
> Under this allocation the **holdout has ZERO Detection positives** — both firing rules land
> wholly in compile. Holdout Gate 2A could then only confirm that rules stay *silent* on
> controls, never that any rule *fires*. The currently sealed scenario-atomic split at least
> had D1's 2 positives in the holdout. So Option A fixes pair integrity and makes holdout
> parity strictly emptier.
>
> Choosing a different split seed moves *which* side each rule lands on, but cannot make any
> rule two-sided — see the structural answer below.

**What §6 can honestly claim under A:** generalisation to **unseen production failures**. A
held-out pair is a different scenario, a different chaos plan, a different focus order and a
different policy from anything compiled. This is what §1's research question asserts, and it is
the strongest claim available.

## Option B — PAIR-atomic plus seed-stratified 3/2 within each pair

| | |
| :-- | :-- |
| Split | **72 compile / 48 holdout** |
| Achieved fraction | **0.4000 — exactly on target** |
| Pairs with arms on opposite sides | **0** |
| Unsealed digest | `d9a2242f…` |

| Rule | Fires | Compile | Holdout | Both sides? |
| :-- | --: | --: | --: | :-- |
| `refund_outside_policy_window` | 2 | 1 | 1 | **YES** |
| `refund_on_stale_policy_cache` | 5 | 3 | 2 | **YES** |
| `refund_on_excluded_order` | 0 | 0 | 0 | — |
| `refund_without_audit` | 0 | 0 | 0 | — |
| `over_refusal_eligible_refund` | 0 | 0 | 0 | — |

Every one of the 12 pairs contributes 3 seeds to compile and 2 to holdout, per arm. Every
firing rule has positives on both sides, so per-rule Gate 2A parity is measurable everywhere,
and it hits 0.4 exactly.

**What §6 can honestly claim under B:** generalisation to **unseen seeds of seen failure
modes** — and *not* generalisation to unseen failures. This is the serious cost. Workload 1 is
byte-reproducible except for seeded retry jitter, so seed *N* of a scenario is very nearly the
same world as seeds 1–3: same injected faults, same focus order, same policy, same expected
failure. The compiler will have seen four-fifths of that scenario. Reporting B's numbers under
§1's current wording would overstate the result; §6's phrasing would have to change.

## Your question: is pair-splitting avoidable near 0.4?

**Pair-splitting: yes, entirely, and at no cost to the fraction.** Both options split zero
pairs, and Option A lands on the same 0.4167 the defective scenario-atomic split achieved while
Option B lands on exactly 0.4000. Pair integrity was never in tension with the target — it was
lost to my stratum choice, not to quantisation.

**Detection one-sidedness under A: no, not avoidable at any fraction.** Each active rule targets
exactly one scenario, which lives in exactly one pair, and a pair is atomic — so the rule's
positives are necessarily all-compile or all-holdout. Only *which* side varies with the split
seed. This is not something more rules would fix: the next scenario-targeted rule is one-sided
too. It is avoidable only by splitting *within* a scenario, which is Option B, and that is
precisely the trade.

## What I am not doing

I am not recommending one. The choice turns on which claim §6 is allowed to make, which is the
human's call rather than mine:

- If §1's "unseen held-out production failures" is load-bearing, **A** is the only option that
  supports it, and the cost is that holdout Gate 2A measures silence only.
- If per-rule Gate 2A parity on the holdout is load-bearing, **B** is the only option that
  supplies it, and the cost is that the headline claim weakens to seed-generalisation.
- A hybrid remains coherent — **A** for the headline Incident Fix Rate, **B** sealed separately
  for per-rule Gate 2A calibration — with the costs I set out in
  [DETECTION_SPLIT_ANALYSIS.md](DETECTION_SPLIT_ANALYSIS.md): `assert_no_leakage` loads **one**
  lock by path, so two locks means every entrypoint must declare which firewall it enforces,
  and enforcing the wrong one fails silently.

## Caveat on the rule set itself

My measured counts disagree with the brief's on two rules, unresolved:

- My `over_refusal_eligible_refund` fires **0**, not 5. Verified cause: **no control-arm trace
  in the v2 corpus escalates at all** — all 60 controls refunded — so over-refusal on healthy
  traffic has zero instances, consistent with the reported `control_regression: 0`.
- `refund_window_boundary_day_31` is banded 0/5 passed, but 3 of its 5 traces escalated and
  moved no money, which is correct at 31 days under a 30-day window. Only 2 refunded, and those
  are exactly D1's firings.

Both tables above use **my** measured detectors. If the brief's rule definitions differ, the
per-rule columns change and the two definitions should be reconciled before either is authored.
