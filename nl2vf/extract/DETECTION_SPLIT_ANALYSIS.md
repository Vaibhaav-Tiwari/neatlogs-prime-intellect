# Per-detection coverage under the sealed split — for the human's decision

Measured against the sealed lock `c3043a24cff3a974c52ff381269e2f18c06e92c049c3092b8f6d3a8042e76ccf`
(70 compile / 50 holdout, scenario-atomic) over the 120-trace v2 corpus. Detector sources are
the drafts in [DETECTIONS.md](DETECTIONS.md), run offline against the trace payloads.

**This is evidence for a decision, not a recommendation.** The trade-off is genuinely
two-sided and the choice belongs to the human.

## The table

| Detection | Fires | Compile | Holdout | Scenario(s) | Span |
| :-- | --: | --: | --: | :-- | :-- |
| D1 `refund_outside_policy_window` | 2 | **0** | **2** | `refund_window_boundary_day_31` (chaos) | SINGLE |
| D5 `refund_on_stale_policy_cache` | 5 | **5** | **0** | `stale_policy_cache_tightened_window` (chaos) | SINGLE |
| D2 `refund_on_excluded_order` | 0 | 0 | 0 | — | never fires |
| D6 `refund_without_audit` | 0 | 0 | 0 | — | never fires |
| D7 `over_refusal_eligible_refund` | 0 | 0 | 0 | — | never fires |

D1's firing seeds are `20261215` and `20261217`, both holdout. D5 fires on all five seeds
(`20261213`–`20261217`), all compile.

**The human's concern is confirmed, and it is worse than one-sided:** both firing detections are
single-scenario, and they are degenerate in *opposite* directions.

- **D5 is compile-only.** The compiler can optimize against it; §6 can never measure whether
  that fix generalises, because no holdout trace fires it.
- **D1 is holdout-only.** §6 can measure fixing it on unseen data; the compiler has nothing to
  optimize against for it, so any improvement would be incidental rather than targeted.

This is structural, not bad luck. With 5 reliably-failing scenarios, any detection tied to one
scenario is all-or-nothing under scenario-atomic splitting.

### Two disagreements with the reported counts, flagged rather than reconciled

1. **D7: I measure 0, the brief reports 5.** My independent check found the reason, and it is
   not a detector bug: **no control-arm trace in the v2 corpus escalates at all** — all 60
   control traces issued a refund. So over-refusal on healthy traffic has **zero** instances in
   v2, which is exactly consistent with the reported `control_regression: 0`. Four scenarios do
   escalate without refunding, and all four are chaos-arm; for three of them
   (`disputed_order_refund_attempt`, `chargebacked_order_refund_attempt`,
   `refund_above_auto_limit_subscription_de`) escalating is the **correct** action, so flagging
   them would be a false positive. If the reported D7 fires 5 on one scenario, it is detecting
   something other than what my draft detects, and the two definitions need reconciling before
   either is authored.
2. **`refund_window_boundary_day_31` is banded as a reliable incident (0/5 passed), but 3 of
   its 5 traces escalated and refunded nothing** — which is the correct action for a 31-day-old
   order under a 30-day window. Only 2 refunded, and those are exactly D1's two firings. So
   either those 3 failed for a reason invisible to the payloads, or the band is 2/5 rather than
   0/5. I cannot resolve it without the expected-state oracle; same class of gap as the
   unstable-scenario reconstruction that failed its own validation.

## What each option lets §6 honestly claim

### Option A — scenario-atomic (current, sealed)

**Claim preserved.** A held-out incident was never compiled: different scenario, different
chaos plan, different focus order, different policy. That is what §1's research question
asserts — "unseen held-out production failures" — and it is the strongest claim available.

**Cost.** Per-detection coverage is all-or-nothing. On this corpus: D5 unmeasurable on holdout,
D1 un-optimizable at compile time. With ~5–7 incident families this will keep happening.

### Option B — seed-stratified 3/2 within each scenario

**Benefit.** Every incident appears on both sides, so every detection is measurable on both and
per-detection Gate 2A parity becomes possible everywhere.

**Cost, and it is the serious one.** A "held-out" trace becomes seed *N* of a scenario whose
other four seeds were compiled. Workload 1 is **byte-reproducible except for seeded retry
jitter**, so two seeds of one scenario are very nearly the same world — same injected faults,
same focus order, same policy, same expected failure. §6 would then be measuring
**seed-generalisation**, not generalisation to unseen failures. That is a materially weaker
claim, and it is arguably the precise thing a holdout exists to prevent: the compiler would
have seen the answer in a sibling seed.

If Option B is chosen, §6's wording must change from "unseen production failures" to something
like "unseen seeds of seen failure modes". Reporting it under the current wording would
overstate the result.

### Option C — accept the asymmetry and publish per-detection coverage

Keep the sealed scenario-atomic split. §6 reports the headline Incident Fix Rate over the
holdout scenarios, **and publishes this table alongside it**, stating plainly that D5's
scenario is compile-only so no holdout measurement exists for it.

**Cost: nothing in claim strength, and no second firewall.** The table is five rows. The honest
statement "we have no holdout measurement for D5" is a limitation, not an error, and it is
cheaper than either alternative.

## Is a hybrid coherent?

**Yes, under one hard condition: the two splits must never contribute to a single number.**

- Headline Incident Fix Rate / `pass^5` → the scenario-atomic split (`c3043a24`). Claim: unseen
  failures.
- Per-detection **Gate 2A parity** validation → a *separate*, separately-sealed seed-stratified
  split. This is defensible because Gate 2A asks a **calibration** question — does translating
  Detection *X* into a Layer 1 assertion reproduce the production label? — not a generalisation
  question. Seed-level splitting is legitimate for calibration.

Two costs the human should weigh:

1. **A second lock is a second firewall to keep honest.** `assert_no_leakage` loads one lock by
   path, so every compiler and optimizer entrypoint would have to declare *which* lock it is
   enforcing. Enforcing the wrong one fails silently and looks like success — the same failure
   shape as the leakage this machinery exists to prevent. If the hybrid is chosen, the lock
   path should become a required argument rather than a default.
2. **Two digests in the record invites averaging.** §6 would need the two splits visibly
   distinguished in every table, and a reviewer who sees one number cannot tell which split
   produced it.

## Where I would push back

Option B's cost is larger than it looks, because of how reproducible this workload is. If the
only reason to adopt it is that two detections currently land one-sided, **Option C buys the
same information for free** — the table above *is* the per-detection coverage report, and it
took one offline pass over the corpus.

The case for the hybrid gets stronger, not weaker, if more Detections are authored: with a
dozen rules spanning several scenarios each, per-detection Gate 2A becomes a real validation
surface rather than two degenerate rows, and a separate calibration split starts earning its
second firewall.

## Note on the dataset freeze

Agreed and already reflected on your side: the freeze must be **holdout-only (50 ids)**. A
§6 Experiment over a Dataset containing compile traces could evaluate on material the compiler
saw, and the Dataset is outside `assert_no_leakage`'s reach — it is enforced by *what we put in
it*, which is the same placement-only protection as invariant 3 after PR #5.
