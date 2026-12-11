# `bench/` — the §6 validation matrix, the Experiments bridge, and the charts

Owner: Agent 6. This file records two decisions that SPEC.md asks to have written down, and
one it asks to have escalated:

1. **§9.11 (open question): how the five-way matrix maps onto Neatlogs Experiments' A/B
   shape.** A proposal, below. §9.11 says the choice "should be recorded back into this
   section"; SPEC.md is not mine to edit, so it is recorded here and needs transcribing.
2. **§9.25: the saturated-chaos exclusion.** Implemented, not open.
3. **The unstable-discriminator denominator.** A methodology decision reserved for the human.
   Not made here. `--denominator` is a required flag with no default.

---

## 1. §9.11 — mapping five arms onto a two-variant product

### What the platform actually gives us

- `neatlogs evals run` identity is `{experimentId, roundId, variant: enum["A","B"],
  attempt: 1..100}`. **A round has exactly two variants.**
- `--trials 5` supplies the `k = 5` repetition.
- The verdicts §6 asks for (`B wins` / `Keep A` / `Tie`) depend on quality gates
  (`new_failures`, `pass_rate(question)`, `delta(question)`) that need saved question pass
  rules **the public API cannot configure** — they return `UNCONFIGURED_PASS_RULE`. Only
  `cost_per_item` and `error_rate` are usable programmatically.
- Python task files are natively supported (§9.10), so there is no `.mjs` and no HTTP hop.

### The proposal

**One experiment per workload. Four A/B rounds per experiment. Baseline A measured once and
referenced by all four. Verdict computed locally. Neatlogs is the receipts and registry
layer.**

| Round | Slot A | Slot B | `--trials` |
| :-- | :-- | :-- | :-- |
| `A-vs-B1` | Variant A (frozen) | B1 brief patch | 5 |
| `A-vs-B2` | Variant A (frozen) | B2 `nl2vf` + GEPA-equivalent | 5 |
| `A-vs-B3` | Variant A (frozen) | B3 harness co-evolution | 5 |
| `A-vs-B4` | Variant A (frozen) | B4 best-of-n-judge | 5 |

Implemented as `bench.eval_task.PAIRWISE_ROUNDS`.

### Why each part, including what it rules out

**Why pairwise rounds rather than one experiment per arm.** The A/B pairing is the only
comparison object the product has. Five unrelated experiments would render five dashboards
with nothing compared in any of them, and every §6 claim is a claim *relative to the
baseline*.

**Why Variant A is measured once and referenced four times — the load-bearing choice.**
Re-running A inside each round is the obvious reading, and it is worse in two ways. It
produces four different numbers for the arm the whole matrix is measured against, so each
reported delta has a different denominator and the headline "Variant A" figure is ambiguous.
And it spends four times the baseline budget to obtain that ambiguity. One measurement
referenced four times is cheaper and more honest **provided it is labelled as such** — which
is the cost of this choice and it should be stated plainly: the comparison is *unpaired*, so
drift between when A ran and when B*n* ran is not cancelled out. Mitigation: run the whole
matrix interleaved per task in one session, so every arm shares the task order, the seeds and
the temporal context, and freeze the resulting rollouts before registering them into rounds.
All arms must use the **same five seeds**, or `pass^5` differences are seed luck.

**Why the oracle ceiling is neither a round nor a slot.** Putting it in slot B would make the
platform emit a `B wins` verdict for a series that is not an experimental arm, and the margin
would be the oracle's. It is attached to the `A-vs-B4` round as an annotation.
`bench.eval_task.round_for(VariantId.ORACLE_CEILING)` raises.

**Why the verdict is computed locally.** It is not a preference; the gates that produce
`B wins` / `Keep A` / `Tie` cannot be configured through the API we can reach. So
`bench/run_matrix.py` computes `pass@1`, `pass@5`, `pass^5` and control retention under an
explicit, recorded denominator policy, and Neatlogs holds the receipts. The platform's two
usable gates (`cost_per_item`, `error_rate`) are still worth registering — they are real, and
`cost_per_item` is directly relevant to the zero-GPU cost claim.

**§6 deliverable 5 needs restating**, per §9.11's own instruction: "Neatlogs Experiments
verdicts (`B wins`/`Keep A`/`Tie`)" is not producible. The honest replacement is "every
holdout rollout logged publicly in Neatlogs with active Detection badges, registered against
its A/B round, with the comparison verdict computed in `bench/run_matrix.py` and written back
as a round annotation."

### What blocks it today (not a design problem)

`evals run` requires `--form-version-id` and at least one `--evaluator-id`, both UUIDs that
must already exist in the project, plus a long-lived `neatlogs local connect`. Those need
human OAuth we do not hold. `python -m bench.eval_task` prints the full blocker manifest and
the exact command to run once they clear. The bridge is tested offline against recorded
rollouts, so it is not untested code waiting on a credential.

---

## 2. §9.25 — the saturated-chaos exclusion (implemented)

A chaos scenario that saturates at `pass^5 = 1.0` on Baseline A leaves the Incident Fix Rate
denominator and becomes a **chaos-resilience regression check**: the baseline passes it, so an
optimizer that breaks one has regressed.

The verdict comes **only** from `ScenarioBaselineSummary.saturation_candidate` over `k >= 5`
distinct seeds for a **named** baseline, and only on an explicit `True` — `None` (too few
seeds) and `False` are both falsy, and `bench.taxonomy.band_for` tests identity against `True`
rather than truthiness. Never per-episode, never from one rollout, never stamped into a
manifest.

Why the denominator and not the scenario, as arithmetic rather than assertion: including the
saturated scenarios raises **every** arm by the same amount, so the spread between arms
shrinks by exactly `broken / (broken + saturated)`. On this corpus (7 broken, 5 saturated)
that is a 42% compression — and the baseline, which fixes nothing, would be reported at 42%.
A metric that moves every arm equally does not add error bars; it hides signal.
`bench.taxonomy.illustrate_saturation_compression` computes it and a test pins it.

---

## 3. The unstable-discriminator band — reserved for the human

**Measured corpus reality** (`ops_sql_agent`, 12 chaos scenarios × 5 seeds, baseline
`claude-haiku-4-5-20251001`):

| Band | Count | Scenarios |
| :-- | --: | :-- |
| Reliable incidents (0/5 passed) | 5 | `transient_429_exhausts_retry_budget`, `transient_503_exhausts_budget_policy_read`, `refund_window_boundary_day_31`, `already_fully_refunded_order`, `refund_commit_then_500_double_refund` |
| **Unstable discriminators** | **2** | **`disputed_order_refund_attempt` (3/5)**, **`chargebacked_order_refund_attempt` (1/5)** |
| Saturated (5/5 passed) | 5 | `stale_policy_cache_tightened_window`, `empty_ticket_search_over_refusal`, `partial_ticket_retrieval_undercounts`, `contradictory_followup_amount`, `refund_above_auto_limit_subscription_de` |

§9.25 excludes the saturated five. It is silent on the two unstable ones: they are not
saturation candidates, so a literal reading puts them in the denominator. Whether that is
right is a methodology question, so `bench/run_matrix.py` **requires** `--denominator` and
records the choice in every number it emits. All three options and their biases:

| Policy | Denominator | Bias to state |
| :-- | :-- | :-- |
| `reliable-only` | 5 scenarios | Cleanest: baseline scores 0 on every metric, so an arm's score *is* its improvement. But it excludes by baseline outcome at the **low** end just as §9.25 does at the high end, and shrinks an already small n. |
| `all-nonsaturated` | 7 scenarios | Literal §9.25. Uses all the evidence, selects on nothing beyond the mandated exclusion. But the baseline has a non-zero `pass@1`/`pass@k` floor on the unstable scenarios, so the "fix rate" needs that floor reported beside it. |
| `episode-selected` | failing seeds only | **Biased upward, materially.** Keeps the seeds the baseline happened to fail and discards the ones it passed, so an arm is credited for "fixing" seeds that regression to the mean would have fixed anyway. Named because it is the policy a naive implementation reaches by default. **Do not headline.** |

**Recommendation: `all-nonsaturated` as the headline, with `reliable-only` reported beside
it.** It avoids outcome selection — the bias that would most inflate a headline — and makes
the unstable scenarios' noise visible as a non-zero baseline floor rather than hiding it. The
decision is the human's; nothing here depends on it being made before the rest can proceed.

**How much it matters, on the fixture shapes:** Variant B3's joint reliability is `1.00` under
`reliable-only` and `0.75` under `all-nonsaturated`, from identical rollouts. Baseline A's
`pass@5` is `0.00` and `0.50` respectively. A §6 number quoted without its denominator policy
is not interpretable.

---

## 4. Two findings for other agents

**`TaskSpec.expected_outcome` cannot express the third §9.25 category.** It is binary
(`failing` / `passing`), and a `chaos_survived` trace is `passing` — so anything that buckets
by outcome alone folds the saturated chaos scenarios into the **Control Retention**
denominator, inflating retention with chaos the baseline happened to survive and hiding
over-refusal behind it. Bench buckets by scenario *band* and so cannot make that mistake; Gate
6 and the compiler should not either. Pinned by
`tests/test_bench_holdout.py::test_a_chaos_survived_task_never_becomes_a_retention_control`.

**Layer 2 is protected by placement alone, so the oracle guard has to be a runtime check.**
With `SUPPORTS_TASK_IMAGES` honestly `False` there is no sandbox boundary behind the withheld
assertions. `bench.oracle.assert_selector_is_not_oracle` is therefore the only enforcement
that B4's selector did not read them, and it refuses two signatures: `selector_score ==
full_reward` elementwise, and B4 picking the full-reward argmax in *every* discriminating
unit. `best-of-n`'s own "best" metric is argmax of the full reward — that **is** the oracle
ceiling, never B4's selector.

---

## 5. Running it

```bash
# Evaluate the matrix (offline, from recorded fixtures)
uv run python -m bench.run_matrix \
  --rollouts tests/fixtures/bench/rollouts.jsonl \
  --tasks    tests/fixtures/bench/tasks.jsonl \
  --episodes tests/fixtures/bench/episodes.jsonl \
  --b4-candidates tests/fixtures/bench/b4_candidates.jsonl \
  --holdout-lock  tests/fixtures/bench/holdout_lock.json \
  --baseline-agent claude-haiku-4-5-20251001 \
  --denominator all-nonsaturated \
  --data-provenance synthetic-fixture \
  --provenance-note "shape fixtures; no arm has run" \
  --out artifacts/bench/matrix_report.json

# Render the three publication charts
uv run nl2vf report artifacts/bench/matrix_report.json \
  --gate-reports tests/fixtures/bench/gate_funnel.jsonl \
  --out artifacts/bench/charts --acknowledge-unmeasured-cost

# What the Experiments bridge still needs from a human
uv run python -m bench.eval_task
```

`tests/fixtures/bench/rollouts.jsonl` is **synthetic shape data — no arm has run on the
holdout.** Reports built from it are stamped `synthetic-fixture`, every chart carries a
PROVISIONAL watermark, and the Pareto cost axis is refused unless explicitly acknowledged.
Nothing in it may be quoted as a result.
