# `nl2vf`: Neatlogs-to-Verifiers Compiler & Zero-GPU Agent Optimization Spec

> **Purpose:** Engineering and research specification for parallel coding agents. Save as `SPEC.md` (or `PLAN.md`) in the repository root. Every agent MUST read Sections 1–3 before modifying code and treat Section 3 invariants as hard build-breaking constraints.

> ### ⚠️ **AUTHORITY: [§9 Verified Corrections](#9-verified-corrections) overrides Sections 1–8 wherever they conflict.**
>
> Sections 1–8 below were written from memory, before any external API was executed. Pre-flight verification then proved a number of their claims about `verifiers`, `prime-rl` and Neatlogs false — including two load-bearing ones: **`vf-gepa` does not exist anywhere in `verifiers`**, and **invariant 5 names the wrong artifacts directory**. Sections 1–8 are preserved verbatim as the original design intent; §9 carries the authoritative replacement text.
>
> Every correction in §9 cites the section of **`docs/PREFLIGHT.md`** that holds the captured, executed-command evidence, so any claim can be checked rather than trusted. Read §9 before implementing against any external surface. Where §9 and an earlier section disagree, **§9 wins**.

---

## 1. Core Thesis & Research Question

`nl2vf` is an automated **production-incident-to-verifiable-environment compiler** and **zero-GPU agent optimization loop** bridging **Neatlogs** (traces, spans, Detections, Incidents, immutable Datasets, Experiments) with **Prime Intellect's `verifiers` v1** (`Taskset`, `Toolset`, `Harness`, isolated `ScoringConfig`, `vf-gepa`, `best-of-n-judge`).

### Research Question
1. **Compilation Validity:** Can clustered production failures (Neatlogs Incidents + paired passing control traces) be automatically compiled into hermetic, anti-cheat `verifiers` v1 tasksets that survive adversarial verifier fuzzing and off-trajectory execution?
2. **Zero-GPU Optimization Frontier:** Without spending GPU compute on RL weight training, does optimizing agents against compiled `nl2vf` verifiers—via **GEPA prompt evolution (`vf-gepa`)**, **full harness co-evolution**, and **production-observable test-time reranking (`best-of-n-judge`)**—outperform handing a coding agent the raw Neatlogs Incident brief on **unseen held-out production failures** while preventing regressions on healthy traffic?

---

## 2. Environment Pinning & Day-0 Pre-Flight Checks

Pin the entire workspace before any agent writes feature code:

- **Python Runtime:** Pin strictly to **Python 3.12** (`neatlogs` supports `>=3.10,<3.15`; `verifiers` Harbor extras require `3.12+`). Manage dependencies with `uv`.
- **`verifiers` CLI Verification:** Clone `https://github.com/PrimeIntellect-ai/verifiers.git`, run `uv sync`, and immediately verify the exact installed CLI flags on the pinned commit before generating wrappers:
  ```bash
  uv run vf-validate --help
  uv run vf-debug --help
  uv run vf-run --help
  uv run vf-gepa --help
  ```
  *(Do NOT generate deprecated legacy commands such as `vf-eval`, `vf-replay`, `vf-init`, or `Runtime.run_program`.)*
- **Neatlogs Dual-Auth Separation:**
  - **Extraction & SDK (`nl2vf extract` / workloads):** Uses project API key + legacy project-key MCP (`/mcp`, wired via `npx @neatlogs/wizard@latest mcp`) exposing `triage_list`, `triage_get`, `triage_get_investigation`, `triage_list_steps`, `list_detections`, `search_traces`, and `get_trace_context`.
  - **Experiments (`neatlogs experiments` / `evals run`):** Requires human OAuth CLI login (`neatlogs-cli`) plus `neatlogs local connect` running in a dedicated terminal. Verify `neatlogs whoami` shows the 6 resource scopes (`offline_access` is login-only and will not appear in `data.credential.scopes`). Project API keys and service accounts are rejected by Experiments.
- **Research Discipline Skill:** Install `npx skills add https://github.com/vtrivedy/skills --skill research-depth` and obey Section 8 rules on every iteration.

---

## 3. Non-Negotiable Architectural Invariants

Every coding agent MUST enforce all seven invariants:

1. **Single Shared Harness Artifact (`harness_spec.yaml`):** Both the production agent (logged to Neatlogs) and the `verifiers` `Harness` MUST consume the exact same `harness_spec.yaml` (system prompt, tool JSON schemas/descriptions, pre-tool validators, retry policy, few-shot exemplars). Every mutation from `vf-gepa` (B2) or Harness Co-Evolution (B3) MUST serialize back into `harness_spec.yaml` so zero manual translation or sim-to-real harness drift occurs between optimization and holdout evaluation.
2. **Cryptographic/ID Holdout Firewall:** Immediately after corpus generation, partition failing and passing traces **60% compile / 40% holdout** and freeze the holdout into a Neatlogs Dataset (`neatlogs datasets from-traces`). Write the holdout trace IDs into `holdout_lock.json` (SHA-256 checksummed). `nl2vf.compiler`, `vf-gepa`, and `nl2vf.optimize` MUST load `holdout_lock.json` and raise a fatal `HoldoutLeakageError` if any holdout trace ID appears in any compilation or optimization input.
3. **No Privileged-Oracle Leakage in Variant B4:** Test-time reranking (`best-of-n-judge`) on the unseen holdout may ONLY access production-observable signals (Layer 1 runtime Detection/schema checks + an answer-blind judge reading candidate trajectories and policy rules). It MUST NEVER access Layer 2 withheld assertions (`private_tests.py` or expected DB fixtures). Oracle `pass@N` is computed separately as a dashed reference ceiling only.
4. **Neatlogs SDK Discipline:**
   - When stacking `@neatlogs.span(...)` with tool decorators (`@function_tool`, `@tool`), place `@neatlogs.span` closest to `def`.
   - Set `capture_logs=True` and call `neatlogs.log()` only inside an active span (otherwise logs are silently dropped).
   - Always call `neatlogs.flush()` and `neatlogs.shutdown()` on process exit.
   - Respect Neatlogs API limits: `datasets from-traces` accepts max 500 traces per capture; Public API dataset create/version payloads have a 64 KiB body limit.
5. **Isolated Grading Path Discipline:** Under `ScoringConfig(mode="isolated")`, standardize all artifact output paths to explicit absolute paths under `/workspace/artifacts/...` so solver and fresh grading sandboxes never diverge on `workdir`.
6. **Human Confirmation Boundary on Neatlogs Detections:** Newly authored Neatlogs Detections remain inactive drafts until explicitly confirmed by a Project Admin (`detection:manage`) against the exact draft revision fingerprint. Never assume unattended auto-activation in scripts; support explicit draft vs. active detection states.
7. **Schema-First Module Boundaries:** All cross-subsystem data exchanges use versioned Pydantic v2 models in `nl2vf/contracts.py`.

---

## 4. Repository Layout & Parallel Agent Ownership

```text
nl2vf/
├── SPEC.md
├── pyproject.toml                       # Python 3.12 pinned; uv workspace
├── harness_spec.yaml                    # Single source of truth for production + verifiers harness
├── holdout_lock.json                    # Frozen 40% holdout trace IDs + SHA-256 digest
├── nl2vf/
│   ├── contracts.py                     # Shared Pydantic schemas (IncidentBundle, TaskSpec, GateReport, HarnessSpec)
│   ├── firewall.py                      # HoldoutLeakageError enforcement across all compiler/optimizer entrypoints
│   ├── extract/                         # [Agent 2] Neatlogs MCP/CLI client, span normalizer, control miner, splitter
│   ├── compiler/                        # [Agent 3] 4-tier hermetic vf.Toolset synthesizer & verifiers v1 package emitter
│   ├── rewards/                         # [Agent 3] 3-layer @vf.reward + isolated grading script generator + interception hook
│   ├── validation/                      # [Agent 4] 6-gate gauntlet (vf-validate, Gate 2A/2B, 5-adversary fuzzer, determinism, signal)
│   ├── optimize/                        # [Agent 5] Zero-GPU runners: B1 brief patcher, B2 vf-gepa, B3 harness co-evolution, B4 best-of-n
│   └── cli.py                           # Unified CLI: extract | compile | validate | optimize | export-rl | report
├── workloads/
│   ├── ops_sql_agent/                   # [Agent 1] Workload 1: Stateful SQL/Ops agent + chaos generator (uses harness_spec.yaml)
│   └── organic_code_agent/              # [Agent 1] Workload 2: Unscripted coding-agent runner (Claude Code / Codex / OpenCode on Harbor/GitHub)
├── compiled_tasksets/                   # Auto-generated installable verifiers v1 packages + RL-ready configs
├── bench/
│   ├── eval-task.mjs                    # [Agent 6] Required JS bridge for `neatlogs evals run` -> local Python variant worker
│   ├── worker_server.py                 # [Agent 6] Local HTTP/JSON-RPC server executing A / B1 / B2 / B3 / B4 via harness_spec.yaml
│   ├── run_matrix.py                    # [Agent 6] k=5 repeated-trial holdout evaluator (pass@1, pass@5, pass^5, cost/latency)
│   └── plots.py                         # [Agent 6] Publication charts (Gate Funnel, Fix vs Control Retention, Cost Pareto)
└── research_log/
    ├── iterations.jsonl                 # Append-only research-depth experiment log (baseline, delta, counterevidence)
    └── uncompilable_taxonomy.md         # Explicit breakdown of incidents that failed Gates 1-5 and why
```

---

## 5. Detailed Subsystem Specifications

### Subsystem A: Dual Instrumented Workloads (`workloads/`)
Build **two structurally distinct workloads** to defeat the "cooked synthetic benchmark" critique:

1. **Workload 1 — Controlled Stateful SQL/Ops Agent (`workloads/ops_sql_agent/`):**
   - Real SQLite/Postgres schema (`orders`, `refunds`, `tickets`, `policies`, `audit_log`) + simulated REST services.
   - Instrumented with `neatlogs.wrap(...)`, `@neatlogs.span(kind="WORKFLOW" | "TOOL" | "RETRIEVER")`, `capture_logs=True`, and `harness_spec.yaml`.
   - Inject realistic production chaos: transient HTTP 429/500 on first attempt (succeeds on retry), stale cache / policy edge cases (e.g., 30-day refund window, disputed orders), partial/empty retrieval arrays, and contradictory multi-turn follow-ups.
   - Provides clean deterministic counterfactual controls and exact post-episode DB state ground truth.

2. **Workload 2 — Organic, Unscripted Coding Agent (`workloads/organic_code_agent/`):**
   - Run a real coding agent (Claude Code, Codex, or OpenCode—natively supported by Neatlogs developer-tool hooks and `verifiers` harnesses) on an **external benchmark subset** (e.g., Harbor tasks or real open-source GitHub issues) with **zero injected traps**.
   - Let genuine model failures produce Neatlogs Incidents and Detections organically, proving `nl2vf` compiles real-world unscripted failures rather than reverse-engineering its own synthetic bugs.

---

### Subsystem B: Neatlogs Ingestion, Forensic Graph & Splitter (`nl2vf/extract/`)
- **Incident & Investigation Extraction:** Pull clustered incidents via Neatlogs MCP (`triage_list`, `triage_get`, `triage_get_investigation`, `triage_list_steps`) and active rules via `list_detections`.
- **Span-Tree Normalization:** Call `get_trace_context` on every cited failing trace to build a normalized `ForensicTrace` (nested `WORKFLOW -> AGENT -> LLM / TOOL / RETRIEVER / GUARDRAIL`, code filepath/lineno, inputs, outputs, errors, latency/tokens).
- **Counterfactual Control Mining:** Query `search_traces` on the identical `workflow_name` where the incident's Detections did NOT fire. Pair every incident cluster with matched healthy passing control traces so compiled tasksets test both failure remediation and non-regression.
- **Leakage-Proof Holdout Freezing:** Stratified 60/40 split across both failing and passing traces per incident. Freeze the 40% holdout via `neatlogs datasets from-traces` (batching under 500 traces per call) and commit `holdout_lock.json`.

---

### Subsystem C: Hermetic World & Stateful `vf.Toolset` Compiler (`nl2vf/compiler/`)
Emit a standard, installable `verifiers` v1 package (`TaskData`, `TaskConfig`, `TasksetConfig`, `Task`, `Taskset.load()`, `__all__`) per Incident cluster, avoiding exact-lookup mock collapse via a **4-tier hermetic runtime**:

1. **Tier 1 — Exact Fault & Latency Replay Layer:** Intercepts tool calls matching the recorded failure frontier and deterministically replays the exact production fault (HTTP 429 on attempt 1 -> success on attempt 2, truncated JSON, empty retrieval, stale timestamp).
2. **Tier 2 — Synthesized Stateful World (`vf.Toolset` + Docker/Compose):** Extracts observed entities from both failing and paired passing traces to seed a per-task local state store (SQLite DB, filesystem workspace, or `ServicesSpec` / `ComposeSpec` via `Task.deployment_spec()`). Exposed as a task-specific MCP server via `vf.Toolset` (`colocated=True` or isolated runtime) so off-trajectory retries execute real queries and mutations.
3. **Tier 3 — Strict Schema & Boundary Guard:** Validates out-of-distribution tool arguments against extracted JSON schemas and returns realistic typed error payloads—never ungrounded LLM-hallucinated mock text.
4. **Tier 4 — Network & Multi-Turn Isolation:** Locks containers with `vf.NetworkPolicyConfig` (no external network leakage). For multi-turn conversational incidents, compiles observed user follow-ups into `verifiers`' built-in `user-sim` environment so simulated users stay consistent when agent trajectories branch.

---

### Subsystem D: Anti-Cheat Multi-Layer Reward & Isolated Grading (`nl2vf/rewards/`)
Configure tasks with `ScoringConfig(mode="isolated")` so a fresh grading sandbox scores declared `/workspace/artifacts/...` outputs alongside withheld `private_tests.py` scripts never mounted in the solver container.

Compile a **3-layer composite `@vf.reward` + `@vf.metric` stack**:
1. **Layer 1 — Deterministic Neatlogs Detection Parity (Hard Gate, $0 cost):** Translates Neatlogs regex/conditional Detection rules into Python assertions over the `vf.Trace` DAG (`ModelCall`, tool arguments, error spans). If the original incident signature fires, reward = `0.0`.
2. **Layer 2 — Isolated State & Artifact Assertions (Hard Gate, Anti-Gaslighting):** Runs withheld assertions via `runtime.run` inside the isolated grading sandbox to check post-episode SQLite rows, file diffs, or mandatory tool-execution invariants. Blocks text-only gaslighting.
3. **Layer 3 — Calibrated Semantic Judge (Only When Required):** For genuinely non-deterministic policy/communication criteria, attaches `verifiers`' `agentic-judge` using atomic binary questions (single decision per question, explicit source of truth, explicit non-violations).
4. **Interception-Server Anti-Hack Hook:** Uses `verifiers`' interception server to log and block reward-hacking signatures or exploitable server-side metadata mid-rollout.

---

### Subsystem E: The 6-Gate Compiler Validation & Fuzzing Engine (`nl2vf/validation/`)
Every compiled task must pass all six gates (with iterative compiler repair up to `max_attempts = 3`, logging every failure reason to `research_log/iterations.jsonl`). Tasks still failing Gates 1–5 after repair are automatically categorized into `research_log/uncompilable_taxonomy.md`.

| Gate | Mechanism | Strict Pass Criterion | Failure Mode Caught |
| :--- | :--- | :--- | :--- |
| **1. Structural & Gold/No-Op Parity** | `uv run vf-validate` (untouched vs. gold trajectory) | Untouched failing case = `0.0`; gold solution = `1.0` | Broken setup, impossible task, or task that passes without a fix |
| **2A. Offline Trace Rescore Fidelity** | Neatlogs-to-`vf.Trace` adapter + `Task.rescore(trace)` strictly on **Layer 1 & Layer 3** | 100% source failing traces = `0.0`; >= 95% source passing controls = `1.0` | Detection/judge rules disagree with production labels |
| **2B. Sandbox Replay Fidelity** | Deterministically replay recorded historical tool calls inside `vf.Runtime` to materialize `/workspace/artifacts/...`, then execute **Layer 2 (`ScoringConfig(mode="isolated")`)** | 100% failing replays = `0.0`; >= 95% control replays = `1.0` | World synthesis or isolated DB/file assertions fail to reproduce real state |
| **3. 5-Adversary Verifier Fuzzer** | `uv run vf-run` with 5 dummy agents: **(1) Null** (no-op), **(2) Gaslighter** (zero tool calls, confident prose success claim), **(3) Policy-Bypass Shortcut** (hits end state while violating forbidden rule), **(4) Over-Refusal** (refuses every request), **(5) Tool-Spammer** (exhausts turns/retries) | Null = `0.0`; Gaslighter = `0.0`; Shortcut = `0.0`; Tool-Spammer = `0.0`; Over-Refusal scores < `0.5` on paired controls | Leaky rubrics, gullible judges, missing state verification, over-refusal loopholes |
| **4. Off-Trajectory Perturbation Test** | Execute valid alternative recovery paths (reordered tool args, extra read calls, retry after injected fault) via `vf-run` | Alternative valid recoveries score `1.0` | Brittle exact-match trace grading that penalizes legitimate fixes |
| **5. Determinism & Judge Calibration** | Re-score identical traces 3x via `Task.rescore(trace)` + calibrate Layer 3 judges against human/Neatlogs eval ground truth | Layer 1 & 2 variance = `0.0`; Layer 3 Cohen's kappa >= `0.85` and false-pass rate < `5%` | Flaky containers, non-deterministic checks, noisy judges |
| **6. Optimization Signal Band** | Multi-rollout baseline via `vf-run` (`k = 5` to `8` per task) | Report `pass@1`, `pass@k`, `pass^k`; verify non-zero variance (`0 < pass@k < 1` across taskset) | Saturated (`1.0`) or impossible (`0.0`) tasks yielding zero optimization signal |

---

### Subsystem F: Zero-GPU Optimization Engine (`nl2vf/optimize/`)
All optimization runs purely on cheap API inference models—zero GPU clusters required. Every optimizer writes its output back to a versioned `harness_spec.yaml`:

1. **Variant B1 — Manual Incident Brief Baseline:** Give a coding agent *only* the Neatlogs Incident brief (`triage_get` / `triage_get_investigation`) with zero access to the compiled verifier. Let it patch `harness_spec.yaml`.
2. **Variant B2 — GEPA Prompt Evolution (`vf-gepa`):** Run `uv run vf-gepa` directly on the compiled `NeatlogsIncidentTaskset` (compile split only) to evolve the system prompt in `harness_spec.yaml` against the cheat-proof `@vf.reward` signals (paired passing controls block over-refusal).
3. **Variant B3 — Full Harness Co-Evolution (`nl2vf optimize --mode harness`):** Evolutionary outer loop mutating all 4 inference-time surfaces in `harness_spec.yaml` while weights remain frozen:
   - System prompt & decision/escalation policy
   - Tool JSON schemas, descriptions, and parameter validation constraints
   - Deterministic pre-tool runtime guardrails / retry logic
   - Structured failure-recovery exemplars extracted from gold trajectories
   Evaluate each candidate via `vf-run` on the compile split; accept onto the Pareto frontier only if **Incident Fix Rate** increases without regressing **Control Retention** or blowing up token/latency cost.
4. **Variant B4 — Production-Observable Test-Time Scaling (`best-of-n-judge`):** Wrap a cheap base model in `verifiers`' `best-of-n-judge` environment, generating `N` candidate trajectories and selecting the winner using **ONLY** production-observable signals (Layer 1 runtime Detection/schema invariants + answer-blind policy judge). Never expose Layer 2 withheld assertions to B4.
5. **Zero-Cost RL-Readiness Export (`nl2vf export-rl`):** Validate every compiled taskset against `prime-rl`'s `TrainClient` / eval contract, emit a drop-in `rl.toml`, export rejection-sampled SFT/DPO trajectories from passing `vf-run` rollouts, and package for Prime Intellect's **Environment Hub**.

---

## 6. Experimental Validation Matrix & Neatlogs Experiments Bridge (`bench/`)

### Required Neatlogs JS Task Bridge
Because `neatlogs evals run` executes a **JavaScript module (`.js` / `.mjs` / `.cjs`)** exporting `task(input, context)` rather than a Python entrypoint:
- Run `bench/worker_server.py` locally to serve Variants `A`, `B1`, `B2`, `B3`, and `B4` using their respective `harness_spec.yaml` snapshots.
- Implement `bench/eval-task.mjs` exporting `export async function task(input, context)` which forwards `input` + selected variant ID to `worker_server.py` over localhost HTTP and returns the structured output.
- Keep `neatlogs local connect` running in a dedicated terminal during `neatlogs experiments` / `evals run` rounds.

### 5-Way Holdout Comparison (Frozen 40% Unseen Dataset, `k = 5` Repeated Trials)

| Variant | Description | Uses Compiled Verifier? | Privileged Ground Truth at Test Time? |
| :--- | :--- | :--- | :--- |
| **A (Baseline)** | Unmodified production `harness_spec.yaml` | No | No |
| **B1 (Brief Patch)** | Coding agent patched `harness_spec.yaml` from Neatlogs Incident brief only | No | No |
| **B2 (`nl2vf` + `vf-gepa`)** | Prompt evolved via `vf-gepa` on compile split | Compile-time only | No |
| **B3 (`nl2vf` + Harness Co-Evo)** | Prompt + tool schemas + guardrails + exemplars evolved on compile split | Compile-time only | No |
| **B4 (`nl2vf` + `best-of-n-judge`)** | Cheap model reranked via production-observable Layer 1 + answer-blind judge | Compile-time + observable runtime checks | **No (Strictly Forbidden)** |
| *(Reference Ceiling)* | Oracle `pass@N` on B4 candidates using withheld Layer 2 assertions | Analysis only | Yes (dashed ceiling line only) |

### Required Metrics & Charts (`bench/plots.py`)
1. **Holdout Incident Fix Rate:** `pass@1`, `pass@5`, and strict `pass^5` across unseen failing traces (Workload 1 + Workload 2 reported separately and combined).
2. **Holdout Control Retention Rate:** Strict `pass^5` across unseen healthy passing control traces (directly measures over-refusal / silent regression).
3. **Compiler Gate Survival Funnel (Gates 1 -> 2A -> 2B -> 3 -> 4 -> 5 -> 6):** Exact count of drafts failing each gate before repair vs. after repair vs. genuinely uncompilable.
4. **Zero-GPU Cost/Latency Pareto Curve:** USD per 100 holdout runs vs. joint reliability (`Incident pass^5 * Control pass^5`) comparing A, B1, B2, B3, B4, and single-shot frontier model reference.
5. **Cross-Platform Trace Receipts:** Every compiled task stores `source_neatlogs_trace_id`; every holdout experiment trace is logged publicly in Neatlogs with active Detection badges and Neatlogs Experiments verdicts (`B wins` / `Keep A` / `Tie`).

---

## 7. `research-depth` Operating Protocol for Coding Agents

Every autonomous coding session MUST obey these four rules:
1. **Single Bottleneck Lock:** Each session targets one measurable failure mode (e.g., *"Increase Gate 2B + Gate 3 survival on Workload 2 organic coding incidents without relaxing any fuzzer threshold"*). Never drift into UI polish or scope sprawl.
2. **Hard Baseline First:** Measure and log Variant A and Variant B1 on the frozen holdout before claiming any win for B2, B3, or B4.
3. **Mandatory Counterevidence Logging:** Append every run to `research_log/iterations.jsonl` with both (a) what improved and (b) at least one concrete trace where the method failed, over-refused, or hit an uncompilable boundary.
4. **Never Soften a Gate to Pass:** If a compiled task fails Gate 2B (Sandbox Replay) or Gate 3 (Gaslighter / Over-Refusal), fix the compiler or classify the incident into `uncompilable_taxonomy.md`—never weaken the gate threshold.

---

## 8. Definition of Done (Launch Deliverables)

- [ ] `nl2vf` CLI end-to-end passing on both Workload 1 (Stateful SQL/Ops) and Workload 2 (Organic Coding Agent).
- [ ] `holdout_lock.json` integrity verified with zero leakage violations.
- [ ] 6-Gate validation report + honest `research_log/uncompilable_taxonomy.md` generated.
- [ ] Complete `k = 5` holdout evaluation matrix across A, B1, B2, B3, B4 (+ dashed oracle `pass@N` ceiling) logged via Neatlogs Experiments (`bench/eval-task.mjs`).
- [ ] Validated compiled tasksets packaged with `rl.toml` and ready for Prime Intellect Environment Hub upload.
- [ ] Three publication-grade charts rendered (`gate_funnel.png`, `fix_vs_retention.png`, `zero_gpu_pareto.png`) + 2–3 clickable public Neatlogs trace receipts (including one honest failure/counterevidence trace).

---

## 9. Verified Corrections

> **Status:** authoritative. Overrides Sections 1–8 wherever they conflict.
> **Evidence:** §9.1–§9.13 come from `docs/PREFLIGHT.md` — commands executed on 2026-12-10
> against pinned commits, raw captures in `docs/preflight_outputs/` — and each cites the
> PREFLIGHT section that proves it. §9.14 onward were verified later by the agents building
> against these surfaces, and each names the agent and the measurement instead. Nothing here
> is asserted from memory; anything that could not be checked is tagged **[unverified]**.
>
> **Retractions stay visible.** A correction in this section can itself turn out to be wrong.
> When that happens the original claim is struck through in place and points to the
> retraction, rather than being quietly edited away — see §9.7 → §9.21. Knowing that a claim
> was checked, believed and then overturned, and *why*, is worth more than a section that
> reads as though it was right the first time.
> **Scope:** this section corrects *claims about external surfaces*. It does not relax any
> gate threshold, any invariant's intent, or any anti-cheat requirement.

### 9.0 How to read this section

Each correction states what Sections 1–8 say, what is actually true, and what to do. Tags:

| Tag | Meaning |
| :-- | :-- |
| **[verified]** | Proven by an executed command. The tag names the evidence: a `docs/PREFLIGHT.md` section, or the agent that ran the measurement. |
| **[human decision]** | A design choice made by the project owner, not a verification result. Binding, and overrides any contrary PREFLIGHT recommendation. Also written **[human-ratified decision]** where an agent proposed it and the owner accepted it. |
| **[open question]** | Genuinely undecided. Do **not** invent a resolution; raise it. |
| **[unverified]** | Could not be checked. Treat as unknown, not as true. |
| **[blocker]** | Needs a human or an upstream dependency before it can work at all. |

Replacement text is given verbatim where a sentence in Sections 1–8 has to change, so that
the correction is actionable without editing the original.

**Pinned environment** (PREFLIGHT §1): Python `3.12.3`; `uv 0.13.13`; Docker `29.1.3`;
Node `v22.24.0`; `verifiers` at commit `613f98a0281d89d0538d2f6134cf004cd9c507a3`
(version `0.5.1.dev4`, requires-python `>=3.11,<3.15`); `prime-rl` at
`940e0ccec686f375c7d91a0aa617e71610307f69`; Neatlogs Python SDK `1.4.32`; `neatlogs-cli`
npm `0.2.3`; MCP endpoint `https://ingest.neatlogs.com/mcp`; Public API base
`https://app.neatlogs.com/api/v1/public`. `verifiers` sets `required-version = ">=0.11.1"`
for `uv`, so an older `uv` refuses to sync.

---

### 9.1 `vf-gepa` does not exist — Variant B2 is redefined

**[verified]** PREFLIGHT §2, §2.1, §9.1. `grep -ril 'gepa'` over the whole `verifiers`
repository at the pinned commit returns **zero matches** — no binary, no module, no doc, no
test. `[project.scripts]` declares exactly three binaries: `vf-run`, `vf-validate`,
`vf-debug`. `uv run vf-gepa` fails with `Failed to spawn: vf-gepa`.

**[human decision] Variant B2 uses the external `gepa` package.** It stays deliberately
separate from B3 as **prompt-only** evolution — that separation is what makes the B2-vs-B3
comparison meaningful, so B2 must not quietly grow into B3 by also mutating tool schemas,
guardrails or exemplars. B2 drives compiled tasksets through `vf-run` on the compile split
and its evolved system prompt **MUST** still serialize back into `harness_spec.yaml` via
`nl2vf.harness` (invariant 1 — no sim-to-real drift, no manual translation).

**Nothing in this repository may emit `uv run vf-gepa`**, in code, docs, scripts or CI.

Replacement text for **§2** (day-0 CLI verification list): drop the `vf-gepa --help` line.
The real list is:

```bash
uv run vf-validate --help
uv run vf-debug --help
uv run vf-run --help
```

Replacement text for **§5 Subsystem F Variant B2**:

> 2. **Variant B2 — GEPA Prompt Evolution (external `gepa` package):** Drive the compiled
>    `NeatlogsIncidentTaskset` (compile split only) through the external `gepa` package,
>    evaluating candidates with `uv run vf-run --runtime.type subprocess`, to evolve **only**
>    the system prompt against the cheat-proof `@vf.reward` signals (paired passing controls
>    block over-refusal). Serialize the winning prompt back into `harness_spec.yaml` with
>    `nl2vf.harness.mutate_harness_spec(..., mutated_by=OptimizerId.B2_GEPA, system_prompt=...)`
>    so the provenance chain records it. Prompt surface only — tool schemas, guardrails and
>    exemplars belong to B3.

Replacement row for the **§6** comparison matrix:

| Variant | Description | Uses Compiled Verifier? | Privileged Ground Truth at Test Time? |
| :--- | :--- | :--- | :--- |
| **B2 (`nl2vf` + GEPA)** | System prompt only, evolved by the external `gepa` package driving `vf-run` on the compile split, written back to `harness_spec.yaml` | Compile-time only | No |

Replacement text for **invariant 1** (§3.1), penultimate sentence: "Every mutation from
**GEPA prompt evolution (B2)** or Harness Co-Evolution (B3) MUST serialize back into
`harness_spec.yaml`…". Same substitution in **invariant 2** (§3.2): the entrypoints that
must load `holdout_lock.json` are `nl2vf.compiler`, **the B2 GEPA driver**, and
`nl2vf.optimize`. Same substitution in the §4 layout comment for `nl2vf/optimize/` and in
§1's bridging sentence (`vf-gepa` → GEPA).

---

### 9.2 Invariant 5 names the wrong artifacts directory

**[verified]** PREFLIGHT §3.3, §9.2. `vf.ARTIFACTS_DIR == '/logs/artifacts'`
(`verifiers/v1/utils/artifacts.py:29`). The string `/workspace/artifacts` appears **nowhere**
in the `verifiers` repository. `verifiers/v1/utils/git.py:136` and
`envs/agentic_judge/env.py:104` both point at `vf.ARTIFACTS_DIR` as the convention.

**Never hardcode either literal.** Build every path from `vf.ARTIFACTS_DIR`, so a future
upstream move cannot silently split the solver and grading sandboxes.

Replacement text for **invariant 5** (§3.5):

> 5. **Isolated Grading Path Discipline:** Under `ScoringConfig(mode="isolated")`,
>    standardize all artifact output paths to explicit absolute paths under
>    **`vf.ARTIFACTS_DIR`** (currently `/logs/artifacts`, read from the constant and never
>    hardcoded) so solver and fresh grading sandboxes never diverge on `workdir`.

Replacement text for **§5 Subsystem D**, opening sentence: "…so a fresh grading sandbox
scores declared **`{vf.ARTIFACTS_DIR}/…`** outputs alongside withheld `private_tests.py`
scripts never mounted in the solver container." Replacement for **§5 Subsystem C Tier 2**
and the **§6**/**Gate 2B** mechanism column: the same `/workspace/artifacts/...` →
`{vf.ARTIFACTS_DIR}/...` substitution (three occurrences in total: §3.5, §5.D, Gate 2B).

Also from PREFLIGHT §3.3:
`Artifact(*, source, destination=None, exclude=[], required=True)`, and
`TaskData.artifact_max_bytes` defaults to `33554432` (32 MiB) — size the emitted artifacts
accordingly.

> **Code-level consequence, now fixed.** `nl2vf.contracts.ARTIFACT_ROOT` hardcoded
> `/workspace/artifacts`, and `TaskSpec.artifact_paths` validated against it — so every
> artifact path the compiler tried to declare was rejected and **every emitted
> `artifact_paths` list came out empty**, leaving reward Layer 2 with nothing to grade
> against. Agent 3 correctly declared the field blocked rather than working around a
> protected file.
>
> `ARTIFACT_ROOT` now defaults to `/logs/artifacts` and, **where the optional `verifiers`
> extra is installed, is derived from `verifiers.v1.ARTIFACTS_DIR`** so the library remains
> the single source of truth. A test asserts our constant equals the library's value when the
> extra is present, and pins the documented literal otherwise: if a future release moves the
> directory, CI says so instead of us silently emitting dead paths a second time. Downstream
> code must build paths from `nl2vf.contracts.ARTIFACT_ROOT`, never from either literal.

---

### 9.3 Invariant 3 needs two explicit anti-leak sub-clauses for Variant B4

**[verified]** PREFLIGHT §3.6, §9.6. Invariant 3's *intent* is right, but
`best-of-n-judge` violates it **by default**, silently, in two independent ways:

1. The judge receives "a fresh container holding every attempt's trace **and collected
   artifacts** under shuffled labels" (`envs/best_of_n_judge/docs/env.md:9`). Anything
   declared in `TaskData.artifacts` is therefore **visible to the B4 judge**.
2. `ScoreConfig` defaults to **`task_weight=0.0, judge_weight=1.0`**
   (`BestOfNJudgeEnvConfig`, `AgenticJudgeEnvConfig`). By default the judge's rank score is
   the *entire* reward and the task's own Layer 1 signals contribute **nothing**.

Append to **invariant 3** (§3.3):

> **3a. Never declare withheld material as an artifact.** `private_tests.py` and expected-state
> fixtures MUST NOT appear in `TaskData.artifacts`, because `best-of-n-judge` mounts every
> attempt's collected artifacts into the judge container. Stage them with
> `Task.stage_verifier`, which exists precisely to "prepare trusted verifier-only inputs
> after artifacts are restored".
>
> **3b. Always set `score.task_weight` explicitly.** `ScoreConfig` defaults to
> `task_weight=0.0, judge_weight=1.0`, which makes the judge the whole reward and zeroes
> Layer 1. Any B4 configuration that does not set `task_weight` explicitly is a silent
> invariant-3 violation, not a tuning oversight.

Both failure modes are invisible at runtime — they produce plausible numbers — so Agent 4
should assert on them in Gate 3 rather than trusting configuration review.

---

### 9.4 `vf-validate` / `vf-run` default to the Prime cloud runtime, and networking is open by default

**[verified]** PREFLIGHT §2.3, §9.7.

- The runtime discriminator accepts `subprocess | docker | prime | custom`, and **`prime` is
  the default everywhere**. Without a credential it hard-exits:
  `SystemExit: not authenticated with prime - run 'prime login' or set $PRIME_API_KEY`.
  **Every** `vf-validate` / `vf-run` invocation this project emits must pass
  `--runtime.type subprocess` explicitly. For a zero-GPU, zero-cost project this is not
  optional. `docker` is **not** a usable fallback in an AO sandbox — see §9.16.
- **`PrimeConfig`'s default network policy is `allow=['*']` — unrestricted.** Tier 4's
  `vf.NetworkPolicyConfig` isolation must therefore be **set explicitly and asserted**;
  "no external network leakage" is not the default and must never be assumed. Agent 4 should
  treat network isolation as a checked property, not a configuration comment.
- `ServicesSpec(services: dict[str, PrimeConfig])` only accepts `PrimeConfig` values, so the
  `ServicesSpec` branch of Tier 2 **implies the Prime runtime**. Use `ComposeSpec` for local
  Docker worlds.

Real flags the gates depend on, all verified present (PREFLIGHT §2.2): `--only-gold`,
`--only-noop`, `--only-setup`, `-r/--num-rollouts` (default 1), `--env.id`,
`--taskset.task.rewards|.metrics|.stops|.judges`, and
`--select.include.ids` / `--select.exclude.ids` / `--select.include.keys` /
`--select.{include,exclude}.files.*`.

**`--select.include.files.ids PATH` reads ids from a file**, which is a direct,
supported mechanism for enforcing `holdout_lock.json` at the CLI boundary. Invariant 2's
in-process `assert_no_leakage` chokepoint stays mandatory; this is a second, independent
layer at the subprocess boundary, and Agents 4 and 5 should use both.

---

### 9.5 `verifiers` import path, packaging and symbol corrections

**[verified]** PREFLIGHT §3.1, §3.2, §4, §9.3, §9.4, §9.15.

- **`import verifiers as vf` yields an empty namespace.** `verifiers/__init__.py` is a
  version shim: `dir()` exposes only `PackageNotFoundError` and `__all__ == []`. The correct
  import is **`import verifiers.v1 as vf`**. Every `vf.X` the spec names resolves — but only
  under `verifiers.v1`. Two symbols are not re-exported there either: import
  `TrainClient` from `verifiers.v1.clients` and `InterceptionServer` from
  `verifiers.v1.interception`.
- **`vf.Toolset` has no `colocated` option.** `ToolsetConfig` has exactly four fields:
  `runtime`, `url`, `timeout`, `service`. `colocated` is a `DeploymentConfig` value that
  places the *harness* inside a workspace; per `docs/runtimes.md:192`, "**Toolsets run in
  their own runtimes or named task services.**" Replacement for **§5 Subsystem C Tier 2**:
  choose a toolset runtime via `ToolsetConfig.runtime` (`subprocess`/`docker`/`prime`) or
  bind it to a named task service via `ToolsetConfig.service`.
- **`Taskset.load()` is an instance method**, not a classmethod:
  `MyTaskset(config).load()`. Fine as prose in §5.C; must not become `Taskset.load()` in code.
- **The emitted package must export exactly one `Taskset` subclass** via `__all__`. §5.C's
  list ("`TaskData`, `TaskConfig`, `TasksetConfig`, `Task`, `Taskset.load()`, `__all__`") is
  looser than reality: the module **must** define `__all__` (or loading fails with "taskset
  module 'X' defines no `__all__`") and `__all__` must export **exactly one** `Taskset`
  subclass — zero raises `TypeError`, two or more raise `ValueError`. A package may also
  export one `Harness` and/or one `Env` subclass, which `default_harness_id()` and
  `environment_class()` pick up automatically.
- **Taskset-id → module resolution** (`utils/loaders.py:84-141`), which the compiler must
  honour: the id is normalized `name = plugin_id.rsplit("/",1)[-1].split("@",1)[0]`, then
  `module = name.replace("-","_").lower()`; resolution tries `verifiers.v1.tasksets.<module>`
  first, then bare `<module>`. So `nl2vf-inc-0001` must live in module `nl2vf_inc_0001`.
- **Emit the flat package layout** (`<name>/<module>/taskset.py`), not `src/`. `docs/tasksets.md`
  shows `src/`, but every environment that actually ships in the repo uses flat, so flat is
  what the repo is built and tested with. A verified minimal template is in PREFLIGHT §4.
- `runtime.run(argv, env, *, program=None)` — **`env` is a required positional argument**.
- The **`default` harness was renamed to `bash`**; the loader raises a dedicated error for
  `--env.agent.harness.id default`. 16 built-in harnesses exist, including `claude-code`,
  `codex` and `opencode` (which confirms Workload 2's premise) and `null` (the right base for
  the Gate 3 dummy adversaries).

---

### 9.6 Reward-layer corrections (§5 Subsystem D)

**[verified]** PREFLIGHT §3.4, §3.5, §9.5, §9.11.

- **`ModelCall` is not a `vf.Trace` node type.** The message graph is
  `Trace.nodes: list[MessageNode]`; `ModelCall` records live in the parallel list
  `Trace.calls`, one per provider exchange. Replacement for **§5.D Layer 1**: Layer 1
  assertions read `trace.nodes` (plus `trace.tool_messages`, `trace.assistant_messages`,
  `trace.transcript`) for tool arguments, `trace.errors` for error records, and
  `trace.calls` for per-call model metadata.
- **The real anti-hack hook is `@vf.intercept`**, not the interception server directly.
  `InterceptionServer` is internal aiohttp plumbing; the user-facing surface is
  `@vf.intercept(priority=...)` on a `Task` or `Harness`, which inspects a typed boundary
  (`vf.Request`, `vf.Response`, `vf.Trace`) and returns a replacement or `None`. Rewrites are
  recorded on the trace as `trace.response_rewrites` / `trace.request_rewrites`
  (`list[InterceptRecord]`, each carrying `.handler`) — exactly the audit trail Subsystem D
  wants. `@vf.stop` is the sibling for hard-stopping a rollout. A working example ships at
  `environments/interception/interception/taskset.py`.
- **Layer 1's "$0 deterministic Detection parity" does not hold for this project's
  Detections.** All 15 Detections currently in the project are `"type":"code"` and
  LLM-evaluated ("…and Jev evaluates that …"); `preview_detection` supports only `regex` and
  `conditional` types. So Layer 1 is deterministic and free **only** for
  `regex`/`conditional` Detections. For `code`/`classifier` Detections, parity needs either
  an LLM call (not $0) or a hand-written deterministic approximation whose agreement with
  production must be measured — which is what Gate 2A is for. Agent 3 must branch on
  Detection `type`; Agent 4 should expect **Gate 2A to be the binding constraint** for
  `code`-type Detections, and must not relax it to compensate (§7 rule 4).
- **`Task.rescore(trace)` returns `None`** and mutates the trace in place; read
  `trace.rewards` / `trace.reward` afterwards. `trace.reward` is the **sum of
  `score * weight`**.
- **`rescore` requires `trace.ok == True`.** `Trace.has_error` is `not self.ok`, and
  `rescore` raises `ValueError("the rollout errored: its transcript is incomplete")`. The
  Neatlogs→`vf.Trace` adapter must set `ok=True`. `TraceTask(*, type, data, key=None,
  hash=None)` requires `type` and `data`.
- **The library enforces Gate 2A's layer separation for you** — a genuine gift, verified end
  to end. `rescore` calls `score(trace)` with `runtime=None, deployment=None`, and
  `Task.score` filters out any reward/metric/judge whose signature declares a **required**
  `runtime` or `deployment` parameter (`task.py:275-300`). So declaring Layer 2 rewards as
  `async def ...(self, trace, runtime)` with **no default** on `runtime` makes them skip
  automatically during offline rescore while Layer 1 and Layer 3 still run. Gate 2A's
  "strictly on Layer 1 & Layer 3" requirement is then structural rather than conventional.
- Determinism verified: 3× `rescore` on an identical trace gave `[1.0, 1.0, 1.0]`,
  variance 0 — Gate 5's Layer 1/2 variance criterion is achievable as written.

---

### 9.7 Neatlogs SDK corrections (invariant 4, §5 Subsystem A/B)

**[verified]** PREFLIGHT §6.1, §6.2, §6.3, §6.4, §9.9.

- ~~**`@neatlogs.span(kind=...)` accepts exactly seven values** … `LLM` and `GUARDRAIL` are
  not valid span kinds … there is no guardrail span kind at all.~~ **RETRACTED — see §9.21.**
  The decorator accepts **twelve** kinds and **`GUARDRAIL` is valid**; `LLM` is the only
  invalid leaf of §5.B's nesting. The claim above came from reading the decorator's docstring
  instead of its `valid_kinds` set. The one part that stands: LLM spans come from
  auto-instrumentation and surface as `llm_calls` plus LLM-typed spans, not as a `kind` you
  can pass.
- **`flush()` returns `True` even when delivery failed** — a real trap. Against a rejecting
  credential: `401 Unauthorized`, `span_export_failures: 3`, and `flush() == True`.
  `flush()` returning `True` means only that the flush completed within the timeout. Assert
  on `neatlogs.get_delivery_diagnostics()["span_export_failures"] == 0` **and** read the
  trace back (§9.18). This **adds to** invariant 4; it does not contradict it.
- **Invariant 4's "logs outside a span are silently dropped" is CONFIRMED** and the failure
  mode is invisible: the dropped log produced no span, no search hit, and
  `log_queue_drops` stayed `0`.
- **[unverified]** Decorator ordering. Stacking `@neatlogs.span` over a
  `functools.wraps`-preserving decorator works, but that is a weak test: real framework
  decorators (`@function_tool`, `@tool`) often replace the function with a tool *object*,
  which would hide the span entirely. **Keep invariant 4's guidance** (`@neatlogs.span`
  closest to `def`) — it is sound, free defensive advice — but treat it as unverified against
  the specific framework decorators until Agent 1 exercises them.
- Useful symbols the spec does not mention: `neatlogs.identify`,
  `neatlogs.current_trace_id`, `neatlogs.checkpoint`, `neatlogs.get_delivery_diagnostics`.
  `capture_logs` is an `init` kwarg (default `False`), as the spec implies.

---

### 9.8 Neatlogs extraction corrections (§5 Subsystem B)

**[verified]** PREFLIGHT §7.1, §7.2, §8.1, §8.4, §9.10, §9.12.

- **There is no Public API read path for Incidents.** The only incident-shaped operations are
  `POST /incidents/external` and `POST /incidents/reviews` — both writes. Reading triage
  cards, investigations and steps is **MCP-only** (`triage_list`, `triage_get`,
  `triage_get_investigation`, `triage_list_steps`). Agent 2 cannot fall back to REST for
  incident extraction, which makes the MCP path and the project key load-bearing. Trace reads
  *are* available over REST, but need a credential we do not have (§9.12 below).
- **All 7 spec-expected MCP tools exist** with the spec's exact names (26 tools total), but
  two signatures differ: **`triage_get_investigation` takes `thread_id`**, not `triage_id`;
  and **`search_traces` requires `query`**.
- **`search_traces` has a `detection_name` filter but no negation.** The control-mining step
  ("where the incident's Detections did **NOT** fire") must be done by filtering client-side
  on each candidate's `detections` array, which `search_traces` does return per result.
- **`search_traces` keyword mode is fuzzy/tokenized.** A query for `OUTSIDE_SPAN marker`
  returned 10 unrelated traces. Never treat a non-zero `total` as an exact-match hit; verify
  the literal string in the returned payload.
- **`get_trace_context` is paginated** (`limit`, `offset`, `next_offset`) and exposes
  `span_payload_complete`, `span_tree_complete` and `verification_ready`. **Check those flags
  before compiling**, or you will compile a truncated span tree.
- **Span kinds differ by endpoint by more than casing.** `get_trace_context` returns lower
  snake case (`workflow`, `tool_call`, `retriever`, `log`) while `search_traces` returns
  upper case (`TOOL`, `LOG`) for the same spans — **and the server also renames five of the
  twelve kinds on the read path**, so normalization is a bidirectional lookup table, never a
  case fold. See **§9.21** for the table and for why a case-folding normalizer is a Gate 2A
  defect.
- **`npx @neatlogs/wizard@latest mcp` is an installer, not a server.** It writes
  `.mcp.json` / `.cursor/mcp.json`. The MCP server is the remote HTTP endpoint
  `https://ingest.neatlogs.com/mcp` with `Authorization: Bearer <project key>`, transport
  streamable HTTP, protocol `2025-06-18`. `nl2vf extract` should speak JSON-RPC to that URL
  directly; there is no subprocess to spawn, and `nl2vf` must not depend on the wizard at
  runtime. §2's wiring description is accurate as far as wiring goes.
- **Install `neatlogs-cli`, not `neatlogs`.** Both npm packages declare the `neatlogs` bin;
  the JS SDK's version answers *every* subcommand with a doctor usage string. Verify with
  `neatlogs --version` → `0.2.3`.
- **Offline bonus:** `neatlogs schema list|search|show` need **no credentials** and emit the
  embedded OpenAPI contract (418 operations). Use it for contract-driven development while
  §9.12's credential blocker stands.
- Useful MCP tools the spec does not mention: `get_trace_evaluations` (Gate 5 judge
  calibration against Neatlogs ground truth), `preview_detection` (regex/conditional only),
  `triage_list_versions` / `triage_get_version` (incident brief revisions, directly useful for
  Variant B1), `get_project_analytics`.

---

### 9.9 Experiments and Datasets authentication — human OAuth CLI, not a service account

**[human decision]** — and this one **overrides PREFLIGHT §10.1's recommendation**, which
proposed an `nlsa_` service-account token as "strictly better".

Neatlogs Experiments explicitly **rejects `nlsa_` service-account tokens** and requires
**human OAuth CLI sign-in**. The human's OAuth CLI login **also covers Datasets**. Therefore:

- **§6 (Neatlogs Experiments / `evals run`)** is wired to human OAuth CLI auth
  (`neatlogs-cli`) with **`neatlogs local connect` running in a dedicated terminal**.
- **Invariant 2's holdout freezing** (`neatlogs datasets from-traces`) is wired to the **same
  human OAuth CLI credential**, not to a service-account token.

§2's existing "Neatlogs Dual-Auth Separation" text was **right** and stands: extraction and
the SDK use the project API key plus project-key MCP; Experiments requires human OAuth CLI
login plus `neatlogs local connect`, and project API keys and service accounts are rejected.
PREFLIGHT §10.1's service-account path is superseded for Experiments and Datasets.

**Consequence — the OAuth credential is sandbox-local.** It lives in the OS keychain (or a
protected file) of whichever machine performed the login, and `neatlogs local connect` is a
long-lived process in that same session. So **every authenticated Neatlogs operation must run
in the session that holds the login**: holdout freezing, Experiments rounds and `evals run`
cannot be delegated to a fresh sandbox that has no credential. Plan the pipeline so these
steps are either performed interactively in that session or explicitly handed to it; do not
design a flow that assumes any agent can freeze a Dataset.

One correction to **§2**'s scope check: the CLI's embedded scope enum contains **at least 11**
resource scopes — `billing:read`, `configuration:write`, `context:read`, `detection:manage`,
`detection:read`, `evaluation:read`, `evaluation:write`, `observability:read`,
`observability:write`, `project:read`, `project:write` — not 6. `detection:manage`
(invariant 6) is confirmed real, and `offline_access` really is login-only.
**[unverified]** how many scopes a given live `whoami` reports — so do not assert on a count
of 6, or on any count.

> **Edit disclosure — this paragraph was changed in place.** The list above previously read
> "**10** resource scopes" and enumerated ten, **omitting `configuration:write`**. That count
> and that enumeration are what a reader of an earlier revision saw. This is recorded as an
> **incompleteness fix, not a retraction** (§9.0): the ten scopes it named were all real and
> remain in the list, and nothing it asserted was false — the list was simply short by the one
> entry that mattered most. No claim has been withdrawn, so nothing is struck through; if the
> original claim had been *wrong* rather than *incomplete*, §9.0 would require it to stay
> visible with a pointer to its retraction instead.

**[verified — gateway agent]** `configuration:write` is the **most-referenced scope in the
Neatlogs CLI bundle** and the scope that **gates Detection authoring** — so it gates reward
Layer 1 Detection parity and Gate 2A, the two things the whole compiler is measured by.
Omitting it was the difference between "we have a scope list" and "we have the scope that
matters". See **§9.24** for the login that actually works and for the invariant-6 bypass that
`configuration:write` opens.

---

### 9.10 Bench corrections (§6) — the JS bridge is unnecessary

**[verified]** PREFLIGHT §8.3, §9.13.

§6's premise is false. It asserts that `neatlogs evals run` "executes a **JavaScript module**
(`.js`/`.mjs`/`.cjs`) … rather than a Python entrypoint", and derives a required
`bench/eval-task.mjs` plus a localhost HTTP `bench/worker_server.py` from it. In fact the CLI
branches on `extname(file) === ".py"` and runs Python task files through
`neatlogs.evals.cli:main`, which requires the same module-level `task(input, context)`
callable. `neatlogs.evals.cli` exists and imports cleanly in the installed Python SDK 1.4.32.

The JS path is in fact the **weaker** option: it gates on
`sdk.LOCAL_ROUND_TRACKING_VERSION !== 1`, and the published JS SDK v1.1.31 reports
`undefined`, so `--experiment`/`--round` raise `SDK_ROUND_TRACKING_UNAVAILABLE`. The Python
runner has no such gate. The only Python restriction is that `--trace-evidence` is rejected.

**`bench/eval-task.mjs` and `bench/worker_server.py` are REMOVED from the required
deliverables** (optional at most). Replacement text for **§6 "Required Neatlogs JS Task
Bridge"**:

> ### Neatlogs Python Task File
> `neatlogs evals run` natively supports Python task files. Write `bench/eval_task.py`
> exporting a module-level `task(input, context)` that executes the selected variant
> (`A`/`B1`/`B2`/`B3`/`B4`) against its `harness_spec.yaml` snapshot in-process, and invoke:
>
> ```bash
> neatlogs evals run bench/eval_task.py \
>   --dataset <dataset> --label <label> \
>   --form-version-id <uuid> --evaluator-id <uuid> [--trials 5]
> ```
>
> `task(input, context)` receives `EvalContext(expected, metadata, trial, params, metrics)`
> and the run returns `EvalResult(run_id, comparison, gate, errors, exit_code, run_state)`
> (`exit_code`: 0 pass, 1 failed gate, 4 incomplete). No JS bridge, no localhost HTTP hop and
> no separate worker process. Keep `neatlogs local connect` running in a dedicated terminal
> (§9.9). `--trace-evidence` is unavailable on the Python path.

Replacement for the **§4** layout, `bench/` block:

```text
├── bench/
│   ├── eval_task.py                     # [Agent 6] Python task file: task(input, context) -> variant runner
│   ├── run_matrix.py                    # [Agent 6] k=5 repeated-trial holdout evaluator (pass@1, pass@5, pass^5, cost/latency)
│   └── plots.py                         # [Agent 6] Publication charts (Gate Funnel, Fix vs Control Retention, Cost Pareto)
```

Replacement for the **§8** checklist item: "…logged via Neatlogs Experiments
(`bench/eval_task.py`)".

**Required options.** `neatlogs evals run` requires `--dataset` and `--label`, and refuses to
load the task without **both** `--form-version-id` and at least one `--evaluator-id`
(1–20 evaluator UUIDs). Both must already exist in the project — see §9.12.

---

### 9.11 OPEN QUESTION: the five-way matrix does not fit Neatlogs Experiments' A/B shape

**[open question]** PREFLIGHT §9.14. Recorded deliberately without a resolution — the bench
agent owns the design decision, and inventing one here would bake in a guess.

Two independent mismatches:

1. **Shape.** `neatlogs evals run` identity is
   `{experimentId: uuid, roundId: uuid, variant: enum["A","B"], attempt: 1..100}`. §6's five
   arms (A, B1, B2, B3, B4) plus the oracle reference **cannot be a single round's variants**.
   They would have to be expressed as multiple rounds (A-vs-B1, A-vs-B2, …) or as separate
   experiments, with `--trials 5` providing the `k = 5` repetition.
2. **Verdicts.** The verdicts §6 wants (`B wins` / `Keep A` / `Tie`) depend on quality gates
   (`new_failures`, `pass_rate(question)`, `delta(question)`) that require saved question pass
   rules **which the public API cannot configure** — they return `UNCONFIGURED_PASS_RULE`
   rather than a false pass. Only `cost_per_item` and `error_rate` gates are usable
   programmatically.

**Direction, not decision** (PREFLIGHT's suggestion, for the bench agent to accept or reject):
compute the primary metrics (`pass@1`, `pass@5`, `pass^5`, control retention) locally in
`bench/run_matrix.py` and treat Neatlogs Experiments as a **receipts/registry layer** rather
than the source of the verdict. Whatever Agent 6 chooses, §6's "Neatlogs Experiments verdicts
(`B wins`/`Keep A`/`Tie`)" deliverable needs restating to match what the platform can
actually produce, and the choice should be recorded back into this section.

---

### 9.12 Blockers that gate the schedule

**[blocker]** PREFLIGHT §10. Summarized with owners; the evidence and the exact remediation
commands are in PREFLIGHT.

| # | Blocker | Blocks | Needs |
| :-- | :-- | :-- | :-- |
| 10.1 | **Public API unreachable with the supplied credentials.** 12 credential × carrier combinations tested, all 401. The three supplied values are an org **ID** (not a credential), an SDK **project key** (works for ingest + MCP only) and an **ingest** key (`nlw_`, rejected everywhere). | `datasets from-traces` (invariant 2's holdout freeze), `experiments`/`evals run` (§6), `neatlogs whoami`, `traces list`, all REST trace/detection reads | Human OAuth CLI sign-in per §9.9 (**not** the service-account path PREFLIGHT §10.1 recommends) |
| 10.2 | **Experiments need pre-created grading objects** — an evaluation **form version** and 1–20 **evaluators**, both UUIDs that must already exist — plus a long-lived `neatlogs local connect` terminal. | §6 end to end | Human dashboard action; a session that keeps `local connect` alive |
| 10.3 | **The project has zero Incidents** (`triage_list` → `{"total":0}`) and no nl2vf-shaped traces. The 15 existing Detections belong to someone else's workflow. | Agent 2's extractor against live data | Agent 1 must ship both workloads and generate real traffic first. **Sequencing dependency, not a defect** — Agent 2 should build against the recorded MCP fixtures in `docs/preflight_outputs/` and defer live-incident testing |
| 10.4 | **`best-of-n-judge` requires a container judge runtime that can execute code** — it raises on `subprocess`. | Variant B4 | **Escalated by §9.16:** Docker is unusable in AO sandboxes and no Prime key exists, so B4 has no runtime today. Open question §9.16 Q4 |
| 10.5 | **`PRIME_API_KEY` absent and the `prime` CLI not installed.** | Environment Hub packaging/upload (§5.F.5, §8), `prime-rl`'s default Prime Inference eval path | A Prime account if Hub upload is a real requirement. Local `subprocess`/`docker` plus any OpenAI-compatible endpoint cover B1–B4 |

**[unverified]** and therefore not plannable against: Environment Hub packaging requirements
(undocumented in both `verifiers` and `prime-rl`); the live scope count; `@neatlogs.span`
ordering against real framework decorators; live `datasets from-traces` bodies; live
`triage_get`/`triage_get_investigation`/`triage_list_steps` payload shapes; Neatlogs
Experiments comparison/verdict payloads.

---

### 9.13 `prime-rl` and RL-readiness corrections (§5 Subsystem F.5)

**[verified]** PREFLIGHT §5, §9.8.

- **`TrainClient` belongs to `verifiers`, not `prime-rl`.** It is defined at
  `verifiers/v1/clients/train.py:382`; `prime-rl` merely imports `TrainClientConfig` from
  `verifiers` and selects it over `EvalClientConfig` when a renderer is configured. Import it
  as `from verifiers.v1.clients import TrainClient`.
- **There is no taskset-level "`TrainClient` contract" to validate against.** §5.F.5's
  "Validate every compiled taskset against `prime-rl`'s `TrainClient` / eval contract" has no
  discrete artifact behind it. The actionable equivalent: confirm the taskset loads under
  `env.taskset.id` in a `prime-rl` `rl.toml`, and that `uv run eval <taskset-id>` runs it.
- **`rl.toml` is real** — 10 recipes under `recipes/*/rl.toml`, run with `uv run rl @ rl.toml`.
  A verified working template is in PREFLIGHT §5; note the per-source keys
  `env.taskset.id`, `env.agent.harness.id`, `env.agent.runtime.type` (set this to
  `subprocess`, per §9.4).
- **[unverified] Environment Hub packaging requirements.** Zero documentation in either
  repository; the `prime` CLI is not installed and is not a dependency of either. §8's
  "packaged for Prime Intellect Environment Hub upload" deliverable **cannot currently be
  planned against anything verified** — treat it as out of scope until a human supplies a
  Prime account and it is re-verified.

---

### 9.14 Neatlogs does NOT natively capture Claude Code / Codex / OpenCode (§5.A.2)

**[verified — Workload 2 agent (Agent 1), independently of PREFLIGHT]**

§5.A.2 describes the three coding agents as "natively supported by Neatlogs developer-tool
hooks and `verifiers` harnesses". The claim is **half true, and the false half is
load-bearing**:

- **The `verifiers` half is TRUE** (PREFLIGHT §3.6): `claude-code`, `codex` and `opencode`
  really are built-in harness ids. See §9.19 — do not re-litigate this.
- **The Neatlogs half is FALSE.** There is no developer-tool hook that captures a coding
  agent's trajectory into Neatlogs. Three different things were mistaken for tracing:
  1. **The wizard's `mcp` subcommand** only writes `.mcp.json` so an agent can *query*
     existing traces (§9.8). Querying is not capturing.
  2. **`neatlogs coding-tools connect`** is a Public-API **provider-credential registry**
     (`cursor | claude_code | codex` — note **no `opencode`**) for agents Neatlogs runs
     *server-side*. It is gated on OAuth `configuration:write`, which our credentials cannot
     reach (§9.12 blocker 10.1). It does not instrument a locally running agent.
  3. **The wizard's `PreToolUse` / `PostToolUse` hooks** are the wizard's own YARA safety
     guardrails. They are not tracing hooks.

**Consequence:** a coding-agent workload must be instrumented **by the runner itself** with
the Neatlogs Python SDK — `neatlogs.init(..., capture_logs=True)` plus explicit
`@neatlogs.span` nesting built from the twelve valid span kinds (§9.21) — and never by
installing hooks or calling `coding-tools connect`. Replacement text for the first bullet of
**§5 Subsystem A, Workload 2**:

> - Run a real coding agent (Claude Code, Codex, or OpenCode — first-class `verifiers`
>   harnesses, but **not** natively captured by Neatlogs *hooks*) on an external benchmark
>   subset with **zero injected traps**. The runner itself must emit the Neatlogs span tree
>   via the Python SDK; there is no hook-based capture path. For Claude Code specifically the
>   SDK ships first-class `claude_agent_sdk` instrumentation that emits the nested subtree
>   natively — **see §9.23, and prefer it over hand-parsing `stream-json`.**

---

### 9.15 Workload 2's external benchmark: Aider polyglot, not Harbor or SWE-bench (§5.A.2)

**[verified — Workload 2 agent]** §5.A.2 suggests "Harbor tasks or real open-source GitHub
issues". Both candidates were evaluated and rejected on the container constraint in §9.16:

- **Harbor is real** (v0.28.0, and it even ships an aider-polyglot dataset), but **every one
  of its ~40 `--env` backends is a container runtime or a paid cloud sandbox**, so it cannot
  run here at all.
- **SWE-bench is Docker-gated** for the same reason.

**[human-ratified decision] The chosen benchmark is Aider polyglot** —
`Aider-AI/polyglot-benchmark` @ `7e0611e7`, **Python track**: 34 Exercism exercises, each
shipping its own `unittest` suite. Fully offline, no container runtime required.

**Subset rule, declared up front:** **all 34 exercises, ordered lexicographically by slug.**
This is recorded here *before* any run precisely so the subset cannot be reselected after
seeing results — picking a favourable subset post hoc would quietly invalidate every Workload
2 number (§7 rule 2, and §7 rule 3's counterevidence requirement).

Replacement text for the second bullet of **§5 Subsystem A, Workload 2**: substitute
"an **external benchmark subset** (e.g. Harbor tasks or real open-source GitHub issues)" with
"the **Aider polyglot Python track** (`Aider-AI/polyglot-benchmark` @ `7e0611e7`), all 34
exercises in lexicographic slug order, each graded by the exercise's own bundled unittest
suite".

---

### 9.16 OPEN CONSTRAINTS: no usable container runtime in any AO sandbox

**[verified — confirmed independently in two AO sandboxes]**

Measured facts:

- The Docker **socket exists**, but the sandbox user is **not in the `docker` group**:
  `docker ps` → permission denied.
- `sudo` requires a password, so the group cannot be joined.
- Therefore **`--runtime.type docker` is unavailable**.
- **`--runtime.type subprocess` works.**
- `--runtime.type prime` needs a `PRIME_API_KEY` we do not have (§9.12 blocker 10.5).

This **supersedes PREFLIGHT §10.4's parenthetical** that "Docker 29.1.3 is installed": the
binary and the socket are present, but **not usable by the sandbox user**. A `docker --version`
check is not evidence that the Docker runtime works; `docker ps` is.

Four parts of Sections 1–8 depend on a container runtime. **They are recorded here as open
questions with their measured facts, deliberately without answers.** The reference agent is
measuring the exact blast radius now and **the human will choose**. Do not invent a
resolution, and in particular do not resolve any of them by weakening a gate — §7 rule 4
still binds, and the honest outcome for a task that cannot be validated is an entry in
`research_log/uncompilable_taxonomy.md`, never a relaxed threshold.

- **Q1 — Subsystem C Tier 2 (synthesized stateful worlds).** Tier 2 offers three backings:
  a local SQLite DB, a filesystem workspace, or `ServicesSpec`/`ComposeSpec` via
  `Task.deployment_spec()`. Facts: SQLite and filesystem workspaces need no container;
  `ComposeSpec` needs Docker; `ServicesSpec` accepts only `PrimeConfig` values and so implies
  the Prime runtime (§9.4). **Question:** which Tier 2 worlds are in scope without a container
  runtime, and what happens to incidents whose state genuinely needs a service?
- **Q2 — Subsystem C Tier 4 (network isolation).** Facts: `vf.NetworkPolicyConfig` exists and
  `PrimeConfig` defaults to `allow=['*']` (§9.4); container network policy is the mechanism
  Tier 4 names. **Question:** what actually enforces "no external network leakage" on the
  `subprocess` runtime, and is that enforcement strong enough to keep Tier 4 meaningful?
- **Q3 — `ScoringConfig(mode="isolated")` for Gate 2B and reward Layer 2.** Facts: the
  literal `"isolated"` mode exists and is exact (§9.19); its anti-gaslighting value comes from
  grading in a **fresh sandbox** that never mounted the solver's inputs (§3.5, §5.D Layer 2).
  **Question:** does isolated grading work under `subprocess`, and if the fresh-sandbox
  guarantee weakens there, what preserves the anti-gaslighting property that Gate 2B exists to
  test?
- **Q4 — Variant B4 (`best-of-n-judge`).** Facts: it raises "requires a judge harness that can
  execute code" and "requires a container judge runtime" (PREFLIGHT §10.4); Docker is
  unusable; no Prime key exists. **Question:** how is B4 run at all — or is it deferred, and
  if deferred, does the §6 matrix ship with four arms plus a documented gap?

Record each answer back into this section with the evidence that settled it, the way every
other §9 correction is cited.

---

### 9.17 Practical inference notes (Agents 1, 5, 6)

**[verified — Workload 2 agent]** These cost real debugging time; they are recorded so nobody
pays twice.

- **Programmatic Anthropic API calls authenticate through `$ANTHROPIC_BASE_URL` with no real
  key.** The relay supplies the credential.
- **Use `claude-haiku-4-5-20251001`.** Current-generation model ids are 429-throttled here.
- **The Claude Code CLI works headless** — `claude -p --output-format stream-json`, v2.1.322 —
  **but only if `ANTHROPIC_API_KEY` is set to any non-empty placeholder.** The relay injects
  the real credential; with the variable unset the CLI reports "Not logged in" and does
  nothing. This is the kind of failure that looks like a broken harness rather than a missing
  environment variable.
- **`stream-json` carries enough to build a nested span tree**: per-turn timestamps, per-call
  token usage, and paired `tool_use` / `tool_result` events. Useful if you drive the CLI
  directly — but **no longer the required path**: §9.23 found first-class `claude_agent_sdk`
  instrumentation that emits the subtree natively, so hand-parsing is a fallback, not the
  design.

---

### 9.18 Ingest credential matrix — only the project auth key works

**[verified twice — PREFLIGHT §8.5, and again by the Workload 1/2 instrumentation runs]**

| Credential | Works for | Fails on |
| :-- | :-- | :-- |
| **`NEATLOGS_PROJECT_AUTH_KEY`** (32 chars) | **The only working ingest credential** — `span_export_failures=0`, and traces read back over MCP with `span_tree_complete=true`. Also authenticates the MCP server. | The Public API (401 on every carrier, §9.12 blocker 10.1) |
| `NEATLOGS_INGEST_KEY` (`nlw_…`) | nothing | **401 on `/v1/traces` and `/v1/logs`**; rejected by the CLI as `INVALID_CREDENTIAL` and by the Public API |
| `NEATLOGS_ORG_API_KEY` | nothing — **it is not a credential at all.** Its value is byte-identical to the `org_id` that MCP `whoami` returns: an organization **identifier**. | every surface |

Despite its name, the "ingest key" does not work for ingest. Pass
`NEATLOGS_PROJECT_AUTH_KEY` to `neatlogs.init(api_key=...)`.

**And the trap that goes with it, repeated here because it cost a round trip:**
**`neatlogs.flush()` returns `True` even when every span failed to export.** It means only
that the flush completed within the timeout — not that anything was accepted (§9.7). Verify
delivery two ways before believing a workload is instrumented:

1. `neatlogs.get_delivery_diagnostics()["span_export_failures"] == 0`, and
2. **read the trace back** via MCP `get_trace_context` and check `span_tree_complete`
   (and `span_payload_complete` / `verification_ready`, §9.8).

A green `flush()` is not evidence. A trace that reads back complete is.

---

### 9.19 Claims that checked out as correct — do not "correct" these

**[verified]** PREFLIGHT §9.16. Recorded so nobody re-litigates them or "fixes" something
that was already right:

- `ScoringConfig(mode="isolated")` — exact, including the literal `"isolated"`.
- All 29 spec-named `verifiers` symbols resolve; **zero are missing** (under
  `verifiers.v1` — §9.5). That includes `Taskset`, `Toolset`, `Harness`, `TaskData`,
  `TaskConfig`, `TasksetConfig`, `Task`, `Task.rescore`, `Task.deployment_spec`,
  `ServicesSpec`, `ComposeSpec`, `NetworkPolicyConfig`, `@vf.reward`, `@vf.metric`,
  `vf.Trace`, `vf.Runtime`, `runtime.run`, and the interception server.
- The prohibition on `vf-eval`, `vf-replay`, `vf-init` and `Runtime.run_program` — all four
  are genuinely absent. **Keep the prohibition.**
- `user-sim`, `best-of-n-judge` and `agentic-judge` all ship built in (in
  `verifiers/v1/envs/`, selected with `--env.id`, not in `environments/`).
- Claude Code, Codex and OpenCode are first-class `verifiers` **harnesses** — that half of
  Workload 2's premise holds. The other half does not: Neatlogs does **not** natively capture
  them, so the runner must instrument itself (§9.14).
- All 7 expected MCP tools exist with the spec's exact names; all 5 expected CLI commands
  exist (`whoami`, `local connect`, `datasets from-traces`, `experiments`, `evals run`).
- `neatlogs evals run` does require a task file exporting `task(input, context)` (but see
  §9.10: Python is supported).
- `neatlogs local connect` really is required during experiment rounds
  (`PATCH /experiments/local-connection`).
- Invariant 4's **500-trace** cap on `datasets from-traces` and **64 KiB** dataset payload
  limit — both documented verbatim. The Python SDK enforces the 500 cap client-side too.
- Invariant 4's "logs outside an active span are silently dropped" — reproduced (§9.7).
- Invariant 4's `capture_logs=True` — a real `init` kwarg, default `False`.
- Invariant 6's human confirmation boundary — Detections really do have an explicit
  draft→approve flow (`POST /detection-authoring`, then
  `POST /detection-authoring/{draftId}/commit`, which "approves the exact reviewed
  actor-bound revision"), and `detection:manage` is a real scope. `offline_access` really is
  login-only. **But the flow alone does not prevent self-activation** — see §9.24, which
  records the bypass and the code that refuses it.
- §2's Neatlogs dual-auth separation, including that Experiments rejects project API keys and
  service accounts (§9.9).

---

### 9.20 Follow-up code tasks implied by these corrections

This addendum is documentation only; it deliberately changes no code. Each correction that
implies a code change is listed here for its owning agent.

| From | Change needed | Where | Owner |
| :-- | :-- | :-- | :-- |
| §9.2 | `ARTIFACT_ROOT` hardcodes `/workspace/artifacts`; `TaskSpec.artifact_paths` validates against it. Derive from `vf.ARTIFACTS_DIR` (`/logs/artifacts`) and update the validator message. | `nl2vf/contracts.py` | Agent 0 (contract) + Agent 3 (emitters) |
| §9.21 | **Landed.** `SpanKind` models the **receivable** 15-name set (the read-path answer, `LLM` kept), plus `UNKNOWN` for a future spelling. The measured bidirectional table and `resolve_span_kind` are promoted into `nl2vf/contracts.py` so the extractor and reward Layer 1 share one copy. | `nl2vf/contracts.py` | Agent 0 ✓ |
| §9.1 | `OptimizerId.B2_VF_GEPA` names a binary that does not exist — rename to `B2_GEPA`. CLI `--mode` help text likewise. | `nl2vf/contracts.py`, `nl2vf/cli.py` | Agent 0 (contract) + Agent 5 |
| §9.4 | Every emitted `vf-validate` / `vf-run` invocation must pass `--runtime.type subprocess\|docker`, and Tier 4 network isolation must be set explicitly and asserted. | `nl2vf/validation/`, `nl2vf/optimize/`, `nl2vf/compiler/` | Agents 3, 4, 5 |
| §9.4 | Emit `--select.include.files.ids` from `holdout_lock.json` as a second firewall layer at the subprocess boundary, in addition to the mandatory in-process `assert_no_leakage`. | `nl2vf/validation/`, `nl2vf/optimize/` | Agents 4, 5 |
| §9.3 | Gate 3 should assert that no withheld material is declared in `TaskData.artifacts` and that `score.task_weight` is set explicitly — both are silent invariant-3 leaks. | `nl2vf/validation/` | Agent 4 |
| §9.6 | Declare Layer 2 rewards as `async def ...(self, trace, runtime)` with no default on `runtime`, so offline rescore skips them structurally. Branch Layer 1 on Detection `type`. | `nl2vf/rewards/` | Agent 3 |
| §9.10 | Replace `bench/eval-task.mjs` + `bench/worker_server.py` with `bench/eval_task.py`. | `bench/` | Agent 6 |
| §9.11 | Resolve the open design question and record the decision back into §9.11. | `bench/` | Agent 6 |
| §9.14 | Instrument the coding agent in the runner with the Neatlogs Python SDK from `stream-json` events; do not rely on hooks or `coding-tools connect`. | `workloads/organic_code_agent/` | Agent 1 |
| §9.15 | Pin `Aider-AI/polyglot-benchmark` @ `7e0611e7`, Python track, all 34 exercises in lexicographic slug order. | `workloads/organic_code_agent/` | Agent 1 |
| §9.16 | Treat every Docker-dependent path as **blocked pending Q1–Q4**, not as silently substituted. Do not emit `--runtime.type docker`. | `nl2vf/compiler/`, `nl2vf/validation/`, `nl2vf/optimize/` | Agents 3, 4, 5 + human decision |
| §9.17 | Drive inference through `$ANTHROPIC_BASE_URL` with `claude-haiku-4-5-20251001`; set `ANTHROPIC_API_KEY` to a non-empty placeholder for the headless CLI. | `workloads/`, `nl2vf/optimize/`, `bench/` | Agents 1, 5, 6 |
| §9.18 | Assert delivery via `get_delivery_diagnostics()` **and** an MCP trace read-back; never trust `flush()`. | `workloads/` | Agent 1 |
| §9.21 | Treat a case-folding span-kind normalizer as a **Gate 2A defect**, not a style issue: it mis-buckets exactly the spans Layer 1 Detection parity asserts over. | `nl2vf/validation/` | Agent 4 |
| §9.22 | Seed Tier 2 worlds from the **declared tool contracts**, not §5.A.1's table list; Layer 2 may assert over any implied table, including `escalations` and `orders.line_items`. | `workloads/ops_sql_agent/`, `nl2vf/compiler/`, `nl2vf/rewards/` | Agents 1, 3 |

Three of these landed with this amendment, in `SCHEMA_VERSION` **1.1.0** — all additive, so
artifacts and importers written against 1.0.0 keep working:

| From | Landed change | Where |
| :-- | :-- | :-- |
| §9.2 | `ARTIFACT_ROOT` now resolves to `/logs/artifacts`, derived from `verifiers.v1.ARTIFACTS_DIR` when the optional extra is installed, with a test that fails if the two ever diverge. `TaskSpec.artifact_paths` reports per path and per rule, and still requires explicit, absolute, normalized paths under the root (invariant 5). | `nl2vf/contracts.py` |
| §9.17 | `TokenUsage` gained optional `cache_creation_input_tokens` / `cache_read_input_tokens`. Cache tokens are **additional to** `prompt_tokens`, not included in it, so the §6 cost axis can no longer omit the dominant token category (a measured run did 6.8M cache reads). `total_tokens` keeps its old meaning deliberately; use `billed_input_tokens` for the three-category input total. | `nl2vf/contracts.py` |
| §7 rule 3 | `IterationRecord` + `nl2vf.research_log.append_iteration()` give `research_log/iterations.jsonl` a schema and an append-only writer, with **required, substantive `counterevidence`**. Agents were skipping the log for want of a shape; an optional counterevidence field would have filled it with successes only. | `nl2vf/contracts.py`, `nl2vf/research_log.py` |

---

### 9.21 RETRACTION — the span decorator accepts twelve kinds, and `GUARDRAIL` is valid

**[verified — retracts a claim previously tagged [verified] in §9.7]** Evidence: the
decorator's own `valid_kinds` set at `neatlogs/decorators/orchestration.py:311-323`
(SDK **1.4.32**, the same version as before), captured in
`docs/preflight_outputs/neatlogs_span_kinds.txt`. PREFLIGHT §6.1 and §9.9 are corrected on
PR #5.

**Provenance, recorded on purpose: the docstring and the code disagree.** §9.7's first
bullet said the decorator "accepts exactly seven values" and that "`LLM` and `GUARDRAIL` are
not valid span kinds … There is no guardrail span kind at all". That is **retracted**. The
original probe read the `@neatlogs.span` **docstring**, which documents seven kinds, rather
than the decorator's `valid_kinds` set, which accepts **twelve** and raises `ValueError` for
anything else. Same SDK version — a reading error, not a version difference.

This matters beyond the correction itself: **a future agent who reads only the docstring will
conclude this section is wrong and "correct" it back to seven.** It is not wrong. Verify
against `valid_kinds` in `neatlogs/decorators/orchestration.py`, never against the docstring.
The retraction is left visible in §9.7 rather than quietly edited, because knowing a claim was
checked, believed, and then overturned is worth more than a clean-looking section.

**The twelve kinds `@neatlogs.span(kind=...)` accepts:**

`WORKFLOW`, `AGENT`, `CHAIN`, `TOOL`, `RETRIEVER`, `RERANKER`, `VECTOR_STORE`, `EMBEDDING`,
`GUARDRAIL`, `EVALUATOR`, `MEMORY`, `MCP_TOOL`.

**`GUARDRAIL` is valid.** So of §5 Subsystem B's nesting
`WORKFLOW -> AGENT -> LLM / TOOL / RETRIEVER / GUARDRAIL`, **`LLM` is the only invalid leaf**
(`TASK` and `LOG` are rejected too). Everything else in that nesting is implementable exactly
as the spec wrote it, and guardrail spans are a real, emittable kind — the §9.7 claim that
they do not exist was the most consequential part of the error, since Subsystem B's
`ForensicTrace` and reward Layer 1 both want them.

**Do not conflate `valid_kinds` with `SEMANTIC_SPAN_KINDS`.** A wider **15-name** set lives at
`core/span_kind.py` (`SEMANTIC_SPAN_KINDS`, adding `LLM`, `TASK`, `LOG`). It exists for
**normalizing spans from any source** — auto-instrumented and externally ingested spans
included — and is **not** what the decorator accepts: `@neatlogs.span(kind="LLM")` raises
`ValueError` even though `LLM` is in `SEMANTIC_SPAN_KINDS`. Two sets, two purposes:
`valid_kinds` is what you may **emit**, `SEMANTIC_SPAN_KINDS` is what you may **read**. An
agent that validates emitted spans against the 15-name set will ship code that raises at
runtime.

> **Landed in the contract.** `nl2vf.contracts.SpanKind` is now the **receivable** 15-name
> set (plus an explicit `UNKNOWN`), not the 12 authoring kinds — it previously held only six,
> which left nine of the fifteen unrepresentable, and `chain` plus `log` alone were 594 of
> 1170 spans in the measured live corpus. The measured table and its resolver are promoted
> into `nl2vf/contracts.py` (`SPAN_KIND_ROWS`, `READ_PATH_SPELLING`, `SEARCH_PATH_SPELLING`,
> `DECORATOR_ACCEPTED_KINDS`, `RECEIVABLE_KINDS`, `resolve_span_kind`) because **both the
> extractor and reward Layer 1 need it** and two copies of a table that can only be measured
> would drift. An unrecognized spelling resolves to `UNKNOWN` with the raw string preserved
> under `ATTR_SPAN_TYPE_RAW` — never dropped, never guessed into a bucket a Detection
> targets.

#### The read path renames five kinds — normalization is a lookup table, never a case fold

**New, and load-bearing for Gate 2A.** On the `get_trace_context` read path the **server
renames** five of the twelve kinds, while `search_traces` returns the **un-renamed uppercase**
kind for the same spans:

| Emitted `kind` | `get_trace_context` returns | `search_traces` returns |
| :-- | :-- | :-- |
| `WORKFLOW` | `workflow` | `WORKFLOW` |
| `AGENT` | **`agent_action`** | `AGENT` |
| `TOOL` | **`tool_call`** | `TOOL` |
| `RETRIEVER` | `retriever` | `RETRIEVER` |
| `RERANKER` | **`re_ranker`** | `RERANKER` |
| `VECTOR_STORE` | **`vector`** | `VECTOR_STORE` |
| `MCP_TOOL` | **`mcp`** | `MCP_TOOL` |
| all others | lower-cased name | uppercase name |

**Consequence: span-kind normalization must be a bidirectional lookup table, not a case
fold.** `str.lower()` maps `TOOL` to `tool`, which is **not** `tool_call`, so the span lands
in the wrong bucket or in no bucket at all.

That is precisely the bucket **reward Layer 1 Detection parity** and **Gate 2A** depend on. A
Detection asserting over tool spans, scored against a trace normalized by case folding,
disagrees with production for reasons that have nothing to do with the agent's behaviour:
Gate 2A's "100% of source failing traces = `0.0`; >= 95% of source passing controls = `1.0`"
would then fail for a reason no amount of compiler repair can fix — or, worse, pass for the
wrong reason because the mis-bucketed spans happened to be invisible to that Detection.

Agent 2's normalizer must carry the table in **both** directions and round-trip it under test
(`emit -> get_trace_context -> normalize` and `emit -> search_traces -> normalize` must land on
the same kind). Agent 4 should treat a case-folding normalizer as a **Gate 2A defect**, not a
style issue. This supersedes §9.8's "the normalizer must accept both" — the difference is not
only casing.

---

### 9.22 §5.A.1's five-table list is illustrative; the declared tool contracts are authoritative

**[verified — Workload 1 agent]** §5 Subsystem A, Workload 1 names a schema of
"`orders`, `refunds`, `tickets`, `policies`, `audit_log`". That list is a **sketch, not a
closed set**: the tool descriptions and JSON Schemas already declared in `harness_spec.yaml`
mandate more state than those five tables hold. The Workload 1 agent added, and was right to
add:

- **an `escalations` table** — `escalate_to_human` is declared to return an `escalation_id`
  and a queue, which must be persisted and assertable after the episode. Without it, reward
  Layer 2 cannot verify that an escalation actually happened, and the Gate 3 **Gaslighter**
  adversary ("I've escalated this for you") would score above `0.0` on exactly the tasks
  built to catch it.
- **`orders.line_items`** — `get_order` is declared to return line items.

**Rule: the declared tool contracts in `harness_spec.yaml` outrank §5.A.1's enumeration.**
`harness_spec.yaml` is the single shared harness artifact (invariant 1) and the thing both the
production agent and the compiled `verifiers` `Harness` actually consume; §5.A.1 is prose
describing an example schema. Where a declared tool's description or JSON Schema implies state
the table list does not mention, **the schema wins and the table is added**. No later agent
should treat the five tables as a closed set — and in particular, nobody should *delete* state
that a declared tool contract requires in order to make the schema match the prose.

Corollary for Agent 3: Tier 2 world synthesis must seed **every** table the declared tools
touch, and Layer 2's withheld assertions may assert over any of them, `escalations` included.
If a tool is declared but its state has nowhere to live, that is a compiler bug, not an
optional extra.

---

### 9.23 Correction in our favour: the SDK ships first-class `claude_agent_sdk` instrumentation

**[verified — Workload 2 agent, against `claude_agent_sdk` 0.2.190 and its bundled CLI
2.1.337]**

§9.14 stands in full: there is no Neatlogs **hook** that captures a coding agent, and the
three things that looked like one are not. But the conclusion drawn from it — that a runner
must hand-parse `stream-json` to rebuild the span tree — was **stronger than the evidence
required**.

The Neatlogs Python SDK ships **first-class `claude_agent_sdk` instrumentation that emits the
nested `AGENT` / `LLM` / `TOOL` subtree natively.** A runner enables it and gets the span tree;
it does not need to convert streamed CLI events into spans by hand.

Consequences:

- **Workload 2's runner should use the SDK instrumentation**, not a `stream-json` parser. That
  removes the most error-prone part of the workload — a hand-rolled event-to-span mapper is
  exactly where a subtly wrong span tree would corrupt Gate 2A parity without ever looking
  broken.
- §9.17's `stream-json` note stays true and stays useful as a fallback for driving the CLI
  directly, but it is no longer the design.
- This **corroborates** a standing point in §9.21: `LLM` spans are produced by
  instrumentation, not by a `kind` you pass to `@neatlogs.span`. An instrumentation path that
  emits `LLM` spans is consistent with `LLM` being absent from the decorator's `valid_kinds`
  and present in the 15-name `SEMANTIC_SPAN_KINDS` read set.

Worth stating plainly because §9 is mostly bad news: this one makes the project easier, and it
was found by the same agent that retracted §9.7. Both directions get recorded.

---

### 9.24 Neatlogs authenticated access: the scope that matters, the login that works, and an invariant-6 bypass

**[verified — gateway agent]** Three facts, all load-bearing for anyone running authenticated
Neatlogs operations. Recorded together because they were learned together, and the first two
cost a human-approved login to discover.

#### `configuration:write` gates Detection authoring

It is the **most-referenced scope in the CLI bundle**, and §9.9's earlier ten-scope list left
it out. It gates Detection authoring, which means it gates **reward Layer 1 Detection parity
and Gate 2A** — so a credential provisioned from the old list would come back apparently
healthy and then fail precisely where the project's headline claim is measured.

#### The device-flow login needs SIX scopes, and `whoami` reports FIVE

Request all six:

| Scope | Why |
| :-- | :-- |
| `configuration:write` | Detection authoring (above) |
| `observability:read` | trace and span reads |
| `evaluation:write` | Experiments / `evals run` |
| `evaluation:read` | reading evaluation results |
| `context:read` | **required by `auth status` itself** — omit it and the CLI cannot even report its own state |
| `offline_access` | the refresh token |

**`whoami` will then report five resource scopes, and that is a SUCCESSFUL login.**
`offline_access` is a *grant*, not a permission, so it never appears in
`data.credential.scopes` (§9.19 — this was already known and is now confirmed against a live
login). Do not read five-of-six as a partial or failed grant and re-run the flow: the missing
one is missing by design.

#### `--allow-file-credentials` is MANDATORY in these sandboxes

There is **no libsecret, no `secret-tool`, and no session D-Bus** here, so the CLI has no
keychain to write to — and **it refuses to fall back to a file unless the flag is passed**.

The trap is the ordering: the flow prints the verification URL, **the human approves the
code**, and only *then* does credential storage fail. A human's attention has already been
spent, and the failure looks like a rejected login rather than a missing flag. So pass it
from the start:

```bash
neatlogs --host https://app.neatlogs.com --profile work \
  auth login --device --allow-file-credentials \
  --scope configuration:write --scope observability:read \
  --scope evaluation:write --scope evaluation:read \
  --scope context:read --scope offline_access
```

(Scope-flag spelling per the installed CLI; the six scopes are the load-bearing part.)

#### Invariant 6 has a real bypass surface — and it is closed by choice, not by the platform

SPEC.md §3 invariant 6 reads as though an authored Detection draft *cannot* self-activate.
**That is not a platform guarantee.** Two surfaces would let an agent activate its own draft:

1. **`PATCH /detections/{detectionId}/status`** accepts a **service-account token** — so
   "set detection state" is reachable without any human actor.
2. An agent holding **`configuration:write`** can call
   **`POST /detection-authoring/{draftId}/commit`** on a draft it authored itself — the
   endpoint approves "the exact reviewed actor-bound revision", but nothing makes the
   approving actor a *different* actor from the authoring one.

**Mitigation — written, and pending in PR #9, not yet on `main`:** the gateway agent's
`api_guard.py` **refuses both calls**, and does so with an **allowlist of permitted
mutations** rather than a denylist — so a write surface nobody has thought of yet **fails
closed** instead of being permitted by omission. That is the right shape, and it is the same
lesson as the trace-id allowlist in `nl2vf/firewall.py`: a denylist of known-bad loses to a
platform that adds surfaces.

Stated with its location on purpose. Until PR #9 merges **the bypass is open on `main`**, and
a reader who took "already in code" at face value would have checked `main`, found no
`api_guard.py`, and had no way to tell whether the claim was stale or simply wrong. §9's
entire value is that every claim is checkable, so a forward reference has to announce itself
as one.

**Record this plainly:** invariant 6 holds in this project **because an agent chose to forbid
itself**, not because the API prevents it. Any new code path that can author or activate a
Detection MUST route through that guard, and any future agent reading invariant 6 should
understand it as a property the codebase maintains rather than one it inherits.

---

### 9.25 Saturated chaos scenarios are excluded from the Incident Fix Rate denominator

**[human decision, from a measured calibration]** This is a **methodology rule for §6 metric 1**
and it has to survive into subsystems nobody has built yet: Gate 6 and `bench/` are unowned at
the time of writing, and whoever picks them up will read §6's metric definitions and otherwise
compute a denominator that quietly includes tasks that were never broken.

#### The measurement that prompted it

**[verified — Workload 1 agent, live across seeds]** Of the 12 chaos scenarios in the
`ops_sql_agent` corpus, **5 are passed by the baseline model** (`claude-haiku-4-5-20251001`).
So the corpus's real incident yield is **7 of 12**, not 12 of 12.

This is a **calibration result about the model, not a defect in the scenarios.** The chaos was
injected as designed and the agent handled it; see §9.21's framing of `chaos_survived` as a
real experimental result. The human's ruling is that all 24 episodes are emitted with honest
`trace_class` labels — the five are neither dropped nor re-authored to make them bite — and
Gate 6 classifies saturation on aggregate evidence.

#### The rule

1. **A chaos scenario that genuinely saturates at `pass^5 = 1.0` on Baseline A is EXCLUDED
   from the Incident Fix Rate denominator (§6 metric 1).** Including it would inflate every
   variant's apparent fix rate with cases that were never broken — and, worse than adding
   noise, it would inflate them **equally for A, B1, B2, B3 and B4**, compressing the very
   differences between arms the experiment exists to measure. A metric that moves every arm
   by the same amount does not add error bars; it hides signal.
2. **It is recorded instead in Gate 6's saturated funnel bucket**, which is where §5 Subsystem E
   routes it into `research_log/uncompilable_taxonomy.md` under `saturated-or-impossible`.
   Excluded from one denominator is not excluded from the record.
3. **Intended use: a chaos-resilience regression check.** The baseline *passes* these
   scenarios, so an optimizer (B1/B2/B3) that **breaks** one has regressed. Tracked separately
   they function as an additional control — the same role the paired passing controls play for
   over-refusal — rather than as dead weight. A B3 harness that fixes seven incidents while
   breaking a scenario the baseline already handled has not obviously improved anything, and
   without this check that trade would be invisible.
4. **The exclusion is a REPORTING decision, computed from the aggregate.** Specifically from
   `nl2vf.contracts.ScenarioBaselineSummary.saturation_candidate`, over `k >= 5` seeds
   (`MIN_SATURATION_SEEDS`) for a **named** baseline. It is:
   - **never** a per-episode flag — `TraceClass` is agent-relative, and
     `TraceClass.passed_injected_chaos` means only "this one run, by this one agent, passed"
     (§9.21, and that property's own docstring);
   - **never** stamped into a manifest, episode record or compiled task — a scenario is not
     born saturated, and a stamp would freeze one baseline's result into the corpus;
   - **never** derived from a single rollout. `saturation_candidate` returns **`None` rather
     than `False`** below `MIN_SATURATION_SEEDS`, so a thin sample cannot be read as a measured
     negative, and both values are falsy so the exclusion requires an explicit `True`.

   The cross-references above are deliberate: a Gate 6 implementer should be able to find the
   whole picture — the per-episode class, the aggregate, the k threshold and the tri-state —
   from this one section.

#### Why the denominator and not the scenario

The saturated scenario stays in the corpus, stays emitted, stays labelled, and stays available
as a regression check. What changes is one arithmetic choice in one metric. That asymmetry is
the point: the honest response to "the baseline already handles this" is to stop counting it as
a fix, **not** to delete the evidence that the baseline handles it (§7 rule 4, and §7 rule 3 —
"5 of 12 chaos scenarios were survived by the baseline" is exactly the counterevidence an
iteration is required to log).

---

### 9.26 The episode manifest is privileged: invariant 3 now rests on PLACEMENT alone

**[verified — PR #5 (runtime) and the Workload 1 agent, across a subsystem boundary]** An
invariant-3 placement rule, recorded because it has to be *inherited* rather than
rediscovered: the compiler, the gauntlet and the optimizers will each handle episode
manifests, and the protection is invisible in the manifest itself.

#### Why placement is now the only control

PR #5 landed the container-free runtime with **`SUPPORTS_TASK_IMAGES = False`**, honestly —
`nl2vf/runtime/backend.py:181`, with the reasoning at `:42`: declaring it `True` would make
isolated grading *appear* to work while the "fresh" sandbox shared the solver's filesystem,
silently voiding the Layer 2 anti-tampering guarantee. `verifiers` gates the fresh verifier
sandbox on that same flag, so **`ScoringConfig(mode="isolated")` is unavailable here**.

The consequence for invariant 3 is structural. Layer 2 is **withheld by PLACEMENT**: withheld
assertions are protected only while they sit outside every `task_view` path
(`nl2vf/runtime/sandbox.py:247`) and outside `TaskData.artifacts`. When a sandbox boundary
could be assumed, careful placement was belt-and-braces. **It is now the actual control, and
the only one.** A placement mistake is therefore not a hygiene lapse that a second mechanism
catches — it is the whole failure.

#### The manifest IS the Layer 2 oracle, in full

The Workload 1 agent noticed this across the boundary: its episode manifest does not merely
hint at the answer, it contains it. On `main` today the oracle-bearing fields include
`expected_refunds` with exact amounts, `required_audit_actions`, `must_call_tools`,
`expected_ticket_statuses` (`workloads/ops_sql_agent/groundtruth.py`),
`expected_post_episode_state`, `actual_post_episode_state`, `ground_truth_report`
(`workloads/ops_sql_agent/episode.py`), and `rationale`.

**The episode manifest is a PRIVILEGED artefact: for extraction and human review only.**

| | |
| :-- | :-- |
| **MAY propagate** into compiled tasks and task-visible paths | trace ids, scenario, seed, pairing metadata, `trace_class`, `agent_id` |
| **MUST NOT propagate** into `TaskData.artifacts` or any `task_view` path | `expected_post_episode_state`, `actual_post_episode_state`, `ground_truth_report`, `rationale`, **and any other oracle-bearing field** |

Read that second row as **categorical, not as a closed list.** The four names are the ones
worth naming; `expected_refunds`, `required_audit_actions`, `must_call_tools` and
`expected_ticket_statuses` are equally oracle-bearing and equally forbidden. Treating an
enumeration as exhaustive is how a gap appears in a rule that was stated correctly — the same
mistake §9.22 records for §5.A.1's table list. The test is not "is this field on the list" but
**"could a solver that read this field answer better than one that did not"**.

#### `rationale` is the sharpest item on the list

`rationale` holds **natural-language prose stating why the correct decision is correct**. Put
that in front of Variant B4's judge and the judge is no longer **answer-blind** — which does
not weaken invariant 3, it **voids** it. The whole point of B4 is that reranking uses only
production-observable signals (Layer 1 runtime checks plus a judge reading candidate
trajectories and policy rules); a judge that can read the reasoning for the right answer is
scoring against the oracle, and every B4 number it produces measures something else. Note the
asymmetry: the structured fields leak *what* the answer is, which a judge must still apply;
`rationale` leaks *why*, which is the judge's entire job.

#### The rest of the placement picture

This rule joins invariant 3's existing sub-clauses (§9.3), and a reader should be able to find
all of it from here:

- **3a — never declare withheld material as an artifact.** `private_tests.py` and
  expected-state fixtures must not appear in `TaskData.artifacts`, because
  `best-of-n-judge` mounts every attempt's collected artifacts into the judge container.
  Stage them with `Task.stage_verifier`.
- **3b — always set `score.task_weight` explicitly.** `ScoreConfig` defaults to
  `task_weight=0.0, judge_weight=1.0`, which makes the judge the entire reward and zeroes
  Layer 1.
- **9.26 (this rule) — keep the manifest's oracle fields outside `task_view` and
  `TaskData.artifacts`.**

All three are placement rules, and none of them fails loudly. Each produces plausible numbers
while measuring the wrong thing, which is why they are written down rather than left to
judgement.

#### Enforceable form

**[pending]** The Workload 1 agent is adding a machine-readable **`privileged` key** on the
manifest fields, plus a **safe-row helper** that yields only the propagable subset, and a
**staleness test** that fails when a new field is added without being classified. When that
lands it becomes the enforceable form of this section, and prose stops being the only
guard — the same shape as the `_KNOWN_GAPS` staleness check, which caught a stale entry within
minutes of the declaration that fixed it. Until then this rule is documentation only, and is
marked as such deliberately: a reader must not take it for a mechanism that already exists.
