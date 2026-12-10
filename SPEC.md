# `nl2vf`: Neatlogs-to-Verifiers Compiler & Zero-GPU Agent Optimization Spec

> **Purpose:** Engineering and research specification for parallel coding agents. Save as `SPEC.md` (or `PLAN.md`) in the repository root. Every agent MUST read Sections 1–3 before modifying code and treat Section 3 invariants as hard build-breaking constraints.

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
