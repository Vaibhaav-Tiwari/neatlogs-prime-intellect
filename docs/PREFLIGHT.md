# `nl2vf` Pre-Flight Verification Report

**Purpose.** `SPEC.md` was written from memory. This document records what is
actually true about every external surface the spec depends on, as verified by
executed commands on 2026-12-10. Raw captured output lives in
[`docs/preflight_outputs/`](preflight_outputs/).

**How to read this.** Every claim below states the command that verified it.
Anything I could not verify is marked **UNVERIFIED** rather than guessed.
Agents 1–6 should treat §9 (SPEC CORRECTIONS) and §10 (BLOCKERS) as binding.

**Every test count here carries the SHA it was measured at** — `1573 passed, 4 skipped @
947247b`, never a bare `1573`. A bare count is ambiguous by the time it is read: six
branches rebase against a moving `main` and merge-on-label lands in seconds, so the same
number means different things at different commits and the reader cannot tell which was
meant.

This is not hypothetical for this document — three of its own lines were caught by the
rule when it was applied:

- One paired a CI count with a host count and called them "the same commit". They were
  `c8cee1a` and `1fde821`.
- One quoted `15 passed, 22 skipped` for a module that had since grown two regression
  tests and now reads `14 passed, 24 skipped @ 947247b`.
- One wrote `1573` for two different trees. `1573 passed, 1 skipped @ 1fde821` (wheel
  tests included) and `1573 passed, 4 skipped @ 947247b` (wheel tests skipped) are
  genuinely different measurements that collide on the same leading number, because #29
  added 3 tests in between.

Every one was true when written and misleading when read. Two practical corollaries:

1. **For a CI figure, give the run id as well as the SHA.** A `push` run tests that
   commit; a `pull_request` run tests a *merge* of head into whatever base existed at
   that moment. The head SHA alone does not pin what executed.
2. **A squash SHA is not the same tree as the branch head it came from** if `main` moved
   in between — see §12.9a, where `b4c0e55` and `947247b` differ by exactly those 3
   tests.

If you cite a figure from this document, carry its SHA with it; if a figure here has no
SHA, treat it as unanchored and re-measure.

Re-check the environment at any time with [`tools/preflight.sh`](../tools/preflight.sh).

---

## 1. Pinned versions and commits

| Component | Pinned value | How verified |
| :-- | :-- | :-- |
| Python | `3.12.3` (`/usr/local/bin/python3.12`) | `python3 --version` |
| `uv` | `0.13.13` | `uv --version` (installed via `astral.sh/uv/install.sh`) |
| Docker | `29.1.3` | `docker --version` |
| Node | `v22.24.0`, npm `10.9.9` | `node --version` |
| `verifiers` tracked release | **`0.5.1`** (tag `v0.5.1` = `9ada34a8a`, 2026-12-10), declared `verifiers>=0.5.0,<0.6.0` with no source override since `a2adbab` | `uv sync --locked` then `python -c "import verifiers; print(verifiers.__version__)"` — see §1.2 for why reading `uv.lock` is not enough |
| `verifiers` read-only checkout | `613f98a0281d89d0538d2f6134cf004cd9c507a3` (`0.5.1.dev4`, 2026-12-09) — §3 was first inventoried here; re-verified against `0.5.1` on 2026-12-11, see §1.1 | `git log -1` in `vendor/verifiers` |
| `verifiers` requires-python | `>=3.11,<3.15` | `pyproject.toml` |
| `prime-rl` repo commit | `940e0ccec686f375c7d91a0aa617e71610307f69` (2026-12-10) | `git log -1` in `vendor/prime-rl` |
| `neatlogs` Python SDK | **`1.4.32`** | `importlib.metadata.version("neatlogs")` |
| `neatlogs-cli` (npm) | **`0.2.3`** — bin name `neatlogs` | `npm view neatlogs-cli version` |
| `@neatlogs/wizard` (npm) | `0.1.11` — bin name `neatlogs-wizard` | `npm view @neatlogs/wizard version` |
| `neatlogs` (npm, JS SDK) | `1.1.31` — **also claims bin `neatlogs`** | `npm view neatlogs version` |
| Neatlogs MCP endpoint | `https://ingest.neatlogs.com/mcp` | generated `.mcp.json`, then live JSON-RPC |
| Neatlogs ingest endpoint | `https://ingest.neatlogs.com` (`/v1/traces`, `/v1/logs`) | live OTLP export |
| Neatlogs Public API base | `https://app.neatlogs.com/api/v1/public` | `neatlogs schema list` + live calls |

`verifiers` sets `exclude-newer = "7 days"` and `required-version = ">=0.11.1"` for
`uv`, so a `uv` older than 0.11.1 will refuse to sync.

> **Install note.** `uv sync` in `vendor/verifiers` installs the `dev` and
> `examples` dependency groups by default (`tool.uv.default-groups`), which
> editable-installs all 18 example environments. Exit code 0.

### 1.1 §3 re-verified against released `0.5.1` (2026-12-11)

§3's API inventory was originally captured against the checkout `613f98a0`, which
reports itself as `0.5.1.dev4`. The project now tracks the **released `0.5.1`**, so the
inventory was re-run against the PyPI wheel. **Nothing in the inventory moved.**

Full captured output: `docs/preflight_outputs/verifiers_0.5.1_recheck.txt`.

The probe that produced it is now committed as `tools/verifiers_api_probe.py`, and its
output under released `0.5.1` as `docs/preflight_outputs/verifiers_api_surface_0.5.1.txt`.
It is deterministic — addresses, `<function ...>` reprs and install-path prefixes are
normalised — so re-running it and diffing against that file is a one-command drift check
the next time the pin moves. Verified: re-running it under `0.5.1` reproduces the
committed file byte-for-byte.

**The version strings mislead, so state the real relationship.** `0.5.1.dev4` is *not*
a predecessor of `0.5.1`. The two commits **diverge** from a shared base:

```
                 ┌─ 613f98a02  (0.5.1.dev4)  v0.5.0 + 4 unreleased commits
v0.5.0 (5c80814) ┤
                 └─ 9ada34a8a  (v0.5.1)      v0.5.0 + 1 commit
```

`git merge-base --is-ancestor 613f98a0 v0.5.1` exits **1**: the dev checkout is not an
ancestor of the release. Practically, the checkout §3 was inventoried against carries
*more* code than ships, not less — so the risk to guard was a documented symbol that
exists only in the dev tree, not a missing one.

| What was re-checked | Result |
| :-- | :-- |
| 622-line API surface probe run under both interpreters | **identical but for the `__version__` line** — one changed line out of 622 |
| `vf-validate --help`, `vf-run --help` vs the committed captures | **byte-identical** (`diff` exit 0) |
| `vf-debug --help` | differs by 2 lines: its `--uuid` default is generated per invocation. Not an API change |
| Console scripts shipped | exactly `vf-debug`, `vf-run`, `vf-validate`; `vf-gepa`/`vf-eval`/`vf-replay`/`vf-init` still absent (§2.1 holds) |
| Every behavioural claim §3 and §12.2 rest on | re-read in the release source, unchanged (§8 of the capture) |
| This repo's own test suite under `verifiers==0.5.1` | passes — see §1.1.2 |
| §12.8's `protobuf` conflict chain | reproduces exactly on the release, same resolved version — see below |

Covered by the identical probe output, and therefore confirmed against the release:
`Taskset`/`Taskset.load()`, `Toolset`, `Harness` and its `ClassVar`s,
`ScoringConfig(mode="isolated")`, `TaskData`/`TaskConfig`/`TasksetConfig`,
`Task.rescore`, `Task.deployment_spec`, `Task.stage_verifier`, `ScoreConfig` weights,
`NetworkPolicyConfig`, `@vf.reward`/`@vf.metric`, `@vf.intercept`, `vf.ARTIFACTS_DIR`,
`SUPPORTS_TASK_IMAGES` and the other backend capability flags, and the built-in
environments (`user-sim`, `best-of-n-judge`, `agentic-judge`).

#### 1.1.1 What the two trees genuinely differ in — and why none of it reaches us

Twenty source files differ, plus `verifiers/v1/utils/blobs.py` which exists only in the
dev tree. Every one is attributable to a commit, and the split is clean:

- **Nineteen are dev-only** — the four unreleased commits: a content-addressed blob
  sidecar for raster images (`#3382`), ACP SDK 1.1.0 (`#3306`), gang-scheduled **Prime**
  tool VMs (`#3379`), and a Code Mode session fix (`#3310`). These touch `session.py`,
  `rollout.py`, `cli/validate.py`, `mcp/{launch,toolset}.py`,
  `runtimes/{strategies,private_network,native_compose,backends/prime}.py`,
  `interception/server.py` and the Codex/Stirrup/Claude Code harnesses. All of it is
  Prime-runtime orchestration or harnesses we do not use. Nothing in this repo or in
  this document references `tool_vms`' new `composed=`/`workspace_only=` keywords,
  `codex_thread_id`, `codex_version`, or `utils.blobs`.
- **Exactly two are the release's own change** — `trace.py` and `episode.py`, from
  `0f8c7f7fd fix: remove direct orjson dependency for v0.5.1`. Released `0.5.1` drops
  `orjson>=3.10.0` from its dependencies and encodes trace records with
  `pydantic_core.to_json` instead, via a new `verifiers.v1.trace.encode_record_json`.
  Nothing here imports `orjson` directly, and `verifiers 0.5.1.dev4` is its **sole**
  dependent in our `uv.lock` — measured by walking every package's dependency lists, not
  inferred — so moving to the release drops `orjson` from the lock entirely rather than
  adding anything. Given the `protobuf` conflict already documented in §12.8, one fewer
  direct dependency is a small point in the release's favour.

The instructive case is `cli/validate.py`: it differs **as a file**, yet
`vf-validate --help` is byte-identical. The dev-only commit changed which arguments
`validate` passes to `backend.deploy` internally and added no flag. `Deployment.__init__`
still accepts `tool_vms` in the release — `runtimes/deployment.py` is byte-identical —
so the signature recorded at `api_signatures.txt:185` remains accurate. A file-level
diff is a prompt to look, not a finding.

#### 1.1.2 Our own code on the release

This was measured **before** the pin moved, while `main` still installed the dev commit,
to answer the question the pin decision actually turned on: does anything here work only
on the dev tree? A scratch venv holding `verifiers==0.5.1` from PyPI — built with
`--no-sources` to bypass the then-current git override, `protobuf` override still
required per §12.8 — imported `nl2vf` and the `nl2vf_harness` shim and ran this repo's
suite:

```
1553 passed, 4 skipped, 3 warnings in 273.11s @ 3d37747      # exit 0
```

Three of those skips were `tests/test_wheel_packaging.py` declining to build because
`uv` was not on that subshell's `PATH`; re-run with `uv` available they are **3 passed @
3d37747**. The fourth is the organic benchmark checkout, absent by design. So:
**1556 passed, 1 skipped, nothing failed @ 3d37747.** `verifiers.v1.utils.blobs` was
absent from that venv, confirming it was the release wheel and not the checkout.

That was the check that would have caught the one outcome that mattered — something
working only on the dev commit. It found none, which is why the pin move in §1.1.4 was
known-safe before anyone ran it. `--no-sources` is no longer needed; see §11.

#### 1.1.3 §12.8's `protobuf` conflict is unchanged on the release

§12.8's console capture was taken when the optional extra still resolved from PyPI to
`0.5.0`, so its chain was re-walked against `0.5.1`. Every link holds, read from the
installed distributions' own metadata:

```text
verifiers        0.5.1   requires  prime-sandboxes>=0.5.20
prime-sandboxes  0.5.25  requires  protobuf>=6.31.1          <- the floor
autogen-core     0.7.5   requires  protobuf~=5.29.3          <- the cap (>=5.29.3,<5.30)
resolved                           protobuf 6.33.6
```

Note the lock cannot answer this question: it was resolved *with*
`override-dependencies` in force, so it reports every `protobuf` constraint as
unconstrained. The numbers above come from `importlib.metadata.requires` on the
installed distributions.

So the floor still arrives via `prime-sandboxes` (not from `verifiers` directly — §12.8
never claimed otherwise), the cap still arrives via `autogen-core` behind a neatlogs
AutoGen instrumentation module this project never imports, and
`override-dependencies = ["protobuf>=6.31.1,<7"]` still lands on the same `6.33.6`.
**§12.8 needs no change, and the override is still required on the release** — the one
thing that would have been easy to assume away.

#### 1.1.4 The pin is gone — resolved, not outstanding

When this section was first written the repo still *installed* the dev commit via
`[tool.uv.sources]`, and §1.1 flagged removing it as a coordination event rather than
performing it. **PR #27 (`a2adbab`) removed it.** `main` now declares
`verifiers>=0.5.0,<0.6.0` with no source override, and the lock resolves it from PyPI.

Confirmed end to end on `main` at `1fde821`, not read off the lockfile:

```console
$ uv sync --locked
 + verifiers==0.5.1
$ .venv/bin/python -c '...'
resolved verifiers : 0.5.1
from               : .venv/lib/python3.12/site-packages/verifiers/__init__.py
blobs module       : False      # the release wheel, not the 613f98a0 checkout
orjson             : absent
```

`orjson` is gone from the environment *and* from `uv.lock`, which is what §1.1.1
predicted from it having a single dependent.

The suite then runs on `main` against that resolution:

```
1570 passed, 4 skipped, 3 warnings in 287.49s @ 1fde821      # exit 0
```

Three skips are `tests/test_wheel_packaging.py` wanting `uv` on `PATH` (**3 passed @
1fde821** with it), the fourth is the absent benchmark checkout — so **1573 passed,
1 skipped, nothing failed @ 1fde821** on the release in situ. Re-measured at `947247b`,
the current `main`: **1573 passed, 4 skipped @ 947247b**, or **1576 passed, 1 skipped @
947247b** with `uv` on `PATH`. The suite grew by 3 in between — #29 took
`tests/test_withheld_placement.py` from 24 tests to 27 — which is why the two figures
differ and why neither is quotable without its SHA.
`tests/test_environment.py`'s guard passes too, which is
what certifies the 21 `verifiers` integration tests actually executed rather than
silently skipping.

> **Worth knowing if you are reading #26's green CI as release evidence: it is not.**
> That run started at 07:22 and installed `verifiers==0.5.1.dev4` from git, because #27
> landed at 07:25 — three minutes later. CI only triggers on `pull_request`, never on
> pushes to `main`, so no CI run has ever exercised `main` on the release. The numbers
> above are that evidence, together with §1.1.2's pre-pin scratch venv.

**And getting here needed more than deleting the pin — see §1.2, which is the part worth
reading.**

#### 1.1.5 Verdict

**No subsystem has anything to change.** No symbol, signature, pydantic field,
capability flag, CLI flag or documented behaviour that any subsystem depends on moved
between the commit §3 was inventoried against and the release the project now tracks.
§3 is confirmed against `0.5.1` rather than assumed to carry over.

### 1.2 Deleting `[tool.uv.sources]` does **not** move you off the prerelease

Found by the compiler agent while landing #27; reproduced and characterised here, because
a trap this shape should be recorded with evidence rather than recollection. Run in a
throwaway `git archive` copy of `main`, so the repository's own `uv.lock` was never
touched. Captures in `docs/preflight_outputs/verifiers_0.5.1_recheck.txt` §13.

Remove the source override and re-lock, and the lock keeps the prerelease:

```console
$ # after deleting [tool.uv.sources], then: uv lock
name = "verifiers"
version = "0.5.1.dev4"                            # <-- still the prerelease
source = { registry = "https://pypi.org/simple" } # <-- source rewritten to PyPI
```

**Why this is a convincing false signal, not an obvious failure.** `0.5.1.dev4` is a
real published wheel — PyPI carries 862 `verifiers` releases including `0.5.1.dev4`,
`0.5.1.dev6`–`dev9` and `0.5.2.dev14` — so that lock is valid and `uv sync --locked`
succeeds against it. The pin is genuinely gone from `pyproject.toml`; it is also
genuinely gone from `uv.lock`, where **zero** git URLs remain. So the natural way to
check the change worked — grep for the git URL — comes back clean. The `source` line
reads `registry = "https://pypi.org/simple"`, which is exactly what a correct migration
looks like. The only thing that differs is five characters of version string.

This is the same shape as the `isolate_pids` silent no-op in §12.9 (flag reported as set,
147 host PIDs still visible) and the wheel-packaging bug recorded in
`tests/test_wheel_packaging.py` (`include` alongside `packages` shipped the shim **zero**
times while every local check passed): a change that reports as applied while having no
effect. Grepping for the thing you removed confirms you removed it — not that removing it
did what you wanted.

**The fix, and the two checks that actually discriminate:**

```bash
uv lock --upgrade-package verifiers      # or: rm uv.lock && uv lock

grep -A 1 '^name = "verifiers"' uv.lock | grep version   # 0.5.1, not 0.5.1.dev4
grep -c 'name = "orjson"' uv.lock                        # 0 = release, 2 = prerelease
```

The `orjson` count is the better canary of the two: it is a boolean rather than a string
comparison, and it only reads 2 when the dev tree is in the lock, because the dev tree is
`orjson`'s sole dependent (§1.1.1).

**The specifier itself is safe — the risk is lock carry-over.** Deleting `uv.lock` and
resolving `verifiers>=0.5.0,<0.6.0` from scratch picks **`0.5.1`**, the stable release;
PEP 440's prerelease exclusion holds, so the range will not drift anyone onto
`0.5.2.dev14` on a fresh resolve. What it will do is preserve whatever prerelease a
previous lock already chose. If you inherit a branch whose lock predates `a2adbab`, run
the two greps above before trusting any result that depends on the library.

---

## 2. `verifiers` v1 — CLI inventory

Captured verbatim: [`vf-validate--help.txt`](preflight_outputs/vf-validate--help.txt),
[`vf-run--help.txt`](preflight_outputs/vf-run--help.txt),
[`vf-debug--help.txt`](preflight_outputs/vf-debug--help.txt),
[`vf-gepa--help.txt`](preflight_outputs/vf-gepa--help.txt).

`[project.scripts]` in `verifiers/pyproject.toml` declares exactly three binaries:

```toml
[project.scripts]
vf-run = "verifiers.v1.cli.run:main"
vf-validate = "verifiers.v1.cli.validate:main"
vf-debug = "verifiers.v1.cli.debug:main"
```

| Binary | Status | Evidence |
| :-- | :-- | :-- |
| `vf-validate` | **EXISTS** | `.venv/bin/vf-validate`; `--help` exit 0 |
| `vf-run` | **EXISTS** | `.venv/bin/vf-run`; `--help` exit 0 |
| `vf-debug` | **EXISTS** | `.venv/bin/vf-debug`; `--help` exit 0 |
| `vf-gepa` | **MISSING** | `error: Failed to spawn: vf-gepa / No such file or directory (os error 2)` |
| `vf-eval` | MISSING (good — spec forbids it) | same spawn failure |
| `vf-replay` | MISSING (good) | not in `.venv/bin` |
| `vf-init` | MISSING (good) | not in `.venv/bin` |

### 2.1 GEPA does not exist anywhere in `verifiers`

```console
$ grep -ril 'gepa' --include='*.py' --include='*.md' --include='*.toml' --include='*.yaml' .
(zero matches)
$ grep -ri 'gepa' . --exclude-dir=.git --exclude-dir=.venv
(zero matches)
```

**Zero occurrences of the string "gepa"** in source, docs, configs, or tests at
the pinned commit. This is the single most consequential spec correction — see
§9.1. `Runtime.run_program` is likewise absent (`hasattr(vf.Runtime, "run_program") == False`),
so the spec is right to forbid it.

### 2.2 Key flags that the gates depend on (all real)

| Need | Real flag | Source |
| :-- | :-- | :-- |
| Gate 1 gold check | `--only-gold` (`Task.setup`, then `Task.validate`) | `vf-validate --help` |
| Gate 1 no-op check | `--only-noop` (`Task.setup`, then `Task.finalize` + full scoring on the untouched task; "Invalid when it already passes") | `vf-validate --help` |
| Setup-only smoke | `--only-setup` | `vf-validate --help` |
| Gate 6 `k=5..8` rollouts | `-r, --num-rollouts INT` (default 1) | `vf-run --help` |
| Task subsetting / holdout firewall | `--select.include.ids`, `--select.exclude.ids`, `--select.include.keys`, and `--select.{include,exclude}.files.*` (read IDs from a file) | both |
| Pick the paired env | `--env.id <id>` | `vf-run --help` |
| Local (free) execution | `--runtime.type subprocess` | see §2.3 |
| Reward/metric/judge override | `--taskset.task.rewards`, `.metrics`, `.stops`, `.judges` (dicts of `{fn, priority, weight}` with `fn` an import path) | `vf-validate --help` |

`--select.include.files.ids PATH` is a direct, supported mechanism for
`holdout_lock.json` enforcement at the CLI boundary (invariant 2).

### 2.3 `vf-validate` / `vf-run` default to the **Prime cloud** runtime

First run failed:

```console
$ uv run vf-validate nl2vf-preflight-demo -n 3 --only-setup
...
File ".../verifiers/v1/utils/prime.py", line 28, in ensure_prime_auth
SystemExit: not authenticated with prime - run `prime login` or set $PRIME_API_KEY
```

The runtime discriminator accepts `subprocess | docker | prime | custom`, and
**`prime` is the default** everywhere (every built-in env config defaults to
`PrimeConfig(..., allow=['*'])`). For zero-cost local work you must pass
`--runtime.type subprocess` (or `docker`) explicitly. Note also that
`PrimeConfig`'s default network policy is `allow=['*']` — **unrestricted** —
so Tier 4 network isolation must be set explicitly, never assumed.

---

## 3. `verifiers` v1 — API inventory

Raw dumps: [`api_signatures.txt`](preflight_outputs/api_signatures.txt),
[`api_methods.txt`](preflight_outputs/api_methods.txt).

### 3.1 The import path in the spec is wrong

```console
$ python -c "import verifiers as vf; print([n for n in dir(vf) if not n.startswith('_')])"
['PackageNotFoundError']
$ python -c "import verifiers; print(verifiers.__all__)"
[]
```

`verifiers/__init__.py` is a version shim only. Its docstring says it outright:

> `"""The verifiers package root; the stack lives in verifiers.v1 (import verifiers.v1 as vf)."""`

**The correct import is `import verifiers.v1 as vf`.** `verifiers.v1` uses PEP 562
lazy attribute resolution over a 200-entry `_NAME_TO_MODULE` map, with a 250-name
`__all__`. Every `vf.X` in the spec resolves — but only under `verifiers.v1`.

### 3.2 Symbol-by-symbol inventory

All 29 spec-named symbols resolve; **zero are missing**. Signatures below are real.

| Spec symbol | Status | Real signature / home |
| :-- | :-- | :-- |
| `Taskset` | **EXISTS** | `verifiers.v1.taskset`; `Taskset(config: TasksetConfigT)`, generic `Taskset[TaskT, ConfigT]` |
| `Taskset.load()` | **EXISTS (instance method)** | `load(self) -> Iterable[TaskT]` — **not** a classmethod; call `MyTaskset(config).load()` |
| `Toolset` | **EXISTS** | `verifiers.v1.mcp`; `Toolset(config: ConfigT)`; methods `register`, `run`, `serve`, `setup`, `setup_task`, `state`, `server_name` |
| `Toolset(colocated=True)` | **MISSING OPTION** | `ToolsetConfig` fields are only `runtime`, `url`, `timeout`, `service`. See §9.3 |
| `Harness` | **EXISTS** | `verifiers.v1.harness`; `Harness(config: ConfigT)` |
| `ScoringConfig(mode="isolated")` | **EXISTS, EXACT** | `mode: Literal['shared','isolated'] = 'shared'`; also `runtime`, `env`, `judge`, `retries`, `network`, `skip` |
| `TaskData` | **EXISTS** | `verifiers.v1.task`; pydantic model, 17 fields (`prompt`, `system_prompt`, `scoring`, `artifacts`, `network`, `timeout`, `resources`, …) |
| `TaskConfig` | **EXISTS** | `verifiers.v1.configs.task`; fields `judges`, `stops`, `metrics`, `rewards` |
| `TasksetConfig` | **EXISTS** | `verifiers.v1.configs.taskset`; fields `task`, `system_prompt`, `id` |
| `Task` | **EXISTS** | `Task(data: DataT, config: ConfigT | None = None)`, generic `Task[DataT, StateT, ConfigT]` |
| `Task.rescore(trace)` | **EXISTS** | `async rescore(self, trace: Trace) -> None` — returns **None**, mutates `trace` in place. See §3.4 |
| `Task.deployment_spec()` | **EXISTS** | `deployment_spec(self) -> ComposeSpec | ServicesSpec | None` (sync) |
| `ServicesSpec` | **EXISTS** | `verifiers.v1.runtimes.deployment`; `ServicesSpec(services: dict[str, PrimeConfig])` — **values must be `PrimeConfig`**, so this path implies the Prime runtime |
| `ComposeSpec` | **EXISTS** | `ComposeSpec(directory, file='environment/docker-compose.yaml', workspace='main', image_override=False, build_dockerfile=False)` |
| `NetworkPolicyConfig` | **EXISTS** | `verifiers.v1.configs.runtime`; `NetworkPolicyConfig(allow: list[str] = [], block: list[str] = [])`; helpers `permits`, `network_restricted`, `with_task_network_policy` |
| `@vf.reward` | **EXISTS** | `reward(func=None, weight: float = 1.0, priority: int = 0)`; bare `@vf.reward` and `@vf.reward(weight=...)` both valid |
| `@vf.metric` | **EXISTS** | `metric(func=None, priority: int = 0)` |
| `@vf.stop` | EXISTS (bonus) | `stop(func=None, priority=0, skip_scoring: bool | float = False)` |
| `@vf.intercept` | **EXISTS** | `intercept(func=None, priority: int = 0)` — this is the real anti-hack hook. See §3.5 |
| `@vf.tool` | EXISTS | `tool(func=None, name: str | None = None)` |
| `vf.Trace` | **EXISTS** | 27 fields; `nodes: list[MessageNode]`, `calls: list[ModelCall]`, `rewards: dict[str, Reward | None]`, `metrics`, `info`, `state`, `ok`, `errors`, `timing` |
| `ModelCall` | **EXISTS, but is not a node type** | `verifiers.v1.trace`; one record per provider exchange, in `Trace.calls`. Message-graph nodes are `MessageNode`. See §9.5 |
| `vf.Runtime` | **EXISTS** | `verifiers.v1.runtimes.runtime` |
| `runtime.run` | **EXISTS** | `async run(self, argv: list[str], env: dict[str,str], *, program=None) -> ProgramResult` — **`env` is a required positional arg** |
| Interception server | **EXISTS, not at `vf.` level** | `from verifiers.v1.interception import InterceptionServer`. `verifiers.v1.__all__` exports only `InterceptRecord`. See §3.5 |
| `TrainClient` | **EXISTS, in `verifiers`** | `verifiers.v1.clients.train.TrainClient`; import via `from verifiers.v1.clients import TrainClient` (not at `vf.` level). See §9.8 |

Other useful confirmations: `ARTIFACTS_DIR`, `Artifact`, `collect`, `restore`,
`capture_patch`, `resolve_head`, `grade_submission`, `run_submission`,
`parse_judge_choice`, `read_answer_file_or_last_reply`, `Judge`, `RubricJudge`,
`DecisionJudge`, `ReferenceJudge`, `Criterion`, `State`, `MessageNode`,
`Deployment`, `DeploymentConfig` all exist as named.

### 3.3 `vf.ARTIFACTS_DIR` is `/logs/artifacts`, not `/workspace/artifacts`

```console
$ python -c "import verifiers.v1 as vf; print(repr(vf.ARTIFACTS_DIR))"
'/logs/artifacts'
$ grep -rn 'ARTIFACTS_DIR' verifiers/v1/utils/artifacts.py
29:ARTIFACTS_DIR = "/logs/artifacts"
$ grep -rn '/workspace/artifacts' .          # whole repo, excluding .git/.venv
(ZERO HITS)
```

This directly contradicts invariant 5. See §9.2 — this is the second most
consequential correction, and it lands squarely on Agent 3.

`Artifact(*, source: str, destination: str | None = None, exclude: list[str] = [], required: bool = True)`.
`TaskData.artifact_max_bytes` defaults to `33554432` (32 MiB).

### 3.4 `Task.rescore` — verified end to end (Gates 2A and 5)

Preconditions, from `verifiers/v1/task.py:237-245`:

```python
async def rescore(self, trace: Trace) -> None:
    """Score a finished trace again, offline: clear its rewards, metrics, judge
    calls and drop, then run this task's signals that need only the trace."""
    if trace.has_error:
        raise ValueError("the rollout errored: its transcript is incomplete")
```

and `Trace.has_error` is `return not self.ok` (`trace.py:813`). So **the
Neatlogs→`vf.Trace` adapter must set `trace.ok = True`** or `rescore` raises.
`TraceTask` also requires `type` and `data`:
`TraceTask(*, type: str, data: DataT, key: str | None = None, hash: str | None = None)`.

Live round-trip on the hand-built taskset ([`rescore_probe.txt`](preflight_outputs/rescore_probe.txt)):

```
--- GOLD: assistant reply='2' ---
  rescore() returned: None
  trace.rewards: {'exact_match': (1.0, 1.0)}
  trace.metrics: {'replied': 1.0}
  trace.reward  = 1.0

--- FAIL: assistant reply='totally wrong' ---
  trace.rewards: {'exact_match': (0.0, 1.0)}
  trace.reward  = 0.0

3x rescore determinism (Gate 5): [1.0, 1.0, 1.0] | variance 0 = True
```

**The library enforces Gate 2A's layer separation for you.** `rescore` calls
`self.score(trace)` with `runtime=None, deployment=None`, and `Task.score`
filters out any reward/metric/judge whose signature declares a **required**
`runtime` or `deployment` parameter (`task.py:275-300`,
`requires_unavailable_resource`). Consequence for Agent 3: declare Layer 2
rewards as `async def ...(self, trace, runtime)` with **no default** on
`runtime`, and they are automatically skipped during offline rescore while
Layer 1/Layer 3 still run. `trace.reward` is the **sum of `score * weight`**.

### 3.5 Interception: the real anti-hack hook is `@vf.intercept`

`InterceptionServer` is internal plumbing (`verifiers/v1/interception/server.py`,
aiohttp, intercepts the model endpoint). The user-facing surface is the
`@vf.intercept` decorator on a `Task` or `Harness`, which inspects a typed
boundary (`vf.Request`, `vf.Response`, or `vf.Trace`) and returns a replacement,
or `None` to leave it unchanged. A real, working example ships at
`environments/interception/interception/taskset.py`:

```python
@vf.intercept(priority=10)
def deterministic_guard(self, response: vf.Response) -> vf.Response | None:
    if "DETERMINISTIC_BLOCK" in (response.message.content or ""):
        return response.model_copy(
            update={"message": vf.AssistantMessage(content="Blocked")}
        )
```

Rewrites are recorded on the trace as `trace.response_rewrites` /
`trace.request_rewrites` (`list[InterceptRecord]`, each with `.handler` =
the function name), which is exactly the audit trail Subsystem D wants.
`@vf.stop` is the sibling for hard-stopping a rollout.

### 3.6 Built-in environments and harnesses

The spec's three environments all ship, but **not** in the `environments/`
directory (those are example *tasksets*). They live in `verifiers/v1/envs/` and
are selected with `--env.id`:

| Env id | Class | Module |
| :-- | :-- | :-- |
| `user-sim` | `UserSimEnv` | `verifiers.v1.envs.user_sim` |
| `best-of-n-judge` | `BestOfNJudgeEnv` | `verifiers.v1.envs.best_of_n_judge` |
| `agentic-judge` | `AgenticJudgeEnv` | `verifiers.v1.envs.agentic_judge` |
| `best-of-n` | `BestOfNEnv` | `verifiers.v1.envs.best_of_n` (bonus) |
| `single-agent` | `SingleAgentEnv` | default when none is named |

Real config fields (`model_fields`, full dump in
[`api_methods.txt`](preflight_outputs/api_methods.txt) region):

- `UserSimEnvConfig`: `assistant: AgentConfig`, `user: AgentConfig` (defaults to
  the `null` harness, `max_turns=8`), `persona: str` (a long default template
  with `{scenario}` and `{done}` placeholders), `done_marker: str = '###DONE###'`.
- `BestOfNEnvConfig`: `agent: AgentConfig`, `n: int = 4`, `threshold: float = 1.0`.
- `BestOfNJudgeEnvConfig`: the above plus `judge: AgentConfig`, `judges: int = 1`,
  `task: RankTaskConfig(prompt, hint)`, `score: ScoreConfig(task_weight=0.0, judge_weight=1.0)`.
- `AgenticJudgeEnvConfig`: `solver: AgentConfig`, `judge: AgentConfig`,
  `task: JudgeTaskConfig(prompt, hint, rubric, include_hidden_reasoning=False)`,
  `score: ScoreConfig(task_weight=0.0, judge_weight=1.0)`.

Two load-bearing details for Variant B4 (§9.6 and §10.4):

1. `best-of-n-judge` **requires a container judge runtime whose harness can
   execute code** — it raises otherwise (`env.py:242,247`).
2. Its judge receives "a fresh container holding every attempt's trace **and
   collected artifacts** under shuffled labels" (`docs/env.md:9`). Anything in
   `TaskData.artifacts` is therefore visible to the B4 judge.
3. `ScoreConfig` defaults to `task_weight=0.0` — by default the judge's rank
   score is the **entire** reward and the task's own Layer 1 rewards contribute
   nothing. B4 must set `task_weight` explicitly.

16 built-in harness ids (`builtin_harness_ids()`):
`antigravity, bash, browser-use, claude-code, codex, deepseek, hermes-agent,
kimi-code, mini-swe-agent, null, openclaw, opencode, pi, prime-agent, rlm, stirrup`.
This confirms Workload 2's premise: `claude-code`, `codex`, and `opencode` are
first-class harnesses. The `null` harness is the right base for the Gate 3 dummy
adversaries. Note the `default` harness was **renamed to `bash`** (the loader
raises a dedicated error for `--env.agent.harness.id default`).

---

## 4. The working minimal taskset template

This is not copied from the docs — I wrote it from scratch, installed it, and
ran `vf-validate` against it. Files are verbatim in
[`preflight_outputs/minimal_taskset_template/`](preflight_outputs/minimal_taskset_template/).

### 4.1 Layout

Two files plus a `pyproject.toml`, **flat** (not `src/`):

```text
nl2vf-preflight-demo/
├── pyproject.toml
└── nl2vf_preflight_demo/
    ├── __init__.py      # re-exports the Taskset class via __all__
    └── taskset.py       # TaskData / Task / TasksetConfig / Taskset
```

`docs/tasksets.md` shows a `src/<name>/` layout; every environment that actually
ships in the repo (`environments/reverse_text`, `alphabet_sort`, `gsm8k`) uses
the flat layout above. Both work — it is only hatchling packaging — but the flat
layout is what the repo itself is built and tested with, so emit that.

### 4.2 `pyproject.toml`

```toml
[project]
name = "nl2vf-preflight-demo"
version = "0.1.0"
description = "Pre-flight proof: minimal installable verifiers v1 taskset."
requires-python = ">=3.12"
dependencies = []

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["nl2vf_preflight_demo"]
```

### 4.3 `__init__.py` — the entrypoint convention

```python
from nl2vf_preflight_demo.taskset import PreflightDemoTaskset

__all__ = ["PreflightDemoTaskset"]
```

### 4.4 `taskset.py`

```python
import verifiers.v1 as vf


class PreflightDemoData(vf.TaskData):
    answer: str


class PreflightDemoTask(vf.Task[PreflightDemoData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.metric
    async def replied(self, trace: vf.Trace) -> float:
        return float(bool(trace.last_reply))

    @vf.reward(weight=1.0)
    async def exact_match(self, trace: vf.Trace) -> float:
        return float((trace.last_reply or "").strip() == self.data.answer)


class PreflightDemoConfig(vf.TasksetConfig):
    num_tasks: int = 3


class PreflightDemoTaskset(vf.Taskset[PreflightDemoTask, PreflightDemoConfig]):
    def load(self) -> list[PreflightDemoTask]:
        return [
            PreflightDemoTask(
                PreflightDemoData(
                    id=f"preflight-{i}",
                    name=f"add-{i}",
                    prompt=f"What is {i} + {i}? Reply with the number only.",
                    answer=str(2 * i),
                ),
                self.config.task,
            )
            for i in range(self.config.num_tasks)
        ]
```

### 4.5 Taskset-id → class resolution (exact rules)

From `verifiers/v1/utils/loaders.py:84-141`. The compiler agent must honour all
of these:

1. The id is normalized: `name = plugin_id.rsplit("/", 1)[-1].split("@", 1)[0]`,
   then `module = name.replace("-", "_").lower()`. So Hub ids of the form
   `owner/name@version` import the module `name`. `nl2vf-preflight-demo` →
   `nl2vf_preflight_demo`.
2. Resolution tries `verifiers.v1.tasksets.<module>` first, then the bare
   top-level `<module>`.
3. The module **must define `__all__`**, or you get
   *"taskset module 'X' defines no `__all__`"*.
4. `__all__` must export **exactly one** `Taskset` subclass. Zero → `TypeError`;
   two or more → `ValueError` ("export exactly one").
5. `TasksetConfig.id` carries the id; `load_taskset(config)` is
   `taskset_class(config.id)(config)`.
6. A package may *also* export one `Harness` and/or one `Env` subclass via the
   same `__all__`; `default_harness_id()` and `environment_class()` pick them up
   automatically, falling back to `bash` and `SingleAgentEnv`.

### 4.6 `vf-validate` passing, for real

```console
$ uv pip install -e /tmp/pf_taskset/nl2vf-preflight-demo
+ nl2vf-preflight-demo==0.1.0

$ uv run vf-validate nl2vf-preflight-demo -n 3 --only-setup --runtime.type subprocess
INFO validating 3/3 task(s) from nl2vf-preflight-demo on the subprocess runtime (setup)
INFO idx=0 valid=True reason=valid (10ms)
INFO idx=1 valid=True reason=valid (0ms)
INFO idx=2 valid=True reason=valid (10ms)
{ "mode": "setup", "outcomes": { "valid": 3, "invalid": 0, "error": 0, ... },
  "total": 3, "valid_rate": 1.0 }

$ uv run vf-validate nl2vf-preflight-demo -n 3 --only-noop --runtime.type subprocess
INFO validating 3/3 task(s) from nl2vf-preflight-demo on the subprocess runtime (noop)
{ "mode": "noop", "outcomes": { "valid": 3, ... }, "valid_rate": 1.0 }
```

Both exit 0. Full output: [`validate_only_setup.txt`](preflight_outputs/validate_only_setup.txt),
[`validate_only_noop.txt`](preflight_outputs/validate_only_noop.txt).
Runs are written to `<output-dir>/<taskset-id>--validate--<hash>/` with
`configs/resolved/validate.json`, which `--resume` reads back.

---

## 5. `prime-rl` and the Environment Hub (spec §5.5)

| Claim | Status |
| :-- | :-- |
| `prime-rl` has an eval entrypoint | **EXISTS** — `uv run eval <taskset-id> -n 32 -r 4 -c 8`, or `uv run eval @ file.toml`. `docs/eval.md` |
| `prime-rl`'s `TrainClient` | **MISATTRIBUTED** — `TrainClient` is a **`verifiers`** class (`verifiers/v1/clients/train.py:382`). `prime-rl` only *imports* `TrainClientConfig` from verifiers and picks `TrainClientConfig` vs `EvalClientConfig` based on whether a renderer is configured (`src/prime_rl/orchestrator/clients.py:428-432`) |
| A taskset-level "`TrainClient` contract" to validate against | **DOES NOT EXIST** as a discrete artifact. The real contract is: the taskset loads via `env.taskset.id`, and the client type is chosen by prime-rl. See §9.8 |
| `rl.toml` | **EXISTS** and is a real format — 10 recipes under `recipes/*/rl.toml`, plus `dev/examples/reverse-text/rl.toml`. `uv run rl @ rl.toml` |
| Environment Hub packaging requirements | **UNVERIFIED** — zero documentation in either repo. `verifiers/docs/overview.md` and `README.md` only link to the web dashboard (`app.primeintellect.ai/dashboard/environments`). `prime-rl` has no Hub references at all. The `prime` CLI (which presumably uploads) is not installed and is not a dependency of either repo |

Verified `rl.toml` shape, from `prime-rl/dev/examples/reverse-text/rl.toml` —
this is a real, working template for `nl2vf export-rl`:

```toml
mode = "rl"
max_steps = 20
seq_len = 2048

[model]
name = "PrimeIntellect/Qwen3-0.6B-Reverse-Text-SFT"

[orchestrator]
batch_size = 128

[orchestrator.train]
group_size = 16

[[orchestrator.train.source]]
name = "reverse-text"
env.taskset.id = "reverse-text"
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"

[orchestrator.eval]
interval = 5

[[orchestrator.eval.source]]
name = "reverse-text-eval"
select.limit = 256
env.taskset.id = "reverse-text"
env.agent.harness.id = "null"
env.agent.runtime.type = "subprocess"

[trainer.optim]
lr = 3e-6

[ckpt]
[inference]

[orchestrator.renderer]
name = "prime-qwen3"
```

---

## 6. Neatlogs — Python SDK

Package name is `neatlogs`; installed version **1.4.32**. Full signature dump:
[`neatlogs_sdk_signatures.txt`](preflight_outputs/neatlogs_sdk_signatures.txt).

| Spec symbol | Status | Real signature |
| :-- | :-- | :-- |
| `neatlogs.init` | **EXISTS** | `init(api_key=None, endpoint=None, workflow_name=None, user_id=None, tags=None, instrumentations=None, sample_rate=1.0, batch_size=100, flush_interval=5.0, debug=False, disable_export=False, capture_logs=False, log_level='INFO', mask=None, pii_enabled=None, pii_entities=None, pii_span_types=None, tracer_provider=None, isolate=None, register_shutdown_handlers=True, uploads_enabled=None, environment=None, release=None) -> None` |
| `capture_logs` | **EXISTS, as an `init` kwarg** | `capture_logs: bool = False` — not a top-level symbol. Spec's phrasing "Set `capture_logs=True`" is correct in effect |
| `neatlogs.wrap` | **EXISTS** | `wrap(client, **workflow_attributes)`. Supports OpenAI/Azure/Anthropic/`google.genai`/bedrock/CrewAI/Pydantic AI/DSPy/Agno/Google ADK/Strands/Hermes/OpenRouter |
| `neatlogs.span` | **EXISTS** | `span(kind: str, name=None, *, description, version, tags, capture_input, capture_output, input_mapper, output_mapper, capture_stdout=False, mask, role, goal, tool_name, parameters, replay=False, session_id, end_user_id, end_user_metadata, prompt_version, checkpoint_id)` |
| `neatlogs.log` | **EXISTS** | `log(msg_template: str, /, level: str = 'info', **data) -> None`. Levels: `info, debug, warning, error, stdout` |
| `neatlogs.flush` | **EXISTS** | `flush(timeout_millis: int = 30000) -> bool` |
| `neatlogs.shutdown` | **EXISTS** | `shutdown(timeout_millis=30000, termination_reason='shutdown') -> bool` |
| `neatlogs.trace` | EXISTS (context manager) | for prompt-template tracking and multi-turn sessions; docstring says it is **not** needed for basic tracing |
| `neatlogs.identify` | EXISTS (bonus) | `identify(session_id=None, end_user_id=None, end_user_metadata=None)` — per-request session/end-user identity |
| `neatlogs.current_trace_id` | EXISTS (bonus) | returns the active trace id, or `None` outside a span |
| `neatlogs.get_delivery_diagnostics` | EXISTS (bonus) | **important** — see §6.3 |
| `neatlogs.checkpoint` | EXISTS (bonus) | `checkpoint(checkpoint_id, *, state=None, state_delta=None)` |

Default endpoint `https://ingest.neatlogs.com`; env vars `NEATLOGS_API_KEY`,
`NEATLOGS_ENDPOINT`. EU region is `https://eu.app.neatlogs.com`.

### 6.1 `span(kind=...)` accepts twelve values, and five are renamed on read

> **CORRECTED 2026-12-10.** An earlier revision of this section claimed seven kinds and
> that `GUARDRAIL` was invalid. That was wrong: it read the decorator's **docstring**,
> which documents seven, instead of the decorator's **validation set**, which accepts
> twelve. The Workload 1 agent's live measurement was right. Re-measured against the
> same `neatlogs` **1.4.32**, so this is a reading error on my part, not a version
> difference. Full captured evidence:
> [`neatlogs_span_kinds.txt`](preflight_outputs/neatlogs_span_kinds.txt).

The authoritative set is `valid_kinds` in `neatlogs/decorators/orchestration.py:311-323`,
which raises `ValueError: Invalid span kind: ...` for anything else:

```python
valid_kinds = {
    "WORKFLOW", "AGENT", "CHAIN", "TOOL", "RETRIEVER", "RERANKER",
    "VECTOR_STORE", "EMBEDDING", "GUARDRAIL", "EVALUATOR", "MEMORY", "MCP_TOOL",
}
```

Measured by constructing a span of each candidate kind:

```
DECORATOR_ACCEPTED = ["WORKFLOW","AGENT","CHAIN","TOOL","RETRIEVER","RERANKER",
                      "VECTOR_STORE","EMBEDDING","GUARDRAIL","EVALUATOR","MEMORY","MCP_TOOL"]
ACCEPTED_COUNT = 12
DECORATOR_REJECTED = {
  "LLM":   "ValueError: Invalid span kind: LLM. Must be one of {...}",
  "TASK":  "ValueError: Invalid span kind: TASK. ...",
  "LOG":   "ValueError: Invalid span kind: LOG. ...",
  "NOT_A_REAL_KIND": "ValueError: Invalid span kind: NOT_A_REAL_KIND. ..."
}
```

**`LLM` really is rejected** — the one part of the old claim that held. `kind="LLM"`
raises; LLM spans come from auto-instrumentation, never from `@neatlogs.span`.

Note a third, wider set exists: `SEMANTIC_SPAN_KINDS` in `neatlogs/core/span_kind.py`
holds **15** names (the 12 plus `LLM`, `TASK`, `LOG`) and is used for normalization and
filtering of spans from *any* source. It is not what `@neatlogs.span` accepts. Three
sets, three purposes — the decorator's 12 is the one a workload author needs.

#### All twelve survive the ingest → MCP round trip; five are renamed

Accepting a kind locally is not the same as it surviving. Measured by sending one span
of each accepted kind and reading the trace back with `get_trace_context`:

```
span_count: 12   returned_span_count: 12   span_tree_complete: True   payload_complete: True
```

Nothing is dropped and nothing is silently discarded — but the **server renames five of
the twelve** on this read path:

| sent `kind=` | `get_trace_context` `type` | `search_traces` `span_type` |
| :-- | :-- | :-- |
| `WORKFLOW` | `workflow` | `WORKFLOW` |
| `AGENT` | **`agent_action`** | `AGENT` |
| `CHAIN` | `chain` | `CHAIN` |
| `TOOL` | **`tool_call`** | `TOOL` |
| `RETRIEVER` | `retriever` | `RETRIEVER` |
| `RERANKER` | **`re_ranker`** | `RERANKER` |
| `VECTOR_STORE` | **`vector`** | `VECTOR_STORE` |
| `EMBEDDING` | `embedding` | `EMBEDDING` |
| `GUARDRAIL` | `guardrail` | `GUARDRAIL` |
| `EVALUATOR` | `evaluator` | `EVALUATOR` |
| `MEMORY` | `memory` | `MEMORY` |
| `MCP_TOOL` | **`mcp`** | `MCP_TOOL` |
| *(from `neatlogs.log()`, not a valid `kind=`)* | `log` | `LOG` |

**`GUARDRAIL` is valid and round-trips unchanged** (`type="guardrail"`), so Subsystem B's
`ForensicTrace` may use it.

The rename is **server-side and cannot be derived from the SDK**: `decorators/_base.py:168`
sends `span.set_attribute("neatlogs.span.kind", openinference_kind.lower())` — i.e.
`agent`, `vector_store`, `mcp_tool` — and the strings `agent_action`, `re_ranker`,
`vector`, `mcp` appear nowhere in the SDK as span-kind values. The table above is
measured, and is the only way to obtain it.

> **This table is now machine-readable.** It was promoted into `nl2vf.contracts` by PR
> #10 as `SPAN_KIND_ROWS`, `READ_PATH_SPELLING`, `SEARCH_PATH_SPELLING`,
> `DECORATOR_ACCEPTED_KINDS`, `RECEIVABLE_KINDS` and `resolve_span_kind()`. **Import from
> there rather than re-typing this table** — the prose here is the evidence, the contracts
> are the source of truth, and `tests/test_span_kind_table_matches_measurement.py`
> restates the measured values as literals and asserts them against the contracts so the
> two cannot drift.
>
> One boundary worth keeping explicit: of the 15 read-path spellings in the contracts, 13
> are probe-confirmed (the 12 accepted kinds plus `log`). `llm` and `task` are **inferred,
> not measured** — neither can be authored through `@neatlogs.span`, so they only arrive
> via auto-instrumentation and were never observed in this round-trip. They are almost
> certainly right; they are simply not evidence yet.

> **For the extractor's normalizer (Agent 2).** The two MCP read paths disagree on
> **both casing and naming for the same span**, confirmed against one trace:
> `get_trace_context` returns lowercase, renamed types; `search_traces` returns the
> uppercase, un-renamed kind. So normalization is a **lookup table in both directions**,
> not `.upper()` / `.lower()`. A normalizer that only case-folds will mis-bucket
> `agent_action`, `tool_call`, `re_ranker`, `vector` and `mcp` — and `tool_call` vs
> `TOOL` is exactly the bucket Layer 1 Detection parity and Gate 2A depend on.

### 6.2 Invariant 4's "logs outside a span are silently dropped" — CONFIRMED

Executed probe: one `neatlogs.log("OUTSIDE_SPAN marker", ...)` before any span,
one `neatlogs.log("INSIDE_SPAN marker", ...)` inside a `WORKFLOW` span.

```
TRACE_ID outside span: None
TRACE_ID inside span: 215a984f8af738b8e289419c081ca2f2
DIAG: {"log_queue_drops": 0, "log_export_failures": 0, ...}
```

Reading the trace back over MCP returned **exactly 3 spans** — the `workflow`
root, the `tool_call`, and the `INSIDE_SPAN marker` log — with **no
`OUTSIDE_SPAN marker` span**, and no literal `OUTSIDE_SPAN` anywhere in a
search over the project. The drop is silent: `log_queue_drops` stayed `0`.
**Invariant 4 is correct, and the failure mode is invisible.**

### 6.3 `flush()` returns `True` even when delivery failed — a real trap

With a credential the ingest endpoint rejects:

```
https://ingest.neatlogs.com:443 "POST /v1/traces HTTP/1.1" 401 19
ERROR Failed to export spans batch code: 401, reason: Unauthorized
FLUSH  = True
DELIVERY_DIAGNOSTICS = { "span_export_failures": 3, "log_export_failures": 2, ... }
```

`flush()` returning `True` only means the flush completed within the timeout,
**not** that spans were accepted. Agent 1 must assert on
`neatlogs.get_delivery_diagnostics()["span_export_failures"] == 0` instead of
trusting `flush()`. This is an addition to invariant 4, not a contradiction of it.

### 6.4 Decorator ordering (invariant 4) — PARTIALLY VERIFIED

I verified that stacking `@neatlogs.span(kind="TOOL")` **outermost** over a
`functools.wraps`-preserving decorator still produced a correct `tool_call` span.
That is a weak test: real framework decorators (`@function_tool`, `@tool`) often
replace the function with a tool *object*, which would hide the span entirely. I
could not verify against the real `openai-agents` / LangChain decorators without
installing those frameworks and exercising them. The spec's guidance (put
`@neatlogs.span` closest to `def`) is sound defensive advice and costs nothing —
**keep it**, but it is **UNVERIFIED** against the specific framework decorators.

---

## 7. Neatlogs — MCP server

**Endpoint:** `https://ingest.neatlogs.com/mcp`, transport streamable HTTP,
auth `Authorization: Bearer <NEATLOGS_PROJECT_AUTH_KEY>`.

`npx @neatlogs/wizard@latest mcp` is an **installer**, not a server — its own
help says *"Install Neatlogs MCP server only"*. Run with
`--ci --install-dir <dir> --api-key <key>`, it writes `.mcp.json` and
`.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "neatlogs": {
      "type": "http",
      "url": "https://ingest.neatlogs.com/mcp",
      "headers": { "Authorization": "Bearer <PROJECT_AUTH_KEY_REDACTED>" }
    }
  }
}
```

So the spec's wiring instruction works, but `nl2vf` should just talk to the HTTP
endpoint directly — there is no stdio subprocess to manage. See §9.10.

`initialize` returns `serverInfo {"name":"neatlogs","version":"1.0.0"}`,
protocol `2025-06-18`, and a long `instructions` block describing canonical
workflows (debug a failing run; work on open fixes; author a detection; check
project health).

### 7.1 Tool inventory — all 7 spec-expected tools exist

`tools/list` returned **26 tools** ([`mcp_tools_list.json`](preflight_outputs/mcp_tools_list.json)).

| Spec-expected tool | Status | Required params | Notable optional params |
| :-- | :-- | :-- | :-- |
| `triage_list` | **EXISTS** | *(none)* | `status`, `severity`, `category`, `triage_label` |
| `triage_get` | **EXISTS** | `triage_id` | — |
| `triage_get_investigation` | **EXISTS** | **`thread_id`** (not `triage_id`) | — |
| `triage_list_steps` | **EXISTS** | `triage_id` | — |
| `list_detections` | **EXISTS** | *(none)* | `group_id` |
| `search_traces` | **EXISTS** | **`query`** | `mode`, `limit`, `offset`, `ranking_id`, `preview_chars`, `workflow_name`, `date_from`, `date_to`, `model`, `framework`, `detection_name`, `min_tokens`, `min_duration`, `min_errored_spans`, `min_cost_usd` |
| `get_trace_context` | **EXISTS** | *(none)* | `trace_id`, `include_evaluations`, `created_after`, `verification_marker`, `candidate_offset`, `limit`, `offset` |

The other 19: `ping`, `whoami`, `log_trace`, `get_detection_trend`,
`list_detection_groups`, `create_detection_group`, `preview_detection`,
`create_detection`, `get_trace_evaluations`, `get_project_analytics`,
`get_detection_capabilities`, `get_detection_status`, `triage_list_versions`,
`triage_get_version`, `triage_accept`, `triage_dismiss`, `triage_update_status`,
`triage_update`, `triage_restore_version`.

Useful extras the spec doesn't mention: `get_trace_evaluations` (Gate 5 judge
calibration against Neatlogs ground truth), `get_project_analytics`,
`preview_detection` (regex/conditional only — classifier and pii do not support
preview), `triage_list_versions`/`get_version` (incident brief revisions for
Variant B1).

### 7.2 Live read-only responses

`whoami` (this is how the project context was resolved):

```json
{"project_id":"4df87b45-4746-48ac-9663-a1c05ed7bcdd",
 "project_name":"Vaibhaav's project",
 "org_id":"<ORG_ID_REDACTED>",
 "project_repo":"","is_archived":false,"tier":"free"}
```

`list_detection_groups` → `{"total":3,"groups":[{"Positive"},{"Negative"},{"Neutral"}]}`
(ids elided here; full output in the capture).

`list_detections` → `{"total":15, ...}`. Every one of the 15 is
`"type":"code"`, `"group_name":"Negative"|...`, `"is_active":true`,
`"threshold":0.5`, `"run_on":{"frequency":"trace"}`, and their descriptions read
*"…and Jev evaluates that …"* — i.e. they are **LLM-evaluated code detections**,
not deterministic regex. See §9.11.

`triage_list` → **`{"total":0,"triage_cards":[]}`** — the project currently has
**no Incidents**. See §10.3.

`get_trace_context` on a trace I sent (full round-trip proof):

```json
{"trace_context_contract_version":2,
 "trace_id":"7c6827e5e4cff803401f0330187f1045",
 "name":"nl2vf_preflight_root","workflow":"nl2vf_preflight_sdk_probe",
 "status":"success","finalization_status":"finalized","latency_ms":4,
 "span_count":5,"root_span_count":1,"span_payload_complete":true,
 "span_tree_complete":true,"verification_ready":true,"llm_calls":0,
 "tool_calls":1,"retrieval_calls":1,"has_error":false,"error_count":0,
 "detections":[],
 "spans":[
   {"span_id":"e34ec02cd24e4f86","name":"looked up {order_id}","type":"log",
    "parent_span_id":"aecb0d3de8a91203","input_value":"looked up ORD-PREFLIGHT-1"},
   {"span_id":"aecb0d3de8a91203","name":"preflight_lookup","type":"tool_call",
    "parent_span_id":"d0350a1c147d37ed",
    "input_value":"{\"order_id\":\"ORD-PREFLIGHT-1\"}",
    "output_value":"{\"order_id\":\"ORD-PREFLIGHT-1\",\"status\":\"shipped\"}"},
   ...]}
```

Two notes for Agent 2's normalizer:

- `get_trace_context` returns span `type` in **lower snake case**
  (`workflow`, `tool_call`, `retriever`, `log`), while `search_traces` returns
  `span_type` in **upper case** (`TOOL`, `LOG`). Normalizing is **not** a case fold:
  five kinds are also *renamed* on the `get_trace_context` path. §6.1 has the full
  measured table in both directions — use it rather than inferring the mapping.
- `get_trace_context` is paginated (`limit`, `offset`, `next_offset`) and exposes
  `span_payload_complete` / `span_tree_complete` / `verification_ready` flags —
  check them before compiling, or you will compile a truncated span tree.
- `search_traces` default `mode` is `keyword` and is **fuzzy/tokenized**: a query
  for `OUTSIDE_SPAN marker` returned 10 unrelated traces whose matched span name
  was `Read`. Do not treat a non-zero `total` as an exact-match hit; verify the
  literal string in the returned payload.

---

## 8. Neatlogs — CLI and Public API

### 8.1 Two npm packages both claim the `neatlogs` binary — install the right one

This cost me a false conclusion, so it is worth flagging loudly:

| Package | Version | Declared bin | What it actually is |
| :-- | :-- | :-- | :-- |
| **`neatlogs-cli`** | 0.2.3 | `neatlogs` | **The real Public API CLI** — 434 commands |
| `neatlogs` | 1.1.31 | `neatlogs` | The JS SDK; its CLI exposes only `neatlogs doctor (--local \| --probe) [--json]` |

Installing both leaves `node_modules/.bin/neatlogs` pointing at the JS SDK's
doctor-only CLI, which silently answers *every* subcommand with the doctor
usage string. **Install `neatlogs-cli` and verify with
`neatlogs --version` → `0.2.3`**, or invoke
`node node_modules/neatlogs-cli/dist/bin.js` directly.

### 8.2 CLI command inventory — every spec-claimed command exists

`neatlogs --help` captured at [`neatlogs_cli--help.txt`](preflight_outputs/neatlogs_cli--help.txt);
the full 434-command list at [`neatlogs_cli_commands.txt`](preflight_outputs/neatlogs_cli_commands.txt)
(extracted from the package's shipped `docs/command-reference.md`).

| Spec-claimed command | Status | Real form |
| :-- | :-- | :-- |
| `neatlogs whoami` | **EXISTS** | `neatlogs whoami` — "show the authenticated actor and resolved authorization context" |
| `neatlogs local connect` | **EXISTS** | `neatlogs local connect` — "keep a project-scoped CLI connection active until interrupted" |
| `neatlogs datasets from-traces` | **EXISTS** | `neatlogs datasets from-traces --body-stdin [--idempotency-key <uuid>] [--standalone]`; body JSON is `{name, traceIds|spanIds, description?}` |
| `neatlogs experiments` | **EXISTS (7 subcommands)** | `checks <run-id>`, `create`, `get <experiment-id>`, `list`, `record`, `round`, `status` |
| `neatlogs evals run` | **EXISTS** | `neatlogs evals run [options] <file>` |

Top-level command groups (41): `account alerts analytics api api-keys auth
billing classifiers coding-tools comments completion credential-migrations
credentials datasets detections evals evaluators experiments feedback filters
groups guest guest-links imports incidents ingest-credentials integrations local
mcp notifications orgs profile projects prompts runs schema service-accounts
sessions sharing skills traces usage version webhooks whoami`.

**Offline bonus:** `neatlogs schema list|search|show` require **no credentials**
and emit the embedded OpenAPI contract. This is how I enumerated 418 Public API
operations without a valid token — use it for contract-driven development.

### 8.3 `neatlogs evals run` — the task-file contract

This is where spec §6 goes wrong, so here is the exact contract from the
bundled runner source.

**JavaScript path** (`dist/bin.js`, inlined runner):

```js
const source = await import(pathToFileURL(process.env.NEATLOGS_EVAL_TASK).href);
if (typeof source.task !== 'function')
  throw Object.assign(new Error('Task file must export task(input, context)'),
                      {code: 'INVALID_TASK_FILE'});
const result = await runEval({...opts, task: source.task});
```

Supported JS extensions: `[".js", ".mjs", ".cjs"]`. Requires the **`neatlogs` JS
SDK** (`runEval`, `Dataset`). And it gates on
`sdk.LOCAL_ROUND_TRACKING_VERSION !== 1` → *"Update the Neatlogs SDK to a build
supporting local round tracking"*. I checked the published JS SDK:

```console
$ node -e "import('neatlogs/dist/index.mjs').then(m=>console.log(m.LOCAL_ROUND_TRACKING_VERSION))"
undefined
```

**So the JS path cannot do local experiment/round tracking with the current
published JS SDK v1.1.31** — `--experiment`/`--round` would raise
`SDK_ROUND_TRACKING_UNAVAILABLE`.

**Python path** — `.py` task files are **natively supported**:

```js
const python = path3.extname(file) === ".py";
if (python && options.traceEvidence) invalidArguments();
// runner: [runtime.env.NEATLOGS_PYTHON ?? "python3", taskPath]
var pythonRunner = "import json, sys\ntry:\n from neatlogs.evals.cli import main\n..."
```

and `neatlogs/evals/cli.py` in the installed Python SDK 1.4.32 confirms the
identical contract:

```python
spec = importlib.util.spec_from_file_location("neatlogs_eval_task", path)
...
task = getattr(module, "task", None)
if not callable(task):
    raise ValueError("Task file must export task(input, context)")
result = run_eval(dataset=dataset, task=task, **options)
```

The Python module exists and imports cleanly:

```console
$ python -c "from neatlogs.evals.cli import main; print(main)"
OK   neatlogs.evals.cli -> .../neatlogs/evals/cli.py
```

The only Python restriction is that `--trace-evidence` is rejected
(`if (python && options.traceEvidence) invalidArguments()`), which is why the
README calls it "upload instrumented **TypeScript** task traces". Crucially, the
Python runner does **not** check `LOCAL_ROUND_TRACKING_VERSION`, so the
round-tracking gate that blocks the JS path does not apply.

**Verified `run_eval` signature** (Python SDK):

```python
run_eval(*, dataset: 'Dataset | str', task: 'Callable', label: 'str',
         grading: 'dict', params=None, trials=1, baseline=None, gates=None,
         git=None, local=None, checks=None, project_id=None, token=None,
         base_url=None, wait_timeout=300, state_path=None, resume=False,
         max_error_rate=0, deadline_seconds=900, case_ids=None)
```

`task(input, context)` receives
`EvalContext(expected: Any, metadata: dict, trial: int, params: dict, metrics: dict)`.
It returns `EvalResult(run_id, comparison, gate, errors, exit_code, run_state)`;
`exit_code` is `0` pass, `1` failed gate, `4` incomplete.

**Required options.** `neatlogs evals run` requires `--dataset` and `--label`,
and refuses to load the task without **both** `--form-version-id` **and** at
least one `--evaluator-id`:

```js
if (!options.formVersionId || !options.evaluatorId.length) invalidArguments();
```

`_validate_grading` enforces `{"formVersionId", "evaluatorIds"}` exactly, with
1–20 evaluator UUIDs. Both must already exist in the Neatlogs project.

**Variants are `A` or `B` only:**

```js
var identitySchema = z7.object({
  experimentId: z7.string().uuid(), roundId: z7.string().uuid(),
  variant: z7.enum(["A", "B"]),
  attempt: z7.number().int().min(1).max(100)
});
```

**Gates are mostly unavailable.** From the package README:

> Numeric `cost_per_item` and `error_rate` gates are available. Quality gates
> (`new_failures`, `pass_rate(question)` and `delta(question)`) require saved
> question pass rules. **The current public API cannot configure those rules;**
> these gates return `UNCONFIGURED_PASS_RULE` rather than report a false pass.

### 8.4 Public API — endpoint inventory

418 operations, enumerated offline via `neatlogs schema list --json`
([`public_api_schema_list.json`](preflight_outputs/public_api_schema_list.json),
spec-relevant subset in
[`public_api_relevant_endpoints.txt`](preflight_outputs/public_api_relevant_endpoints.txt)).

**Traces (33 ops)** — reads exist and are rich:
`GET /traces`, `GET /traces/{traceId}`, `GET /traces/{traceId}/spans`,
`GET /traces/{traceId}/spans/{spanId}`, `GET /traces/{traceId}/spans/{spanId}/payload`,
`GET /traces/{traceId}/raw-spans`, `GET /traces/{traceId}/export`,
`GET /traces/{traceId}/evaluations`, `POST /search/traces`,
`POST /search/traces/semantic`.

**Detections (51 ops)** — including the draft/approve flow that invariant 6
depends on: `POST /detection-authoring` ("Prepare an OAuth user draft or execute
a reviewed service-account authoring action"),
`POST /detection-authoring/{draftId}/commit` ("**Approve the exact reviewed
actor-bound revision** and atomically create its Detection"),
`/retest`, `/revise`, and `PATCH /detections/{detectionId}/status`
("Set detection state"). Also `GET /detections/{detectionId}/hits`,
`/results`, `/history`, `/trends`, and `POST /detections/preview`.

**Triage / Incidents (2 ops)** — and this is important:
`POST /incidents/external` and `POST /incidents/reviews` are both **publish**
operations. **There is no Public API endpoint to read triage cards or
incidents.** Incident reads are MCP-only. See §9.12.

**Datasets (23 ops)** — the two limits in invariant 4 are confirmed verbatim
in the operation summaries:

- `POST /datasets/from-traces` — *"Capture **up to 500** explicit recorded
  traces or spans into a new dataset"*
- `POST /datasets` — *"Create a dataset from imported cases (**64 KiB** request limit)"*
- `POST /datasets/{datasetId}/versions` — *"Publish expected outcomes, supporting
  context, or case removals (**64 KiB** request limit)"*
- `POST /dataset-capture-jobs/{jobId}/complete` — *"Seal SDK trace evidence and
  queue capture (**64 KiB** request limit)"*
- `POST /datasets/{datasetId}/traces` — append to the latest pinned version
- `GET /datasets/{datasetId}/cases`, `GET /datasets/{datasetId}/cases/{caseId}`

The Python SDK enforces the 500 cap client-side too
(`neatlogs/datasets/_api.py:157-160`: *"cases must be a list of at most 500 case
objects"*). `POST /dataset-capture-jobs` notes a **one-hour recording deadline**,
and `GET /dataset-capture-jobs` lists only "the 50 most recent dataset captures".

**Experiments (7 ops)** — the real resource is `local-experiments`:
`GET|POST /local-experiments`, `GET /local-experiments/{experimentId}`,
`POST /local-experiments/{experimentId}/checkpoints`,
`POST /experiments/local-activity`, and
`PATCH /experiments/local-connection` ("Record an active local CLI session") —
which confirms that `neatlogs local connect` is genuinely required during
experiment rounds, exactly as the spec says.

### 8.5 Authentication — the hard blocker

Full matrix: [`neatlogs_auth_matrix.txt`](preflight_outputs/neatlogs_auth_matrix.txt).

The embedded OpenAPI `securitySchemes` (from `neatlogs schema show
get_api_v1_public_whoami`, captured at
[`schema_whoami.json`](preflight_outputs/schema_whoami.json)) define four
credential kinds:

| Scheme | Carrier | Prefix |
| :-- | :-- | :-- |
| `PublicApiKeyAuth` | `x-api-key` header | legacy project-bound public API key |
| `PublicApiLegacyBearerAuth` | `Authorization: Bearer` | same legacy key, legacy carrier |
| `ServiceAccountBearerAuth` | `Authorization: Bearer` + `x-project-id` | **`nlsa_`** |
| `OAuth2` | `Authorization: Bearer` + `x-project-id` | **`nloa_`** |

Measured results for the three supplied credentials:

| Credential | SDK ingest | MCP server | Public REST API |
| :-- | :-- | :-- | :-- |
| `NEATLOGS_ORG_API_KEY` (`85db737d-…`) | **401** | not applicable | **401** (all carriers) |
| `NEATLOGS_PROJECT_AUTH_KEY` (32 chars) | **200 — works** | **200 — works** | **401** (all carriers) |
| `NEATLOGS_INGEST_KEY` (`nlw_…`) | **401** | not tested (MCP expects the project key) | **401 / INVALID_CREDENTIAL** |

I tested 12 credential × carrier × `x-project-id` combinations against the
Public API, including the documented `x-api-key` scheme and the correct project
UUID once MCP `whoami` revealed it. **All 401.** The server's own remediation
hint is unambiguous:

> `"SDK project keys cannot authenticate the public API. … Run neatlogs --host
> <dashboard-origin> --profile <name> auth login --device, then keep …
> --credential-source profile on read commands; or set NEATLOGS_TOKEN to a
> service-account token and use --credential-source token."`

Two further findings worth recording:

1. **`NEATLOGS_ORG_API_KEY` is not an API key at all.** Its supplied value is
   byte-identical to the `org_id` that MCP `whoami` returns for this project —
   it is an organization **identifier**, not a credential, which is why it
   authenticates nothing on any surface. (Value redacted here; compare the
   `.env` entry against `whoami`'s `org_id` yourself to confirm.)
2. **The `nlw_` "ingest key" does not work for ingest.** Only
   `NEATLOGS_PROJECT_AUTH_KEY` is accepted by `neatlogs.init(api_key=...)`.
   The CLI rejects `nlw_…` outright as `INVALID_CREDENTIAL`, and the SDK's
   dataset client documents its `token` as *"a public API user/service-account
   credential, **never an ingestion key**"*.

### 8.6 OAuth scopes

The CLI bundle's embedded scope enum contains **10** resource scopes, not 6:

```
billing:read  context:read  detection:manage  detection:read
evaluation:read  evaluation:write  observability:read  observability:write
project:read  project:write
```

- Spec's `detection:manage` (invariant 6) — **CONFIRMED** as a real scope.
- Spec's "`offline_access` is login-only and will not appear in
  `data.credential.scopes`" — **CONFIRMED** by the README:
  *"`offline_access` allows refresh tokens; it is not an API permission shown by
  `whoami`."*
- Spec's "6 resource scopes" — **WRONG or at best under-specified**; the enum has
  10. I could not observe a live `whoami` response to see how many a default
  login actually reports, so the exact number for a given credential is
  **UNVERIFIED**.

Service-account carrier rules (README, "Configuration and output"):

> "A service-account token is sent only as `Authorization: Bearer` and the
> selected project only as `x-project-id`. A legacy key is sent only as
> `x-api-key`." … "Product reads and selected-project context commands require
> `--project <uuid>` or `NEATLOGS_PROJECT_ID` for OAuth/service-account
> credentials." … "`--host <origin>` overrides `NEATLOGS_HOST`. One of them is
> required for online commands; the CLI never guesses a deployment domain.
> Offline `schema` commands require neither."

---

## 9. SPEC CORRECTIONS

Ordered by how much rework they imply.

### 9.1 `vf-gepa` does not exist — Variant B2 has no implementation (§2, §5.F.2, §6)

The spec names `vf-gepa` in the day-0 checks, in Subsystem F Variant B2, and in
the §6 comparison matrix. There are **zero** occurrences of the string "gepa"
anywhere in `verifiers` at the pinned commit — no binary, no module, no doc, no
test. `[project.scripts]` declares only `vf-run`, `vf-validate`, `vf-debug`.

**Impact:** Variant B2 ("GEPA Prompt Evolution") as specified cannot be run.
**Recommendation for Agent 5:** either (a) take GEPA as an external dependency
(the upstream `gepa` package) and drive compiled tasksets through it via
`vf-run`, or (b) fold B2 into B3's evolutionary loop restricted to the
system-prompt surface, which is implementable today with `vf-run` +
`--taskset.system-prompt`. Do not emit `uv run vf-gepa` anywhere. Whichever path
is chosen, the §6 matrix row for B2 needs rewording.

### 9.2 `vf.ARTIFACTS_DIR` is `/logs/artifacts` — invariant 5 names the wrong path

Invariant 5 mandates *"explicit absolute paths under `/workspace/artifacts/...`"*.
The real constant is `/logs/artifacts`, and `/workspace/artifacts` appears
nowhere in the repo. `verifiers/v1/utils/git.py:136` says to *"Point it at
`vf.ARTIFACTS_DIR`"*, and `agentic_judge/env.py:104` references
`` `{vf.ARTIFACTS_DIR}/` `` as the convention.

**Impact:** every artifact path Agent 3 emits, and every `TaskData.artifacts`
declaration. **Recommendation:** never hardcode either literal — always build
paths from `vf.ARTIFACTS_DIR`. Reword invariant 5 to "standardize all artifact
output paths to explicit absolute paths under `vf.ARTIFACTS_DIR`".

### 9.3 `vf.Toolset` has no `colocated` option (§5.C Tier 2)

The spec says the task-specific MCP server is *"Exposed as a task-specific MCP
server via `vf.Toolset` (`colocated=True` or isolated runtime)"*. `ToolsetConfig`
has exactly four fields: `runtime`, `url`, `timeout`, `service`. `colocated` is
a `DeploymentConfig` value — `mode: Literal["colocated"] = "colocated"` — and
per `docs/runtimes.md:192` it means *"setting `agent.deployment.mode =
"colocated"` places the harness inside that same workspace. **Toolsets run in
their own runtimes or named task services.**"*

**Impact:** Agent 3's Tier 2 synthesizer. Choose a toolset runtime via
`ToolsetConfig.runtime` (`subprocess`/`docker`/`prime`) or bind it to a named
task service via `ToolsetConfig.service`. `colocated` is about the *harness*,
not the toolset.

### 9.4 `import verifiers as vf` yields an empty namespace (throughout)

Every `vf.X` in the spec is correct, but only under `import verifiers.v1 as vf`.
`import verifiers as vf` exposes one name (`PackageNotFoundError`) and
`__all__ == []`. Also note `TrainClient` and `InterceptionServer` are **not** in
`verifiers.v1.__all__` — import them from `verifiers.v1.clients` and
`verifiers.v1.interception` respectively.

### 9.5 `ModelCall` is not a `vf.Trace` node type (§5.D Layer 1)

The spec says *"Python assertions over the `vf.Trace` DAG (`ModelCall`, tool
arguments, error spans)"* and the task brief calls `ModelCall` a node type. The
message graph is `Trace.nodes: list[MessageNode]`; `ModelCall` records live in a
parallel list `Trace.calls`, one per provider exchange, carrying `model`,
`sampling`, `endpoint`, `finish_reason`, `usage`, `time`, `error`, `policy`,
`acp`. Layer 1 assertions should read `trace.nodes` (and
`trace.tool_messages` / `trace.assistant_messages` / `trace.transcript`) for
tool arguments, `trace.errors` for error records, and `trace.calls` for
per-call model metadata.

### 9.6 Invariant 3 is at risk by default in `best-of-n-judge` (§3.3, §5.F.4)

Invariant 3 forbids B4 from seeing Layer 2 withheld assertions. But
`best-of-n-judge` hands each judge *"a fresh container holding every attempt's
trace **and collected artifacts**"*, and `ScoreConfig` defaults to
`task_weight=0.0, judge_weight=1.0` — so by default the judge's opinion is the
whole reward and the Layer 1 signals count for nothing.

**Recommendation:** (a) never declare `private_tests.py` or expected-state
fixtures in `TaskData.artifacts` — stage them with `Task.stage_verifier`, which
exists precisely to *"Prepare trusted verifier-only inputs after artifacts are
restored"*; and (b) set `score.task_weight` explicitly so Layer 1 contributes.
Add this as an explicit sub-clause of invariant 3; it is a silent leak otherwise.

### 9.7 `vf-validate` / `vf-run` default to the Prime cloud runtime (§2, §5.E)

The day-0 checks and the gate table imply local execution. Every runtime default
is `PrimeConfig`, which hard-exits with *"not authenticated with prime"*. Pass
`--runtime.type subprocess` or `--runtime.type docker` for local work. Related:
`PrimeConfig`'s default network policy is `allow=['*']`, so Tier 4's
`NetworkPolicyConfig` must be set explicitly — isolation is **not** the default.
`ServicesSpec` additionally only accepts `PrimeConfig` values, so the
`ServicesSpec` branch of Tier 2 implies the Prime runtime; use `ComposeSpec` for
local Docker.

### 9.8 `TrainClient` belongs to `verifiers`, not `prime-rl` (§5.F.5)

Spec §5.5 says to *"Validate every compiled taskset against `prime-rl`'s
`TrainClient` / eval contract"*. `TrainClient` is defined in
`verifiers/v1/clients/train.py`; `prime-rl` merely imports `TrainClientConfig`
from verifiers and selects it over `EvalClientConfig` when a renderer is
configured. There is no separate taskset-validation contract to check against.
The actionable equivalent is: confirm the taskset loads under
`env.taskset.id` in a `prime-rl` `rl.toml` and that `uv run eval <taskset-id>`
runs it. A verified `rl.toml` template is in §5.

### 9.9 `LLM` is not a valid span kind; `GUARDRAIL` is (§5.B)

> **This correction was itself corrected on 2026-12-10.** The previous text said
> *"`LLM` and `GUARDRAIL` are not valid span kinds"* and listed seven accepted kinds.
> `GUARDRAIL` **is** valid, and there are **twelve**. See §6.1 for the measurement and
> the full table; this entry is the SPEC-facing summary. Anyone propagating §9.9 into
> `SPEC.md` §9 must carry the corrected form.

Subsystem B specifies a normalized `ForensicTrace` nesting of
`WORKFLOW -> AGENT -> LLM / TOOL / RETRIEVER / GUARDRAIL`. Of those four leaf kinds:

- `TOOL`, `RETRIEVER` and **`GUARDRAIL` are all valid** `@neatlogs.span(kind=...)`
  values, and all three round-trip through ingest and back out over MCP (§6.1).
- **`LLM` is the only invalid one** — `kind="LLM"` raises
  `ValueError: Invalid span kind: LLM`. LLM spans are produced by auto-instrumentation
  (surfacing in `get_trace_context` as `llm_calls` plus LLM-typed spans), not by a
  `kind` a workload can pass.

So the spec's nesting is *almost* right: only the `LLM` leaf cannot be authored
explicitly. The full accepted set is
`WORKFLOW, AGENT, CHAIN, TOOL, RETRIEVER, RERANKER, VECTOR_STORE, EMBEDDING, GUARDRAIL,
EVALUATOR, MEMORY, MCP_TOOL`.

Agent 2 should still normalize against the **observed server-side `type` values** rather
than the `kind` enum, because the two differ: five kinds are renamed on the
`get_trace_context` path (`AGENT`→`agent_action`, `TOOL`→`tool_call`,
`RERANKER`→`re_ranker`, `VECTOR_STORE`→`vector`, `MCP_TOOL`→`mcp`) while `search_traces`
returns the un-renamed uppercase kind. That is a lookup table in both directions, not a
case fold — see the table and the warning in §6.1.

### 9.10 `npx @neatlogs/wizard@latest mcp` installs config; it is not the server (§2)

The MCP server is a remote HTTP endpoint, `https://ingest.neatlogs.com/mcp`,
authenticated with `Authorization: Bearer <project key>`. The wizard's `mcp`
subcommand only writes `.mcp.json` / `.cursor/mcp.json`. `nl2vf extract` should
speak streamable-HTTP JSON-RPC to that URL directly — there is no subprocess to
spawn or manage. The spec's description ("legacy project-key MCP (`/mcp`), wired
via `npx @neatlogs/wizard@latest mcp`") is accurate as far as wiring goes, but
`nl2vf` should not depend on the wizard at runtime.

### 9.11 Layer 1's "$0 deterministic Detection parity" does not hold for this project's Detections (§5.D Layer 1)

Layer 1 is specified as translating *"Neatlogs regex/conditional Detection rules
into Python assertions"* at *"$0 cost"*. All 15 Detections currently in the
project are `"type":"code"` and their descriptions end *"…and Jev evaluates
that …"* — they are LLM-evaluated, not regex or conditional. `preview_detection`
confirms the split: per the MCP server's own instructions, *"preview-supported
types: regex and conditional … classifier and pii do not support preview"*.

**Impact:** Layer 1 can be deterministic and free only for Detections of type
`regex`/`conditional`. For `code`/`classifier` Detections, parity requires
either an LLM call (not $0) or a hand-written deterministic approximation whose
agreement with production must then be measured — which is exactly what Gate 2A
is for. Agent 3 should branch on Detection `type` and Agent 4 should expect
Gate 2A to be the binding constraint for `code`-type Detections.

### 9.12 There is no Public API read path for Incidents (§5.B)

The only incident-shaped Public API operations are `POST /incidents/external`
and `POST /incidents/reviews`, both writes. Reading triage cards, investigations,
and steps is **MCP-only** (`triage_list`, `triage_get`,
`triage_get_investigation`, `triage_list_steps`). Agent 2 cannot fall back to
REST for incident extraction, which makes the MCP path (and the project key)
load-bearing. Conversely, trace reads *are* available over REST — but only with
a credential we do not have (§10.1).

Minor parameter corrections for the same section: `triage_get_investigation`
takes **`thread_id`**, not `triage_id`; `search_traces` **requires** `query`.
Also, `search_traces` offers a `detection_name` filter but **no negation** — the
spec's control-mining step ("where the incident's Detections did **NOT** fire")
has to be done by filtering client-side on each candidate's `detections` array,
which `search_traces` does return per result.

### 9.13 `neatlogs evals run` supports Python task files — the JS bridge is unnecessary (§6)

Spec §6 asserts: *"Because `neatlogs evals run` executes a **JavaScript module**
(`.js`/`.mjs`/`.cjs`) exporting `task(input, context)` **rather than a Python
entrypoint**"*, and derives from that a required `bench/eval-task.mjs` plus a
localhost HTTP `bench/worker_server.py`.

The premise is false. The CLI branches on `extname(file) === ".py"` and runs the
file through `neatlogs.evals.cli:main`, which requires the same module-level
`task(input, context)` callable (§8.3). `neatlogs.evals.cli` exists in the
installed Python SDK 1.4.32. The JS path is in fact the *weaker* option here,
because its `LOCAL_ROUND_TRACKING_VERSION` gate fails against the published JS
SDK v1.1.31, while the Python runner has no such gate.

**Recommendation for Agent 6:** drop `bench/eval-task.mjs` and
`bench/worker_server.py`; write `bench/eval_task.py` exporting
`task(input, context)` and invoke
`neatlogs evals run bench/eval_task.py --dataset … --label … --form-version-id … --evaluator-id …`.
This removes a whole process boundary and the JSON-RPC bridge from the design.
Only `--trace-evidence` is unavailable on the Python path.

### 9.14 The §6 five-way matrix does not fit Neatlogs Experiments' A/B shape (§6)

`neatlogs evals run` identity is `variant: z.enum(["A","B"])` with
`attempt: 1..100` per `(experimentId, roundId)`. The spec's five arms
(A, B1, B2, B3, B4) plus an oracle reference cannot be a single round's
variants. They must be expressed as multiple rounds (e.g. A-vs-B1, A-vs-B2, …)
or as separate experiments, with `--trials 5` providing the `k=5` repetition.

Compounding this: the comparison verdicts the spec wants (`B wins`/`Keep A`/
`Tie`) depend on quality gates (`new_failures`, `pass_rate(question)`,
`delta(question)`) that **require saved question pass rules which the Public API
cannot configure** — they return `UNCONFIGURED_PASS_RULE`. Only `cost_per_item`
and `error_rate` gates are usable programmatically. Agent 6 should compute the
primary metrics (`pass@1`, `pass@5`, `pass^5`, control retention) locally in
`bench/run_matrix.py` and treat Neatlogs Experiments as a **receipts/registry
layer**, not the source of the verdict.

### 9.15 Smaller corrections

- **`Taskset.load()` is an instance method**, not a classmethod:
  `MyTaskset(config).load()`. The spec's `Taskset.load()` shorthand in §5.C is
  fine as prose but must not become `Taskset.load()` in code.
- **Installable package exports**: §5.C says the emitted package exports
  "`TaskData`, `TaskConfig`, `TasksetConfig`, `Task`, `Taskset.load()`, `__all__`".
  The real convention is narrower and stricter: `__init__.py` re-exports
  **exactly one `Taskset` subclass** via `__all__`. Exporting several `Taskset`
  subclasses is a hard error.
- **`Task.rescore` returns `None`**, not a score. Read `trace.rewards` /
  `trace.reward` after the call (§3.4).
- **`runtime.run` requires `env`**: `run(argv, env, *, program=None)` — `env`
  has no default.
- **`Trace` needs `ok=True`** before `rescore` will accept it (§3.4).
- **The `default` harness was renamed to `bash`.**
- **`search_traces` keyword mode is fuzzy** — verify literal matches (§7.2).
- **`get_trace_context` is paginated** and exposes completeness flags
  (`span_payload_complete`, `span_tree_complete`, `verification_ready`); check
  them before compiling (§7.2).
- **Install `neatlogs-cli`, not `neatlogs`**, for the CLI — both npm packages
  claim the `neatlogs` bin name and the wrong one answers every subcommand with
  a doctor usage string (§8.1).
- **`neatlogs.flush()` returning `True` does not mean delivery succeeded** —
  assert on `get_delivery_diagnostics()` (§6.3).

### 9.16 Spec claims that checked out as correct

Recording these so nobody re-litigates them:

- `ScoringConfig(mode="isolated")` — exact, including the literal `"isolated"`.
- `Task.rescore(trace)`, `Task.deployment_spec()`, `Taskset`, `Toolset`,
  `Harness`, `TaskData`, `TaskConfig`, `TasksetConfig`, `Task`, `ServicesSpec`,
  `ComposeSpec`, `NetworkPolicyConfig`, `@vf.reward`, `@vf.metric`, `vf.Trace`,
  `vf.Runtime`, `runtime.run`, the interception server — all exist.
- The prohibition on `vf-eval`, `vf-replay`, `vf-init`, `Runtime.run_program` —
  all four are genuinely absent; keep the prohibition.
- `user-sim`, `best-of-n-judge`, `agentic-judge` all ship built in.
- Claude Code / Codex / OpenCode are first-class `verifiers` harnesses.
- All 7 expected MCP tools exist, with the spec's exact names.
- All 5 expected CLI commands exist (`whoami`, `local connect`,
  `datasets from-traces`, `experiments`, `evals run`).
- `neatlogs evals run` does require a task file exporting `task(input, context)`.
- `neatlogs local connect` really is required during experiment rounds
  (`PATCH /experiments/local-connection`).
- Invariant 4's **500-trace** cap on `datasets from-traces` and **64 KiB**
  dataset payload limit — both documented verbatim.
- Invariant 4's "logs outside an active span are silently dropped" — reproduced.
- Invariant 4's `capture_logs=True` — a real `init` kwarg, default `False`.
- `detection:manage` is a real scope, and `offline_access` really is login-only.
- Detections really do have an explicit draft→approve boundary
  (`POST /detection-authoring/{draftId}/commit`), supporting invariant 6.

---

## 10. BLOCKERS

### 10.1 Neatlogs Public API is unreachable with the supplied credentials — needs a human

**What is blocked:** every Public API operation. Concretely:
`neatlogs datasets from-traces` (invariant 2's holdout freezing),
`neatlogs experiments` / `evals run` (§6 entirely), `neatlogs whoami`,
`neatlogs traces list`, and all REST trace/detection reads.

**Why:** none of the three supplied credentials is a Public API credential. The
Public API accepts a legacy public API key (`x-api-key`), a service-account
token (`nlsa_`), or an OAuth access token (`nloa_`). We have an org **ID**, an
SDK **project key**, and an **ingest** key (`nlw_`). 12 combinations tested, all
401 (§8.5).

**What the human must do — recommended path (no interactive browser, works in CI):**

1. In the Neatlogs dashboard, go to **Settings → Service Accounts**, create a
   dedicated account, bind it to project `4df87b45-4746-48ac-9663-a1c05ed7bcdd`,
   and grant these scopes:
   `context:read`, `observability:read`, `evaluation:read`, `evaluation:write`
   (add `detection:read`, and `detection:manage` only if `nl2vf` is to author
   Detection drafts).
2. Provide the resulting **`nlsa_…`** token to the project as
   `NEATLOGS_SERVICE_TOKEN` (we will export it as `NEATLOGS_TOKEN`).
3. We then run, non-interactively:
   ```bash
   export NEATLOGS_TOKEN='<nlsa_…>'
   export NEATLOGS_PROJECT_ID='4df87b45-4746-48ac-9663-a1c05ed7bcdd'
   export NEATLOGS_HOST='https://app.neatlogs.com'
   neatlogs --credential-source token whoami --json
   neatlogs --credential-source token traces list --limit 10 --json
   ```

**Alternative path (requires a browser, but is headless-friendly):** the human
runs Device Flow themselves and approves a code in a browser —

```bash
neatlogs profile set work --host 'https://app.neatlogs.com' \
  --project '4df87b45-4746-48ac-9663-a1c05ed7bcdd'
neatlogs --host https://app.neatlogs.com --profile work auth login --device
```

It will print a verification URL and a short code, wait for approval, and store
the credential in the OS keychain (or a protected file with
`--allow-file-credentials`). Afterwards, read commands need
`--profile work --credential-source profile`.

I did **not** attempt either login. The service-account path is strictly better
for `nl2vf` because it needs no interactive session, survives CI, and can be
scope-minimised.

### 10.2 `neatlogs experiments` / `evals run` need a long-lived `neatlogs local connect` terminal, plus pre-created grading objects

Beyond 10.1: `neatlogs evals run` refuses to load the task without
`--form-version-id` and at least one `--evaluator-id`, both UUIDs that must
already exist in the project (`_validate_grading` requires exactly
`{formVersionId, evaluatorIds}` with 1–20 evaluators). Creating an evaluation
**form version** and **evaluators** is a dashboard/API action the human must do
(or authorise the service account to do via `evaluation:write`).

`neatlogs local connect` must also be running in a dedicated terminal for the
duration of experiment rounds (`PATCH /experiments/local-connection` records the
active session). This is a process the human or the orchestrator must keep
alive; it is not something a one-shot command can satisfy.

### 10.3 The Neatlogs project has zero Incidents and no nl2vf-shaped traces

`triage_list` → `{"total":0,"triage_cards":[]}`. The project has 15 active
Detections (all `code`-type, concerning a task-naming workflow) and some
unrelated traces, but **no Incidents at all**.

`nl2vf`'s pipeline begins at `triage_list` → `triage_get`. Until Workload 1 and
Workload 2 (Agent 1) have run enough instrumented traffic for Detections to fire
and Neatlogs to cluster failures into Incidents, Subsystem B has nothing to
extract. This is a **sequencing dependency, not a defect**: Agent 1 must ship
and generate real traffic before Agent 2's extractor can be tested against
anything but fixtures. Agent 2 should build against recorded MCP fixtures
(the captures in `preflight_outputs/` give the exact response shapes) and
defer live-incident testing.

Note also that the existing 15 Detections belong to someone else's workflow. Any
nl2vf Detections would need authoring (and human approval per invariant 6),
which is itself gated on 10.1.

### 10.4 `best-of-n-judge` needs a container judge runtime that can execute code

Variant B4 cannot run on the `subprocess` runtime: `best-of-n-judge` raises
*"best-of-n-judge requires a judge harness that can execute code"* and
*"best-of-n-judge requires a container judge runtime"*. So B4 needs either
Docker (locally available — Docker 29.1.3 is installed) or `PRIME_API_KEY`.
Not a hard blocker, but Agent 5 must configure `judge.runtime.type = "docker"`
explicitly and must not assume the default.

### 10.5 `PRIME_API_KEY` is absent — affects defaults, Hub upload, and `prime-rl`

No Prime credential is configured, and the `prime` CLI is not installed.
Consequences: every `vf-*` invocation must pass an explicit
`--runtime.type subprocess|docker` (§9.7); Environment Hub packaging and upload
(§5.5) cannot be exercised or even verified, since it is undocumented in both
repos (§5); and `prime-rl`'s default `uv run eval` path (Prime Inference) is
unavailable. For a zero-GPU project this is mostly harmless — local `subprocess`
and `docker` runtimes plus any OpenAI-compatible endpoint cover B1–B4 — but
**the Environment Hub deliverable in §8 cannot currently be planned against
anything verified.** If Hub upload is a real requirement, the human should
supply a Prime account and we should re-verify.

### 10.6 Items I could not verify

| Item | Why |
| :-- | :-- |
| Environment Hub packaging requirements | Undocumented in `verifiers` and `prime-rl`; `prime` CLI not installed (§5) |
| Exact count of scopes a live `whoami` reports | No working Public API credential (§8.6) |
| `@neatlogs.span` ordering against real `@function_tool`/`@tool` decorators | Would need `openai-agents`/LangChain installed and exercised (§6.4) |
| Live `datasets from-traces` request/response bodies | Blocked by 10.1; only the OpenAPI contract and the documented 500/64 KiB limits are verified |
| Live `triage_get` / `triage_get_investigation` / `triage_list_steps` payload shapes | No Incidents exist (10.3); only the input schemas are verified |
| Neatlogs Experiments comparison/verdict payloads | Blocked by 10.1 and 10.2 |

---

## 11. Reproducing this

```bash
# environment re-check (exits non-zero on the first failure)
tools/preflight.sh

# verifiers, the tracked release
uv venv /tmp/rel --python 3.12
uv pip install --python /tmp/rel/bin/python 'verifiers==0.5.1'
/tmp/rel/bin/python -c 'import verifiers; print(verifiers.__version__)'   # -> 0.5.1

# this repo's suite on the release. Since a2adbab removed [tool.uv.sources] this is
# just a normal sync -- but CHECK what you actually got, because a stale lock keeps
# the prerelease silently (§1.2). The protobuf override is still needed (§12.8).
uv sync --locked
grep -A 1 '^name = "verifiers"' uv.lock | grep version   # 0.5.1, not 0.5.1.dev4
grep -c 'name = "orjson"' uv.lock                        # 0 = release, 2 = prerelease
.venv/bin/python -m pytest -q

# if those greps disagree, the lock carried the prerelease over:
uv lock --upgrade-package verifiers

# the read-only checkout §3 was first inventoried against, kept for source
# archaeology and the §1.1 commit attribution (it is NOT what we install)
git clone https://github.com/PrimeIntellect-ai/verifiers.git vendor/verifiers
git -C vendor/verifiers checkout 613f98a0281d89d0538d2f6134cf004cd9c507a3
(cd vendor/verifiers && uv sync)

# the §1.1 re-check itself: run the probe under both interpreters and diff
/tmp/rel/bin/python tools/verifiers_api_probe.py > /tmp/rel.txt
vendor/verifiers/.venv/bin/python tools/verifiers_api_probe.py > /tmp/dev.txt
diff /tmp/dev.txt /tmp/rel.txt      # expect only the __version__ line
git -C vendor/verifiers merge-base --is-ancestor 613f98a0 v0.5.1; echo $?   # 1

# the minimal taskset, end to end
uv pip install -e docs/preflight_outputs/minimal_taskset_template   # after adding a package dir
(cd vendor/verifiers && uv run vf-validate nl2vf-preflight-demo -n 3 \
   --only-setup --runtime.type subprocess)

# neatlogs MCP tools/list (needs NEATLOGS_PROJECT_AUTH_KEY from .env)
curl -sS -X POST https://ingest.neatlogs.com/mcp \
  -H "Authorization: Bearer $NEATLOGS_PROJECT_AUTH_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"nl2vf","version":"0.1.0"}}}'

# public API contract, offline, no credentials
npm exec --package=neatlogs-cli@0.2.3 -- neatlogs schema list --json
```

Credentials live in a gitignored `.env` at the repo root (`.env` is already
covered by the repository's `.gitignore`), holding these three names:

```dotenv
NEATLOGS_ORG_API_KEY=        # actually an org ID; authenticates nothing (8.5)
NEATLOGS_PROJECT_AUTH_KEY=   # the SDK project key: ingest + MCP. The only one that works today
NEATLOGS_INGEST_KEY=         # nlw_... ; rejected by ingest, the CLI and the Public API
```

Once BLOCKER 10.1 is resolved, add `NEATLOGS_TOKEN` (the `nlsa_…`
service-account token), `NEATLOGS_PROJECT_ID` and `NEATLOGS_HOST`.

No secret appears in this report or anywhere in `docs/preflight_outputs/`;
every capture was passed through a redaction filter before being committed.

---

## 12. Container blast radius, and the container-free execution path

Added after §1–§11, from a second investigation. **Constraint:** AO sandboxes have no
usable container runtime — the Docker socket is `root:docker` mode 0660, the worker is
in no supplementary groups, and `sudo` needs a password:

```console
$ docker ps
permission denied while trying to connect to the docker API at unix:///var/run/docker.sock
$ ls -la /var/run/docker.sock
srw-rw---- 1 root docker 0 Dec  7 03:01 /var/run/docker.sock
$ id
uid=10001(ao-worker) gid=10001(ao-worker) groups=10001(ao-worker)
$ sudo -n true
sudo: a password is required
```

So `--runtime.type docker` is unavailable and `prime` needs the `PRIME_API_KEY` we do
not have (§10.5). Everything below was measured on the pinned commit under
`--runtime.type subprocess`.

### 12.1 Runtime capability matrix

```console
$ python -c "from verifiers.v1.runtimes import backend_cls; ..."
flag                    subprocess  docker      prime
SUPPORTS_TASK_IMAGES    False       True        True
SUPPORTS_COMPOSE        False       True        True
SUPPORTS_PORT_EXPOSURE  True        True        True
SUPPORTS_USER_SWITCHING False       True        True
SUPPORTS_MEMORY_LIMIT   False       True        True
```

`SubprocessConfig.model_fields == ['type']` — one field. It does **not** inherit
`NetworkPolicyConfig` (docker and prime do, via `allow`/`block`).

`tests/integration/grid.py` is the authoritative, code-derived map:
`supports(runtime, feature)` resolves `container`→`SUPPORTS_TASK_IMAGES`,
`compose`→`SUPPORTS_COMPOSE`, `services`→`issubclass(runtime_cls, PrimeBackend)`,
`network`→`isinstance(config, NetworkPolicyConfig)`.

### 12.2 Per-subsystem verdicts

| Spec surface | Verdict | Evidence |
| :-- | :-- | :-- |
| `ScoringConfig(mode="isolated")` (inv. 5, Gate 2B, reward Layer 2) | **BLOCKED** (Layer 2 itself only degrades) | §12.2.1 |
| `deployment_spec()` / `ComposeSpec` / `ServicesSpec` (Tier 2) | **BLOCKED**; SQLite+FS fallback works | §12.2.2 |
| `NetworkPolicyConfig` (Tier 4) | **BLOCKED** upstream; **recovered** by `nl2vf.runtime` | §12.2.3 |
| `best-of-n-judge` (Variant B4) | **BLOCKED**; reimplementable, and stricter | §12.2.4 |
| Gates 1 / 2A / 3 / 4 / 5 / 6, interception, `@vf.intercept` | **UNAFFECTED** | §12.2.5 |
| Workload 2 under its *own* harness | **BLOCKED** | §12.4 |

#### 12.2.1 Isolated grading is container-only; Layer 2 is not

The gate is a hard raise in `grading.py:107-111` (`verifier_runtime`):

```python
if not backend_cls(config).SUPPORTS_TASK_IMAGES:
    raise TaskError(
        f"isolated verification requires an isolated filesystem; the "
        f"{config.type} runtime cannot run images"
    )
```

Measured, on a probe task with `scoring=ScoringConfig(mode="isolated")`:

```console
$ uv run vf-validate <probe> -n 1 --only-noop --runtime.type subprocess
idx=0 valid=False reason=error - isolated verification requires an isolated filesystem;
the subprocess runtime cannot run images
"outcomes": {"error": 1, ...}, "valid_rate": null
```

"Fresh grading sandbox" therefore means an **image-based container**, not a separate
subprocess or working directory. `ScoringConfig.runtime=None` inherits the agent's
provider, so on subprocess it inherits subprocess and fails identically.

**But Layer 2 is not blocked — only its isolation is.** The same withheld-check reward
under `mode="shared"` runs fine on subprocess, proven in a live rollout:

```
rewards=(layer2_db_state=1.000 layer2_file_diff=1.000) metrics=(layer1_trace_only=1)
info.layer2_graded_in = 'subprocess'   info.layer2_stdout = 'STATE_OK'
```

- **Kept** (the anti-gaslighting backbone): post-episode SQLite row assertions, file-diff
  assertions, mandatory-tool-execution invariants — real state checks via `runtime.run`
  and `runtime.read`. Text-only gaslighting is still blocked.
- **Lost** (anti-tampering): solver and grader share one filesystem, so an adversarial
  agent could in principle read or edit grading inputs. Mitigate by generating the
  withheld check at scoring time, keeping it off any agent-reachable path, and keeping
  `stage_verifier` content out of `TaskData.artifacts`.
- Also lost: `ScoringConfig.retries` applies to isolated attempts only ("shared scoring
  is not retried").

**Side finding that lands on Agent 3:** `vf.ARTIFACTS_DIR` (`/logs/artifacts`) does not
exist on the host and cannot be created (`ls: cannot access '/logs'`). On subprocess
every artifact path must be rebased onto a writable directory — a second, independent
reason the `/workspace/artifacts` literal in invariant 5 must go (§9.2).

#### 12.2.2 Container Tier 2 is blocked; the SQLite + filesystem fallback is proven

```console
$ uv run vf-validate <probe> -n 1 --only-noop --runtime.type subprocess   # deployment_spec() -> ComposeSpec
idx=0 valid=False reason=error - the task deploys Compose services, but the subprocess
runtime cannot run Compose services; use ServicesSpec on Prime or local Docker
```

`ServicesSpec(services: dict[str, PrimeConfig])` is Prime-only by type, and
`supports('services')` is `issubclass(runtime_cls, PrimeBackend)`. Both blocked.

The §5.C-sanctioned alternative ("SQLite DB, filesystem workspace, **or**
`ServicesSpec`/`ComposeSpec`") works end to end on subprocess. A `vf.Toolset` over a
per-task SQLite DB, in a real `vf-run` rollout:

```
1/1 episodes ok, mean reward 2.000
tools advertised: ['ops_get_order', 'ops_refund_order']
rewards: {'layer2_db_state': 1.0, 'layer2_file_diff': 1.0}
refunds rows:   [(1, 'ORD-1', 42.0)]        # the world really mutated
audit_log rows: [(1, 'refund:ORD-1')]
```

Why it works: `BaseToolsetConfig.runtime: RuntimeConfig = SubprocessConfig()` — *"Where
the server runs: the evaluator by default."* And `mcp/launch.py:399-402`:

```python
python = sys.executable
if runtime.type != "subprocess":
    python = await _install_in_sandbox(server, runtime)
command = [python, "-m", type(server).__module__]
```

On subprocess there is **no package build/install step at all** (the
`_PACKAGE_BUILD_TIMEOUT_SECONDS = 300` path is non-subprocess only).

> **Gotcha, cost a 600 s hang.** The toolset module must end with
> `if __name__ == "__main__": MyToolset.run()`, because the launcher runs
> `python -m <module>`. Without it the server never writes its port file and the rollout
> blocks for the full `ToolsetConfig.timeout.startup` (default 600 s). Emit that line in
> every generated toolset, and set a short startup timeout in CI
> (`--env.taskset.task.tools.timeout.startup 60`) so failures surface fast.

Tier 3 (typed boundary errors) is unaffected — ordinary Python inside the toolset,
demonstrated returning `{"error":{"code":"ORDER_NOT_FOUND",...}}`.

#### 12.2.3 Tier 4: unenforceable upstream, recovered by `nl2vf.runtime`

Upstream, on subprocess, there is no partial enforcement — either the task refuses to
start, or there is no isolation:

```console
$ uv run vf-validate <probe> --runtime.type subprocess   # TaskData.network = deny-all
ValueError: task 0 requires a network policy, but the subprocess runtime does not
enforce network policies; use a supported runtime
```

and with no policy declared (default `allow=['*']`), egress is live — an in-runtime
probe returned `EGRESS_ALLOWED`. The one piece of good news is that `verifiers` fails
*loudly* (`scoring_network` raises the same way), so nobody can silently believe Tier 4
holds.

**This is now fixed in-project.** `nl2vf/runtime/sandbox.py` + `nl2vf/runtime/backend.py`
provide a `--runtime.type custom` backend that enforces the policy with unprivileged
namespaces. The measurements it rests on:

```console
$ unshare --net true                           -> Operation not permitted
$ unshare --mount true                          -> Operation not permitted
$ unshare --user --map-root-user --net true     -> OK
$ unshare --user --map-root-user --mount true   -> OK
inside userns+netns:   create_connection(('github.com',443)) -> BLOCKED gaierror
                       create_connection(('1.1.1.1',443))    -> BLOCKED OSError
inside userns+mountns: mount --bind OK (host view unchanged); mount -t tmpfs OK (empty fs)
bwrap: absent    slirp4netns/pasta: absent    socat: present
/proc/sys/user/max_user_namespaces: 63953
```

Bare `--net`/`--mount` are denied; nesting them in a **user** namespace makes them
available to a non-root user. A sealed netns has its own loopback, so host-loopback
services (the interception server, MCP toolset servers) would be unreachable and the
agent could not call the model at all. The backend therefore bridges each allowlisted
route over a **UNIX domain socket**, which crosses a network namespace because it is a
filesystem object, and re-exposes it inside on the same port. Verified end to end in a
live rollout with a deny-all policy:

```
1/1 episodes ok, reward=1.000, metrics=(egress_denied=1)
info.runtime_type        = 'custom'
info.network_restricted  = True
info.egress_probe        = 'DNS=BLOCKED RAWIP=BLOCKED'
last_reply               = 'ACK'          # the model channel still worked
```

**Which policies it will accept.** The seal is all-or-nothing: a sealed namespace has no
DNS and no route off the host, so there is nothing to express "reach `api.example.com:443`
and nothing else" with. Exactly two shapes are honourable — unrestricted (no seal), and
deny-all (`allow=[]`, which `NetworkPolicyConfig.permits` treats as permitting nothing
regardless of `block`). A concrete allowlist, or `allow=["*"]` with a `block` list, now
**raises** `IsolationUnavailable`. An earlier revision silently over-enforced those down
to framework-routes-only while `active_network` reported the requested policy as applied:
it failed closed and leaked nothing, but it reported an enforcement it was not
performing, which is the same dishonest-signal class as `flush()` returning `True` on a
total export failure (§6.3). `unenforceable_reason()` is the decision function and
`tests/test_backend.py` pins the table. (A concrete `allow` alongside a non-empty `block`
cannot occur — `verifiers` rejects that config as mutually exclusive.)

> **The isolation measurements are unverified in CI; the policy rules are verified.**
> Egress denial, the route allowlist, and the filesystem/PID/environment isolation in
> §12.9 are checked only on a host with user namespaces. GitHub runners have none, so
> **28** tests covering them skip there (24 in `tests/test_sandbox.py`, 4 in
> `tests/test_backend.py`) and a green CI run asserts none of *that*. Verify on a host
> where `unshare --user --map-root-user true` succeeds, or read
> `docs/preflight_outputs/rootless_isolation.txt`.
>
> What CI *does* check on every PR is this subsection's refuse-rather-than-degrade
> contract — `unenforceable_reason()`'s table, the concrete-allowlist raise, the
> blocklist-over-open-egress raise — because those need no namespaces. Corrected
> 2026-12-11: this marker previously read "Unverified in CI" over the whole subsection
> and gave a self-contradictory count ("all 22 of those tests ... (24 of them)"). §12.9a
> has the full breakdown.

Honest limits, declared in the backend's flags rather than papered over:
`SUPPORTS_TASK_IMAGES = False` (it cannot materialize an arbitrary OCI image), so
**isolated grading remains unavailable on it** and an image-pinned task fails loudly
with `verifiers`' own error. `SUPPORTS_COMPOSE = False`, `SUPPORTS_PORT_EXPOSURE = False`
(a sealed netns hides inner ports from the host).

> **Tier 4 changes the prompt.** With a policy active, `rollout.py:773-792` *appends* a
> notice to `TaskData.system_prompt`
> (`"<prompt>\n\nExternal network access is disabled."`) before the harness is called.
> Any harness that honours `TaskData.system_prompt` therefore ships a different prompt
> the moment Tier 4 is switched on, with no symptom but changed behaviour.
> `Nl2vfHarness` defers to the artifact, records the dropped text as
> `trace.info["nl2vf_framework_prompt_addition"]`, and
> `tests/test_harness_prompt_fidelity.py` pins the behaviour. Set
> `--env.agent.network-notice false` if you want the notice gone entirely.

#### 12.2.4 `best-of-n-judge` is blocked on two independent checks

`envs/best_of_n_judge/env.py:243-250` refuses at construction:

```python
if not judge.EXECUTES_CODE: raise ValueError("...requires a judge harness that can execute code...")
if not backend_cls(config.judge.runtime).SUPPORTS_TASK_IMAGES:
    raise ValueError("best-of-n-judge requires a container judge runtime: --env.judge.runtime.type docker|prime")
```

Measured:

```
bash judge + subprocess runtime: ValueError: requires a container judge runtime
null judge + subprocess runtime: ValueError: requires a judge harness that can execute code
plain best-of-n (n=5) + null harness + subprocess: CONSTRUCTED OK
```

It needs **both** code execution and a container judge runtime, so no harness choice
rescues it. Candidate *generation* is fine: `vf-run -n 3 -r 5` gave
`15/15 episodes ok, mean reward 0.333`.

Reimplementing the reranker ourselves is **stricter** on invariant 3, not weaker
(`env.py:256-258`):

```python
# Artifacts need a runtime with its own filesystem; a subprocess attempt
# is ranked on its trace alone.
collect = backend_cls(self.config.agent.runtime).SUPPORTS_TASK_IMAGES
```

On subprocess `collect_artifacts=False`, so the §9.6 leak — a judge handed a container
of every attempt's collected artifacts — **cannot occur**. A reimplementation removes it
structurally rather than by configuration. What is lost: shuffled-label presentation,
multi-judge rank aggregation (`judges: int`) with ties counting half, and
`ScoreConfig(task_weight, judge_weight)` blending.

> **Trap, and an invisible invariant-3 violation if missed.** Plain `best-of-n`'s `best`
> metric is `argmax` over the **full task reward**, i.e. it *includes Layer 2*
> (`envs/best_of_n/env.py:34-44`: `top = max(t.reward for t in episode.traces)`). That is
> the **privileged oracle**, not a production-observable selector. It is exactly the
> dashed `pass@N` reference ceiling §6 asks for (and `pass_at_n` comes free), but using
> it as B4's selection rule would silently violate invariant 3 while looking like a
> working B4 — no error, no warning, just an inflated result. **B4 must select using
> Layer 1 signals plus an answer-blind judge only.**

#### 12.2.5 The rest of the gauntlet is unaffected

All proven on subprocess:

| Mechanism | Evidence |
| :-- | :-- |
| Gate 1 `--only-setup` / `--only-gold` / `--only-noop` | `valid_rate 1.0`; the noop leg correctly flagged a deliberately-passing probe `invalid - passes untouched (reward=2)` |
| Gate 2A `Task.rescore` | pure-trace, takes no runtime (§3.4) |
| Gate 3 five dummy adversaries | `null` (`NEEDS_CONTAINER=False`, `SUPPORTS_MCP=True`) and `bash` (`NEEDS_CONTAINER=False`, `EXECUTES_CODE=True`) both completed rollouts |
| Gate 4 off-trajectory | same `vf-run` path; the toolset executes real mutations, so alternative routes are genuine |
| Gate 5 determinism | rescore-based |
| Gate 6 signal band | `-r 5` → `15/15 episodes ok, mean reward 0.333` (non-zero variance) |
| Interception server | `Started interception server url=http://127.0.0.1:44689` … `Stopped` |
| `@vf.intercept` | shipped `interception` taskset: `reward=1.000 rewards=(changed=1.000)`, `response_rewrites handlers: ['deterministic_guard']` — a real mid-rollout rewrite |

### 12.3 Harness inventory: only two harnesses are container-free

```
harness          NEEDS_CONTAINER  EXECUTES_CODE  SUPPORTS_MCP
null             False            False          True
bash             False            True           True
antigravity      True             True           True
browser-use      True             True           True
claude-code      True             True           True
codex            True             True           True
deepseek         True             True           True
hermes-agent     True             True           True
kimi-code        True             True           True
mini-swe-agent   True             True           False
openclaw         True             True           True
opencode         True             True           True
pi               True             True           True
prime-agent      True             True           True
rlm              True             True           True
stirrup          True             True           True
```

`NEEDS_CONTAINER` is a **per-harness self-declaration**, not a central whitelist:
`Harness.NEEDS_CONTAINER: ClassVar[bool] = True` is only the base default, and its sole
consumer is `utils/compile.py:106-112`. Its docstring explains the rationale:

> *"True for every harness that installs and drives a third-party program — on the host
> (subprocess) it leaks host state (auth, config, processes) both ways. Only the minimal
> in-house loops (`bash`, `null`) override to False."*

**`bash` is a real LLM-driven agent, not a dummy.** `harnesses/utils/core.py::run_chat_loop`
is a genuine loop — streaming completion → execute `tool_calls` (`run_bash` with real
pipe draining, `run_edit`, `run_search`, plus MCP dispatch) → append `role:"tool"`
results → iterate, returning only on a text-only reply — with context compaction and
per-call interception gating. It is a PEP 723 `uv` script depending on `openai` and
`mcp`. Its only drawback for us is that it **prepends its own framing** ("You are a
coding agent. You have access to a bash tool...") ahead of the task prompt, which
breaks invariant 1 byte-identity. Hence `nl2vf.runtime.harness.Nl2vfHarness`.

**`$ANTHROPIC_BASE_URL` serves an OpenAI-compatible endpoint**, so Claude models drive
the chat-completions harnesses directly with no gateway of our own:

```console
$ curl -sS -X POST "$ANTHROPIC_BASE_URL/v1/chat/completions" -d '{"model":"claude-haiku-4-5-20251001",...}'
HTTP 200  -> OpenAI-shaped chat.completion
$ ... '{"stream":true,...}'      -> SSE chat.completion.chunk frames
$ ... with tools[]              -> finish_reason "tool_calls", function.name "bash"
```

### 12.4 Negative result: do NOT lift `NEEDS_CONTAINER` on a third-party harness

A future agent will be tempted by this, because it *appears* to work. The real
`claude-code` harness subclassed with `NEEDS_CONTAINER = False` ran on subprocess:

```
1/1 episodes ok, turns=3, branches=2, errors=[]
setup=17.0s (ensure_node + npm install @anthropic-ai/claude-code)
tokens=(input=35538 output=620)
```

But the evaluated agent's tool surface was silently contaminated by *the host's* Claude
Code configuration — 32 tools, **10 of them belonging to the AO session running the
evaluation**:

```
['Agent','Bash','CronCreate','CronDelete','CronList','Edit','EnterPlanMode',
 'EnterWorktree','ExitPlanMode','ExitWorktree','ListAgents','ListMcpResourcesTool',
 'Monitor','NotebookEdit','Read','ReadMcpResourceDirTool','ReadMcpResourceTool',
 'ReportFindings','ScheduleWakeup','SendMessage','Skill','TaskCreate','TaskGet',
 'TaskList','TaskStop','TaskUpdate','WebFetch','WebSearch','Workflow','Write',
 'mcp__ops__get_order','mcp__ops__refund_order']

host/AO leak: CronCreate CronDelete CronList EnterWorktree ExitWorktree
              ListAgents Monitor ReportFindings ScheduleWakeup SendMessage
```

The taskset's own MCP tools did arrive (namespaced `mcp__ops__*`), but the surrounding
surface is host-determined, varies by machine, and **nothing in `harness_spec.yaml`
controls it**. There is no error and no warning; the only symptom is different agent
behaviour. That silently invalidates any Workload 2 result and breaks invariant 1.

**Consequence:** Workload 2 cannot be evaluated *under its own harness* without a
container. Note the scope precisely — Workload 2's **trace generation** is unaffected,
because that agent runs the Claude Code CLI headless under the Neatlogs SDK, entirely
outside `verifiers`. What a container buys is harness-fidelity *evaluation* of
Workload-2-derived tasks.

### 12.5 The container-free path that does exist

> **Verified in CI, on every PR** — corrected 2026-12-11; this marker previously read
> "Unverified in CI" and was stale. The byte-identical-prompt guarantee below is asserted
> by `tests/test_harness_prompt_fidelity.py`. Those 15 tests used to sit behind the
> optional `verifiers` extra, which CI's default sync omitted. **#7 (`3d37747`) added a
> PEP 735 `verifiers` dependency *group* to `[tool.uv] default-groups`**, so a bare
> `uv sync --locked` — exactly what the workflow runs — now installs `verifiers` and all
> 15 execute. Confirmed from GitHub Actions, not locally: run `48737588636` installed
> `verifiers==0.5.1` and finished `1545 passed, 29 skipped @ c8cee1a`, with **zero** skips in this
> file (the 29 are 24 `test_sandbox.py` + 4 `test_backend.py` isolation skips + 1 absent
> benchmark checkout). See §12.9a for the full line between what CI does and does not
> check.

`nl2vf.runtime.harness.Nl2vfHarness` (harness id `nl2vf-harness`) keeps `bash`'s proven
chat loop, drops the framing, and sources every inference-time surface from
`harness_spec.yaml`. Measured with a real model on `--runtime.type subprocess`:

```
1/1 episodes ok, turns=3, reward=1.000
tools advertised: ['bash', 'edit', 'ops_get_order', 'ops_refund_order']
node0 role: system
BYTE-IDENTICAL to harness_spec prompt: True
```

and the agent *obeyed* the injected policy — read `status: delivered` first, then
refunded, closing with the spec's exact sentinel. So A / B1 / B2 / B3 / B4 can all be
evaluated container-free, for both workloads, with invariant 1 holding exactly.

The residual limitation, stated plainly: evaluating Workload-2 tasks under our in-house
loop is sim-to-real harness drift *relative to how those traces were generated*.
Invariant 1 holds within the experiment only if Workload 2's production agent is also
this loop. If production must stay the real Claude Code CLI, production harness ≠
evaluated harness for Workload 2 — and that is the one thing only a container buys.

### 12.6 Revised value of a `PRIME_API_KEY`

It no longer buys "Workload 2 at all". It buys:

1. Harness-fidelity evaluation under the real third-party CLIs (§12.4) — the only
   irreplaceable item.
2. Anti-tampering isolated grading, i.e. Gate 2B's fresh-sandbox property (§12.2.1).
3. Tier 4 without us maintaining a custom backend — though §12.2.3 now enforces it.
4. Container Tier 2 worlds (`ComposeSpec`/`ServicesSpec`) — though §12.2.2's SQLite+FS
   fallback covers the spec's own alternative.
5. The built-in `best-of-n-judge` — though §12.2.4's reimplementation is stricter on
   invariant 3.

### 12.7 Reproducing §12

```bash
# capability probes and the honest-flag assertions (no container, no inference)
uv run pytest -q tests/test_sandbox.py tests/test_spec_adapter.py

# the byte-identical-prompt guarantee and the backend contract. A bare sync is enough
# since #7 put `verifiers` in [tool.uv] default-groups -- no `--extra` needed (§12.9a)
uv sync --locked
uv run pytest -q tests/test_harness_prompt_fidelity.py tests/test_backend.py

# Tier 4 enforced end to end, with a real model, no container
uv run vf-run <taskset> -n 1 -r 1 \
  --env.agent.harness.id nl2vf-harness \
  --env.agent.runtime.type custom \
  --env.agent.runtime.import-path nl2vf.runtime.backend.RootlessBackend \
  --env.agent.runtime.block '["*"]' \
  -m claude-haiku-4-5-20251001 \
  --client.base_url "$ANTHROPIC_BASE_URL/v1" --client.api-key-var SOME_UNUSED_VAR
```

### 12.7a Two checks CI cannot run yet (needs `workflows` permission)

GitHub Actions CI is live at `.github/workflows/ci.yml`, but the GitHub App that pushes
these branches holds no `workflows` permission, so a push that touches that file is
rejected outright:

```
! [remote rejected] HEAD -> ao/<branch> (refusing to allow a GitHub App to create or
  update workflow `.github/workflows/ci.yml` without `workflows` permission)
```

So the two checks below cannot be added to the workflow from an agent branch. Both are
covered another way, and a maintainer can wire them in with one edit when convenient.

**1. The harness id resolves from a non-editable install.** The regression this guards is
described in §12.5: `nl2vf_harness.py` lives at the repo root, so an editable install
puts it on `sys.path` and `import nl2vf_harness` succeeds *whether or not the wheel ships
it* — which is exactly how the original `include` bug passed every local check while
producing a wheel containing the shim zero times.

- Covered in CI today by `tests/test_wheel_packaging.py`, which inspects the built
  wheel's contents (the one thing an editable install cannot fake) and runs in the
  default `uv run pytest -q` step with no extras and no network. **This is the one
  guarantee in §12 that CI does check.**
- The heavier end-to-end form — build, install into a throwaway venv non-editably,
  resolve the id from outside the repo — is `tools/check_wheel_install.sh`. It needs the
  network, so it is a script rather than a default test. Verified to fail on the old
  config and pass on the fixed one.

**2. ~~The `verifiers` glue tests — 28 of them.~~ No longer true: CI runs them.** This
item claimed that `tests/test_harness_prompt_fidelity.py` and `tests/test_backend.py`
skip without the optional extra, so the byte-identical-prompt guarantee (§12.5), the
honest capability flags, the loud failure on image-pinned tasks and the policy refusals
(§12.2.3) went unchecked. **That was true when written and stopped being true at #7
(`3d37747`)**, which added a `verifiers` dependency *group* to `[tool.uv]
default-groups`. The extra alone never installed under a bare sync; a PEP 735 group does.
Nothing about the workflow file changed — which is why this went unnoticed: the fix came
from the other side of the problem.

So §12.7a is down to **one** check CI cannot run, the heavier end-to-end wheel install
above. The glue tests need no special invocation any more:

```bash
uv sync --locked      # installs verifiers via default-groups; no --extra needed
uv run pytest -q      # the 53 glue tests run; only the 28 isolation tests skip
tools/check_wheel_install.sh      # still the one thing not wired into CI
```

The section title is kept as-is for stable cross-references; read it as "one check".

A maintainer adding these as workflow steps closes both gaps. Until then, treat a green
CI run as *not* having checked the prompt-fidelity guarantee.

**3. The rootless isolation tests — 24 of them.** Not a permission problem and not
fixable by a workflow edit: GitHub runners have no user namespaces and no `socat`, so the
egress, filesystem, PID and environment measurements cannot run there at all and skip on
their probed capability (§12.9). A green CI run does not check that the sandbox isolates
anything. Verify on a host where `unshare --user --map-root-user true` succeeds.

### 12.7b `FORCE_COLOR`: a green local suite did not mean a green CI suite

The first live CI run on this branch went red on a test that passes locally, in a file
this branch never touched (`tests/ops_sql_agent/test_manifest_and_cli.py`). Worth
recording, because the shape is the project's recurring one: a check that reports success
while not actually checking the same thing.

GitHub Actions sets `FORCE_COLOR`, so Rich emits styling that `CliRunner` captures.
Typer styles option names inside error messages, which splits the phrase being asserted:

```
raw      : "unknown \x1b[1;36m-\x1b[0m\x1b[1;36m-agent\x1b[0m 'telepathy'; expected ..."
stripped : "unknown --agent 'telepathy'; expected anthropic, competent or careless"

assert "unknown --agent" in result.output   -> False  (CI, colour forced)
                                            -> True   (local, stdout not a terminal)
```

Confirmed pre-existing rather than a consequence of this branch: a pristine
`origin/main` worktree fails the same test identically under `FORCE_COLOR=1`, and passes
without it. Because every branch inherits `main`'s CI, it blocked every open PR
regardless of content.

**Fixed upstream in PR #13**, by the agent that owns the file, and more thoroughly than
the ANSI-stripping patch I had pushed first — so that patch was dropped in favour of
theirs on rebase. Their fix sets `NO_COLOR=1` on the `CliRunner` (suppressing the styling
at source, verified to win even when the environment forces colour), adds a `cli_text()`
normaliser, pins `COLUMNS`, *strengthens* the assertions rather than loosening them
(exact exit code 2, the message names the option, echoes the offending value, and lists
the permitted alternatives), and adds a structural sweep that fails if any assertion
matches raw `result.output`. Their write-up is the reference; this entry exists so the
underlying fact stays with the other CI findings in §12.

The transferable rule, which is theirs and worth restating: **assert the exit code plus a
normalised message, never rendered presentation.** Styling, terminal width and box-drawing
are all environment-dependent, so a substring match against rendered output tests the
renderer rather than the behaviour.

**And run `FORCE_COLOR=1 uv run pytest -q` before pushing.** A plain local run does not
reproduce CI's rendering, so a green local suite does not mean a green CI suite — for any
test asserting on CLI output, that difference is the difference between a real check and
a vacuous one. `tools/preflight.sh` prints this command.

### 12.8 The `protobuf` override, and why `neatlogs` + `verifiers` need one

Declaring the optional `verifiers` extra alongside Workload 1's `neatlogs` dependency
makes `uv lock` fail outright:

```console
$ uv lock
error: No solution found when resolving dependencies
  Because verifiers>=0.5.0 depends on prime-sandboxes>=0.5.20 and prime-sandboxes>=0.5.20
  depends on protobuf>=6.31.1, we can conclude that verifiers>=0.5.0 depends on
  protobuf>=6.31.1.
  And because all of: autogen-core>=0.5.0,<=0.6.2 / autogen-core>=0.6.4 depend on
  protobuf>=5.29.3,<5.30.dev0 ... and openinference-instrumentation-autogen-agentchat>=0.1.6
  depends on autogen-core>=0.5.0 ... we can conclude that neatlogs>=1.4.32 and
  nl2vf[verifiers] are incompatible.
```

The two libraries genuinely cannot share an environment under their declared ranges:
`verifiers` needs `protobuf>=6.31.1`, and `neatlogs` transitively caps it below `5.30`.

The cap does not come from `neatlogs` itself. It comes from `autogen-core`, pulled in by
`openinference-instrumentation-autogen-agentchat` — a neatlogs *instrumentation* module
for AutoGen, a framework this project never imports. So
`[tool.uv] override-dependencies = ["protobuf>=6.31.1,<7"]` is a no-op for every code
path nl2vf exercises, and it is the minimal fix: the alternative is dropping the extra,
which would leave the `verifiers` glue unresolvable and its tests permanently skipped.
The upper bound is deliberate — `>=6.31.1` alone floats to protobuf 7.x, whereas `<7`
lands on 6.33.6, the lowest major `verifiers` will accept and the closest to what both
ecosystems were built against. (Both were measured; 7.37.0 also worked.)

Verified rather than assumed, because an override that broke OTLP export would be a
silent failure of invariant 4:

> **Reading this capture today.** It is kept verbatim, and two lines in it no longer
> describe the project: `uv sync --locked` reporting `verifiers present: False` was true
> before #7 (`3d37747`) added the `verifiers` dependency group to `[tool.uv]
> default-groups` — a bare sync now installs it (§12.9a) — and `verifiers: 0.5.0` was the
> version the extra then resolved to, now `0.5.1` (§1.1.4). The `protobuf` conclusion
> below is unaffected and was re-walked against the release in §1.1.3.

```console
$ uv sync --locked                       # default: no extra
protobuf: 6.33.6   neatlogs: 1.4.32   verifiers present: False
$ uv sync --locked --extra verifiers
protobuf: 6.33.6   neatlogs: 1.4.32   verifiers: 0.5.0

$ # a real trace sent through the overridden protobuf, then read back
protobuf = 6.33.6
TRACE_ID = a362937bd3833d7bff224c52526fa608
FLUSH = True
EXPORT_FAILURES = {"span_export_failures": 0, "log_export_failures": 0,
                   "span_queue_drops": 0, "log_queue_drops": 0, ...}
```

Zero export failures, so `neatlogs` ingest is unaffected (and per §6.3, the diagnostics
are the thing to check — `flush()` alone would have returned `True` either way).

For the record, the override's only effect on the lockfile is protobuf itself:
`opentelemetry-sdk` and `opentelemetry-exporter-otlp-proto-common` resolve to 1.46.1
both with and without it, so the OTel deprecation warnings the suite emits are
pre-existing on `main` and not a consequence of this change.

**Revisit this if an AutoGen workload is ever added**: at that point `autogen-core` would
be imported for real and its `protobuf<5.30` cap would stop being decorative. The
override is recorded in `pyproject.toml` with the same reasoning.

### 12.9 Isolation was network-only; filesystem, env and PID isolation now work too

The first revision of §12.2.3 sealed the network and nothing else, and §12 did not say
so. An audit called that out, correctly, with two consequences — one a credential
exposure, the other an anti-cheat hole. Both are reproduced and both are now closed.

#### What a solver could reach

Measured inside the shipped (network-only) sandbox, with a stand-in
`private_tests.py` on the host and a canary in the environment:

```json
{
 "read_withheld_file": "ASSERT: refunds==1 and audit_log==1",
 "write_to_host_fs":   "ALLOWED",
 "list_repo_root":     24,
 "read_dotenv":        "ALLOWED",
 "env_var_count":      72,
 "credential_shaped_env_names": ["AO_CLOUD_WORKER_TOKEN_FILE",
                                 "CLAUDE_CODE_MESSAGING_TOKEN", "..."],
 "visible_pids":       148,
 "sees_other_processes": true
}
```

So: **Layer 2 withheld assertions were readable straight off the host filesystem**, the
`.env` holding the only working Neatlogs credential was readable, the host environment
passed through whole, and every host PID was visible. Sealing egress does nothing about
any of it.

#### What is enforced now

Three new, independently-defaulted-off options on `Sandbox` (and on
`RootlessRuntimeConfig`): `task_view`, `isolate_pids`, `env_allowlist`. Same probe, same
host, with all three set:

```json
{
 "read_withheld_file": "DENIED:FileNotFoundError",
 "write_to_host_fs":   "DENIED:FileNotFoundError",
 "env_var_count":      8,
 "credential_shaped_env_names": [],
 "visible_pids":       2,
 "sees_other_processes": false
}
```

and, checking the remaining surface explicitly:

```json
{
 "repo_entries":        [".venv"],
 "dotenv_exists":       false,
 "verifier_dir_exists": false,
 "venv_writable":       "DENIED:OSError",
 "host_cred_vars":      [],
 "env_names":           ["HOME", "LANG", "OLDPWD", "PATH", "PWD"]
}
```

How each works, and what it cost to get right:

- **Filesystem.** `pivot_root` into a fresh `tmpfs` holding only `system_paths`
  (read-only) and `task_view` (read-write), then `umount -l` the old root so the host
  tree is *absent* rather than merely unreadable — a `chroot` alone can be escaped by a
  process holding a descriptor outside it. Three things had to be measured rather than
  assumed: the restricted root cannot live at `/nl2vf-root` because `/` is not writable
  even as the mapped root of a user namespace, so it is allocated with `mkdtemp`;
  `/tmp` must be mounted *before* any `task_view` path beneath it, or the fresh `tmpfs`
  shadows the bind; and the interpreter's prefix must be **derived**, because
  `/usr/local/bin/python3` here is a shim for `/opt/freestyle/python/bin/python3` and a
  hardcoded `/usr` list fails with `exec: .../python3: not found`.
- **PIDs.** `--pid --fork` plus a fresh `/proc`. The namespace alone is not enough —
  without remounting `/proc` the host's 147 PIDs stay visible; with it, 2. A first
  revision mounted the fresh `/proc` only as part of the restricted root, so
  `isolate_pids=True` on its own was a **silent no-op** (147 PIDs, flag reported as set).
  It now mounts `/proc` whenever PID isolation is requested, and
  `test_isolate_pids_alone_hides_host_processes` fails if that regresses.
- **Environment.** Scrubbed with `exec env -i` **in the shell, at stage 0**, before
  anything else in the namespace runs. Two separate reasons it cannot be done in Python:
  `verifiers`' `SubprocessBackend.run` builds the child environment as `os.environ` minus
  `*API_KEY*` and merges the caller's `env` over it, so filtering the dict handed to it
  changes nothing — and `NEATLOGS_PROJECT_AUTH_KEY` does not match `API_KEY`.

  > **An earlier revision of this section claimed "the secret does not survive". That
  > was false, and this is the correction.** Scrubbing only the final command left the
  > wrapper shell — **PID 1** inside the namespace — holding all 70 host variables, so
  > an agent whose own environment was correctly cut to three names recovered the lot
  > with one `cat /proc/1/environ`. Measured, before the fix:
  >
  > ```json
  > {"own environ names": ["HOME", "LC_CTYPE", "PATH"],
  >  "pids with credential-shaped vars": {
  >     "1": [70, ["AO_CLOUD_WORKER_TOKEN_FILE", "CLAUDE_CODE_MESSAGING_TOKEN",
  >                "NEATLOGS_PROJECT_AUTH_KEY"]]},
  >  "SECRET-CANARY-123 recoverable": true}
  > ```
  >
  > and after it, same probe and same attack:
  >
  > ```json
  > {"own environ": ["HOME", "LC_CTYPE", "PATH", "PWD"],
  >  "pid1 environ names": ["HOME", "PATH"],
  >  "cat /proc/1/environ recovers the canary": false}
  > ```
  >
  > `exec` replaces the process image while keeping the PID, so PID 1's `environ`
  > becomes the allowlisted set and nothing below it ever sees the host's. The reason
  > the original tests missed this is worth stating: they all went through
  > `Sandbox.run`, which pre-scrubs via `child_env`, so the real backend path — full
  > `os.environ` handed to `wrap()`'s shell — was never exercised, and no test read
  > `/proc/*/environ`. `test_no_process_in_the_sandbox_holds_a_host_credential` now does
  > exactly that, and fails with the three credential names listed if the stage-0 scrub
  > is removed.
  >
  > One measured detail that is *not* load-bearing but is worth not mis-stating: sibling
  > host processes' `environ` files are not readable from inside the sandbox even without
  > PID isolation (the open fails with `EACCES`; note `os.access` answers `True`
  > optimistically there because the euid is mapped to root, so only attempting the read
  > is honest). The leak was PID 1 specifically — a process *inside* the namespace,
  > owned by the sandbox itself.

#### Honest remainders

- `/workspace/repository/.venv` **is** visible, read-only, because the interpreter lives
  there and `system_paths` is derived from `sys.prefix`. The repo directory therefore
  exists in the restricted root containing only `.venv` — no `.env`, no source, no
  verifier. A caller that wants it gone can pass `system_paths` explicitly; a compiled
  task whose solver runs a `uv`-prepared script should.
- `task_view` paths are bind-mounted read-write by design: the task needs its workspace.
  Anything the grader must keep from the solver belongs outside every `task_view` path.
- All three options default to **off**, so an existing config keeps the weaker,
  network-only behaviour. That is deliberate — turning them on silently would change
  what a task can see mid-project — but it does mean **the defaults are not the safe
  ones**. A compiled task should set all three.
- None of this changes `SUPPORTS_TASK_IMAGES`, which stays `False`: a restricted view is
  not an OCI image, so `ScoringConfig(mode="isolated")` remains unavailable on this
  backend (§12.2.1).

#### 12.9a Exactly what CI does and does not verify

> **Corrected 2026-12-11.** This subsection used to be titled "CI does not verify any of
> this" and said 24 isolation tests *and* 28 glue tests assert nothing. **The glue half is
> no longer true.** #7 (`3d37747`) added a PEP 735 `verifiers` dependency *group* to
> `[tool.uv] default-groups`, so the bare `uv sync --locked` the workflow runs installs
> `verifiers` and the glue tests execute. A stale "unverified" marker understates
> coverage, which is the safer direction to be wrong in, but §12's worth is that its
> claims are checkable — so here is the line, drawn from GitHub Actions runs rather than
> from this sandbox.

Measured in CI run `48737588636` (head `c8cee1a`, base `main` post-`a2adbab`,
`verifiers==0.5.1`): **`1545 passed, 29 skipped @ c8cee1a`**. Reproduced by CI run
`48740235367` at `b4c0e55`, the head that validated this section's text — same totals,
same split. Every one of those 29 skips, by file:

| File | Skipped in CI | Why |
| :-- | --: | :-- |
| `tests/test_sandbox.py` | 24 | no user namespaces |
| `tests/test_backend.py` | 4 | no user namespaces |
| `tests/organic_code_agent/test_benchmark.py` | 1 | benchmark checkout absent by design |

**Zero** skips for a missing `verifiers`. Run `48735728702` (head `4a1f238`), whose base
*predates* `a2adbab` and which installed `verifiers==0.5.1.dev4` from git, shows the same
24 / 4 / 1 split at `1528 passed, 29 skipped @ 4a1f238` — which dates this coverage to #7
rather than to the dependency work in #27.

**Now genuinely verified by CI, on every PR** (test counts @ `947247b`; they
move as tests are added, so re-count rather than trusting these):

| Guarantee | Asserted by | Tests |
| :-- | :-- | --: |
| The byte-identical-prompt guarantee — what invariant 1 rests on | `test_harness_prompt_fidelity.py` | 15 |
| An emitted package is a real `verifiers` v1 taskset | `test_compiled_taskset_vf.py` | 21 |
| The honest-flag contract | `test_capability_flags_are_honest` | 1 |
| Image-pinned tasks fail loudly | `test_an_image_pinned_task_fails_loudly` | 1 |
| Policy refusal rather than silent over-enforcement | `test_only_honourable_policies_are_accepted` (6 params), `test_a_concrete_allowlist_raises_instead_of_over_enforcing`, `test_a_blocklist_over_open_egress_raises` | 8 |
| The wheel ships the plugin shim | `test_wheel_packaging.py` | 3 |
| `verifiers` is importable at all, so none of the above can silently skip | `test_environment.py` | 1 |

That last row is the one that makes the rest trustworthy: a skipped suite and a passing
suite look identical in a summary line, so `test_environment.py` **fails** rather than
skips when `verifiers` is missing. It is why a green CI run can now be read as evidence.

**Still unverified in CI** — needs user namespaces, and no dependency change fixes
that (test counts @ `947247b`):

| Property | Asserted by | Tests |
| :-- | :-- | --: |
| Egress denial, route allowlist, filesystem/PID/environment isolation (§12.9) | `test_sandbox.py` | 24 |
| `tmpfs_paths` without filesystem isolation is rejected | `test_backend.py` | 1 |
| A restrictive policy seals the runtime and wraps argv | `test_backend.py` | 1 |
| `expose` refuses while sealed | `test_backend.py` | 1 |
| `active_network` reports only what is applied | `test_backend.py` | 1 |

So **28 tests** assert nothing in CI, all of them isolation-gated — not 24 isolation plus
28 glue. **A green CI run still says nothing about whether the sandbox isolates
anything.** Verify that on a host where `unshare --user --map-root-user true` succeeds,
or read `docs/preflight_outputs/rootless_isolation.txt`. Observed in the
failing run that caught the namespace limit:

```
IsolationUnavailable: rootless network isolation is unavailable on this host
(unshare=True, user_ns=False, net_ns=False)
```

Consequence: all the real isolation tests are skip-marked on the probed capability and
therefore skip in CI. The same commit measured in both places, SHAs attached because the
whole point is that these two numbers describe one tree and not two:

Compared on trees that collect the same 1577 tests, so the gap is the isolation gap and
nothing else:

| Where | Result | SHA |
| :-- | :-- | :-- |
| GitHub runner (no user namespaces), CI run `48753967994` (`push`) | `1548 passed, 29 skipped` | `8c79ff7` |
| A host that has them, `uv` on `PATH` | `1576 passed, 1 skipped` | `947247b` |

`1576 − 1548 = 28` passes, `29 − 1 = 28` skips: **the 28 isolation-gated tests of the
second table, exactly.**

> **Why that row is pinned to `8c79ff7` and not to the earlier `b4c0e55` — a worked
> example of why counts carry SHAs.** CI run `48740235367` measured
> `1545 passed, 29 skipped @ b4c0e55`. Comparing *that* against the host's `1576` gives
> 31, not 28, and a reader would reasonably conclude the isolation gap is 31 tests. It is
> not: `b4c0e55` predates #29, which took `tests/test_withheld_placement.py` from 24
> tests to 27. That run started at `07:54:49`; #29 landed at `08:00:47`, six minutes
> later. Collected totals prove the trees differ — 1574 at `b4c0e55`, 1577 at `947247b` —
> so `31 = 28 isolation + 3 from #29`. The later run `48753967994` sits on a base that
> includes #29 and collects 1577, which is why it is the honest comparison. Two correct
> measurements, one wrong conclusion, and the only thing that distinguishes them is
> *when*.

The gap is exactly the 28 isolation tests in the second table of §12.9a. What CI does
check of §12.9 is the policy that holds everywhere: argument validation, the
refuse-rather-than-degrade rules, and `child_env`.

(Two earlier versions of this line were wrong in instructive ways. The first read "51
skipped there against 29 locally" — both figures predated the `verifiers` group landing
in #7. The second paired `1545` with `1570` and called them "the same commit"; they were
`c8cee1a` and `1fde821`. That is precisely the ambiguity this document now avoids by
quoting a SHA with every count.)

That failing run also exposed a real bug of my own, worth recording because the shape
recurs: two tests documented as "unit-level, so the policy is checked even where
namespaces are unavailable" still called the real `Sandbox(...)` constructor, which
raised on the runner. The fix was not to special-case the tests but to reorder
`__post_init__` so **argument validation runs before host-capability checks** — a
relative `task_view` path is a caller bug and must raise the same `ValueError` on every
machine, rather than having the API's contract depend on what the host supports. The
genuinely host-independent tests now pass a synthetic `IsolationSupport`, and the whole
module was re-run against a simulated runner with user namespaces disabled to prove it:
**`14 passed, 24 skipped, 0 failed @ 947247b`**. (This read `15 passed, 22 skipped` when
first written; the module has gained the two regression tests described in §12.9 since,
which is exactly why the SHA belongs next to the number.)

To verify the isolation claims, run `tests/test_sandbox.py` on a host with user
namespaces (`unshare --user --map-root-user true` succeeding is the check) — or read
`docs/preflight_outputs/rootless_isolation.txt`, which is the captured before/after.

#### The Gate 2B consequence, for the compiler agent

Isolated grading is still unavailable, so Layer 2 runs in `mode="shared"` — the grader
and the solver share one filesystem *view*. With `task_view` set, that view no longer
contains the host, so the practical exposure is gone; but the guarantee is still
**"withheld by placement"**, not "withheld by isolation". Two rules follow, and they
hold regardless of how good the sandbox gets:

1. **Never place withheld assertions, expected-state fixtures or gold answers inside a
   `task_view` path.** Stage them with `Task.stage_verifier`, which exists to prepare
   trusted verifier-only inputs after artifacts are restored.
2. **Never declare them in `TaskData.artifacts`** — artifacts are collected and handed
   onward, and §9.6 shows `best-of-n-judge` passing collected artifacts to a judge.

With those two held, Gate 2B is sound on this backend. Without them it is not, and no
amount of namespace work fixes it.
