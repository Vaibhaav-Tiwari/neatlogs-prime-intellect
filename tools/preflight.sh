#!/usr/bin/env bash
# nl2vf pre-flight environment check.
#
# Re-verifies every external surface that docs/PREFLIGHT.md pins. Exits
# non-zero with a clear message on the FIRST failure, so CI output points at
# one thing to fix.
#
# Usage:
#   tools/preflight.sh                 # full check
#   tools/preflight.sh --skip-network  # skip everything that needs the network
#
# Environment:
#   VERIFIERS_DIR  path to the verifiers checkout       (default: vendor/verifiers)
#   VERIFIERS_SHA  expected verifiers commit            (default: the pinned SHA)
#   NEATLOGS_PROJECT_AUTH_KEY  required for the MCP reachability check;
#                              read from .env if present.

set -uo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

VERIFIERS_DIR=${VERIFIERS_DIR:-vendor/verifiers}
VERIFIERS_SHA=${VERIFIERS_SHA:-613f98a0281d89d0538d2f6134cf004cd9c507a3}
NEATLOGS_MCP_URL=${NEATLOGS_MCP_URL:-https://ingest.neatlogs.com/mcp}

SKIP_NETWORK=0
for arg in "$@"; do
  case "$arg" in
    --skip-network) SKIP_NETWORK=1 ;;
    -h|--help) sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $arg (try --help)" >&2; exit 2 ;;
  esac
done

CHECKS=0

pass() { CHECKS=$((CHECKS + 1)); printf '  \033[32mok\033[0m    %s\n' "$1"; }
skip() { printf '  \033[33mskip\033[0m  %s\n' "$1"; }

# die <what failed> <why / how to fix>
die() {
  printf '\n\033[31mPREFLIGHT FAILED\033[0m: %s\n' "$1" >&2
  printf '  fix: %s\n' "$2" >&2
  exit 1
}

section() { printf '\n\033[1m%s\033[0m\n' "$1"; }

# ---------------------------------------------------------------- toolchain --

section "Toolchain"

command -v python3 >/dev/null 2>&1 \
  || die "python3 not found on PATH" "install Python 3.12"

PY_VERSION=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null) \
  || die "python3 present but could not report its version" "check the python3 install"
[ "$PY_VERSION" = "3.12" ] \
  || die "python3 is $PY_VERSION, expected 3.12" \
         "nl2vf pins Python 3.12 (verifiers Harbor extras need >=3.12; neatlogs needs <3.15). Use python3.12."
pass "python 3.12 ($(python3 -c 'import sys; print(sys.version.split()[0])'))"

# uv may be installed but not yet on PATH in a fresh shell.
if ! command -v uv >/dev/null 2>&1; then
  [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 \
  || die "uv not found on PATH" \
         "curl -LsSf https://astral.sh/uv/install.sh | sh  (then: export PATH=\"\$HOME/.local/bin:\$PATH\")"

UV_VERSION=$(uv --version 2>/dev/null | awk '{print $2}')
python3 - "$UV_VERSION" <<'PYEOF' || die "uv is $(uv --version 2>/dev/null | awk '{print $2}'), but verifiers requires uv >= 0.11.1" "upgrade with: uv self update"
import sys
def parts(v):
    out = []
    for piece in v.split("."):
        digits = "".join(c for c in piece if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out + [0, 0])[:3]
sys.exit(0 if parts(sys.argv[1]) >= (0, 11, 1) else 1)
PYEOF
pass "uv $UV_VERSION (>= 0.11.1, required by verifiers)"

command -v docker >/dev/null 2>&1 \
  || die "docker not found on PATH" \
         "Docker is required for container runtimes (Tier 2 Compose worlds, and the best-of-n-judge judge runtime)"
pass "docker $(docker --version 2>/dev/null | awk '{print $3}' | tr -d ,)"

command -v node >/dev/null 2>&1 \
  || die "node not found on PATH" "install Node.js 22 or 24 (neatlogs-cli requires it)"
NODE_MAJOR=$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null)
[ -n "$NODE_MAJOR" ] && [ "$NODE_MAJOR" -ge 22 ] 2>/dev/null \
  || die "node is $(node --version 2>/dev/null), expected >= 22" "neatlogs-cli requires Node.js 22 or 24"
pass "node $(node --version)"

# ---------------------------------------------------------------- verifiers --

section "verifiers (pinned)"

[ -d "$VERIFIERS_DIR/.git" ] \
  || die "no verifiers checkout at $VERIFIERS_DIR" \
         "git clone https://github.com/PrimeIntellect-ai/verifiers.git $VERIFIERS_DIR && git -C $VERIFIERS_DIR checkout $VERIFIERS_SHA"

ACTUAL_SHA=$(git -C "$VERIFIERS_DIR" rev-parse HEAD 2>/dev/null)
[ "$ACTUAL_SHA" = "$VERIFIERS_SHA" ] \
  || die "verifiers is at ${ACTUAL_SHA:-<unknown>}, expected the pinned $VERIFIERS_SHA" \
         "git -C $VERIFIERS_DIR fetch origin && git -C $VERIFIERS_DIR checkout $VERIFIERS_SHA  (or set VERIFIERS_SHA to re-pin deliberately, and update docs/PREFLIGHT.md)"
pass "verifiers commit $VERIFIERS_SHA"

[ -d "$VERIFIERS_DIR/.venv" ] \
  || die "verifiers has no .venv at $VERIFIERS_DIR/.venv" "(cd $VERIFIERS_DIR && uv sync)"
pass "verifiers .venv present"

# The spec's import path is verifiers.v1, NOT verifiers. See PREFLIGHT.md 9.4.
(cd "$VERIFIERS_DIR" && uv run --no-sync python -c 'import verifiers.v1 as vf' >/dev/null 2>&1) \
  || die "'import verifiers.v1 as vf' failed inside $VERIFIERS_DIR" \
         "(cd $VERIFIERS_DIR && uv sync)   # note: 'import verifiers as vf' is an empty namespace by design"
pass "import verifiers.v1 as vf"

# Required binaries.
for bin in vf-validate vf-run vf-debug; do
  [ -x "$VERIFIERS_DIR/.venv/bin/$bin" ] \
    || die "$bin is missing from $VERIFIERS_DIR/.venv/bin" \
           "(cd $VERIFIERS_DIR && uv sync) -- [project.scripts] should declare vf-run, vf-validate and vf-debug"
  pass "$bin present"
done

# Binaries that must NOT exist. vf-gepa never existed (PREFLIGHT.md 9.1); the
# other three are deprecated and the spec forbids generating them. If one shows
# up, verifiers changed and the spec's assumptions need re-review.
for bin in vf-gepa vf-eval vf-replay vf-init; do
  if [ -x "$VERIFIERS_DIR/.venv/bin/$bin" ]; then
    die "$bin now EXISTS in $VERIFIERS_DIR/.venv/bin, but docs/PREFLIGHT.md records it as absent" \
        "verifiers has changed upstream: re-run the pre-flight audit and update docs/PREFLIGHT.md (sections 2 and 9.1) before relying on it"
  fi
done
pass "vf-gepa / vf-eval / vf-replay / vf-init correctly absent"

# Load-bearing API facts that PREFLIGHT.md asserts.
(cd "$VERIFIERS_DIR" && uv run --no-sync python - <<'PYEOF' >/dev/null 2>&1) \
  || die "verifiers API no longer matches docs/PREFLIGHT.md section 3" \
         "run: (cd $VERIFIERS_DIR && uv run python -c 'import verifiers.v1 as vf; print(vf.ARTIFACTS_DIR)') and re-audit sections 3 and 9 of docs/PREFLIGHT.md"
import sys
import verifiers.v1 as vf

# Artifact dir is /logs/artifacts, not /workspace/artifacts (PREFLIGHT.md 9.2).
assert vf.ARTIFACTS_DIR == "/logs/artifacts", vf.ARTIFACTS_DIR

# ScoringConfig really accepts mode="isolated".
assert vf.ScoringConfig(mode="isolated").mode == "isolated"

# Symbols the compiler and rewards agents emit against.
for name in (
    "Taskset", "Toolset", "Harness", "ScoringConfig", "TaskData", "TaskConfig",
    "TasksetConfig", "Task", "ServicesSpec", "ComposeSpec",
    "NetworkPolicyConfig", "reward", "metric", "stop", "intercept", "tool",
    "Trace", "ModelCall", "Runtime", "TraceTask", "AgentInfo", "MessageNode",
):
    getattr(vf, name)

# Methods the gates call.
for name in ("rescore", "deployment_spec", "setup", "finalize", "score", "validate",
             "stage_verifier", "grading_task"):
    assert hasattr(vf.Task, name), name
assert hasattr(vf.Taskset, "load")
assert hasattr(vf.Runtime, "run")
# The spec forbids Runtime.run_program; it must stay absent.
assert not hasattr(vf.Runtime, "run_program")

# Toolset has no `colocated` option (PREFLIGHT.md 9.3).
assert "colocated" not in vf.ToolsetConfig.model_fields

# The three built-in envs the spec relies on.
import importlib
for mod in ("user_sim", "best_of_n_judge", "agentic_judge"):
    importlib.import_module(f"verifiers.v1.envs.{mod}")

# The interception server lives under verifiers.v1.interception.
from verifiers.v1.interception import InterceptionServer  # noqa: F401
from verifiers.v1.clients import TrainClient  # noqa: F401
PYEOF
pass "verifiers API matches PREFLIGHT.md (ARTIFACTS_DIR=/logs/artifacts, isolated scoring, built-in envs, no run_program)"

# ------------------------------------------------------------------ neatlogs --

section "Neatlogs SDK"

NL_PY=${NL_PY:-}
if [ -z "$NL_PY" ]; then
  for candidate in "$REPO_ROOT/.venv/bin/python" /tmp/nl/nlvenv/bin/python; do
    [ -x "$candidate" ] && NL_PY="$candidate" && break
  done
fi
[ -n "$NL_PY" ] || NL_PY=python3

if "$NL_PY" -I -c 'import neatlogs' >/dev/null 2>&1; then
  NL_VERSION=$("$NL_PY" -I -c 'import neatlogs; print(neatlogs.__version__)' 2>/dev/null)
  pass "neatlogs SDK imports (version $NL_VERSION, interpreter $NL_PY)"

  "$NL_PY" -I - <<'PYEOF' >/dev/null 2>&1 \
    || die "the neatlogs SDK API no longer matches docs/PREFLIGHT.md section 6" \
           "re-audit section 6 of docs/PREFLIGHT.md against the installed neatlogs version"
import inspect
import neatlogs

for name in ("init", "wrap", "span", "log", "flush", "shutdown",
             "current_trace_id", "get_delivery_diagnostics", "identify"):
    assert callable(getattr(neatlogs, name)), name

# capture_logs is an init kwarg, defaulting to False (invariant 4).
params = inspect.signature(neatlogs.init).parameters
assert "capture_logs" in params
assert params["capture_logs"].default is False

# The Python eval task runner must exist, or the bench plan has to use the JS
# bridge instead (PREFLIGHT.md 9.13).
from neatlogs.evals.cli import main  # noqa: F401
from neatlogs.evals import run_eval, EvalContext  # noqa: F401
PYEOF
  pass "neatlogs API matches PREFLIGHT.md (capture_logs kwarg, neatlogs.evals.cli:main present)"
else
  die "the neatlogs Python SDK is not importable with $NL_PY" \
      "uv pip install neatlogs   (or set NL_PY to an interpreter that has it)"
fi

# ------------------------------------------------------------------- network --

section "Neatlogs MCP reachability"

if [ "$SKIP_NETWORK" = "1" ]; then
  skip "network checks disabled via --skip-network"
else
  # Load credentials from .env if the key is not already exported.
  if [ -z "${NEATLOGS_PROJECT_AUTH_KEY:-}" ] && [ -f .env ]; then
    set -a; . ./.env; set +a
  fi

  if [ -z "${NEATLOGS_PROJECT_AUTH_KEY:-}" ]; then
    die "NEATLOGS_PROJECT_AUTH_KEY is not set and .env does not define it" \
        "copy .env.example to .env and fill in NEATLOGS_PROJECT_AUTH_KEY (the SDK project key -- the only credential accepted by both ingest and MCP; see docs/PREFLIGHT.md section 8.5)"
  fi

  command -v curl >/dev/null 2>&1 || die "curl not found on PATH" "install curl"

  MCP_BODY='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"nl2vf-preflight","version":"0.1.0"}}}'
  MCP_OUT=$(mktemp)
  trap 'rm -f "$MCP_OUT"' EXIT

  MCP_CODE=$(curl -sS --max-time 30 -o "$MCP_OUT" -w '%{http_code}' -X POST "$NEATLOGS_MCP_URL" \
    -H "Authorization: Bearer $NEATLOGS_PROJECT_AUTH_KEY" \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d "$MCP_BODY" 2>/dev/null)

  case "$MCP_CODE" in
    200) : ;;
    401|403)
      die "Neatlogs MCP rejected NEATLOGS_PROJECT_AUTH_KEY (HTTP $MCP_CODE) at $NEATLOGS_MCP_URL" \
          "the MCP server wants the SDK *project* key as a Bearer token -- not the org id and not the nlw_ ingest key (docs/PREFLIGHT.md section 8.5)" ;;
    000)
      die "could not reach the Neatlogs MCP server at $NEATLOGS_MCP_URL" \
          "check network egress, or re-run with --skip-network" ;;
    *)
      die "Neatlogs MCP returned HTTP $MCP_CODE at $NEATLOGS_MCP_URL" \
          "inspect the response, or re-run with --skip-network" ;;
  esac

  grep -q '"serverInfo"' "$MCP_OUT" \
    || die "Neatlogs MCP answered HTTP 200 but without a serverInfo handshake" \
           "the MCP protocol version may have changed; re-audit docs/PREFLIGHT.md section 7"
  pass "Neatlogs MCP initialize OK ($NEATLOGS_MCP_URL)"
fi

# ------------------------------------------------------- container-free exec --

section "Container-free execution (docs/PREFLIGHT.md section 12)"

# A container runtime is NOT required, but knowing which path is available up front
# saves a confusing failure later. Reported, never fatal: a host without user
# namespaces can still run everything except Tier 4 enforcement.
if docker ps >/dev/null 2>&1; then
  pass "docker is usable: --runtime.type docker is available"
else
  skip "docker socket present but not usable by this user (expected in an AO sandbox)"
fi

if [ -n "${PRIME_API_KEY:-}" ]; then
  pass "PRIME_API_KEY is set: --runtime.type prime is available"
else
  skip "PRIME_API_KEY unset: isolated grading (Gate 2B) and the real third-party agent
        harnesses stay unavailable -- see docs/PREFLIGHT.md sections 12.2.1 and 12.4"
fi

# The project's own interpreter, which is a different thing from NL_PY (that one just
# needs the neatlogs SDK, which the project venv deliberately does not carry).
PROJECT_PY=${PROJECT_PY:-}
if [ -z "$PROJECT_PY" ]; then
  for candidate in "$REPO_ROOT/.venv/bin/python" python3; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import nl2vf' >/dev/null 2>&1; then
      PROJECT_PY="$candidate"
      break
    fi
  done
fi

if [ -n "$PROJECT_PY" ] && "$PROJECT_PY" -c 'import nl2vf.runtime.sandbox' >/dev/null 2>&1; then
  ISOLATION=$("$PROJECT_PY" - <<'PYEOF'
from nl2vf.runtime.sandbox import isolation_support

support = isolation_support()
print(
    f"egress_denial={support.can_deny_egress} "
    f"route_allowlist={support.can_allowlist_routes} "
    f"filesystem={support.can_isolate_filesystem}"
)
PYEOF
)
  case "$ISOLATION" in
    *egress_denial=True*route_allowlist=True*)
      pass "rootless isolation available ($ISOLATION): Tier 4 is enforceable via
        --runtime.type custom --runtime.import-path nl2vf.runtime.backend.RootlessBackend" ;;
    *)
      skip "rootless isolation unavailable ($ISOLATION): Tier 4 stays DEGRADED --
        tool implementations must be hermetic by construction" ;;
  esac
else
  skip "nl2vf.runtime.sandbox not importable (run 'uv sync' in the repo first)"
fi

# --------------------------------------------------------------------- done --

printf '\n\033[32mPREFLIGHT OK\033[0m — %d checks passed.\n' "$CHECKS"
printf 'Ground truth: docs/PREFLIGHT.md   Raw captures: docs/preflight_outputs/\n'
printf 'Packaging check (needs network): tools/check_wheel_install.sh\n'
printf 'Reproduce CI test rendering: FORCE_COLOR=1 uv run pytest -q\n'
if [ "$SKIP_NETWORK" != "1" ]; then
  printf '\nReminder: the Neatlogs Public API (datasets/experiments/evals) is still\n'
  printf 'blocked -- it needs a service-account token. See BLOCKERS 10.1.\n'
fi
