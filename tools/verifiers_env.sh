#!/usr/bin/env bash
# Create (or refresh) the SEPARATE virtualenv the `verifiers` integration tests need, and
# run them in it.
#
# Why a second venv rather than an extra. `neatlogs` (a core dependency, Workload 1's
# Neatlogs instrumentation) and `verifiers` are transitively INCOMPATIBLE:
#
#   neatlogs  -> openinference-instrumentation-autogen-agentchat -> autogen-core
#                                                    -> protobuf>=5.29.3,<5.30
#   verifiers -> prime-sandboxes                     -> protobuf>=6.31.1
#
# `uv lock` has no solution when both are in one resolution, so the `verifiers` extra could
# not stay in pyproject.toml -- with it there, even the base `uv sync --locked` failed.
# `[tool.uv] conflicts` cannot express a conflict against a *core* dependency, and moving
# `neatlogs` out of the core dependencies would change Agent 1's invocation and break
# tests/ops_sql_agent, which imports it at module scope.
#
# So: `nl2vf` is installed here WITHOUT its dependencies, alongside `verifiers` and the few
# libraries the compiler and reward modules actually import. The 19 tests in
# tests/test_compiled_taskset_vf.py skip in the base environment and run here.
#
# Usage:
#   tools/verifiers_env.sh                 # create/refresh, then run the gated tests
#   tools/verifiers_env.sh --shell         # just print the venv path and exit
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

VENV=${NL2VF_VERIFIERS_VENV:-.venv-verifiers}
VERIFIERS_SHA=${VERIFIERS_SHA:-613f98a0281d89d0538d2f6134cf004cd9c507a3}
VERIFIERS_URL="git+https://github.com/PrimeIntellect-ai/verifiers.git@${VERIFIERS_SHA}"

command -v uv >/dev/null 2>&1 || { echo "uv not on PATH" >&2; exit 1; }

if [ ! -d "$VENV" ]; then
  uv venv --python 3.12 "$VENV" >&2
fi

# `--no-deps` for nl2vf is the whole point: its dependency list includes neatlogs, which
# cannot coexist with verifiers here.
VIRTUAL_ENV="$VENV" uv pip install --quiet --no-deps -e . >&2
VIRTUAL_ENV="$VENV" uv pip install --quiet "$VERIFIERS_URL" pytest pyyaml typer jsonschema >&2

if [ "${1:-}" = "--shell" ]; then
  echo "$VENV"
  exit 0
fi

echo "running the verifiers-gated integration tests in $VENV" >&2
exec "$VENV/bin/python" -m pytest tests/test_compiled_taskset_vf.py "$@"
