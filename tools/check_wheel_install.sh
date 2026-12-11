#!/usr/bin/env bash
# Prove the harness id resolves from a NON-EDITABLE install.
#
# `nl2vf_harness.py` sits at the repo root because `verifiers` resolves a harness id to a
# top-level module. That makes it the one file whose packaging cannot be checked by
# importing it: an editable install puts the repo root on `sys.path`, so
# `import nl2vf_harness` succeeds whether or not the wheel ships it.
#
# That is not hypothetical. `[tool.hatch.build.targets.wheel] include` alongside
# `packages` only filters *within* the package roots, so the shim was in the wheel zero
# times, a non-editable install raised ModuleNotFoundError for the harness id, and every
# local check passed regardless. Fixed with `force-include`.
#
# `tests/test_wheel_packaging.py` guards it offline by inspecting the built wheel's
# contents, and runs in the normal suite. This script is the heavier end-to-end form:
# build, install into a throwaway venv, and resolve the id from outside the repo. It
# needs the network (it fetches `verifiers`), which is why it is a script rather than a
# default test.
#
# Usage:  tools/check_wheel_install.sh
# Exits non-zero with a clear message on the first failure.

set -uo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_ROOT"

die() {
  printf '\n\033[31mWHEEL INSTALL CHECK FAILED\033[0m: %s\n' "$1" >&2
  [ "$#" -ge 2 ] && printf '  fix: %s\n' "$2" >&2
  exit 1
}

if ! command -v uv >/dev/null 2>&1; then
  [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 \
  || die "uv is not on PATH" "curl -LsSf https://astral.sh/uv/install.sh | sh"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

printf 'building the wheel...\n'
uv build --wheel --out-dir "$WORK/dist" >/dev/null 2>&1 \
  || die "uv build failed" "run 'uv build --wheel' and read the output"

WHEEL=$(find "$WORK/dist" -name '*.whl' | head -1)
[ -n "$WHEEL" ] || die "no wheel was produced in $WORK/dist"

# Cheap check first, so a packaging regression is reported before the slow install.
python3 -c "
import sys, zipfile
names = zipfile.ZipFile(sys.argv[1]).namelist()
hits = [n for n in names if n.endswith('nl2vf_harness.py')]
if hits != ['nl2vf_harness.py']:
    print(f'nl2vf_harness.py appears {len(hits)} time(s) in the wheel: {hits}')
    raise SystemExit(1)
" "$WHEEL" \
  || die "the wheel does not contain nl2vf_harness.py exactly once" \
         "use [tool.hatch.build.targets.wheel.force-include], not 'include' (which only filters within 'packages')"
printf '  wheel contains nl2vf_harness.py exactly once\n'

printf 'installing into a throwaway venv (non-editable)...\n'
uv venv --python 3.12 "$WORK/venv" >/dev/null 2>&1 || die "could not create a venv"
uv pip install --python "$WORK/venv/bin/python" --quiet \
  "$WHEEL" 'verifiers>=0.5.0,<0.6.0' >/dev/null 2>&1 \
  || die "installing the wheel plus verifiers failed" "check network access and the lockfile"

# Run from OUTSIDE the repo, so the repo root is not on sys.path and cannot mask a
# missing module.
printf 'resolving the harness id from outside the repo...\n'
(
  cd "$WORK" || exit 1
  "$WORK/venv/bin/python" - <<'PYEOF'
import sys

import nl2vf_harness

if "site-packages" not in nl2vf_harness.__file__:
    sys.exit(f"nl2vf_harness resolved from {nl2vf_harness.__file__}, not site-packages")

from verifiers.v1.utils.loaders import harness_class, harness_config_type

harness = harness_class("nl2vf-harness")
config = harness_config_type("nl2vf-harness")
if harness.__name__ != "Nl2vfHarness":
    sys.exit(f"harness id resolved to {harness.__name__}")
if config.__name__ != "Nl2vfHarnessConfig":
    sys.exit(f"config type resolved to {config.__name__}")
print(f"  harness id 'nl2vf-harness' -> {harness.__name__} from {nl2vf_harness.__file__}")
PYEOF
) || die "the harness id did not resolve from a non-editable install" \
         "see docs/PREFLIGHT.md section 12.5 and tests/test_wheel_packaging.py"

printf '\n\033[32mWHEEL INSTALL CHECK OK\033[0m\n'
