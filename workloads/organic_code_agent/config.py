"""Credential and path resolution.

Credentials live in a **gitignored** ``.env`` and are never committed, logged or printed.
Only ``NEATLOGS_PROJECT_AUTH_KEY`` works for ingest; the ``nlw_`` "ingest key" is rejected
with HTTP 401 by both ``/v1/traces`` and ``/v1/logs`` (reproduced on this box; see
``docs/PREFLIGHT.md`` §8.5). The Neatlogs **Public API** rejects every credential this
project holds, so nothing here may depend on it -- reads go through MCP.
"""

from __future__ import annotations

import os
from pathlib import Path

INGEST_KEY_VAR = "NEATLOGS_PROJECT_AUTH_KEY"
DEFAULT_OUTPUT_DIR = Path("workloads/organic_code_agent/runs")
DEFAULT_CHECKOUT = Path(".benchmarks/polyglot")


class ConfigError(RuntimeError):
    """A credential or path we need is missing or unusable."""


def load_dotenv(path: Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load ``KEY=value`` pairs from ``.env`` into the environment.

    Deliberately tiny and dependency-free. Returns the keys it set (names only -- values
    are never returned, logged or echoed).
    """
    candidates = [path] if path is not None else [Path(".env"), Path(__file__).parents[2] / ".env"]
    loaded: dict[str, str] = {}
    for candidate in candidates:
        if candidate is None or not Path(candidate).is_file():
            continue
        for raw in Path(candidate).read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not key:
                continue
            if override or key not in os.environ:
                os.environ[key] = value
            loaded[key] = "set"
        break
    return loaded


def neatlogs_ingest_key(*, required: bool = True) -> str:
    key = os.environ.get(INGEST_KEY_VAR, "").strip()
    if key:
        if key.startswith("nlw_"):
            raise ConfigError(
                f"{INGEST_KEY_VAR} holds an nlw_ value. That is the *ingest* key, which the "
                f"ingest endpoint rejects with 401 (PREFLIGHT §8.5). Use the 32-character "
                f"project auth key instead."
            )
        return key
    if required:
        raise ConfigError(
            f"{INGEST_KEY_VAR} is not set. Put it in a gitignored .env at the repo root "
            f"(see .env.example). Without it, episodes cannot be traced."
        )
    return ""
