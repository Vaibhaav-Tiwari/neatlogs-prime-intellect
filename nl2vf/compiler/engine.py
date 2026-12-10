"""The engine digest: which code a compiled plan's meaning depends on.

A compiled taskset is a scientific artifact. The same package must keep meaning the same
thing, or a number measured against it last week and a number measured today are not
comparable -- and nothing about the package would show that. So every emitted manifest
records a digest of the ``nl2vf`` modules that *interpret* a plan, and loading refuses on a
mismatch (overridably, loudly: see
:attr:`nl2vf.compiler.runtime_support.NL2VFTasksetConfig.require_engine_digest`).

This lives in its own module, with no imports beyond the standard library, for one specific
reason: it is needed by :mod:`nl2vf.compiler.emit`, and ``emit`` must stay importable without
``verifiers``. That is what lets the whole compile-and-score path -- and therefore the
adversarial reward tests -- run from a clean clone with no extras installed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["ENGINE_MODULES", "engine_digest", "engine_root"]

ENGINE_MODULES: tuple[str, ...] = (
    "nl2vf/compiler/plan.py",
    "nl2vf/compiler/world.py",
    "nl2vf/compiler/faults.py",
    "nl2vf/compiler/toolkit.py",
    "nl2vf/compiler/schema_guard.py",
    "nl2vf/compiler/runtime_support.py",
    "nl2vf/rewards/withheld.py",
    "nl2vf/rewards/layer1.py",
    "nl2vf/rewards/layer2.py",
    "nl2vf/rewards/layer3.py",
    "nl2vf/rewards/scoring.py",
    "nl2vf/rewards/antihack.py",
    "nl2vf/rewards/trace_view.py",
)
"""The modules whose behaviour a compiled plan depends on.

Explicit rather than a directory walk, so adding a module to the set is a decision someone
made. Note what is *absent*: :mod:`nl2vf.compiler.synthesize`,
:mod:`nl2vf.compiler.emit`, :mod:`nl2vf.compiler.pipeline` and the recipes. Those decide what
a plan *contains*, which is already captured in the plan itself and in the manifest's
``harness_spec_digest`` -- changing them cannot alter the meaning of a plan already on disk.
Including them would make every compiler change invalidate every emitted package, and a
tripwire that fires constantly is a tripwire people turn off.
"""


def engine_root() -> Path:
    """The directory the paths in :data:`ENGINE_MODULES` are relative to.

    Resolved from the installed :mod:`nl2vf` package, so the digest is computable from a
    wheel as well as from a source checkout.
    """
    import nl2vf

    return Path(nl2vf.__file__).resolve().parent.parent


def engine_digest() -> str:
    """SHA-256 over the engine modules, in :data:`ENGINE_MODULES` order.

    Each file's path is hashed alongside its bytes, separated by NULs, so renaming a module
    changes the digest even if its contents do not -- and a module that is missing entirely
    hashes as a distinct marker rather than being skipped.
    """
    root = engine_root()
    hasher = hashlib.sha256()
    for relative in ENGINE_MODULES:
        path = root / relative
        hasher.update(relative.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes() if path.is_file() else b"<missing>")
        hasher.update(b"\0")
    return hasher.hexdigest()
