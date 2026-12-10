"""Plugin shim so ``verifiers`` can resolve the harness id ``nl2vf-harness``.

``verifiers``' plugin loader normalizes a harness id to a module name
(``nl2vf-harness`` -> ``nl2vf_harness``) and imports it as a **top-level** module, first
under ``verifiers.v1.harnesses.`` and then bare. A module nested inside the ``nl2vf``
package therefore cannot be addressed by id, which is why this file exists at the repo
root rather than under ``nl2vf/``.

The loader also requires exactly one ``Harness`` subclass exported via ``__all__``.

The implementation lives in :mod:`nl2vf.runtime.harness`; this module only re-exports
it, and needs the optional ``verifiers`` extra (``uv sync --extra verifiers``).
"""

from __future__ import annotations

from nl2vf.runtime.harness import Nl2vfHarness

__all__ = ["Nl2vfHarness"]
