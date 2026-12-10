"""nl2vf: Neatlogs-to-verifiers incident compiler and zero-GPU agent optimization loop.

The shared contract surface lives in :mod:`nl2vf.contracts` (invariant 7), the holdout
firewall in :mod:`nl2vf.firewall` (invariant 2) and the single harness artifact loader in
:mod:`nl2vf.harness` (invariant 1). Subsystem packages are owned by other agents; see
``SPEC.md`` §4 for the ownership map.
"""

from nl2vf.contracts import SCHEMA_VERSION

__all__ = ["SCHEMA_VERSION", "__version__"]

__version__ = "0.1.0"
