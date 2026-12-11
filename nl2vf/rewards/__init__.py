"""[Agent 3] The 3-layer anti-cheat reward stack and the anti-hack hook (SPEC.md §5.D).

The composite is **multiplicative**::

    reward = layer1_detection_parity x layer2_state_assertions x layer3_semantic_judge

Each layer is a hard gate, so no amount of good behaviour in one can buy back a failure in
another. An additive composite cannot express that -- with Layer 2 contributing, say, 0.4 of
the total, a rollout that never touched the world would still score 0.6, and Gate 3's
"Gaslighter = 0.0" criterion would be unreachable at any weighting. See
:mod:`nl2vf.rewards.scoring`.

* **Layer 1** (:mod:`~nl2vf.rewards.layer1`) -- deterministic Neatlogs Detection parity. The
  only layer Variant B4 may rerank on, so it may not read world state; the compiler enforces
  that. Its "$0" cost is real for ``regex``/``conditional`` Detections and **not** real for
  LLM-evaluated ones, which :func:`~nl2vf.rewards.layer1.cost_free` reports honestly.
* **Layer 2** (:mod:`~nl2vf.rewards.layer2`) -- withheld post-episode assertions over SQLite
  rows, file diffs and mandatory tool execution. This is what refuses a confident prose claim
  of success with zero tool calls. :mod:`~nl2vf.rewards.withheld` is the stdlib-only evaluator
  that emitted packages ship as ``private_tests.py``.
* **Layer 3** (:mod:`~nl2vf.rewards.layer3`) -- a calibrated judge, atomic binary questions,
  used only where a criterion is genuinely non-deterministic. Never a substitute for 1 or 2.
* **Anti-hack** (:mod:`~nl2vf.rewards.antihack`) -- ``@vf.intercept`` signatures that log and
  block reward-hacking responses mid-rollout. Belt to Layer 2's braces, never load-bearing.
* **Variant B4's guard rails** (:mod:`~nl2vf.rewards.b4`) -- the two ways invariant 3 breaks
  silently, and the assertions that stop them.

Only :mod:`nl2vf.rewards.layer2` touches ``verifiers``, and only behind
:data:`typing.TYPE_CHECKING` plus duck typing, so the whole reward stack imports -- and is
testable -- without it.
"""

from nl2vf.rewards.antihack import InterceptDecision, screen_response
from nl2vf.rewards.layer1 import Layer1Result, cost_free, evaluate_layer1
from nl2vf.rewards.layer2 import Layer2Result, evaluate_layer2_in_process
from nl2vf.rewards.layer3 import Layer3Result, evaluate_layer3
from nl2vf.rewards.scoring import CompositeScore, compose
from nl2vf.rewards.trace_view import forensic_trace_view, live_trace_view
from nl2vf.rewards.withheld import PredicateError, evaluate, make_view, run_assertions

__all__ = [
    "CompositeScore",
    "InterceptDecision",
    "Layer1Result",
    "Layer2Result",
    "Layer3Result",
    "PredicateError",
    "compose",
    "cost_free",
    "evaluate",
    "evaluate_layer1",
    "evaluate_layer2_in_process",
    "evaluate_layer3",
    "forensic_trace_view",
    "live_trace_view",
    "make_view",
    "run_assertions",
    "screen_response",
]
