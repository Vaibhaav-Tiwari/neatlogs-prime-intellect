"""Where a READABLE scenario label may appear, and where it may never (SPEC.md §9.26, §5.F).

:attr:`~nl2vf.validation.bands.ScenarioBand.scenario_name` exists because a human record has
to be readable: §9.25 requires saturated scenarios to be recorded in the funnel and routed to
``research_log/uncompilable_taxonomy.md``, and a heading reading
``### scn_9f2c1a... — Gate 6 saturated`` satisfies the letter of that while defeating its
purpose. An unreadable record is not a record.

What makes the split principled rather than convenient is that the readable side is confined.
``refund_window_boundary_day_31`` states the failure mode outright, so it must never reach
anything that *learns*. Two boundaries, not one:

**Solver-visible** -- the emitted package, every ``task_view`` path, ``TaskData`` and
``TaskData.artifacts``. Watched by :mod:`nl2vf.validation.placement`, which refuses
``scenario_name`` outright (it unions in PR #29's ``SOLVER_UNSAFE_FIELDS``).

**Optimizer-visible** -- and this is the half a placement scan does not watch, because it is
not a filesystem question. SPEC.md §5.F gives each variant a different diet:

* **B1** receives *only* the Neatlogs incident brief (``triage_get`` /
  ``triage_get_investigation``) and patches ``harness_spec.yaml`` from it;
* **B2** evolves the system prompt against compile-split reward signals;
* **B3** mutates all four inference-time surfaces in ``harness_spec.yaml``;
* **B4** reranks on production-observable Layer 1 signals plus an **answer-blind** judge.

A band report or a taxonomy heading is not a file any of them reads today. But if one ever
becomes an optimizer input -- a brief enriched with "the saturated scenarios are X, Y, Z", a
judge context carrying the funnel, a prompt mutated to mention a scenario name -- the readable
label leaks by a route no filesystem scan is looking at, and the §6 numbers would be measuring
an optimizer that was told the answer. The leak would also be *invisible*: every placement
check would still pass.

So this module is the check to call at that boundary, and :func:`assert_labels_absent` exists
to be called by Subsystem F when it is built rather than discovered as a gap afterwards. The
boundary is pinned now, while it is fresh, instead of being rediscovered by whoever first
writes a prompt mutator.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence

from nl2vf.validation.placement import oracle_leakage

__all__ = [
    "OPTIMIZER_VISIBLE_SURFACES",
    "assert_optimizer_input_clean",
    "ReadableLabelLeak",
    "assert_labels_absent",
    "default_labels",
    "readable_label_leakage",
]

OPTIMIZER_VISIBLE_SURFACES: Mapping[str, str] = {
    "b1_incident_brief": (
        "Variant B1's only input: the Neatlogs incident brief from triage_get / "
        "triage_get_investigation. A brief that named the saturated scenarios would hand B1 "
        "the failure modes in prose."
    ),
    "b2_prompt_population": (
        "Variant B2's evolving system prompt and its compile-split reward signals. A mutated "
        "prompt that mentions a scenario name has been told the answer."
    ),
    "b3_harness_surfaces": (
        "Variant B3's four inference-time surfaces in harness_spec.yaml -- system prompt, "
        "tool schemas/descriptions, pre-tool validators, exemplars. All four are "
        "model-facing by definition (invariant 1)."
    ),
    "b4_candidate_view": (
        "Variant B4's reranking inputs: production-observable Layer 1 signals and an "
        "ANSWER-BLIND judge context. Invariant 3 is explicit that B4 may read neither Layer 2 "
        "withheld assertions nor anything equivalent -- and a scenario name is equivalent."
    ),
    "optimizer_report_input": (
        "Any gauntlet output fed back to an optimizer: a funnel report, a band report, a "
        "taxonomy entry. These are human records and are not optimizer inputs today; this "
        "entry exists so that making one an input is a deliberate act that fails this check."
    ),
}
"""The surfaces a readable scenario label must never reach, and why for each.

Enumerated rather than left as "anything an optimizer sees", because a named surface is one
someone can check against and an unnamed one is one everybody assumes somebody else checked.
"""


class ReadableLabelLeak(RuntimeError):
    """A readable scenario label reached a surface that learns from it.

    Fatal rather than reported. A solver or optimizer that has been told the failure mode
    invalidates the §6 comparison it feeds -- the number would measure an agent that was
    given the answer, which is worse than a missing number because it looks like a result.
    """


def _as_text(payload: object) -> str:
    """Flatten any payload to searchable text, structure included.

    JSON first so nested keys and values are covered; ``str()`` as the fallback for objects
    that do not serialize. A label hidden three levels down in a dict leaks exactly as much
    as one at the top, so the search must not depend on shape.
    """
    if isinstance(payload, str):
        return payload
    try:
        return json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError):  # pragma: no cover - default=str covers almost everything
        return str(payload)


def readable_label_leakage(payload: object, labels: Iterable[str]) -> list[str]:
    """Which readable labels appear anywhere in ``payload``. Empty means clean.

    Matched on a word boundary rather than as a bare substring, so a label is found whether
    it arrives as a key, a value, or a sentence mentioning it -- while a *shorter* label that
    happens to be a prefix of a longer one does not produce a phantom hit.
    """
    text = _as_text(payload)
    found = [
        label
        for label in sorted({item for item in labels if item and item.strip()})
        if re.search(rf"\b{re.escape(label)}\b", text)
    ]
    return found


def default_labels() -> tuple[str, ...]:
    """Every readable scenario label in the measured corpus. The default for a caller.

    Resolved lazily so this module stays importable on its own, and so a caller does not have
    to know which labels exist in order to be protected from them. Subsystem F should not be
    in the business of enumerating scenario names -- being handed that list is how it would
    acquire the very thing this boundary exists to keep away from it.
    """
    from nl2vf.validation.corpus import scenario_names

    return tuple(sorted(scenario_names().values()))


def assert_labels_absent(
    payload: object,
    *,
    labels: Sequence[str] | None = None,
    context: str,
) -> None:
    """Raise if any readable scenario label reached ``payload``.

    The function Subsystem F calls before handing anything to B1's brief, B2/B3's harness
    mutation, or B4's judge context -- and before feeding any gauntlet output back into an
    optimizer.

    Args:
        payload: the structure about to cross the boundary.
        labels: the readable scenario names that must not be in it. **Optional**: omitted, it
            defaults to :func:`default_labels`, the measured corpus. Optional on purpose --
            an optimizer module should be able to call this without first obtaining a list of
            scenario names, since obtaining that list is itself the thing being prevented.
        context: which surface this is, ideally a key of
            :data:`OPTIMIZER_VISIBLE_SURFACES`, so the error names the boundary crossed. An
            unrecognised value still works and gets a generic reason rather than raising --
            a guard that refused an unfamiliar context string would be a guard that fails
            closed against its own caller, and the caller is the one being protected.

    Raises:
        ReadableLabelLeak: a label is present.
    """
    leaked = readable_label_leakage(payload, labels if labels is not None else default_labels())

    # Privileged/oracle FIELD names as well as readable labels. The function keeps its
    # narrower name because five call sites in nl2vf/optimize already use it, and broadening
    # what it refuses cannot weaken any of them -- every payload it accepted before, it still
    # accepts. Naming it `assert_labels_absent` while it also refuses `ground_truth_report`
    # is a small dishonesty in the name; renaming it and breaking the call sites would be a
    # larger one in the behaviour, because a guard nobody calls refuses nothing.
    # `assert_optimizer_input_clean` is the honest alias for new callers.
    privileged = oracle_leakage(payload)
    if not leaked and not privileged:
        return
    why = OPTIMIZER_VISIBLE_SURFACES.get(context, "an optimizer- or solver-visible surface")
    if privileged and not leaked:
        raise ReadableLabelLeak(
            f"privileged manifest field(s) {privileged} reached {context!r}. {why} These are "
            f"the Layer 2 oracle itself (SPEC.md §9.26), so an optimizer that reads one has "
            f"been handed the graded answer rather than a signal to optimize against -- and "
            f"for Variant B4 specifically that voids invariant 3 rather than weakening it. "
            f"Only trace ids, scenario, seed, pairing metadata, trace_class and agent_id may "
            f"propagate; use nl2vf.contracts.solver_safe_mapping() to filter."
        )
    raise ReadableLabelLeak(
        f"readable scenario label(s) {leaked} reached {context!r}. {why} A name like "
        f"'refund_window_boundary_day_31' states the failure mode outright, so an agent that "
        f"reads it has been told the answer and every §6 number drawn from it measures the "
        f"wrong thing. Join on the OPAQUE id from nl2vf.contracts.derive_scenario_id(); the "
        f"readable label belongs only in human records under research_log/, which no solver "
        f"and no optimizer reads."
    )


def assert_optimizer_input_clean(
    payload: object,
    *,
    labels: Sequence[str] | None = None,
    context: str,
) -> None:
    """Honest alias for :func:`assert_labels_absent`, which refuses more than its name says.

    Both reject readable scenario labels **and** privileged manifest fields. The older name
    is kept working because ``nl2vf/optimize`` already calls it from five surfaces, and a
    guard nobody calls refuses nothing; new callers should prefer this one, whose name
    matches the behaviour.
    """
    assert_labels_absent(payload, labels=labels, context=context)
