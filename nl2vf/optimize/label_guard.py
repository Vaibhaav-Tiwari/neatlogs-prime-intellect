"""The five optimizer-visible surfaces, and the one boundary check they all route through.

Subsystem E owns the boundary. This module owns **the list of places Subsystem F exposes to a
model**, and it deliberately contains *no boundary logic of its own* -- no field list, no
label matcher, no fallback check. It locates
``nl2vf.validation.label_boundary.assert_labels_absent`` and calls it.

That restraint is the point. Four subsystems on this project have restated a shared list
instead of importing it, and one of those omissions let a planted worked solution through a
gate. A boundary is worse to copy than a list, because a private copy *passes* while checking
something subtly different -- so if the real function is missing, this module raises rather
than degrading to a weaker check. An optimizer that cannot verify its surfaces does not get to
run with a comforting warning.

The five surfaces, each of which is Subsystem F's:

1. :attr:`OptimizerSurface.B1_BRIEF` -- the incident brief. B1's coding agent sees only this.
2. :attr:`OptimizerSurface.B2_PROMPT_POPULATION` -- the external ``gepa`` loop's candidates
   and, crucially, the reflective dataset handed to the reflection LM.
3. :attr:`OptimizerSurface.B3_HARNESS_SURFACES` -- the four co-evolved harness surfaces.
4. :attr:`OptimizerSurface.B4_JUDGE_CONTEXT` -- the answer-blind judge's prompt.
5. :attr:`OptimizerSurface.GAUNTLET_FEEDBACK` -- any gauntlet output fed back into an
   optimizer. A *shape* rather than a named thing, and the one most likely to bite later: the
   moment someone wires a ``GateReport`` into a fitness function, gate detail becomes
   optimizer-visible. It is enumerated here before it exists so the call site has somewhere
   to go.

What must never reach any of them: readable scenario labels --
``refund_window_boundary_day_31`` *names the failure mode* -- and the seven privileged
manifest fields, of which ``trajectory`` is the sharpest, because for a passing trace it is a
worked solution with a prose ``final_response``, so a leaked paired-control trajectory makes
an incident task solvable by transcription.

Owner: Agent 5 (Subsystem F). Boundary owner: Agent 4 (Subsystem E).
"""

from __future__ import annotations

import enum
from collections.abc import Sequence

__all__ = [
    "BOUNDARY_CONTEXT",
    "BOUNDARY_IMPORT_PATH",
    "LabelBoundaryUnavailable",
    "OptimizerSurface",
    "assert_surface_clean",
    "boundary_available",
]

BOUNDARY_IMPORT_PATH = "nl2vf.validation.label_boundary.assert_labels_absent"
"""The single sanctioned boundary check. Named as a string so the error can quote it."""


class OptimizerSurface(enum.StrEnum):
    """Every surface Subsystem F exposes to a model. Enumerated so none is checked by memory."""

    B1_BRIEF = "b1_incident_brief"
    B2_PROMPT_POPULATION = "b2_prompt_population"
    B3_HARNESS_SURFACES = "b3_harness_surfaces"
    B4_JUDGE_CONTEXT = "b4_answer_blind_judge_context"
    GAUNTLET_FEEDBACK = "gauntlet_output_fed_into_an_optimizer"


BOUNDARY_CONTEXT: dict[OptimizerSurface, str] = {
    OptimizerSurface.B1_BRIEF: "b1_incident_brief",
    OptimizerSurface.B2_PROMPT_POPULATION: "b2_prompt_population",
    OptimizerSurface.B3_HARNESS_SURFACES: "b3_harness_surfaces",
    OptimizerSurface.B4_JUDGE_CONTEXT: "b4_candidate_view",
    OptimizerSurface.GAUNTLET_FEEDBACK: "optimizer_report_input",
}
"""Our surface names mapped onto Subsystem E's ``OPTIMIZER_VISIBLE_SURFACES`` keys.

A translation between two vocabularies, **not** a copy of the boundary: it decides only which
*reason string* the error quotes, never what is refused. An unrecognised key degrades the
message and leaves the protection intact, so a stale entry here costs clarity rather than
safety -- and ``tests/optimize/test_invariant3.py`` fails if any value stops being one of
their keys, so the drift is loud rather than silent.

Three names match theirs exactly. Two do not, and the difference is deliberate on our side:

* ``b4_answer_blind_judge_context`` -> ``b4_candidate_view``. Theirs covers both of B4's
  inputs under one name; ours separates them, because they have genuinely different
  protections -- the candidate view is a frozen typed object that *cannot* carry a verdict
  payload, while the judge context is rendered prose that has to be scanned. Keeping the
  finer name internally is why this mapping exists rather than a rename.
* ``gauntlet_output_fed_into_an_optimizer`` -> ``optimizer_report_input``. Same surface,
  described from the two ends of the same wire.
"""


class LabelBoundaryUnavailable(RuntimeError):
    """Raised when Subsystem E's boundary check cannot be imported.

    Deliberately fatal rather than a warning, and deliberately **not** satisfied by a local
    fallback. A private reimplementation of a boundary is the failure mode this project has
    already paid for: it passes, it looks like a check, and it checks something subtly
    different from the real one. Better to refuse to run.
    """

    def __init__(self, surface: OptimizerSurface, detail: str) -> None:
        self.surface = surface
        super().__init__(
            f"cannot verify optimizer-visible surface {surface.value!r}: "
            f"{BOUNDARY_IMPORT_PATH} is unavailable ({detail}).\n"
            f"This is not reimplemented here on purpose. The boundary enumerates readable "
            f"scenario labels (a name like 'refund_window_boundary_day_31' states the failure "
            f"mode) and the seven privileged manifest fields, and a private copy of it would "
            f"pass while checking something subtly different -- which is how a planted worked "
            f"solution already got through a gate on this project once.\n"
            f"Land Subsystem E's label_boundary module, or pass check=False to run without "
            f"verification and say so in the report."
        )


def boundary_available() -> bool:
    """Whether Subsystem E's boundary check can be imported right now."""
    try:
        _resolve()
    except LabelBoundaryUnavailable:
        return False
    return True


def _resolve():
    """Import the boundary check, or raise with the reason."""
    try:
        from nl2vf.validation.label_boundary import (  # type: ignore[import-not-found]
            assert_labels_absent,
        )
    except ImportError as exc:
        raise LabelBoundaryUnavailable(OptimizerSurface.B1_BRIEF, str(exc)) from exc
    return assert_labels_absent


def assert_surface_clean(
    surface: OptimizerSurface,
    payload: object,
    *,
    check: bool = True,
    required: bool = False,
    context: str | None = None,
) -> bool:
    """Route one optimizer-visible surface through Subsystem E's boundary check.

    Returns **whether the surface was actually verified**, which is the part callers must
    propagate. There are three distinct states here and collapsing any two of them is a way
    to be wrong:

    * **verified clean** -- the boundary ran and passed. Returns ``True``.
    * **verified dirty** -- the boundary ran and refused. Raises, with its own message.
    * **not verified** -- the boundary is not importable. Returns ``False``.

    The third is the live state today: Subsystem E's module has not landed. Raising there
    would block every arm on another subsystem's unlanded file; silently returning would let a
    number be read as verified when nothing checked it. So it returns ``False`` and every arm
    carries that into its result as ``label_boundary_verified``, so the claim travels with the
    caveat instead of the caveat living in a commit message.

    Args:
        surface: which of the five surfaces this payload is about to become.
        payload: the text or structure that will reach a model. Passed through untouched --
            this module inspects nothing itself.
        check: set ``False`` to skip entirely, which the caller must then disclose.
        required: raise :class:`LabelBoundaryUnavailable` instead of returning ``False`` when
            the boundary is missing. For a holdout run, where unverified is not acceptable.
        context: human-readable description of the call site, for the boundary's error.

    Raises:
        LabelBoundaryUnavailable: if the boundary is missing and ``required`` is true.
        Exception: whatever the boundary raises on a violation. Propagated unchanged, because
            the boundary's own message is the one worth reading.
    """
    if not check:
        return False
    try:
        assert_labels_absent = _resolve()
    except LabelBoundaryUnavailable:
        if required:
            raise
        return False
    # `context` is the boundary's SURFACE slot, not free text: it keys
    # `OPTIMIZER_VISIBLE_SURFACES` so the error names the boundary crossed. It takes the bare
    # key -- decorating it would make the lookup miss and degrade every message -- and this
    # module's call-site description is attached as an exception note instead, which leaves
    # the boundary's own message and type untouched.
    #
    # `labels` is left at its default deliberately: it falls back to Subsystem E's measured
    # corpus, and an optimizer module obtaining that list for itself is the very thing the
    # boundary exists to prevent.
    try:
        assert_labels_absent(payload, context=BOUNDARY_CONTEXT[surface])
    except Exception as exc:
        if context:
            exc.add_note(f"Subsystem F call site: {context}")
        exc.add_note(f"optimizer-visible surface: {surface.value}")
        raise
    return True


def surfaces_for(arm: str) -> Sequence[OptimizerSurface]:
    """Which surfaces a given arm exposes. Used by the tests that enumerate call sites."""
    mapping: dict[str, tuple[OptimizerSurface, ...]] = {
        "B1": (OptimizerSurface.B1_BRIEF,),
        "B2": (OptimizerSurface.B2_PROMPT_POPULATION,),
        "B3": (OptimizerSurface.B3_HARNESS_SURFACES,),
        "B4": (OptimizerSurface.B4_JUDGE_CONTEXT,),
    }
    return mapping.get(arm, ())
