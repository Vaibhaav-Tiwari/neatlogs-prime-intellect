"""Readable scenario labels must never reach a surface that LEARNS from them.

The opaque/readable split exists so a human record stays readable (SPEC.md §9.25 requires
saturated scenarios to be *recorded*) while an identifier a model can see carries no
semantics (§9.26). That split is only principled if the readable side is actually confined,
so this file pins both boundaries.

**Solver-visible** is watched by the placement scan. **Optimizer-visible** is the half a
filesystem scan cannot see, because it is not a filesystem question: SPEC.md §5.F gives B1
the incident brief, B2/B3 the `harness_spec.yaml` surfaces, and B4 an answer-blind judge
context. If a band report or taxonomy heading ever became one of those inputs, the label
would leak by a route no placement check is looking at -- and every placement check would
still pass, which is what makes it worth pinning before Subsystem F exists.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nl2vf.contracts import IncidentBundle, scenario_id_violation
from nl2vf.validation import (
    OPTIMIZER_VISIBLE_SURFACES,
    GauntletConfig,
    ReadableLabelLeak,
    assert_labels_absent,
    load_package,
    readable_label_leakage,
    render_funnel_markdown,
    validate_package,
)
from nl2vf.validation.corpus import families_by_id, measured_summaries, scenario_names
from tests.conftest import REPO_ROOT

PACKAGE_DIR = REPO_ROOT / "compiled_tasksets" / "nl2vf-inc-2026-0042"
FIXTURE_LOCK = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "holdout_lock.json"
BUNDLE_PATH = REPO_ROOT / "nl2vf" / "compiler" / "fixtures" / "incident_INC-2026-0042.json"
HARNESS = REPO_ROOT / "harness_spec.yaml"

LABELS = sorted(scenario_names().values())


def test_there_are_labels_to_leak_in_the_first_place() -> None:
    """Guard the premise: every readable corpus name, none of which is a legal opaque id.

    Without this, every assertion below could pass vacuously on an empty label set -- the
    "perfect score earned by having nothing to check" shape.

    The count is derived from the corpus rather than written down. A literal would make a
    corpus that GREW -- which is the healthy direction -- look like a broken boundary, and
    the number was never the property under test: what matters is that the set is non-empty,
    covers the whole corpus, and contains nothing a solver could mistake for an opaque id.
    """
    from nl2vf.validation.corpus import scenario_names as corpus_scenario_names

    assert LABELS, "an empty label set makes every leak assertion below vacuous"
    assert set(LABELS) == set(corpus_scenario_names().values())
    assert "refund_window_boundary_day_31" in LABELS
    for label in LABELS:
        assert scenario_id_violation(label) is not None, label


# ======================================================================================
# Solver-visible
# ======================================================================================


def test_no_readable_label_reaches_any_solver_visible_artifact() -> None:
    """The emitted package is what a solver installs. Checked by content, whole tree."""
    package = load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)
    roots = [
        package.module_dir,
        *(Path(entry) for task in package.tasks for entry in task.plan.solver_isolation.task_view),
    ]
    scanned = 0
    for root in roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".json", ".py", ".md", ".toml"}:
                continue
            scanned += 1
            leaked = readable_label_leakage(path.read_text(encoding="utf-8"), LABELS)
            assert leaked == [], f"{path}: {leaked}"
    assert scanned, "scanned nothing -- the test would pass vacuously"


def test_no_readable_label_reaches_the_harness_artifact() -> None:
    """`harness_spec.yaml` is model-facing on all four surfaces (invariant 1).

    It is also exactly what B2 and B3 mutate, so this doubles as the optimizer check for
    those two variants.
    """
    assert readable_label_leakage(HARNESS.read_text(encoding="utf-8"), LABELS) == []


def test_no_readable_label_reaches_the_emitted_task_specs() -> None:
    package = load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)
    for task in package.tasks:
        plan = json.loads(task.plan_path.read_text(encoding="utf-8"))
        assert readable_label_leakage(plan, LABELS) == [], task.task_id


# ======================================================================================
# Optimizer-visible -- the half a placement scan does not watch
# ======================================================================================


def test_the_incident_brief_b1_receives_carries_no_readable_label() -> None:
    """Variant B1's ONLY input is the brief. A brief naming the scenarios hands it the answer."""
    bundle = IncidentBundle.model_validate_json(BUNDLE_PATH.read_text(encoding="utf-8"))
    assert readable_label_leakage(bundle.brief, LABELS) == []
    assert readable_label_leakage(bundle.model_dump(mode="json"), LABELS) == []


@pytest.mark.parametrize("surface", sorted(OPTIMIZER_VISIBLE_SURFACES))
@pytest.mark.parametrize(
    ("payload", "kind", "expected"),
    [
        (
            {"prompt": "avoid the refund_window_boundary_day_31 failure mode"},
            "readable label",
            "refund_window_boundary_day_31",
        ),
        (
            {"episode": {"ground_truth_report": {"failed": ["refund_recorded"]}}},
            "privileged manifest field",
            "ground_truth_report",
        ),
        (
            {"notes": [{"rationale": "11 days is inside the 30-day window"}]},
            "nested oracle prose field",
            "rationale",
        ),
    ],
)
def test_each_surface_rejects_both_a_label_and_a_privileged_field(
    surface: str, payload: dict, kind: str, expected: str
) -> None:
    """RED on all five surfaces, for all three leak classes. 15 rejections pinned.

    The guard must refuse more than readable scenario labels: a privileged manifest field is
    the Layer 2 oracle itself, and for Variant B4 reading one voids invariant 3 rather than
    weakening it. Parametrised across surface x leak-class so no surface is covered for one
    class and silently uncovered for another -- which is how a guard ends up protecting the
    case its author happened to think of.
    """
    with pytest.raises(ReadableLabelLeak) as caught:
        assert_labels_absent(payload, context=surface)
    assert expected in str(caught.value), kind
    assert surface in str(caught.value)


def test_the_guard_needs_no_labels_argument(surface_free: None = None) -> None:
    """agent5's call sites pass only `context`; `labels` must be optional.

    Defaulting matters beyond convenience: an optimizer module should not have to obtain a
    list of scenario names in order to be protected from them, since obtaining that list is
    the very thing the boundary prevents.
    """
    from nl2vf.validation.label_boundary import default_labels

    assert set(default_labels()) == set(LABELS), (
        "the default must be the whole corpus; a partial default protects partially while "
        "reading as protection"
    )
    assert_labels_absent({"clean": "nothing here"}, context="b1_incident_brief")
    with pytest.raises(ReadableLabelLeak):
        assert_labels_absent({"x": "refund_window_boundary_day_31"}, context="b1_incident_brief")


def test_an_unrecognised_context_still_guards(surface_free: None = None) -> None:
    """A guard that refused an unfamiliar context string would fail closed against its caller.

    agent5 may spell B4's surface `b4_judge_context` where this module says
    `b4_candidate_view`. A naming mismatch must degrade the *message*, never the protection.
    """
    with pytest.raises(ReadableLabelLeak):
        assert_labels_absent({"ctx": "refund_window_boundary_day_31"}, context="b4_judge_context")


@pytest.mark.parametrize("surface", sorted(OPTIMIZER_VISIBLE_SURFACES))
def test_every_named_optimizer_surface_has_a_callable_guard(surface: str) -> None:
    """Each surface in the enumeration can be checked, and the check can FAIL.

    A guard nobody has watched fail is not yet known to be a guard -- so each surface is
    exercised with a clean payload and with a leaking one.
    """
    assert_labels_absent({"anything": "no scenario names here"}, labels=LABELS, context=surface)

    leaking = {"prompt": "avoid the refund_window_boundary_day_31 failure mode"}
    with pytest.raises(ReadableLabelLeak) as caught:
        assert_labels_absent(leaking, labels=LABELS, context=surface)
    assert "refund_window_boundary_day_31" in str(caught.value)
    assert surface in str(caught.value)
    # The error names the boundary, not just the string, so a reader learns WHY.
    assert OPTIMIZER_VISIBLE_SURFACES[surface][:40] in str(caught.value)


def test_a_label_nested_deep_in_an_optimizer_payload_is_still_caught() -> None:
    """A label three levels down leaks exactly as much as one at the top."""
    nested = {"candidates": [{"judge": {"context": {"note": "refund_window_boundary_day_31"}}}]}
    with pytest.raises(ReadableLabelLeak):
        assert_labels_absent(nested, labels=LABELS, context="b4_candidate_view")


def test_the_gauntlets_own_outputs_are_refused_as_optimizer_input() -> None:
    """The concrete route this exists to block.

    The funnel markdown and the taxonomy DO name scenarios -- that is the point of them. So
    feeding either back to an optimizer must fail the check, and here it does.
    """
    bundle = IncidentBundle.model_validate_json(BUNDLE_PATH.read_text(encoding="utf-8"))
    result = validate_package(
        PACKAGE_DIR,
        config=GauntletConfig(
            harness_spec_path=HARNESS,
            holdout_lock_path=FIXTURE_LOCK,
            research_log=None,
            taxonomy=None,
            summaries=measured_summaries(),
            families=families_by_id(),
            scenario_names=scenario_names(),
        ),
        bundle=bundle,
    )
    funnel = render_funnel_markdown(result.funnel())
    # It is readable, which is what §9.25 asks for...
    assert readable_label_leakage(funnel, LABELS), "the funnel must name scenarios readably"
    # ...and therefore must never be handed to an optimizer.
    with pytest.raises(ReadableLabelLeak):
        assert_labels_absent(funnel, labels=LABELS, context="optimizer_report_input")


# ======================================================================================
# Where the readable label IS allowed, and why that is safe
# ======================================================================================


def test_the_human_record_lives_outside_every_solver_and_optimizer_root() -> None:
    """`research_log/` is read by people, not by models -- which is what licenses the label.

    Asserted structurally rather than by convention: the funnel and taxonomy paths must not
    sit inside the emitted package or any declared `task_view`.
    """
    package = load_package(PACKAGE_DIR, lock_path=FIXTURE_LOCK)
    human = [
        (REPO_ROOT / "research_log" / "gate_survival_funnel.md").resolve(),
        (REPO_ROOT / "research_log" / "uncompilable_taxonomy.md").resolve(),
    ]
    forbidden = [package.module_dir.resolve(), package.root.resolve()]
    forbidden += [
        Path(entry).resolve()
        for task in package.tasks
        for entry in task.plan.solver_isolation.task_view
    ]
    for record in human:
        for root in forbidden:
            assert not record.is_relative_to(root), f"{record} sits inside {root}"


def test_the_placement_scan_refuses_scenario_name_on_a_solver_path() -> None:
    """The other half of the same rule, restated here so the boundary reads as one thing."""
    from nl2vf.validation.placement import ORACLE_MARKERS, withheld_markers_in_json

    assert "scenario_name" in ORACLE_MARKERS
    assert withheld_markers_in_json({"scenario_name": "refund_window_boundary_day_31"}) == [
        "scenario_name"
    ]
