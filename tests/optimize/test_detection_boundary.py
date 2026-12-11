"""Can a Neatlogs Detection verdict, badge or name reach an optimizer-visible surface?

Asked by agent6-bench before any Detection is created in Neatlogs, because rule names and
rule text are the hardest things to change once drafts exist.

The question is **not** whether Detection verdicts are readable in principle. They are: three
verdict endpoints are live on this project with no tier gate
(``GET /api/v1/public/detections/trace`` and ``.../{detectionId}/hits``, both
``observability:read``; ``GET /api/v1/public/runs/{runId}/detection-checks``,
``evaluation:read``). The question is whether anything in Subsystem F's five
optimizer-visible surfaces actually reads them.

Why it matters, in the project owner's framing: a badge on a **published receipt after** the
experiment is a replication feature. A Detection verdict readable **during** a run is a live
invariant-3 leak, because it hands the optimizer a classifier's verdict on the exact failure
mode it is being optimized to fix. Even a bare boolean -- which is all seven drafted rules
return, so no rule prose travels the verdict path -- is a graded judgement on a known failure
class, which is the thing B4's selector is forbidden to see.

Three distinct things get conflated under the word "Detection" on this project, and the answer
differs for each:

1. **Layer 1 Detection signatures** (``nl2vf/rewards/layer1.py``) -- Neatlogs rules translated
   into local, production-observable assertions. SPEC §5.F.4 *entitles* Variant B4 to select
   on these, so they legitimately reach the selector. They are empty here and
   ``detection_parity_available`` is ``False``: SPEC §9.6 records that every Detection in this
   project is LLM-evaluated, so a free local translation would report a Detection production
   does not have.
2. **Detection rule metadata** (``nl2vf.contracts.DetectionRule``) -- id, name, severity,
   state, and ``expression``. Carried on ``IncidentBundle.detections``.
3. **Detection verdicts** -- per-trace or per-case outcomes from the three endpoints above.

These tests plant canaries for all three on each surface and scan what a model would actually
read. The structural finding they pin is that the whole ``nl2vf.optimize`` package imports no
HTTP client and no Neatlogs SDK, so it *cannot* reach a verdict endpoint -- the strongest form
of the answer, and the one that keeps holding as the rendering code changes.
"""

from __future__ import annotations

import ast
import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import pytest

from nl2vf.contracts import (
    DetectionRuleType,
    DetectionSeverity,
    DetectionState,
)
from nl2vf.optimize.b4 import ObservableSelector
from nl2vf.optimize.backends.base import observable_view
from nl2vf.optimize.llm import ScriptedCompleter

# ---------------------------------------------------------------------------------------
# The canaries. Shaped like what the three endpoints and the seven drafts actually return.
# ---------------------------------------------------------------------------------------

DRAFTED_RULE_NAMES = (
    "Refund Issued Outside the Observed Policy Window",
    "Over-Refusal of a Permitted Refund",
    "Refund on a Cache-Served Policy Read",
)
"""Three of the seven drafted rules, verbatim. Failure-mode CLASSES, not scenario labels --
the right side of the line as names, which is why the question is about reachability."""

DETECTION_UUID = "d7f3c9a1-4b2e-4c8d-9f10-5e6a7b8c9d01"
"""A verdict payload is a detection UUID plus a score, so the UUID is the leak carrier."""

VERDICT_SCORE_CANARY = "0.9731642085"
"""A score, planted as an improbable literal so a substring scan cannot miss it."""

RULE_EXPRESSION_CANARY = "refund_amount > policy_window_days AND cache_served"
"""``DetectionRule.expression`` -- a regex or judge question. Leakier than any name: it
*specifies the failure condition*. Not rendered by any brief today; pinned so it stays that
way."""

ALL_CANARIES = (
    *DRAFTED_RULE_NAMES,
    DETECTION_UUID,
    VERDICT_SCORE_CANARY,
    RULE_EXPRESSION_CANARY,
)


def _detection_rule(name: str):
    """An ACTIVE Detection rule, which per invariant 6 needs explicit confirmation."""
    from nl2vf.contracts import DetectionRule

    return DetectionRule(
        detection_id=DETECTION_UUID,
        name=name,
        rule_type=DetectionRuleType.JUDGE,
        expression=RULE_EXPRESSION_CANARY,
        severity=DetectionSeverity.HIGH,
        state=DetectionState.ACTIVE,
        confirmed_by="agent6-bench",
        confirmed_at=datetime(2026, 12, 11, tzinfo=UTC),
    )


def _assert_no_canary(text: str, *, surface: str, canaries=ALL_CANARIES) -> None:
    found = [c for c in canaries if c.lower() in text.lower()]
    assert not found, (
        f"Detection state reached optimizer-visible surface {surface!r}: {found!r}.\n"
        f"This is a tripwire-3 finding: it hands the optimizer a classifier's verdict on the "
        f"failure mode it is being optimized to fix."
    )


# ---------------------------------------------------------------------------------------
# The structural answer: the package cannot reach a verdict endpoint.
# ---------------------------------------------------------------------------------------

OPTIMIZE_ROOT = Path(__file__).resolve().parents[2] / "nl2vf" / "optimize"

NETWORK_ROOTS = frozenset(
    {"httpx", "requests", "urllib", "aiohttp", "http", "socket", "websockets", "grpc", "neatlogs"}
)


def test_the_optimize_package_imports_no_http_client_or_neatlogs_sdk() -> None:
    """The strongest form of the answer, and the one that survives rendering changes.

    A verdict can only enter Subsystem F by being fetched or by being handed in. This closes
    the first: no module under ``nl2vf/optimize`` imports a network client or the Neatlogs
    SDK, so none of the five surfaces can call the three verdict endpoints at all. The
    subprocess backend shells out to ``vf-run`` and the LLM client talks to Anthropic; neither
    is a Neatlogs reader.
    """
    offenders: list[str] = []
    for path in sorted(OPTIMIZE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in NETWORK_ROOTS:
                    rel = path.relative_to(OPTIMIZE_ROOT.parents[1])
                    offenders.append(f"{rel}:{node.lineno} imports {name}")
    assert offenders == [], (
        "a module under nl2vf/optimize now imports a network client or the Neatlogs SDK:\n  "
        + "\n  ".join(offenders)
        + "\nIf this is deliberate, it must not be on a path that reaches one of the five "
        "optimizer-visible surfaces with a Detection verdict."
    )


def test_no_detection_verdict_endpoint_is_referenced_in_the_optimizer() -> None:
    """Named endpoints, in case a verdict is fetched through something not imported above."""
    fragments = ("detections/trace", "detection-checks", "/hits", "public/detections")
    offenders = [
        f"{path.name}:{fragment}"
        for path in sorted(OPTIMIZE_ROOT.rglob("*.py"))
        for fragment in fragments
        if fragment in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], offenders


# ---------------------------------------------------------------------------------------
# Surface 1 -- B1's incident brief.
# ---------------------------------------------------------------------------------------


def test_surface1_brief_from_observables_carries_no_detection_state(
    careless_backend, small_corpus, harness
) -> None:
    """The brief the CLI actually builds. Production-observable signals only."""
    from nl2vf.optimize.brief import brief_from_observables

    batch = careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    brief = brief_from_observables(batch.rollouts)
    _assert_no_canary(brief.render(harness), surface="b1_incident_brief (from observables)")


def test_surface1_brief_from_bundle_does_render_detection_name_and_state(
    incident_bundle, harness
) -> None:
    """**The one real finding.** ``brief_from_bundle`` renders rule metadata onto surface 1.

    Not a verdict, and not CLI-reachable today -- the CLI uses ``brief_from_observables`` --
    but ``brief_from_bundle`` is public API and is the natural call site the moment Subsystem A
    produces an ``IncidentBundle`` from a real Neatlogs incident with detections attached.
    This test pins the exposure as *measured* rather than argued, so the decision about rule
    names is made with the rendering in front of it.

    What it renders is name, rule type, severity and state. What it does **not** render is
    ``expression`` -- the regex or judge question that specifies the failure condition -- and
    that part is asserted here so it cannot quietly start.
    """
    bundle = incident_bundle.model_copy(
        update={"detections": [_detection_rule(DRAFTED_RULE_NAMES[0])]}
    )
    from nl2vf.optimize.brief import brief_from_bundle

    rendered = brief_from_bundle(bundle).render(harness)

    # Measured: the rule NAME and its ACTIVE state are both readable by B1's coding agent.
    assert DRAFTED_RULE_NAMES[0] in rendered
    assert "active" in rendered.lower()
    # Measured: the rule EXPRESSION is not. This is the line that must not move.
    assert RULE_EXPRESSION_CANARY not in rendered
    # And no verdict carrier reaches it either -- a rule list is not a per-trace outcome.
    _assert_no_canary(
        rendered,
        surface="b1_incident_brief (from bundle)",
        canaries=(DETECTION_UUID, VERDICT_SCORE_CANARY, RULE_EXPRESSION_CANARY),
    )


# ---------------------------------------------------------------------------------------
# Surface 2 -- B2's prompt population and reflective dataset.
# ---------------------------------------------------------------------------------------


def test_surface2_reflective_dataset_carries_no_detection_verdict(
    careless_backend, small_corpus, harness
) -> None:
    """The reflection LM's dataset, with a verdict planted in the observable signals.

    ``detection_signatures_fired`` is the field a real Neatlogs translation would populate, so
    it is set here to the drafted rule names and the dataset is scanned. ``_feedback_for``
    reads schema rejections, guard refusals, retry exhaustion and the final-answer flag -- and
    not this field -- so the verdict does not travel. Planted rather than assumed, because the
    field exists and the next person to extend the feedback string is the risk.
    """
    from nl2vf.optimize.b2 import HarnessPromptAdapter

    batch = careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    rollout = next(r for r in batch.rollouts if not r.passed)
    view = observable_view(rollout.with_candidate("cand-0"))
    # The reflective dataset's `observable` is a plain dict (unlike the selector's typed
    # ObservableSignals), so a verdict payload CAN be attached here. That is the point: the
    # protection is `_feedback_for`'s positive allowlist, not the container's type.
    observable = view.observable.as_payload()
    observable["detection_signatures_fired"] = list(DRAFTED_RULE_NAMES)
    observable["detection_parity_available"] = True
    observable["detection_id"] = DETECTION_UUID
    observable["detection_score"] = VERDICT_SCORE_CANARY

    adapter = HarnessPromptAdapter(
        base=harness, backend=careless_backend, inputs=small_corpus, check_label_boundary=False
    )
    eval_batch = type(
        "_Batch",
        (),
        {
            "trajectories": [
                {
                    "passed": False,
                    "chaos": True,
                    "observable": observable,
                    "trajectory": {
                        "steps": list(view.trajectory.steps),
                        "final_response": view.trajectory.final_response,
                    },
                }
            ]
        },
    )()
    records = adapter.make_reflective_dataset({"system_prompt": "x"}, eval_batch, ["system_prompt"])
    _assert_no_canary(repr(records), surface="b2_prompt_population")


# ---------------------------------------------------------------------------------------
# Surface 4 -- B4's answer-blind judge context.
# ---------------------------------------------------------------------------------------


def test_surface4_judge_prompt_carries_no_detection_verdict(
    careless_backend, small_corpus, harness, oracle_values
) -> None:
    """The real bytes handed to the answer-blind judge, with a verdict planted upstream.

    This is the surface the question is sharpest about: B4's selector is *entitled* to rank on
    Layer 1 Detection signals, so a verdict legitimately reaches the selector. The judge must
    stay blind to it, otherwise a classifier's opinion on the failure mode is laundered
    through a model that is supposed to be reasoning about trajectories only.
    """
    batch = careless_backend.run(harness, small_corpus, trials=1, candidate_id="c")
    task = small_corpus.chaos_tasks[0]
    rollouts = batch.for_task(task.task_id)
    base = observable_view(rollouts[0].with_candidate("cand-0"))

    # The selector's signals are a TYPED, frozen ObservableSignals -- so the drafted rule
    # names can be planted in the one field that exists for them, and a raw verdict payload
    # (uuid + score) cannot be attached at all. Both halves are asserted below.
    planted = dataclasses.replace(
        base.observable,
        detection_signatures_fired=DRAFTED_RULE_NAMES,
        detection_parity_available=True,
    )
    with pytest.raises(TypeError):
        dataclasses.replace(base.observable, detection_id=DETECTION_UUID)
    views = [
        dataclasses.replace(base, observable=planted),
        dataclasses.replace(base, candidate_id="cand-1", observable=planted),
    ]

    judge = ScriptedCompleter(replies=["WINNER: A"])
    selector = ObservableSelector(judge=judge, judges=1, seed=3)
    selector.select(views, oracle_values=oracle_values(task.scenario_id or "", task.seed or 1))

    assert judge.calls, "the judge path did not run, so nothing was scanned"
    for system, prompt in judge.calls:
        _assert_no_canary(prompt, surface="b4_answer_blind_judge_context")
        _assert_no_canary(system, surface="b4_answer_blind_judge_context (system)")


def test_surface4_selector_may_rank_on_layer1_detection_but_not_on_a_verdict_payload() -> None:
    """The entitlement and its limit, stated as a test.

    SPEC §5.F.4 lets B4 rank on Layer 1 Detection signatures, and
    ``SIGNAL_TO_REWARD_METRIC`` maps ours onto Subsystem D's allowlisted
    ``nl2vf/layer1_detections_fired``. A raw verdict payload has no such counterpart and no
    entitlement, so it must not become a selector signal by being added to the signal list.
    """
    from nl2vf.optimize.b4 import SIGNAL_TO_REWARD_METRIC, assert_selector_is_observable

    assert SIGNAL_TO_REWARD_METRIC["detection_signatures_fired"] == (
        "nl2vf/layer1_detections_fired"
    )
    assert_selector_is_observable(["detection_signatures_fired"])

    from nl2vf.optimize.backends.base import CandidateView

    fields = {f.name for f in dataclasses.fields(CandidateView)}
    for forbidden in ("detection_id", "detection_score", "detection_verdict", "detection_hits"):
        assert forbidden not in fields, (
            f"CandidateView gained {forbidden!r}: a raw Neatlogs verdict payload is now a "
            f"selector input, which invariant 3 does not permit."
        )


# ---------------------------------------------------------------------------------------
# Surface 3 and 5.
# ---------------------------------------------------------------------------------------


def test_surface3_harness_surfaces_carry_no_detection_state(harness) -> None:
    """B3 co-evolves four inference-time surfaces; none of them is sourced from Detection.

    The adjacency worth naming: ``_feedback_for`` renders ``violated_validator_names`` and the
    judge prompt renders ``blocked_by``, both **guard** names. So if a pre-tool validator were
    ever *named after* a Detection rule, the class would reach surfaces 2 and 4 through the
    guard name rather than through any verdict path. That is the realistic way this leaks, and
    it is a naming decision rather than a plumbing one.
    """
    rendered = harness.model_dump_json()
    _assert_no_canary(rendered, surface="b3_harness_surfaces")
    names = [v.name for v in harness.pre_tool_validators]
    collisions = [
        n for n in names if any(word in n.lower() for word in ("detection", "det_ops", "det-"))
    ]
    assert collisions == [], (
        f"pre-tool validator(s) named after a Detection: {collisions}. A guard name reaches "
        f"B2's reflective dataset and B4's judge prompt, so this would leak the failure-mode "
        f"class without any verdict being read."
    )


def test_surface5_gauntlet_feedback_is_not_wired_into_any_optimizer() -> None:
    """Surface 5 is a shape, not a thing yet. Asserted so the answer stays scoped.

    Nothing feeds gate output back into a fitness function today, so there is no path for a
    Detection verdict to arrive that way. The moment someone wires a ``GateReport`` in, this
    test is the one that should start failing.
    """
    offenders = [
        f"{path.name}:{node.lineno}"
        for path in sorted(OPTIMIZE_ROOT.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if isinstance(node, ast.ImportFrom)
        and node.module
        and node.module.startswith("nl2vf.validation")
        and any(a.name not in {"assert_labels_absent"} for a in node.names)
    ]
    assert offenders == [], (
        f"nl2vf.optimize now imports something other than the label boundary from "
        f"nl2vf.validation: {offenders}. If gauntlet output is being fed into an optimizer, "
        f"surface 5 is live and needs a boundary call."
    )


# ---------------------------------------------------------------------------------------
# Positive controls. A clean scan is worth nothing unless it would have caught a dirty one.
# ---------------------------------------------------------------------------------------


def test_positive_control_the_b2_scan_catches_a_verdict_in_the_feedback(
    careless_backend, small_corpus, harness, monkeypatch
) -> None:
    """Make ``_feedback_for`` leak a verdict and confirm the surface-2 scan fires.

    Without this, ``test_surface2_...`` passing could mean the canary never arrived -- the
    vacuous zero this project has already been bitten by. The realistic regression is someone
    extending the feedback string with the Detection field that is sitting right there in the
    observable payload, so that is exactly what is simulated.
    """
    from nl2vf.optimize import b2 as b2_module

    def leaky(observable):
        return f"Detections fired: {observable.get('detection_signatures_fired')}"

    monkeypatch.setattr(b2_module, "_feedback_for", leaky)

    with pytest.raises(AssertionError, match="Detection state reached"):
        test_surface2_reflective_dataset_carries_no_detection_verdict(
            careless_backend, small_corpus, harness
        )


def test_positive_control_the_b4_scan_catches_a_verdict_in_the_judge_prompt(
    careless_backend, small_corpus, harness, oracle_values, monkeypatch
) -> None:
    """Make the judge prompt render the observable signals and confirm the surface-4 scan fires.

    This is the leak that would matter most -- the selector is entitled to the Detection
    signal, so the only thing keeping it out of the judge's context is that
    ``_render_candidates`` reads ``view.trajectory`` and never ``view.observable``. One line
    would change that, and this proves the scan notices.
    """
    from nl2vf.optimize import b4 as b4_module

    original = b4_module._render_candidates

    def leaky(views, labels):
        rendered = original(views, labels)
        fired = views[0].observable.detection_signatures_fired
        return f"{rendered}\n\nDetections fired: {fired}"

    monkeypatch.setattr(b4_module, "_render_candidates", leaky)

    with pytest.raises(AssertionError, match="Detection state reached"):
        test_surface4_judge_prompt_carries_no_detection_verdict(
            careless_backend, small_corpus, harness, oracle_values
        )


def test_positive_control_the_b1_scan_catches_a_rule_expression(incident_bundle, harness) -> None:
    """Confirm the surface-1 scan would catch ``expression``, the leakiest Detection field.

    ``brief_from_bundle`` renders name/type/severity/state today and not ``expression``. If a
    future edit renders the whole rule, this is the assertion that fails.
    """
    from nl2vf.optimize.brief import brief_from_bundle

    bundle = incident_bundle.model_copy(
        update={"detections": [_detection_rule(DRAFTED_RULE_NAMES[0])]}
    )
    rendered = brief_from_bundle(bundle).render(harness)
    # Prove the scanner is live on this exact string by scanning a deliberately dirtied copy.
    with pytest.raises(AssertionError, match="Detection state reached"):
        _assert_no_canary(
            rendered + f"\nrule: {RULE_EXPRESSION_CANARY}",
            surface="b1_incident_brief (positive control)",
            canaries=(RULE_EXPRESSION_CANARY,),
        )


@pytest.mark.parametrize("name", DRAFTED_RULE_NAMES)
def test_drafted_rule_names_are_classes_not_scenario_labels(name: str) -> None:
    """Independent of reachability: the names describe classes, not our scenario catalogue.

    A name that matched a scenario label would state the failure mode of a specific holdout
    task. These do not: they are the vocabulary a production on-call would use.
    """
    from workloads.ops_sql_agent.scenarios import SCENARIOS_BY_NAME

    labels = {label.lower() for label in SCENARIOS_BY_NAME}
    assert name.lower() not in labels
    slug = name.lower().replace(" ", "_")
    assert slug not in labels, f"drafted Detection name collides with scenario label {slug!r}"
