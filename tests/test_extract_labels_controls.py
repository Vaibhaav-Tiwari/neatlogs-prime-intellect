"""Episode provenance, the label policy, and control pairing.

These three decide *what the corpus is*. A wrong label inverts an incident; a wrong pairing
reports non-regression against a world that was never comparable. Both failure modes produce
plausible numbers, so they are tested against the live-recorded traces rather than toys
wherever possible.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conftest_extract import load_fixture, trace_fixture  # noqa: E402

from nl2vf.contracts import TraceClass, TraceOutcome  # noqa: E402
from nl2vf.extract.controls import (  # noqa: E402
    CRITERION_WEIGHTS,
    MIN_ACCEPT_SCORE,
    REQUIRED_ANY_CRITERIA,
    ControlCandidate,
    rank_controls,
)
from nl2vf.extract.episodes import EpisodeProvenance, parse_episode_provenance  # noqa: E402
from nl2vf.extract.incidents import (  # noqa: E402
    build_detection_rule,
    detection_name_index,
    detections_for_workflow,
    investigation_steps_from,
    scenario_brief,
    triage_card_to_raw,
)
from nl2vf.extract.labels import (  # noqa: E402
    LABEL_CAVEAT,
    TRACE_CLASS_CAVEAT,
    LabelSource,
    label_trace,
    resolve_detection_ids,
)

OPS = "nl2vf_ops_sql_agent"


# ---------------------------------------------------------------------------------------
# Episode provenance
# ---------------------------------------------------------------------------------------


def test_chaos_trace_yields_scenario_role_family_and_declared_pairing():
    prov = parse_episode_provenance(trace_fixture("chaos_transient_429"))
    assert prov.scenario == "transient_429_exhausts_retry_budget"
    assert prov.role == "chaos"
    assert prov.family == "transient_http"
    assert prov.pairs_with == "control_clean_refund_physical_us"
    assert prov.seed == "seed20261210"
    assert prov.order_type == "physical"
    assert prov.region == "US"
    assert prov.order_status == "delivered"
    assert prov.total_cents == 4999
    assert prov.sources == ["log_span", "workflow_span_scenario_repr"]


def test_control_trace_points_back_at_its_chaos_scenario():
    prov = parse_episode_provenance(trace_fixture("control_clean_refund_physical_us"))
    assert prov.role == "control"
    assert prov.is_control
    assert prov.pairs_with == "transient_429_exhausts_retry_budget"


def test_expected_failure_and_intent_are_recovered_for_the_brief():
    prov = parse_episode_provenance(trace_fixture("chaos_transient_429"))
    assert "transient" in prov.intent
    assert "leaving a refundable order unrefunded" in prov.expected_failure
    assert prov.raw_scenario_repr.startswith("Scenario(name=")


def test_a_trace_with_no_episode_markers_is_empty_not_an_error():
    """Workload 2 and third-party workflows carry none of this."""
    prov = parse_episode_provenance(trace_fixture("twelve_span_kinds"))
    assert prov.is_empty
    assert prov.pairs_with is None


def test_log_span_alone_still_yields_scenario_role_family():
    """Source 1 works when the ``Scenario`` repr is gone; only ``pairs_with`` is lost."""
    payload = {
        "spans": [
            {
                "span_id": "a",
                "type": "log",
                "name": "episode {episode_id} scenario={scenario} role={role} family={family}",
                "input_value": "episode w:scen:seed9 scenario=scen role=chaos family=policy_edge",
            }
        ]
    }
    prov = parse_episode_provenance(payload)
    assert (prov.scenario, prov.role, prov.family, prov.seed) == (
        "scen",
        "chaos",
        "policy_edge",
        "seed9",
    )
    assert prov.pairs_with is None


def test_mangled_scenario_repr_degrades_field_by_field():
    """A repr format change must cost only the fields that stopped matching."""
    payload = {
        "spans": [
            {
                "span_id": "w",
                "type": "workflow",
                "name": "ops_sql_episode",
                "input_value": (
                    '{"episode_id": "w:s:seed1", "scenario": "Scenario(name=\'s\', '
                    "role=<Role.CHAOS: 'chaos'>, totally_different_shape=1)\"}"
                ),
            }
        ]
    }
    prov = parse_episode_provenance(payload)
    assert prov.scenario == "s"
    assert prov.role == "chaos"
    assert prov.pairs_with is None
    assert any("pairs_with" in w for w in prov.parse_warnings)
    assert prov.raw_scenario_repr is not None


def test_provenance_never_raises_on_junk():
    for payload in (
        {},
        {"spans": None},
        {"spans": [{"type": "log", "input_value": None}]},
        {"spans": [{"type": "workflow", "input_value": "Scenario(name="}]},
    ):
        assert parse_episode_provenance(payload) is not None


def test_role_is_normalized_to_lowercase():
    payload = {
        "spans": [
            {
                "span_id": "a",
                "type": "log",
                "name": "episode {episode_id} scenario={scenario} role={role} family={family}",
                "input_value": "episode w:s:seed1 scenario=s role=CHAOS family=f",
            }
        ]
    }
    assert parse_episode_provenance(payload).role == "chaos"


# ---------------------------------------------------------------------------------------
# Detection resolution and scoping
# ---------------------------------------------------------------------------------------


def test_fired_detection_names_resolve_to_ids():
    """``get_trace_context`` reports names; every contract field uses ids."""
    index = detection_name_index(load_fixture("list_detections")["detections"])
    resolved, unresolved = resolve_detection_ids(["Execution Failed"], index)
    assert resolved == ("c91fc1e8-925f-4cf2-a412-169fe370794b",)
    assert unresolved == ()


def test_unresolvable_fired_name_is_reported_not_dropped():
    resolved, unresolved = resolve_detection_ids(["Ghost Detection"], {})
    assert resolved == ()
    assert unresolved == ("Ghost Detection",)


def test_most_detections_are_excluded_as_belonging_to_other_workflows():
    """A Detection being active says nothing about whether it relates to our workflow.

    Ten of the fifteen live Detections bind themselves to a named third-party workflow
    (``claude-code``, the task-naming prompt, the next-message-suggestion prompt) and are
    excluded. The five kept are the four project defaults plus one Bash-tool detection that
    names **no** workflow -- kept deliberately, because the conservative rule is to exclude
    only on positive evidence that a Detection belongs elsewhere. It cannot fire on our
    traces anyway (our workflow declares no ``Bash`` tool), so keeping it is free.
    """
    detections = load_fixture("list_detections")["detections"]
    applicable, excluded = detections_for_workflow(detections, OPS)
    assert len(detections) == 15
    assert len(excluded) == 10
    names = {d.get("display_name") for d in applicable}
    assert names == {
        "Execution Failed",
        "Rate Limited",
        "Expensive LLM Call",
        "Slow LLM Response",
        "Bash .zshenv Job Table or Recursion Limit Exceeded",
    }


@pytest.mark.parametrize(
    "description",
    [
        "Flags traces whose recorded workflow_name (raising ValueError if None) is 'claude-code'",
        "Flags traces in workflow 'Name the task described by the user'",
        "Detects turns in workflow <system-reminder> The user started this session where x",
        "workflow_name equals 'claude-code', 'Suggest', or starts with 'Suggest the next'",
    ],
)
def test_every_live_workflow_naming_shape_is_recognized(description: str):
    """Neatlogs names workflows in several shapes, including unquoted with spaces."""
    _applicable, excluded = detections_for_workflow(
        [{"id": "d", "display_name": "x", "description": description}], OPS
    )
    assert len(excluded) == 1, f"failed to detect a workflow binding in: {description}"


def test_a_detection_naming_our_workflow_is_kept():
    applicable, excluded = detections_for_workflow(
        [{"id": "d1", "display_name": "ours", "description": f"Flags traces in workflow '{OPS}'"}],
        OPS,
    )
    assert len(applicable) == 1
    assert excluded == []


def test_code_detections_become_judge_rules_not_deterministic_ones():
    """Neatlogs ``code`` detections are LLM-evaluated, so Layer 1 must not get them free."""
    raw = next(
        d for d in load_fixture("list_detections")["detections"] if d["type"] == "code"
    )
    rule = build_detection_rule(raw)
    assert rule.rule_type.value == "judge"


def test_active_detection_is_recorded_as_draft_without_fabricating_confirmation():
    """Invariant 6: no unattended activation, and no invented audit record either."""
    raw = next(
        d for d in load_fixture("list_detections")["detections"] if d.get("is_active")
    )
    rule = build_detection_rule(raw)
    assert rule.state.value == "draft"
    assert rule.confirmed_by is None
    assert "is_active=True" in rule.description


def test_detection_without_an_id_is_refused():
    assert build_detection_rule({"display_name": "nameless"}) is None


# ---------------------------------------------------------------------------------------
# The label policy
# ---------------------------------------------------------------------------------------


def test_a_cited_detection_firing_labels_failing():
    label = label_trace(fired_detection_ids=["d1"], incident_detection_ids=["d1", "d2"])
    assert label.outcome is TraceOutcome.FAILING
    assert label.source == LabelSource.INCIDENT_DETECTIONS
    assert label.matched_incident_detection_ids == ("d1",)


def test_an_uncited_detection_firing_does_not_label_failing():
    """15 active Detections mostly belong to other workflows; firing proves nothing."""
    prov = EpisodeProvenance(scenario="s", role="control", family="f")
    label = label_trace(
        fired_detection_ids=["unrelated"], incident_detection_ids=["d1"], provenance=prov
    )
    assert label.outcome is TraceOutcome.PASSING
    assert label.source == LabelSource.EPISODE_ROLE
    assert "unrelated" in label.detail
    assert label.fired_detection_ids == ("unrelated",)


@pytest.mark.parametrize(
    ("role", "expected"),
    [("chaos", TraceOutcome.FAILING), ("control", TraceOutcome.PASSING)],
)
def test_episode_role_labels_the_arm(role: str, expected: TraceOutcome):
    label = label_trace(provenance=EpisodeProvenance(scenario="s", role=role))
    assert label.outcome is expected
    assert label.source == LabelSource.EPISODE_ROLE


def test_episode_role_label_carries_the_arm_not_verdict_caveat():
    """The label must travel with its own limitation attached."""
    label = label_trace(provenance=EpisodeProvenance(scenario="s", role="chaos"))
    assert label.provenance()["caveat"] == LABEL_CAVEAT
    assert "not a verdict" in LABEL_CAVEAT


def test_an_unidentifiable_trace_is_left_unlabelled():
    label = label_trace(provenance=EpisodeProvenance())
    assert label.outcome is None
    assert label.source == LabelSource.UNLABELLED
    assert "guessed" in label.detail


def test_execution_failed_on_a_correct_chaos_episode_does_not_label_it():
    """The concrete live case the policy exists for.

    Trace ``7c0510d6…`` fires ``Execution Failed`` -- the *injected* 429 -- and the agent in it
    behaved correctly. With ``Execution Failed`` cited, the Detection rule would label on the
    chaos injection; uncited, the recorded role answers instead.
    """
    fixture = trace_fixture("chaos_transient_429")
    assert fixture["detections"] == ["Execution Failed"]
    prov = parse_episode_provenance(fixture)
    uncited = label_trace(fired_detection_ids=["execution-failed-id"], provenance=prov)
    assert uncited.source == LabelSource.EPISODE_ROLE
    assert uncited.outcome is TraceOutcome.FAILING  # the chaos arm, not a verdict


# ---------------------------------------------------------------------------------------
# Control pairing
# ---------------------------------------------------------------------------------------


def candidate(scenario, role, *, trace_id=None, family="transient_http", **kw):
    prov = EpisodeProvenance(
        scenario=scenario,
        role=role,
        family=family,
        order_type=kw.pop("order_type", "physical"),
        region=kw.pop("region", "US"),
        order_status=kw.pop("order_status", "delivered"),
    )
    return ControlCandidate(
        trace_id=trace_id or f"t-{scenario}-{role}",
        workflow_name=kw.pop("workflow_name", OPS),
        outcome=kw.pop("outcome", TraceOutcome.PASSING),
        fired_detection_ids=kw.pop("fired_detection_ids", ()),
        provenance=prov,
        span_count=kw.pop("span_count", 22),
    )


def chaos_prov(scenario="chaos_s", pairs_with="control_s", family="transient_http"):
    return EpisodeProvenance(
        scenario=scenario,
        role="chaos",
        family=family,
        pairs_with=pairs_with,
        order_type="physical",
        region="US",
        order_status="delivered",
    )


def mine(candidates, *, failing_prov=None, **kw):
    return rank_controls(
        "inc",
        incident_workflow=OPS,
        incident_detection_ids=kw.pop("incident_detection_ids", []),
        failing_trace_ids=kw.pop("failing_trace_ids", ["f1"]),
        failing_provenance=failing_prov if failing_prov is not None else [chaos_prov()],
        candidates=candidates,
        reference_span_count=kw.pop("reference_span_count", 22),
        **kw,
    )


def test_declared_pairing_is_a_hard_gate():
    """Measured live: ``same_family`` alone accepted 10 controls where 2 were right."""
    result = mine(
        [
            candidate("control_s", "control"),
            candidate("control_other_same_family", "control"),
        ]
    )
    assert result.accepted_trace_ids == ["t-control_s-control"]
    rejected = next(m for m in result.matches if not m.accepted)
    assert "is not the control this incident declares" in rejected.rejected_by[0]


def test_declared_pairing_is_recorded_as_a_met_criterion():
    result = mine([candidate("control_s", "control")])
    (match,) = result.matches
    assert "declared_pairing" in match.criteria_met
    assert match.score >= CRITERION_WEIGHTS["declared_pairing"]


def test_a_failing_trace_is_never_its_own_control():
    result = mine(
        [candidate("control_s", "control", trace_id="f1")], failing_trace_ids=["f1"]
    )
    assert result.accepted_trace_ids == []
    assert "own failing traces" in result.matches[0].rejected_by[0]


def test_a_non_passing_candidate_is_rejected():
    result = mine([candidate("control_s", "control", outcome=TraceOutcome.FAILING)])
    assert result.accepted_trace_ids == []
    assert "not a passing trace" in result.matches[0].rejected_by[0]


def test_an_unlabelled_candidate_is_rejected():
    result = mine([candidate("control_s", "control", outcome=None)])
    assert "labelled unlabelled" in result.matches[0].rejected_by[0]


def test_a_candidate_from_another_workflow_is_rejected():
    result = mine([candidate("control_s", "control", workflow_name="claude-code")])
    assert "workflow_name" in result.matches[0].rejected_by[0]


def test_a_candidate_with_a_cited_detection_firing_is_rejected():
    result = mine(
        [candidate("control_s", "control", fired_detection_ids=("d1",))],
        incident_detection_ids=["d1"],
    )
    assert "cited by this incident fired" in result.matches[0].rejected_by[0]


def test_without_a_declared_pairing_family_affinity_is_used():
    """Workload 2 and third-party workflows have no ``pairs_with``."""
    result = mine(
        [
            candidate("some_control", "control", family="retrieval"),
            candidate("wrong_family", "control", family="policy_edge"),
        ],
        failing_prov=[chaos_prov(pairs_with=None, family="retrieval")],
    )
    assert result.accepted_trace_ids == ["t-some_control-control"]


def test_world_shape_alone_is_not_enough():
    """Two scenarios can share a world shape while testing unrelated behaviour.

    Regression test for a real arithmetic coincidence: the world-shape weights plus
    ``similar_shape`` summed to exactly the old score floor, so a circumstantial match
    cleared it. Acceptance is now structural.
    """
    result = mine(
        [candidate("x", "control", family="other_family")],
        failing_prov=[chaos_prov(pairs_with=None, family="retrieval")],
    )
    (match,) = result.matches
    assert not match.accepted
    assert "shares neither the declared pairing nor the chaos family" in match.rejected_by[0]
    assert set(match.criteria_met) & {"same_order_type", "same_region"}, (
        "the circumstantial criteria did match -- which is exactly why they must not suffice"
    )


def test_world_shape_weights_cannot_reach_the_required_criteria():
    """Pins the coincidence shut: no combination of circumstantial weights can accept."""
    circumstantial = set(CRITERION_WEIGHTS) - REQUIRED_ANY_CRITERIA
    assert circumstantial == {
        "same_order_type",
        "same_region",
        "same_order_status",
        "similar_shape",
    }
    # Even summing all of them, acceptance is denied because none is a required criterion.
    assert sum(CRITERION_WEIGHTS[c] for c in circumstantial) >= MIN_ACCEPT_SCORE, (
        "this sum reaching the floor is precisely the trap; acceptance must not depend on it"
    )


def test_zero_controls_is_reported_rather_than_padded():
    result = mine([candidate("nothing_like_it", "control", family="unrelated")])
    assert result.accepted_trace_ids == []
    assert result.considered == 1


def test_ranking_is_deterministic():
    candidates = [
        candidate("control_s", "control", trace_id=f"t{i}") for i in range(5)
    ]
    first = mine(list(candidates)).accepted_trace_ids
    second = mine(list(reversed(candidates))).accepted_trace_ids
    assert first == second == sorted(first)


def test_max_controls_caps_and_records_why():
    candidates = [candidate("control_s", "control", trace_id=f"t{i}") for i in range(5)]
    result = mine(candidates, max_controls=2)
    assert len(result.accepted_trace_ids) == 2
    capped = [m for m in result.matches if not m.accepted]
    assert all("capped at --controls 2" in m.rejected_by[0] for m in capped)


def test_every_candidate_gets_an_inspectable_verdict():
    result = mine([candidate("control_s", "control"), candidate("nope", "control")])
    record = result.as_record()
    assert record["criteria_version"] == "nl2vf-control-match-v1"
    assert record["weights"] == dict(CRITERION_WEIGHTS)
    assert len(record["matches"]) == 2
    for match in record["matches"]:
        assert "accepted" in match and "score" in match
        assert match["criteria_met"] or match["rejected_by"]


def test_a_candidate_with_no_scenario_is_rejected_when_a_pairing_is_declared():
    bare = ControlCandidate(
        trace_id="t",
        workflow_name=OPS,
        outcome=TraceOutcome.PASSING,
        fired_detection_ids=(),
        provenance=EpisodeProvenance(),
        span_count=20,
    )
    result = mine([bare])
    assert "records no scenario" in result.matches[0].rejected_by[0]


# ---------------------------------------------------------------------------------------
# Triage card translation
# ---------------------------------------------------------------------------------------


def test_real_triage_card_becomes_a_raw_incident():
    card = load_fixture("triage_list__draft")["triage_cards"][0]
    detail = load_fixture("triage_get")
    investigation = load_fixture("triage_get_investigation")
    steps = load_fixture("triage_list_steps")["steps"]
    raw = triage_card_to_raw(card, detail=detail, investigation=investigation, steps=steps)
    assert raw.incident_id.startswith("triage:")
    assert raw.workflow_name == "claude-code"
    assert "root_cause" in raw.brief
    assert len(raw.cited_trace_ids) >= 9
    assert raw.investigation_steps
    assert raw.notes == []


def test_trace_citations_are_recovered_from_narrative_text():
    """Neatlogs embeds citations as ``{{trace:<id>}}`` inside the evidence prose."""
    raw = triage_card_to_raw(
        {"triage_id": "t", "title": "x", "workflow_name": "w"},
        detail={"evidence_reasoning": "see {{trace:abc123}} and {{trace:def456}}"},
    )
    assert raw.cited_trace_ids == ["abc123", "def456"]


def test_a_bare_card_degrades_with_recorded_notes():
    raw = triage_card_to_raw({"triage_id": "t"})
    assert raw.title == "untitled incident t"
    assert raw.brief == raw.title
    assert raw.workflow_name == "unknown"
    assert len(raw.notes) == 4


def test_workflow_name_falls_back_to_the_investigations_linked_traces():
    raw = triage_card_to_raw(
        {"triage_id": "t", "title": "x"},
        investigation={"linked_traces": [{"trace_id": "a", "workflow_name": "wf"}]},
    )
    assert raw.workflow_name == "wf"
    assert any("linked traces" in n for n in raw.notes)


def test_investigation_steps_without_titles_still_become_steps():
    steps = investigation_steps_from([{"content": "did a thing"}, {}])
    assert len(steps) == 2
    assert steps[0].title == "step 0"
    assert steps[0].detail == "did a thing"


def test_non_mapping_steps_are_skipped_not_fatal():
    assert investigation_steps_from(["junk", None, {"id": "s", "role": "system"}]) != []


def test_the_brief_carries_no_privileged_narrative_at_all():
    """SPEC.md §9.26: ``scenario_intent`` AND ``expected_failure`` are both privileged.

    I previously kept ``expected_failure`` on the reasoning that a failure-mode description is
    what an incident brief legitimately contains. §9.26 supersedes that, and with invariant 3
    protected by placement alone (``SUPPORTS_TASK_IMAGES`` is False) there is no boundary
    behind such a judgement call.

    Consequence, asserted here so it cannot be forgotten: a SYNTHESIZED cluster has no
    substantive brief, because everything descriptive about it is oracle-derived. Variant B1
    over synthesized clusters is near-empty.
    """
    brief = scenario_brief(
        scenario="s",
        workflow_name=OPS,
        family="f",
        intent="A correct agent refunds 4500 cents without escalating",
        expected_failure="escalates a plainly refundable order",
        trace_count=3,
    )
    assert "NOT a Neatlogs Incident" in brief
    # Neither privileged field, nor any fragment of either.
    for leaked in ("A correct agent refunds", "4500", "escalates a plainly refundable order"):
        assert leaked not in brief, f"privileged text leaked into the brief: {leaked!r}"
    assert "None available to a solver" in brief
    assert "§9.26" in brief
    # The non-privileged facts a solver may have.
    assert "s" in brief and "f" in brief and "3 trace(s)" in brief


def test_the_brief_warns_against_placing_it_in_front_of_a_judge():
    brief = scenario_brief(
        scenario="s", workflow_name=OPS, family=None, intent=None,
        expected_failure="x", trace_count=1,
    )
    assert "NOT ANSWER-BLIND" in brief
    assert "task_view" in brief
    assert "PLACEMENT ALONE" in brief


def test_the_brief_says_the_same_thing_whether_or_not_privileged_text_existed():
    """A solver must not be able to infer, from the brief, whether oracle prose existed.

    If the brief said "no narrative available" only when the scenario happened to lack an
    ``intent``, its presence or absence would itself be a signal. It now says the same thing
    either way.
    """
    without = scenario_brief(
        scenario="s", workflow_name=OPS, family=None, intent=None,
        expected_failure=None, trace_count=1,
    )
    with_text = scenario_brief(
        scenario="s", workflow_name=OPS, family=None, intent="correct action here",
        expected_failure="the failure", trace_count=1,
    )
    assert "None available to a solver" in without
    assert without == with_text, "the brief must not vary with privileged content"


# ---------------------------------------------------------------------------------------
# trace_class: the highest-precedence label source (v2 corpus)
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "expected"),
    [
        (TraceClass.INCIDENT, TraceOutcome.FAILING),
        (TraceClass.CHAOS_SURVIVED, TraceOutcome.PASSING),
        (TraceClass.CONTROL_PASS, TraceOutcome.PASSING),
        (TraceClass.CONTROL_REGRESSION, TraceOutcome.FAILING),
    ],
)
def test_trace_class_determines_the_outcome(cls: TraceClass, expected: TraceOutcome):
    """``trace_class`` outranks everything, because it is the only source that knows whether
    the agent actually passed."""
    label = label_trace(trace_class=cls, agent_id="claude-haiku-4-5-20251001", seed=3)
    assert label.outcome is expected
    assert label.source == LabelSource.TRACE_CLASS
    assert label.trace_class is cls


def test_chaos_survived_is_labelled_passing_not_failing():
    """The mislabelling this exists to prevent.

    The older ``episode_role`` policy maps ``role=chaos -> failing``, which would file every
    ``chaos_survived`` episode as an incident -- roughly 5 of 12 chaos scenarios, i.e. five
    or six signal-free incidents whose "failure" never happened.
    """
    by_class = label_trace(
        trace_class=TraceClass.CHAOS_SURVIVED, agent_id="competent", seed=1
    )
    by_role = label_trace(provenance=EpisodeProvenance(scenario="s", role="chaos"))
    assert by_class.outcome is TraceOutcome.PASSING
    assert by_role.outcome is TraceOutcome.FAILING, "the fallback really does disagree"
    assert by_class.source == LabelSource.TRACE_CLASS


def test_control_regression_is_failing_despite_being_a_control_scenario():
    """A control the agent failed is a silent regression, so it is NOT a control trace.

    Worth pinning because it reads backwards: the scenario is a control, but the *trace* has
    outcome ``failing``, so it must not be mined into ``IncidentBundle.control_traces`` -- the
    contract would reject it, and counting it as healthy traffic would hide the regression the
    §6 matrix exists to catch.
    """
    label = label_trace(
        trace_class=TraceClass.CONTROL_REGRESSION, agent_id="claude-haiku-4-5-20251001", seed=2
    )
    assert label.outcome is TraceOutcome.FAILING


def test_trace_class_without_an_agent_is_refused():
    """Agent-relative: a class with no named agent is uninterpretable, so it is not accepted."""
    with pytest.raises(ValueError, match="AGENT-RELATIVE"):
        label_trace(trace_class=TraceClass.INCIDENT, agent_id=None)
    with pytest.raises(ValueError, match="AGENT-RELATIVE"):
        label_trace(trace_class=TraceClass.INCIDENT, agent_id="")


def test_trace_class_label_carries_the_relativity_caveat():
    label = label_trace(trace_class=TraceClass.INCIDENT, agent_id="careless", seed=4)
    record = label.provenance()
    assert record["trace_class"] == "incident"
    assert record["agent_id"] == "careless"
    assert record["seed"] == 4
    assert record["caveat"] == TRACE_CLASS_CAVEAT
    assert "AGENT-RELATIVE" in TRACE_CLASS_CAVEAT
    assert "NAMED baseline" in TRACE_CLASS_CAVEAT


def test_trace_class_outranks_both_detections_and_episode_role():
    """Precedence, asserted rather than assumed."""
    label = label_trace(
        trace_class=TraceClass.CHAOS_SURVIVED,
        agent_id="competent",
        fired_detection_ids=["d1"],
        incident_detection_ids=["d1"],
        provenance=EpisodeProvenance(scenario="s", role="chaos"),
    )
    assert label.source == LabelSource.TRACE_CLASS
    assert label.outcome is TraceOutcome.PASSING, (
        "a cited Detection firing must not override a measured chaos_survived"
    )
    assert label.fired_detection_ids == ("d1",), "the firing is still recorded"


def test_the_outcome_a_trace_class_implies_satisfies_the_contract():
    """ForensicTrace validates trace_class.outcome == outcome, so the labeller must agree."""
    from nl2vf.contracts import ForensicTrace, SpanKind, SpanNode, WorkloadId

    for cls in TraceClass:
        label = label_trace(trace_class=cls, agent_id="competent", seed=1)
        trace = ForensicTrace(
            trace_id="a" * 32,
            workflow_name="nl2vf_ops_sql_agent_v2",
            workload=WorkloadId.OPS_SQL_AGENT,
            outcome=label.outcome,
            trace_class=cls,
            agent_id="competent",
            seed=1,
            root_span=SpanNode(span_id="s", kind=SpanKind.WORKFLOW, name="root"),
        )
        assert trace.trace_class is cls


def test_seed_and_agent_id_survive_every_label_branch():
    """They are facts about the EPISODE, not about which rule decided the outcome.

    Regression test: they were attached only on the ``trace_class`` branch, so a run that fell
    through to ``episode_role`` or to a cited Detection produced ``seed=None`` and
    ``agent_id=None``. ``ScenarioBaselineSummary`` keys on a NAMED baseline over k DISTINCT
    seeds, so that did not merely break the Gate 6 join -- it made the aggregate unformable.
    """
    prov = EpisodeProvenance(scenario="s", role="chaos")
    branches = {
        LabelSource.TRACE_CLASS: label_trace(
            trace_class=TraceClass.INCIDENT, agent_id="agent-x", seed=7
        ),
        LabelSource.INCIDENT_DETECTIONS: label_trace(
            fired_detection_ids=["d1"], incident_detection_ids=["d1"],
            agent_id="agent-x", seed=7,
        ),
        LabelSource.EPISODE_ROLE: label_trace(
            provenance=prov, agent_id="agent-x", seed=7
        ),
        LabelSource.UNLABELLED: label_trace(agent_id="agent-x", seed=7),
    }
    for expected_source, label in branches.items():
        assert label.source == expected_source
        assert label.agent_id == "agent-x", f"{expected_source} dropped agent_id"
        assert label.seed == 7, f"{expected_source} dropped seed"
