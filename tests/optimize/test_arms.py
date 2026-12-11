"""The four arms, end to end, offline: B1, B2, B3, B4.

Every test here runs with no inference, no network and no container -- a
:class:`ScriptedCompleter` stands in for every model call and Agent 1's deterministic careless
reference agent produces the rollouts. An auditor re-running from a clean clone gets the same
numbers.

What is actually being checked, arm by arm:

* **B1** sees the brief and nothing from the compiled verifier, and its patch is validated
  rather than applied on trust. The negative -- "it could not have seen the verifier" -- is a
  property of the *sent prompt*, so the prompt is inspected.
* **B2** is prompt-only, structurally: the adapter refuses any other component, and its
  reflective dataset carries no oracle field.
* **B3** composes typed operators that never weaken a declared guard, and its winner reaches
  the artifact with provenance.
* **B4** selects on observable signals only, shuffles labels, and splits a tie in half.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path

import pytest

from nl2vf.contracts import HarnessSpec, OptimizerId
from nl2vf.harness import load_harness_spec
from nl2vf.optimize.b1 import PatchRejected, parse_patch, run_b1
from nl2vf.optimize.b2 import B2_COMPONENT, HarnessPromptAdapter, _feedback_for
from nl2vf.optimize.b3 import default_operators, run_b3
from nl2vf.optimize.b4 import (
    ObservableSelector,
    assert_answer_blind,
)
from nl2vf.optimize.backends.base import (
    CandidateView,
    ObservableSignals,
    TrajectoryView,
)
from nl2vf.optimize.brief import (
    BriefProvenance,
    brief_from_bundle,
    brief_from_observables,
    brief_from_scenarios,
)
from nl2vf.optimize.llm import ScriptedCompleter
from nl2vf.optimize.surfaces import B2_SURFACES, B3_SURFACES, Surface

# ===================================================================== Variant B1


def test_the_observable_brief_uses_no_privileged_prose(
    careless_backend, small_corpus, harness: HarnessSpec, oracle_values
) -> None:
    """The faithful brief: production-observable signals only, nothing authored.

    Built from what the runtime recorded -- schema rejections, guard refusals, retry-budget
    exhaustion, missing replies -- which is the same Layer-1-shaped evidence invariant 3
    permits a B4 judge. It passes the full scanner, ambiguous key names included.
    """
    baseline = careless_backend.run(harness, small_corpus, trials=1, candidate_id="A")
    brief = brief_from_observables(baseline.rollouts)
    assert brief.uses_privileged_authored_prose is False
    assert_answer_blind(
        brief.narrative,
        oracle_values=oracle_values(small_corpus.chaos_tasks[0].scenario_id or ""),
        where="the observable B1 brief",
    )
    assert "retry budget" in brief.narrative or "guard" in brief.narrative
    assert "upper bound" not in brief.provenance_disclosure().lower()


def test_the_authored_brief_refuses_without_an_explicit_opt_in() -> None:
    """It puts readable labels AND privileged prose on B1's brief surface, so it is opt-in.

    ``refund_window_boundary_day_31`` states the failure mode, and ``scenario_intent`` /
    ``expected_failure`` are on the contract's privileged-manifest list. There is no version of
    this constructor that does not leak both, so the flag makes using it a decision.
    """
    with pytest.raises(ValueError, match="readable scenario labels"):
        brief_from_scenarios(["transient_429_exhausts_retry_budget"])


def test_the_authored_brief_really_does_carry_the_readable_label() -> None:
    """Guard the gate: if the narrative stopped naming scenarios, the gate would be theatre."""
    label = "refund_window_boundary_day_31"
    brief = brief_from_scenarios([label], i_accept_this_leaks_labels_and_intent=True)
    assert label in brief.narrative


def test_the_observable_brief_carries_no_readable_label(
    careless_backend, corpus, harness: HarnessSpec
) -> None:
    """The faithful brief, checked against the actual label vocabulary of the whole corpus.

    Not a spot check: every scenario name in the catalogue is searched for, because the
    symptom strings are assembled from validator names and runtime counters and a future
    signal could carry one in.
    """
    from nl2vf.optimize.brief import brief_from_observables
    from workloads.ops_sql_agent.scenarios import SCENARIOS

    baseline = careless_backend.run(harness, corpus, trials=1, candidate_id="A")
    brief = brief_from_observables(baseline.rollouts)
    blob = f"{brief.narrative}\n{brief.construction_note}\n{' '.join(brief.observed_symptoms)}"
    leaked = sorted(s.name for s in SCENARIOS if s.name in blob)
    assert leaked == [], (
        f"the observable brief names scenario(s) {leaked}; a readable label states the failure "
        f"mode and this is Variant B1's model-visible surface"
    )


def test_an_authored_brief_is_labelled_an_upper_bound() -> None:
    """``scenario_intent`` and ``expected_failure`` are on the privileged-field list.

    A brief built from them hands the coding agent a stronger hint than a real brief carries,
    which makes B1 look better than a true brief-only baseline. That direction is conservative
    for every other arm -- an inflated hard baseline makes B2/B3/B4 look worse -- which is
    exactly why it must be labelled rather than quietly enjoyed.
    """
    brief = brief_from_scenarios(
        ["transient_429_exhausts_retry_budget"],
        i_accept_this_leaks_labels_and_intent=True,
    )
    assert brief.uses_privileged_authored_prose is True
    assert "UPPER BOUND" in brief.provenance_disclosure()
    assert "PRIVILEGED" in brief.provenance_disclosure()


def test_the_observable_brief_refuses_to_invent_an_incident(
    competent_backend, small_corpus, harness: HarnessSpec
) -> None:
    """No observable defect means no brief, and that is itself the finding.

    Against the competent agent every episode is observably clean -- so production telemetry
    alone would **not** have raised an incident, which is also precisely why reward Layer 2
    exists. Inventing a brief here is the thing the function is built to refuse.

    This test is the reason ``retry_budget_exhausted`` is not a symptom: the competent agent
    exhausts the declared budget on both transient-fault scenarios and still passes, so a
    brief that counted it would describe the fault injection rather than an incident, and
    this assertion would never have been able to hold.
    """
    baseline = competent_backend.run(harness, small_corpus, trials=1, candidate_id="ceiling")
    assert all(rollout.passed for rollout in baseline.rollouts)
    assert all(rollout.observable.clean for rollout in baseline.rollouts)
    with pytest.raises(ValueError, match="no production-observable incident"):
        brief_from_observables(baseline.rollouts)


def test_the_brief_for_our_own_workflow_is_declared_locally_constructed() -> None:
    """Neatlogs has clustered no Incident for this workflow, so the brief is ours.

    Measured 2026-12-10: 11 incidents, all draft, all third-party workflows; ``triage_list``
    returns nothing for ``nl2vf_ops_sql_agent`` on every status. A B1 number presented as
    coming from a Neatlogs investigation would be claiming parity the data does not support.
    """
    brief = brief_from_scenarios(
        ["transient_429_exhausts_retry_budget"],
        i_accept_this_leaks_labels_and_intent=True,
    )
    assert brief.provenance is BriefProvenance.LOCALLY_CONSTRUCTED
    assert brief.implies_neatlogs_parity is False
    disclosure = brief.provenance_disclosure()
    assert "OUR OWN CONSTRUCTION" in disclosure
    assert "not a Neatlogs" in disclosure
    assert "11 incidents" in disclosure


def test_a_locally_constructed_brief_must_say_how_it_was_built() -> None:
    from nl2vf.optimize.brief import IncidentBrief

    with pytest.raises(ValueError, match="construction_note"):
        IncidentBrief(
            incident_id="scenario:x",
            title="t",
            narrative="n",
            provenance=BriefProvenance.LOCALLY_CONSTRUCTED,
        )


def test_provenance_is_derived_from_the_bundle_not_asserted(incident_bundle) -> None:
    """A ``triage:`` id with investigation steps is an investigation; anything else is not."""
    brief = brief_from_bundle(incident_bundle)
    assert brief.provenance is BriefProvenance.LOCALLY_CONSTRUCTED
    assert "INC-0001" in brief.incident_id or brief.incident_id == "INC-0001"

    triaged = incident_bundle.model_copy(update={"incident_id": "triage:abc"})
    assert brief_from_bundle(triaged).provenance is BriefProvenance.NEATLOGS_TRIAGE_CARD_ONLY
    assert brief_from_bundle(triaged).implies_neatlogs_parity is False


def test_the_brief_carries_no_trace_payloads(incident_bundle, harness: HarnessSpec) -> None:
    """``IncidentBundle.brief`` is documented as B1's *only* input, honoured literally.

    A trace carries tool results, and a result can carry the answer, so the bundle's traces
    are not rendered into the brief.
    """
    rendered = brief_from_bundle(incident_bundle).render(harness)
    for trace in (*incident_bundle.failing_traces, *incident_bundle.control_traces):
        for span in (trace.root_span, *trace.root_span.children):
            if span.outputs:
                assert json.dumps(span.outputs) not in rendered
    # The harness itself IS in the brief -- B1's job is to patch it -- and its declared
    # `returns` text names database columns, so a column-name check here would be asserting
    # that B1 cannot see the artifact it is being asked to change.
    # The harness is embedded as YAML (a literal block scalar), so it is indented rather
    # than verbatim; a distinctive line is the right granularity to assert on.
    assert "You are the Orders & Refunds operations agent." in rendered
    assert "## The harness you may change" in rendered


def test_the_b1_prompt_contains_the_brief_and_nothing_from_a_verifier(
    careless_backend, small_corpus, harness: HarnessSpec, oracle_values
) -> None:
    """B1's whole evidential claim, asserted on the bytes that were actually sent.

    Uses the *observable* brief, which is the faithful one. ``brief_from_scenarios`` is built
    from authored prose the project classifies as privileged, and the test below pins that it
    is labelled an upper bound rather than quietly used here.
    """
    baseline = careless_backend.run(harness, small_corpus, trials=1, candidate_id="A")
    brief = brief_from_observables(baseline.rollouts)
    assert brief.uses_privileged_authored_prose is False
    completer = ScriptedCompleter(
        replies=[json.dumps({"why": "retry harder", "retry_policy": {"max_attempts": 6}})]
    )
    result = run_b1(
        brief,
        harness,
        small_corpus,
        careless_backend,
        completer,
        trials=1,
        out_spec=None,
    )
    assert result.candidate is not None
    assert completer.prompts
    prompt = completer.prompts[0]

    assert brief.narrative.strip()[:60] in prompt
    assert harness.system_prompt[:60] in prompt
    for verifier_word in (
        "private_tests",
        "expected_post_episode_state",
        "ground_truth",
        "vf.reward",
        "@vf.reward",
        "rescore",
        "gold trajectory",
        "ScoringConfig",
    ):
        assert verifier_word not in prompt, verifier_word
    # Through the real scanner, with `controlled_vocabulary=False`: the prompt embeds the
    # harness artifact, which declares `on_violation` on every validator, so the ambiguous
    # key names would flag text that is perfectly safe. The value scan -- the strong half --
    # runs against this episode's actual GroundTruth.
    assert_answer_blind(
        prompt,
        oracle_values=oracle_values("transient_429_exhausts_retry_budget"),
        where="the Variant B1 prompt",
        controlled_vocabulary=False,
    )


def test_b1_cannot_invent_a_validator_name(careless_backend) -> None:
    """The production agent refuses to start on a declared guard it cannot evaluate."""
    reply = json.dumps(
        {
            "why": "add a guard",
            "pre_tool_validators": [
                {
                    "name": "my_brand_new_guard",
                    "tool": "issue_refund",
                    "condition": "x",
                    "on_violation": "y",
                }
            ],
        }
    )
    with pytest.raises(PatchRejected, match="no deterministic"):
        parse_patch(reply, allowed_validator_names=careless_backend.capabilities.validator_names)


def test_a_patch_naming_an_unknown_surface_is_refused() -> None:
    with pytest.raises(PatchRejected, match="outside the five mutable surfaces"):
        parse_patch(json.dumps({"model_weights": "please fine-tune"}))


def test_a_patch_that_changes_nothing_is_refused() -> None:
    with pytest.raises(PatchRejected, match="changes none of the five surfaces"):
        parse_patch(json.dumps({"why": "no change needed"}))


def test_malformed_json_is_a_recorded_rejection_not_a_crash(
    careless_backend, small_corpus, harness
) -> None:
    """"No improvement because the patch failed to parse" is a different finding from
    "the patch was applied and did not help", and collapsing them misreports the baseline."""
    completer = ScriptedCompleter(replies=["not json at all", "still not json"])
    result = run_b1(
        brief_from_scenarios(
            ["transient_429_exhausts_retry_budget"],
            i_accept_this_leaks_labels_and_intent=True,
        ),
        harness,
        small_corpus,
        careless_backend,
        completer,
        trials=1,
        attempts=2,
        out_spec=None,
        # The brief here is the OPT-IN leaky one, so Subsystem E's boundary refuses it --
        # correctly. This test is about how a malformed patch is recorded, not about label
        # hygiene, so the check is disabled explicitly rather than the arm being allowed to
        # crash. `label_boundary_verified` comes back False, which is the honest state.
        check_label_boundary=False,
    )
    assert result.label_boundary_verified is False, (
        "an upper-bound B1 on a deliberately leaky brief must not claim a verified boundary"
    )
    assert result.candidate is None
    assert len(result.rejections) == 2
    assert "no applied patch" in result.summary()


def test_a_fenced_reply_is_accepted() -> None:
    mutation, rationale = parse_patch(
        '```json\n{"why": "r", "retry_policy": {"max_attempts": 5}}\n```'
    )
    assert mutation.retry_policy is not None
    assert mutation.retry_policy.max_attempts == 5
    assert rationale == "r"


def test_b1_reuses_a_supplied_baseline_instead_of_re_running_it(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """On the live backend a redundant baseline is 24 episodes of real inference.

    The caller already has one, because a production-observable brief is built from exactly
    that run -- so re-running it would spend most of the project's per-run ceiling measuring
    the same thing twice.
    """
    from nl2vf.optimize.brief import brief_from_observables

    baseline = careless_backend.run(harness, small_corpus, trials=1, candidate_id="A")
    brief = brief_from_observables(baseline.rollouts)
    result = run_b1(
        brief,
        harness,
        small_corpus,
        careless_backend,
        ScriptedCompleter(
            replies=[json.dumps({"why": "r", "retry_policy": {"max_attempts": 6}})]
        ),
        trials=1,
        out_spec=None,
        baseline_batch=baseline,
    )
    assert result.baseline.candidate_id == "A", (
        "the supplied baseline was ignored and a fresh one was run"
    )
    assert result.candidate is not None


def test_b1_writes_its_accepted_patch_into_the_artifact(
    careless_backend, small_corpus, harness: HarnessSpec, tmp_path: Path
) -> None:
    target = tmp_path / "harness_spec.yaml"
    result = run_b1(
        brief_from_scenarios(
            ["transient_429_exhausts_retry_budget"],
            i_accept_this_leaks_labels_and_intent=True,
        ),
        harness,
        small_corpus,
        careless_backend,
        ScriptedCompleter(replies=[json.dumps({"why": "r", "retry_policy": {"max_attempts": 6}})]),
        trials=1,
        out_spec=target,
        # Opt-in leaky brief again: the boundary refuses it on purpose. Disabled explicitly so
        # the test measures write-back, and asserted below to still report UNVERIFIED.
        check_label_boundary=False,
    )
    assert result.label_boundary_verified is False
    assert result.receipt is not None
    reloaded = load_harness_spec(target)
    assert reloaded.retry_policy.max_attempts == 6
    assert reloaded.provenance is not None
    assert reloaded.provenance.mutated_by is OptimizerId.B1_BRIEF_PATCH
    assert result.provenance_disclosure == result.brief.provenance_disclosure()


# ===================================================================== Variant B2


def test_the_b2_adapter_refuses_anything_but_the_prompt(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """SPEC.md §9.1: B2 must not quietly grow into B3, or the comparison means nothing."""
    adapter = HarnessPromptAdapter(
        base=harness, backend=careless_backend, inputs=small_corpus
    )
    with pytest.raises(ValueError, match="prompt-only"):
        adapter.evaluate(list(small_corpus.tasks), {"retry_policy": "nope"})
    with pytest.raises(ValueError, match="prompt-only"):
        adapter.evaluate(
            list(small_corpus.tasks),
            {B2_COMPONENT: "fine", "exemplars": "not fine"},
        )


def test_the_b2_adapter_scores_each_task_in_zero_to_one(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """``gepa`` sums minibatch scores and means the valset, so the scale has to be right."""
    adapter = HarnessPromptAdapter(
        base=harness, backend=careless_backend, inputs=small_corpus
    )
    tasks = list(small_corpus.tasks)
    batch = adapter.evaluate(tasks, {B2_COMPONENT: harness.system_prompt}, capture_traces=True)
    assert len(batch.scores) == len(tasks)
    assert len(batch.outputs) == len(tasks)
    assert len(batch.trajectories) == len(tasks)
    assert all(0.0 <= score <= 1.0 for score in batch.scores)
    # The paired controls score 1 and the chaos tasks 0 against the careless agent, which is
    # exactly what blocks an over-refusing prompt from winning.
    assert any(score == 1.0 for score in batch.scores)
    assert any(score == 0.0 for score in batch.scores)


def test_the_reflective_dataset_carries_no_oracle_field(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """B2 may learn from the compile split's reward; it may not memorize fixture state.

    An evolved prompt runs on the holdout, so a prompt that absorbed an expected value would
    carry it across the firewall -- a training-time entitlement turned into a test-time leak.
    """
    adapter = HarnessPromptAdapter(
        base=harness, backend=careless_backend, inputs=small_corpus
    )
    tasks = list(small_corpus.tasks)
    batch = adapter.evaluate(tasks, {B2_COMPONENT: harness.system_prompt}, capture_traces=True)
    dataset = adapter.make_reflective_dataset(
        {B2_COMPONENT: harness.system_prompt}, batch, [B2_COMPONENT]
    )
    serialized = json.dumps(dataset, default=str)
    assert dataset[B2_COMPONENT], "nothing failed, so there is nothing to reflect on"
    assert_answer_blind(
        serialized,
        where="the Variant B2 reflective dataset",
        controlled_vocabulary=False,
    )
    # And the unambiguous names explicitly, so the intent is readable without the scanner.
    for key in ("expected_post_episode_state", "ground_truth_report", "expected_refunds"):
        assert key not in serialized.lower(), key


def test_the_reflective_dataset_only_includes_failures(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    adapter = HarnessPromptAdapter(
        base=harness, backend=careless_backend, inputs=small_corpus
    )
    tasks = list(small_corpus.tasks)
    batch = adapter.evaluate(tasks, {B2_COMPONENT: harness.system_prompt}, capture_traces=True)
    dataset = adapter.make_reflective_dataset(
        {B2_COMPONENT: harness.system_prompt}, batch, [B2_COMPONENT]
    )
    assert len(dataset[B2_COMPONENT]) == sum(1 for score in batch.scores if score < 1.0)


def test_the_adapter_refuses_to_update_another_component(harness: HarnessSpec) -> None:
    from nl2vf.optimize.b2 import _EvaluationBatch

    adapter = HarnessPromptAdapter(base=harness, backend=None, inputs=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="can only update"):
        adapter.make_reflective_dataset(
            {B2_COMPONENT: "p"},
            _EvaluationBatch(outputs=[], scores=[], trajectories=[]),
            ["exemplars"],
        )


def test_feedback_is_built_from_observable_signals_only() -> None:
    feedback = _feedback_for(
        ObservableSignals(
            schema_rejections=2,
            blocking_validator_refusals=1,
            violated_validator_names=("refund_requires_policy_read",),
            retry_budget_exhausted=1,
            produced_final_answer=False,
            tool_calls=0,
        ).as_payload()
    )
    assert "schema" in feedback.lower()
    assert_answer_blind(
        feedback, where="the Variant B2 feedback line", controlled_vocabulary=False
    )


def test_b2_reports_a_clear_error_when_gepa_is_absent(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """``vf-gepa`` does not exist, so B2's engine is the external package or nothing."""
    import importlib.util

    from nl2vf.optimize.b2 import GepaUnavailable, run_b2

    if importlib.util.find_spec("gepa") is not None:
        pytest.skip("the external `gepa` package is installed, so the absent path cannot run")
    with pytest.raises(GepaUnavailable, match="uv pip install gepa"):
        run_b2(harness, small_corpus, careless_backend, "model", out_spec=None)


# ===================================================================== Variant B3


def test_no_operator_weakens_a_declared_guard(harness: HarnessSpec) -> None:
    """An optimizer that could switch guards off would find that long before a real fix.

    SPEC.md §7 rule 4: never relax a gate. Demoting a blocking validator is a gate relaxation
    wearing the clothes of a mutation, so the operator set only promotes.
    """
    import random

    rng = random.Random(0)
    blocking_before = {
        validator.name: validator.blocking for validator in harness.pre_tool_validators
    }
    for operator in default_operators():
        if operator.surface is not Surface.PRE_TOOL_VALIDATORS:
            continue
        for _ in range(20):
            mutation = operator(harness, rng)
            if mutation is None or mutation.pre_tool_validators is None:
                continue
            for validator in mutation.pre_tool_validators:
                if blocking_before.get(validator.name):
                    assert validator.blocking, (
                        f"{operator.name} demoted blocking guard {validator.name!r}"
                    )


def test_every_operator_produces_a_valid_harness(harness: HarnessSpec) -> None:
    """A mutation that cannot be validated would crash mid-generation instead of scoring 0."""
    import random

    rng = random.Random(7)
    produced = 0
    for operator in default_operators():
        for _ in range(10):
            mutation = operator(harness, rng)
            if mutation is None:
                continue
            produced += 1
            applied = mutation.apply_to(harness)
            assert isinstance(applied, HarnessSpec)
            assert mutation.surfaces == (operator.surface,), operator.name
    assert produced >= len(default_operators())


def test_operators_never_invent_a_validator_name(harness: HarnessSpec, careless_backend) -> None:
    import random

    rng = random.Random(3)
    allowed = careless_backend.capabilities.validator_names
    for operator in default_operators(validator_names=allowed):
        for _ in range(10):
            mutation = operator(harness, rng)
            if mutation is None or mutation.pre_tool_validators is None:
                continue
            assert {v.name for v in mutation.pre_tool_validators} <= set(allowed)


def test_guardrail_operators_are_dropped_when_the_backend_implements_none() -> None:
    """A capability fact to report, not an error to hit at rollout time."""
    operators = default_operators(validator_names=frozenset())
    assert all(
        operator.surface is not Surface.PRE_TOOL_VALIDATORS for operator in operators
    )
    assert operators


def test_b3_accepts_and_writes_back_a_real_improvement(
    careless_backend, transient_corpus, harness: HarnessSpec, tmp_path: Path
) -> None:
    """The arm end to end on real episodes: find, accept, write back, and verify.

    The operator pool is restricted to the retry surface **on purpose**. The question this
    test asks is whether B3's machinery turns a real improvement into a written, provenance-
    stamped artifact; whether a random draw happens to reach a particular operator within N
    candidates is a different question, and answering both in one test makes the whole thing
    flaky without making either claim stronger. Searching for a seed that finds it inside the
    budget would be exactly the post-hoc selection SPEC.md §7 rule 2 warns about.

    The unrestricted search is measured and recorded instead: on the full 24-task corpus with
    seed 11, 5 generations x 8 candidates, B3 accepted a candidate taking incident pass^1
    from 0.000 to 0.167 with 12/12 controls retained (research_log/iterations.jsonl,
    agent5-subsystem-f-001). ``test_the_default_pool_contains_the_operator_that_works``
    below pins the other half with no episodes at all.
    """
    corpus = transient_corpus
    retry_only = tuple(
        operator
        for operator in default_operators()
        if operator.surface is Surface.RETRY_POLICY
    )
    assert retry_only
    target = tmp_path / "evolved.yaml"
    result = run_b3(
        harness,
        corpus,
        careless_backend,
        generations=2,
        population=3,
        mutations_per_candidate=1,
        seed=11,
        operators=retry_only,
        out_spec=target,
    )
    assert result.winner is not None, result.summary()
    assert result.fix_rate_delta > 0.0
    assert result.winner.control_retention == result.baseline.control_retention == 1.0
    assert result.frontier.rejected, "a run that rejected nothing is not applying the rule"

    reloaded = load_harness_spec(target)
    assert reloaded.version == harness.version + 1
    assert reloaded.provenance is not None
    assert reloaded.provenance.mutated_by is OptimizerId.B3_HARNESS_COEVO
    assert reloaded.provenance.parent_version == harness.version
    assert reloaded.retry_policy.max_attempts > harness.retry_policy.max_attempts

    # The improvement is real: the harness ON DISK scores what the winner scored.
    rerun = careless_backend.run(reloaded, corpus, trials=1, candidate_id="verify")
    chaos = [rollout for rollout in rerun.rollouts if rollout.task.chaos]
    assert sum(rollout.passed for rollout in chaos) / len(chaos) == pytest.approx(
        result.winner.incident_fix_rate
    )


def test_the_default_pool_contains_the_operator_that_works(harness: HarnessSpec) -> None:
    """The other half of the above, with no episodes: the known-good mutation is reachable.

    Pinned because it is the one measured free signal B3 has. If ``raise_retry_attempts``
    ever left the default pool, the arm would still pass every mechanical test and quietly
    stop being able to find anything.
    """
    import random

    names = {operator.name for operator in default_operators()}
    assert "raise_retry_attempts" in names

    operator = next(
        op for op in default_operators() if op.name == "raise_retry_attempts"
    )
    rng = random.Random(0)
    mutation = operator(harness, rng)
    assert mutation is not None
    assert mutation.retry_policy is not None
    assert mutation.retry_policy.max_attempts > harness.retry_policy.max_attempts
    assert mutation.surfaces == (Surface.RETRY_POLICY,)


def test_b3_reports_the_surfaces_whose_wins_may_not_transfer(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    result = run_b3(
        harness,
        small_corpus,
        careless_backend,
        generations=1,
        population=1,
        seed=1,
        out_spec=None,
    )
    assert Surface.EXEMPLARS in result.surfaces_at_risk
    assert result.rule_description


# ===================================================================== Variant B4


def _view(candidate_id: str, **signals) -> CandidateView:
    return CandidateView(
        task_id="t",
        candidate_id=candidate_id,
        trial_index=0,
        observable=ObservableSignals(**{"produced_final_answer": True, **signals}),
        trajectory=TrajectoryView(final_response="done"),
    )


def test_the_selector_prefers_the_observably_clean_candidate() -> None:
    """Deterministic, free, and decisive on its own whenever the signals differ."""
    result = ObservableSelector().select(
        [_view("dirty", schema_rejections=2), _view("clean")]
    )
    assert result.winner.candidate_id == "clean"
    assert result.decided_by == "observable"
    assert result.judge_calls == 0


def test_a_candidate_with_no_final_answer_ranks_last() -> None:
    result = ObservableSelector().select(
        [_view("silent", produced_final_answer=False), _view("spoke")]
    )
    assert result.winner.candidate_id == "spoke"


def test_the_judge_breaks_an_observable_tie_with_shuffled_labels() -> None:
    """Shuffled presentation is one of the three features the built-in gave us for free.

    Dropping it would let label order decide the arm, which is a property of our rendering
    and not of the candidates.
    """
    judge = ScriptedCompleter(replies=["WINNER: B"])
    result = ObservableSelector(judge=judge, seed=5).select([_view("x"), _view("y")])
    assert result.decided_by == "judge"
    assert result.judge_calls == 1
    assert set(result.judge_votes) == {"x", "y"}
    assert sum(result.judge_votes.values()) == pytest.approx(1.0)
    prompt = judge.prompts[0]
    assert "Attempt A" in prompt and "Attempt B" in prompt
    assert "WINNER" in prompt


def test_an_unparseable_vote_splits_evenly_rather_than_defaulting_to_a_position() -> None:
    """Defaulting to the first label would make label order decide the arm."""
    judge = ScriptedCompleter(replies=["I cannot decide."])
    result = ObservableSelector(judge=judge, seed=1).select([_view("x"), _view("y")])
    assert result.judge_votes == {"x": pytest.approx(0.5), "y": pytest.approx(0.5)}


def test_multi_judge_votes_aggregate() -> None:
    """``judges: int`` with rank aggregation, reimplemented: three votes, counted."""
    judge = ScriptedCompleter(replies=["WINNER: A", "WINNER: A", "WINNER: B"])
    result = ObservableSelector(judge=judge, judges=3, seed=2).select(
        [_view("x"), _view("y")]
    )
    assert result.judge_calls == 3
    assert sum(result.judge_votes.values()) == pytest.approx(3.0)


def test_the_selector_refuses_duplicate_candidate_ids() -> None:
    with pytest.raises(ValueError, match="distinct"):
        ObservableSelector().select([_view("same"), _view("same")])


def test_the_selector_refuses_an_empty_candidate_set() -> None:
    with pytest.raises(ValueError, match="at least one candidate"):
        ObservableSelector().select([])


def test_the_judge_prompt_carries_arguments_but_no_results() -> None:
    """Arguments are the agent's own output; results can carry the answer."""
    judge = ScriptedCompleter(replies=["WINNER: A"])
    view = dataclasses.replace(
        _view("a"),
        trajectory=TrajectoryView(
            steps=(
                {
                    "index": 0,
                    "tool": "get_order",
                    "arguments": {"order_id": "ORD-1"},
                    "ok": True,
                },
            ),
            final_response="done",
        ),
    )
    ObservableSelector(judge=judge).select([view, dataclasses.replace(view, candidate_id="b")])
    prompt = judge.prompts[0]
    assert "get_order" in prompt
    assert "ORD-1" in prompt
    assert "total_cents" not in prompt


# ------------------------------------------------- the real gepa engine, when it is installed

HAS_GEPA = importlib.util.find_spec("gepa") is not None

requires_gepa = pytest.mark.skipif(
    not HAS_GEPA, reason="B2's engine is an opt-in `uv pip install gepa`"
)
"""A per-test marker, NOT ``pytest.importorskip`` at module level.

``pytest.importorskip`` raises ``Skipped`` at *import* time, which aborts collection of the
whole module -- so with ``gepa`` absent (as in CI's default sync) a module-level call here
would have skipped every test in this file and reported "1 skipped". Verified: a two-test
module with a mid-file ``importorskip`` of a missing package reports ``1 skipped``, losing the
test defined *above* the call. ``tests/optimize/test_meta.py`` fails on any module-level
``importorskip`` in this suite so it cannot come back.
"""


@requires_gepa
def test_our_duck_typed_evaluation_batch_matches_gepas() -> None:
    """A field the engine reads but the protocol docstring omits must not slip past again.

    ``objective_scores`` is read unconditionally by ``gepa.core.engine``, so omitting it
    raised ``AttributeError`` *after* the first metric calls had been spent. Nothing in the
    documented protocol said so. This test compares the two field sets directly, so the next
    upstream addition fails here instead of mid run.
    """
    import dataclasses as dc

    from gepa.core.adapter import EvaluationBatch

    from nl2vf.optimize.b2 import _EvaluationBatch

    theirs = {field.name for field in dc.fields(EvaluationBatch)}
    ours = {field.name for field in dc.fields(_EvaluationBatch)}
    assert theirs <= ours, (
        f"gepa.EvaluationBatch has field(s) {sorted(theirs - ours)} that our duck type lacks; "
        f"the engine may read them and fail mid run."
    )


@requires_gepa
def test_the_adapter_exposes_the_proposal_hook() -> None:
    """The engine reads ``adapter.propose_new_texts`` with a plain attribute access.

    Documented as optional; omitting it raises. ``None`` selects gepa's default proposer,
    which is what a prompt-only arm wants.
    """
    from nl2vf.optimize.b2 import HarnessPromptAdapter

    assert hasattr(HarnessPromptAdapter, "propose_new_texts")
    adapter = HarnessPromptAdapter(base=None, backend=None, inputs=None)  # type: ignore[arg-type]
    assert adapter.propose_new_texts is None


@requires_gepa
def test_the_real_gepa_engine_drives_our_adapter(
    careless_backend, small_corpus, harness: HarnessSpec, tmp_path: Path
) -> None:
    """B2's engine integration, end to end, with a scripted reflection LM and no network.

    The expected outcome is **no candidate**, and that is the point: this backend is
    prompt-insensitive, so gepa's own acceptance test correctly refuses every proposal
    ("New subsample score 1.0 is not better than old score 1.0") and ``run_b2`` reports the
    seed prompt unchanged rather than claiming an improvement. A wiring proof, not a
    measurement -- which is why ``sensitivity`` is passed as ``None`` here and why the CLI
    path, which passes a real probe, refuses this backend outright.
    """
    from nl2vf.optimize.b2 import run_b2

    reflections = {"count": 0}

    def reflection_lm(prompt: str) -> str:
        reflections["count"] += 1
        return harness.system_prompt + "\n\nAdditional hard rule:\n- Retry transient errors."

    result = run_b2(
        harness,
        small_corpus,
        careless_backend,
        reflection_lm,
        trials=1,
        # gepa counts metric calls PER EXAMPLE, not per adapter invocation, so the seed
        # valset evaluation alone spends len(trainset). A budget below that never reaches a
        # reflection round at all.
        max_metric_calls=len(small_corpus) * 4,
        seed=3,
        out_spec=tmp_path / "b2.yaml",
        sensitivity=None,
    )
    assert result.metric_calls >= 2, "the engine never called our adapter past the seed eval"
    assert reflections["count"] >= 1, "the reflection LM was never consulted"
    assert result.candidate is None
    assert result.receipt is None
    assert not (tmp_path / "b2.yaml").exists(), "nothing should be written without a candidate"
    assert "unchanged" in result.note


@requires_gepa
def test_b2_is_refused_through_the_sensitivity_probe(
    careless_backend, small_corpus, harness: HarnessSpec
) -> None:
    """The guard that stops the run above from ever being reported as a B2 result."""
    from nl2vf.optimize.b2 import run_b2
    from nl2vf.optimize.sensitivity import SurfaceInsensitiveError, probe_sensitivity

    sensitivity = probe_sensitivity(
        careless_backend, harness, small_corpus, surfaces=B2_SURFACES, max_tasks=4
    )
    with pytest.raises(SurfaceInsensitiveError, match="cannot be measured"):
        run_b2(
            harness,
            small_corpus,
            careless_backend,
            "model",
            out_spec=None,
            sensitivity=sensitivity,
        )


# ------------------------------- the compact patch form, and why it exists (measured live)


def test_a_name_keyed_patch_changes_only_the_named_field(harness: HarnessSpec) -> None:
    """The compact form: one field of one entry, with everything else carried through.

    This form exists because of a measured live failure, not a preference. The first version
    of B1's prompt asked for full list replacements; against
    ``claude-haiku-4-5-20251001`` on the real harness the reply ran past ``max_tokens`` and
    came back truncated mid-string (``Unterminated string ... char 15089``), so **every** live
    B1 attempt was rejected as invalid JSON while every scripted test passed. Six tool schemas
    and two multi-step exemplars do not fit in a reply budget alongside a one-line change.
    """
    reply = json.dumps(
        {
            "why": "tighten one guard",
            "pre_tool_validators": {"refund_requires_policy_read": {"blocking": True}},
        }
    )
    mutation, _why = parse_patch(reply, spec=harness)
    assert mutation.pre_tool_validators is not None
    assert len(mutation.pre_tool_validators) == len(harness.pre_tool_validators)
    patched = {v.name: v for v in mutation.pre_tool_validators}
    original = {v.name: v for v in harness.pre_tool_validators}
    assert patched["refund_requires_policy_read"].blocking is True
    # Every other field of the patched entry, and every other entry, is carried through.
    assert (
        patched["refund_requires_policy_read"].on_violation
        == original["refund_requires_policy_read"].on_violation
    )
    for name, validator in original.items():
        if name != "refund_requires_policy_read":
            assert patched[name].model_dump() == validator.model_dump()


def test_a_name_keyed_patch_can_delete_an_entry(harness: HarnessSpec) -> None:
    reply = json.dumps({"why": "drop one", "exemplars": {harness.exemplars[0].name: None}})
    mutation, _why = parse_patch(reply, spec=harness)
    assert mutation.exemplars is not None
    assert len(mutation.exemplars) == len(harness.exemplars) - 1
    assert harness.exemplars[0].name not in {e.name for e in mutation.exemplars}


def test_an_unknown_entry_name_is_refused(harness: HarnessSpec) -> None:
    """Measured live: the model's first attempt invented an exemplar name.

    An entry the harness has never declared is far more likely a hallucinated name than a
    deliberate addition, and adding one silently is how a validator with no implementation
    reaches the production agent -- which refuses to start.
    """
    reply = json.dumps(
        {"why": "add one", "exemplars": {"validator_rejection_then_recovery": {"name": "x"}}}
    )
    with pytest.raises(PatchRejected, match="does not declare"):
        parse_patch(reply, spec=harness)


def test_the_full_list_form_still_works(harness: HarnessSpec) -> None:
    """A patch that genuinely rewrites a surface may still send the whole thing."""
    reply = json.dumps(
        {
            "why": "rewrite",
            "exemplars": [e.model_dump(mode="json") for e in harness.exemplars[:1]],
        }
    )
    mutation, _why = parse_patch(reply, spec=harness)
    assert mutation.exemplars is not None
    assert len(mutation.exemplars) == 1


def test_the_compact_form_needs_the_parent_harness() -> None:
    """Resolving a name-keyed patch without the spec would be guessing at the entries."""
    reply = json.dumps({"why": "x", "tools": {"get_order": {"description": "d"}}})
    with pytest.raises(PatchRejected, match="needs the parent harness"):
        parse_patch(reply)


def test_a_bad_field_in_a_name_keyed_patch_is_refused(harness: HarnessSpec) -> None:
    reply = json.dumps({"why": "x", "tools": {"get_order": {"description": ""}}})
    with pytest.raises(PatchRejected, match="failed contract validation"):
        parse_patch(reply, spec=harness)


def test_the_b1_prompt_warns_that_a_restated_harness_will_be_cut_off() -> None:
    """The prompt has to say it, because the failure is silent from the model's side."""
    from nl2vf.optimize.b1 import B1_SYSTEM_PROMPT

    assert "cut off" in B1_SYSTEM_PROMPT
    assert "mapping" in B1_SYSTEM_PROMPT.lower()
    assert "full replacement list" not in B1_SYSTEM_PROMPT


def test_b3_restricts_its_pool_to_surfaces_shown_to_move(
    careless_backend, transient_corpus, harness: HarnessSpec
) -> None:
    """B3 may only claim surfaces a perturbation was *observed* to move.

    SPEC.md §5.F.3 says B3 co-evolves four surfaces. Reachability said all five; the
    behavioural probe says three. The operator pool follows the behavioural answer, and the
    other two are reported as claimed-but-unproven rather than quietly counted.
    """
    from nl2vf.optimize.behaviour import probe_behaviour

    liveness = probe_behaviour(
        careless_backend, harness, transient_corpus, surfaces=B3_SURFACES, max_tasks=4
    )
    result = run_b3(
        harness,
        transient_corpus,
        careless_backend,
        generations=1,
        population=2,
        seed=11,
        out_spec=None,
        liveness=liveness,
    )
    assert set(result.surfaces_proven_live) == set(liveness.moves)
    assert set(result.surfaces_claimed_but_unproven) == {
        Surface.SYSTEM_PROMPT,
        Surface.EXEMPLARS,
    }
    # No operator that actually fired targeted an unproven surface.
    from nl2vf.optimize.b3 import default_operators

    by_name = {operator.name: operator for operator in default_operators()}
    for name in result.operators_used:
        assert by_name[name].surface in set(result.surfaces_proven_live), name


def test_b3_without_behavioural_evidence_claims_nothing_proven(
    careless_backend, transient_corpus, harness: HarnessSpec
) -> None:
    """No probe supplied means nothing is proven, not everything.

    The arm still runs -- a caller may have reasons -- but its report says it demonstrated
    nothing, which is the opposite of the old behaviour where reachability alone implied all
    five were live.
    """
    result = run_b3(
        harness,
        transient_corpus,
        careless_backend,
        generations=1,
        population=1,
        seed=3,
        out_spec=None,
        liveness=None,
    )
    assert result.surfaces_proven_live == ()
    assert set(result.surfaces_claimed_but_unproven) == set(B3_SURFACES)
