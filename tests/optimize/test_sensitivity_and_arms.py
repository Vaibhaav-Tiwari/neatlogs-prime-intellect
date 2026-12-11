"""The guard against an arm claiming an improvement it could not have earned.

Reachability says a mutation arrives at the evaluated harness. **Sensitivity** says the agent
being evaluated can act on it. The two come apart, measurably, and the gap is where an unearned
claim lives:

Against Agent 1's deterministic reference agents, ``retry_policy``, ``pre_tool_validators`` and
the *schema* half of the tool surface are sensitive, because the runtime enforces them.
``system_prompt`` and ``exemplars`` are **insensitive**, because a reference agent is a Python
program that decides from conversation state and cannot read prompt text at all.

Variant B2 mutates the system prompt and nothing else. So on this backend B2's ceiling is zero
**by construction**, and "B3 beat B2" would be a true statement about the backend and a false
one about harness co-evolution. These tests assert that the code refuses to produce that claim.
"""

from __future__ import annotations

import pytest

from nl2vf.contracts import HarnessSpec
from nl2vf.optimize.sensitivity import (
    Sensitivity,
    SurfaceInsensitiveError,
    comparison_is_meaningful,
    probe_sensitivity,
)
from nl2vf.optimize.surfaces import B2_SURFACES, B3_SURFACES, Surface


@pytest.fixture(scope="module")
def careless_sensitivity(request):
    """One probe, shared across this module: it runs real episodes and is the slow part."""
    from nl2vf.firewall import write_holdout_lock
    from nl2vf.harness import load_harness_spec
    from nl2vf.optimize.admission import admit
    from nl2vf.optimize.backends.workload1 import (
        AgentKind,
        Workload1Backend,
        corpus_tasks,
    )

    spec = load_harness_spec()
    backend = Workload1Backend(agent=AgentKind.CARELESS)
    tasks = corpus_tasks(seeds=(1,))
    directory = request.config.rootpath / ".pytest_cache" / "optimize"
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / "sensitivity_lock.json"
    write_holdout_lock(
        ["ops_sql_agent:held_back_scenario:seed99"],
        lock,
        compile_trace_ids=[task.task_id for task in tasks],
    )
    inputs = admit(list(tasks), context="sensitivity-module", lock_path=lock)
    return probe_sensitivity(backend, spec, inputs, surfaces=B3_SURFACES, max_tasks=6)


def test_the_mechanically_enforced_surfaces_are_sensitive(careless_sensitivity) -> None:
    """These three are what gives Variant B3 real signal on a free, deterministic backend."""
    for surface in (Surface.RETRY_POLICY, Surface.PRE_TOOL_VALIDATORS, Surface.TOOLS):
        assert careless_sensitivity[surface].sensitivity is Sensitivity.SENSITIVE, (
            careless_sensitivity[surface].detail
        )


def test_the_prompt_shaped_surfaces_are_insensitive(careless_sensitivity) -> None:
    """A reference agent cannot read prompt text. Measured, not assumed."""
    for surface in (Surface.SYSTEM_PROMPT, Surface.EXEMPLARS):
        assert careless_sensitivity[surface].sensitivity is Sensitivity.INSENSITIVE, (
            careless_sensitivity[surface].detail
        )


def test_b2_is_refused_on_a_backend_that_cannot_read_prompts(careless_sensitivity) -> None:
    """The single most important guard in this subsystem.

    A prompt-only arm whose only surface is inert would report a measured zero, which reads
    as "prompt evolution does not help" rather than "prompt evolution was never exercised".
    """
    with pytest.raises(SurfaceInsensitiveError, match="cannot be measured"):
        careless_sensitivity.require_any(B2_SURFACES, arm="B2")


def test_b3_is_permitted_because_it_has_other_surfaces(careless_sensitivity) -> None:
    """B3 owns five surfaces and is a real experiment if even one of them moves the metric."""
    careless_sensitivity.require_any(B3_SURFACES, arm="B3")


def test_a_b2_vs_b3_comparison_is_refused_on_this_backend(careless_sensitivity) -> None:
    ok, reason = comparison_is_meaningful(
        careless_sensitivity, {"B2": B2_SURFACES, "B3": B3_SURFACES}
    )
    assert ok is False
    assert "B2" in reason
    assert "zero by construction" in reason


def test_a_b3_only_report_is_permitted(careless_sensitivity) -> None:
    ok, reason = comparison_is_meaningful(careless_sensitivity, {"B3": B3_SURFACES})
    assert ok is True
    assert "comparable" in reason


def test_a_stochastic_backend_reports_inconclusive_without_spending_anything(
    harness: HarnessSpec, small_corpus
) -> None:
    """A stochastic agent's single-rollout diff is not evidence, so nothing is run.

    Declining to answer is better than burning the budget to produce an unsound answer; the
    honest home for the prompt-shaped arms is the live backend, which this says explicitly.
    """
    from nl2vf.optimize.backends.workload1 import AgentKind, Workload1Backend

    live = Workload1Backend(agent=AgentKind.LIVE)
    report = probe_sensitivity(live, harness, small_corpus, surfaces=B3_SURFACES)
    assert report.deterministic is False
    assert all(
        result.sensitivity is Sensitivity.INCONCLUSIVE for result in report.results
    )
    assert "stochastic" in report[Surface.SYSTEM_PROMPT].detail
    # An INCONCLUSIVE surface does not trip require_any: undecidable is not disproved.
    report.require_any(B2_SURFACES, arm="B2")


def test_insensitive_is_distinguished_from_inconclusive(careless_sensitivity) -> None:
    """Three states, not two. "We could not tell" must never read as "it does not work"."""
    states = {result.sensitivity for result in careless_sensitivity.results}
    assert Sensitivity.INSENSITIVE in states
    assert Sensitivity.SENSITIVE in states


def test_the_sensitivity_report_is_serializable_for_the_research_log(
    careless_sensitivity,
) -> None:
    import json

    payload = careless_sensitivity.as_payload()
    assert json.loads(json.dumps(payload))["deterministic"] is True
    assert set(payload["surfaces"]) == {surface.value for surface in B3_SURFACES}
