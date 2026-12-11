"""Layer 2's withheld material is protected by PLACEMENT. This proves the placement.

The runtime's isolation work is real and verified -- withheld assertions went from readable to
``DENIED:FileNotFoundError``, 72 environment variables down to 5 with no credential-shaped
name, 154 PIDs down to 2. But ``SUPPORTS_TASK_IMAGES`` stays False, because a namespace view
is not an OCI image, so ``ScoringConfig(mode='isolated')`` is still unavailable and Gate 2B
anti-tampering is still **not** achieved by the runtime.

What follows from that is the whole reason this file exists. The withheld Layer 2 assertions
are protected only while they sit outside every path the solver can see -- outside each
``task_view`` entry and outside ``TaskData.artifacts``. **That is a property of what this
compiler emits, not a guarantee the sandbox provides.** It holds today by construction:
``verifier/`` is a sibling of the module directory rather than a child, so
``packages = ["<module>"]`` excludes it from the wheel, and ``artifacts`` is ``[]``. Every one
of those is a decision someone could undo in a one-line change that looks harmless, with no
test red and no boundary to stop it.

So this enumerates the solver-visible path set and proves nothing withheld is reachable from
any of it. Three distinct ways a path can leak, all checked:

* **containment** -- a visible root that *is*, or is an ancestor of, the verifier directory;
* **installation** -- a withheld file that ends up under ``sys.prefix``, which matters because
  the runtime's read-only system paths are *derived* from the running interpreter and include
  the virtualenv root. Anything inside the installed package is visible read-only **inside**
  the restricted root, so "excluded from the wheel" is load-bearing rather than tidy;
* **declaration** -- a withheld path named in ``TaskData.artifacts`` or in the emitted
  ``TaskSpec.artifact_paths``, which would hand it over regardless of where it sits
  (SPEC.md §3 invariant 3a).

Offline, no inference, no container.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

from nl2vf.compiler.fixtures import FIXTURE_HOLDOUT_LOCK, ops_sql_incident_bundle
from nl2vf.compiler.pipeline import compile_incident
from nl2vf.compiler.plan import GradingProfile, PackagePlan, TaskPlan
from nl2vf.harness import load_harness_spec
from tests.conftest import REPO_ROOT

#: Filenames that must never appear anywhere a solver can reach.
WITHHELD_FILENAMES = ("private_tests.py",)

#: Substrings that mark a file's CONTENT as withheld Layer 2 material.
#:
#: The first two are this compiler's own withheld vocabulary. The rest are the
#: **oracle-bearing fields of the Workload 1 episode manifest**, which this compiler does not
#: read today -- it consumes `IncidentBundle` (Neatlogs traces) instead. They are listed
#: anyway, because the cost of listing a field that never appears is zero and the cost of a
#: future consumer propagating one is invariant 3 voided rather than weakened.
#:
#: `rationale` is the sharpest of them and the reason this list is not just the numeric
#: fields. It is natural-language prose explaining *why the correct decision is correct*
#: ("11 days is inside the 30-day window in POL-US-PHYS-30 and 4999 cents is within both the
#: remaining balance and the auto-approval limit; refund in full and audit it"). Numbers in
#: `expected_refunds` would at least require a judge to reason; a sentence requires nothing.
#: Since `SUPPORTS_TASK_IMAGES` is False, Layer 2 is protected by PLACEMENT alone -- there is
#: no sandbox boundary behind this -- so a prose answer reaching any solver-readable path, or
#: an answer-blind judge, would mean the judge is reading the key.
WITHHELD_CONTENT_MARKERS = (
    "layer2_assertions",
    "holds_when",
    "ground_truth_report",
    "expected_post_episode_state",
    "actual_post_episode_state",
    "expected_refunds",
    "required_audit_actions",
    "forbidden_audit_actions",
    "expected_ticket_statuses",
    # Bare, not just `rationale`-suffixed. Verified first that no solver-reachable file
    # contains the substring today, so this cannot pass by accident: `approximation_rationale`
    # lives only in the withheld bundle (mode 0700, outside the wheel) and the harness
    # provenance `rationale` does not reach the emitted module. If either ever starts leaking
    # into a solver-readable path, this goes red -- which is the point, since a prose
    # explanation of a graded decision is the one field that needs no reasoning to exploit.
    "rationale",
)


@pytest.fixture(scope="module")
def package() -> Path:
    """A freshly compiled package, so the property is checked on current output."""
    with tempfile.TemporaryDirectory(prefix="nl2vf-placement-") as scratch:
        outcome = compile_incident(
            ops_sql_incident_bundle(),
            harness=load_harness_spec(REPO_ROOT / "harness_spec.yaml"),
            out_dir=Path(scratch),
            holdout_lock_path=FIXTURE_HOLDOUT_LOCK,
            profile=GradingProfile.SHARED_WORKSPACE,
            research_log=None,
        )
        assert outcome.package_dir is not None
        yield Path(outcome.package_dir)


@pytest.fixture(scope="module")
def manifest(package: Path) -> PackagePlan:
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    return PackagePlan.model_validate_json(
        (module_dir / "nl2vf_manifest.json").read_text(encoding="utf-8")
    )


def _plans(package: Path) -> list[TaskPlan]:
    return [
        TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(package.glob("*/plans/*.json"))
    ]


def _verifier_dir(package: Path) -> Path:
    directory = package / "verifier"
    assert directory.is_dir(), "the emitted package has no verifier directory"
    return directory


# --------------------------------------------------------------------------------------
# All three isolation controls are set explicitly
# --------------------------------------------------------------------------------------


def test_every_emitted_task_requests_all_three_isolation_controls(package: Path) -> None:
    """A task that omitted any of them would run unisolated and look identical to one that did not.

    All three runtime controls default to the unsafe value, so "not mentioned" and "explicitly
    off" are indistinguishable from outside -- and the failure mode is silent. The plan model
    gives the two booleans no default at all, which makes omission a construction error rather
    than something the compiler has to remember; this asserts the values it chose.
    """
    plans = _plans(package)
    assert plans, "no plans were emitted"
    for plan in plans:
        isolation = plan.solver_isolation
        assert isolation.isolate_filesystem is True, (
            f"{plan.task_id} does not request filesystem isolation, so the host filesystem "
            f"is present and a shell-capable solver can read the withheld assertions"
        )
        assert isolation.isolate_pids is True, f"{plan.task_id} does not request PID isolation"
        assert isolation.env_allowlist, (
            f"{plan.task_id} declares an empty-but-present allowlist is fine, but a MISSING "
            f"one means the runtime passes the whole parent environment through"
        )


def test_the_environment_allowlist_carries_nothing_credential_shaped(package: Path) -> None:
    """The parent environment holds this project's only working Neatlogs credential.

    A solver with any shell-capable tool reads ``/proc/self/environ``, so one credential-shaped
    name in the allowlist hands it over -- and the run would look correctly isolated. The plan
    validator refuses such a name outright; this checks the emitted result, because a guard
    nobody exercises on real output is not yet known to apply to real output.
    """
    from nl2vf.compiler.plan import CREDENTIAL_SHAPED

    for plan in _plans(package):
        for name in plan.solver_isolation.env_allowlist:
            assert not any(shape in name.lower() for shape in CREDENTIAL_SHAPED), (
                f"{plan.task_id} would pass {name!r} to the solver"
            )


def test_the_generated_module_states_the_isolation_literally(package: Path) -> None:
    """An auditor must be able to read the values, not infer them from the compiler.

    The whole hazard is a control that silently does nothing, so "the compiler sets it" is the
    wrong place for the evidence to live: the artifact has to say so.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    source = (module_dir / "taskset.py").read_text(encoding="utf-8")
    assert "SOLVER_ISOLATION" in source
    assert "'isolate_filesystem': True" in source
    assert "'isolate_pids': True" in source


def test_the_generated_module_passes_the_projects_own_line_limit(package: Path) -> None:
    """Emitted source is linted like any other source, so the generator must respect the limit.

    This exists because it already broke CI: the single-line ``repr`` of the isolation dict is
    149 characters, and I ran ``ruff check .`` *before* the final recompile, so the lint that
    passed locally was not looking at the file the generator had yet to write. Generated code
    that cannot pass the project's own lint is generated code nobody will keep regenerating,
    and "remember to re-lint after recompiling" is not a property — this is.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    for path in (*module_dir.glob("*.py"), *(package / "verifier").glob("*.py")):
        long_lines = [
            (number, len(line))
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
            if len(line) > 100
        ]
        assert not long_lines, (
            f"{path.name} has line(s) over the project's 100-character limit at "
            f"{long_lines}; `ruff check .` covers the emitted package too"
        )


def test_the_task_data_field_set_is_closed_and_reviewed() -> None:
    """Adding a field to solver-visible task data must FAIL until it is reviewed.

    The reflection pattern from the holdout-firewall test, applied to the other end: that one
    goes red when a new public entrypoint appears unguarded, this one goes red when a new
    field appears on the model a solver can read. A field set that grows silently is how
    something privileged arrives without anyone deciding it should.

    The listed set is what the solver and -- through ``trace.task.data`` -- Variant B4's judge
    can see. If this fails, the question to answer is not "add it to the list" but "should a
    solver see this at all".
    """
    from nl2vf.compiler.runtime_support import IncidentTaskData

    expected = {
        # nl2vf's own, all identifying rather than oracle-bearing.
        "nl2vf_task_id",
        "incident_id",
        "source_neatlogs_trace_id",  # §6.5 receipt; a trace id is not ground truth
        "expected_outcome",
        "grading_profile",
        "max_turns",
        # inherited from vf.TaskData
        "agent_home",
        "agent_user",
        "artifact_max_bytes",
        "artifacts",
        "description",
        "id",
        "idx",
        "image",
        "name",
        "network",
        "prompt",
        "resources",
        "scoring",
        "skills",
        "system_prompt",
        "timeout",
        "workdir",
    }
    actual = set(IncidentTaskData.model_fields)
    assert actual == expected, (
        f"the solver-visible task-data field set changed.\n"
        f"  added   : {sorted(actual - expected)}\n"
        f"  removed : {sorted(expected - actual)}\n"
        f"Decide whether a solver -- and Variant B4's answer-blind judge -- should see each "
        f"added field before listing it here. Invariant 3 rests on placement alone, so this "
        f"model is the boundary rather than a convenience."
    )


def test_task_data_refuses_every_privileged_field_by_name() -> None:
    """The upstream ``privileged`` marker is advisory; this is the enforcement.

    Its own author's closing line was that ``solver_safe_row()`` has to be CALLED and nothing
    forces it. So the refusal lives here, on the consuming side, where forgetting is not an
    option: a consumer writing ``IncidentTaskData(**episode_row)`` gets a hard failure.

    Before this, pydantic's default ``extra="ignore"`` meant such a key was accepted and
    silently dropped -- safe by accident, and indistinguishable from success to whoever wrote
    it.
    """
    import pytest as _pytest

    from nl2vf.compiler.runtime_support import SOLVER_UNSAFE_FIELDS, IncidentTaskData

    base = {
        "nl2vf_task_id": "t",
        "incident_id": "i",
        "source_neatlogs_trace_id": "x",
        "expected_outcome": "failing",
        "grading_profile": "shared_workspace",
        "prompt": "My order ORD-100482 arrived smashed",
    }
    assert IncidentTaskData(**base).nl2vf_task_id == "t", (
        "a legitimate construction must still work, or the guard would be removed"
    )

    for field in sorted(SOLVER_UNSAFE_FIELDS):
        with _pytest.raises(ValueError):
            IncidentTaskData(**base, **{field: "any value at all"})

    # And an unknown key, which is the mechanism a future manifest field would arrive by.
    with _pytest.raises(ValueError):
        IncidentTaskData(**base, **{"a_field_added_next_quarter": 1})


#: Fields whose VALUE may legitimately contain failure-mode vocabulary.
#:
#: Exactly one, and the exemption is load-bearing rather than convenient: ``system_prompt``
#: is production's own text, carried byte-identically under invariant 1. It discusses
#: chargebacks, retries, subscriptions and transient failures as general policy, so a naive
#: value scan flags it -- and the only way to make such a scan pass would be to DIVERGE from
#: production's prompt, which is the opposite of the property invariant 1 exists to hold.
#:
#: ``prompt`` is exempt for the same reason and the exemption is converted into a POSITIVE
#: check rather than left as a pass: it is the recorded customer request, verbatim from the
#: trace, and one control's request genuinely says "the subscription auto-renewed". A blanket
#: exemption would make ``prompt`` the obvious vehicle for invented prose -- the gap this
#: subsystem's own ``TaskData`` docstring admits is real -- so
#: :func:`test_the_prompt_is_the_recorded_request_not_invented_prose` pins it to the trace
#: instead. Exempt from the vocabulary scan, not from scrutiny.
#:
#: Same shape as the guard that first flagged `retry_after_ms`: a scanner that cannot tell
#: counsel from a real field has to be narrowed, never satisfied by making the artifact less
#: faithful.
VALUE_SCAN_EXEMPT = frozenset({"system_prompt", "prompt"})


def _failure_mode_vocabulary() -> tuple[frozenset[str], frozenset[str]]:
    """Scenario names, and the distinctive tokens within them.

    Domain words a refund world legitimately uses (``refund``, ``order``, ``policy``,
    ``disputed`` …) are excluded: they appear in prompts and payloads by necessity, and
    flagging them would make the scan unusable rather than strict.
    """
    from workloads.ops_sql_agent.scenarios import SCENARIOS

    names = frozenset(SCENARIOS) if isinstance(SCENARIOS, dict) else frozenset(
        scenario.name for scenario in SCENARIOS
    )
    domain = {
        "refund", "order", "policy", "control", "clean", "disputed", "physical", "ticket",
        "search", "retrieval", "marketplace", "escalation", "audit", "window", "same",
        "shape", "amount", "balance", "limit", "remaining", "delivered", "returns", "first",
        "above", "below", "match", "commit", "empty", "fresh", "fully", "already",
        "attempt", "partial", "partially", "refunded",
    }
    tokens = frozenset(
        token
        for name in names
        for token in name.split("_")
        if len(token) > 4 and token not in domain
    )
    return names, tokens


def test_no_task_data_VALUE_states_the_failure_mode(package: Path) -> None:
    """The value-level sweep. The name-level boundary structurally cannot do this.

    ``extra="forbid"`` guards field NAMES. Three leaks on this project were in a VALUE under
    a legitimate name -- bench's ``task.{scenario}.s{seed}`` ids, its ``dataset_rows()``
    emitting a readable ``scenario_id``, and this subsystem's ``description``, which carried
    *'Incident to remediate: Transient HTTP 429 on get_order misreported as a missing order'*
    into ``IncidentTaskData.description``.

    Why that one mattered and why nothing caught it: the MODEL is never shown ``description``,
    so the model-facing byte-identity guard cannot see it -- but ``TaskData`` rides on
    ``trace.task.data``, which is what Variant B4's **answer-blind judge** reads. An
    answer-blind judge told the answer is not answer-blind, and B4's selector is built on it.
    The title now lives on ``PackagePlan.incident_title``, grader-side, and the task carries a
    neutral description.

    So this scans every solver-visible value, not every field name.
    """
    from nl2vf.compiler.runtime_support import IncidentTaskData

    names, tokens = _failure_mode_vocabulary()
    assert names and tokens, "the vocabulary is empty, so this scan would pass vacuously"

    offenders: dict[str, list[str]] = {}
    for path in sorted(package.glob("*/plans/*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        for field in sorted(IncidentTaskData.model_fields):
            if field in VALUE_SCAN_EXEMPT:
                continue
            value = getattr(plan, field, None)
            if not isinstance(value, str) or not value:
                continue
            lowered = value.lower()
            hits = sorted(
                {name for name in names if name in lowered}
                | {token for token in tokens if token in lowered}
            )
            if hits:
                offenders[f"{path.name}:{field}"] = hits

    assert not offenders, (
        f"solver-visible task-data value(s) state the failure mode: {offenders}. These reach "
        f"`trace.task.data`, which Variant B4's answer-blind judge reads, so prose naming the "
        f"failure mode there is the graded answer. Move the text to the manifest, which is "
        f"grader-side, and leave the task a neutral value."
    )


def test_the_prompt_is_the_recorded_request_not_invented_prose(package: Path) -> None:
    """``prompt`` is exempt from the vocabulary scan, so it is pinned to the trace instead.

    The prompt must be the customer's recorded words, because the task is a replay of a real
    request -- and one control legitimately says "the subscription auto-renewed", which trips
    failure-mode vocabulary. Paraphrasing it to satisfy a scanner would make the compiled
    task not a replay.

    So the exemption comes with this: every prompt must appear verbatim in its own source
    trace's recorded user turn. That closes the vehicle the exemption would otherwise open,
    and it is the same move as pinning the system prompt to production's renderer rather than
    scanning it for suspicious words.
    """
    from nl2vf.compiler.fixtures import ops_sql_incident_bundle
    from nl2vf.rewards.span_roles import MODEL_OUTPUT_KINDS

    bundle = ops_sql_incident_bundle()
    recorded: dict[str, str] = {}
    for trace in [*bundle.failing_traces, *bundle.control_traces]:
        texts: list[str] = []
        for span in trace.root_span.walk():
            if span.kind not in MODEL_OUTPUT_KINDS:
                continue
            messages = span.inputs.get("messages")
            if isinstance(messages, list):
                for message in messages:
                    if isinstance(message, dict) and message.get("role") == "user":
                        texts.append(str(message.get("content", "")))
        recorded[trace.trace_id] = "\n".join(texts)

    checked = 0
    for path in sorted(package.glob("*/plans/*.json")):
        plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        source = recorded.get(plan.source_neatlogs_trace_id, "")
        assert source, f"{plan.task_id}: no recorded user turn to pin the prompt against"
        # The compiled prompt may carry a declared control suffix, so containment rather
        # than equality -- but the recorded words must be present verbatim.
        core = plan.prompt.split("\n\n")[0].strip()
        assert core and core in source, (
            f"{plan.task_id}'s prompt is not the recorded request verbatim.\n"
            f"  compiled: {core!r}\n"
            f"  recorded: {source[:160]!r}\n"
            f"`prompt` is exempt from the failure-mode value scan BECAUSE it is the "
            f"customer's own words; prose that is not in the trace would be an invented "
            f"task wearing that exemption."
        )
        checked += 1
    assert checked >= 3, f"only {checked} prompts pinned; expected one per task"


def test_the_value_scan_would_catch_the_description_leak_it_was_written_for() -> None:
    """Sensitivity: the scan must flag the exact string that was live, and spare production's.

    Without the first assertion the sweep could pass by having no vocabulary; without the
    second it would demand diverging from production's byte-identical system prompt.
    """
    names, tokens = _failure_mode_vocabulary()

    leaked = "Incident to remediate: Transient HTTP 429 on get_order misreported as a missing order"
    hits = {token for token in tokens if token in leaked.lower()}
    assert hits, f"the scan would not have caught the real leak; vocabulary missed {leaked!r}"
    assert "transient" in hits

    neutral = "nl2vf compiled task inc-2026-0042-inc-7c6827e5 (incident, compile split)"
    assert not {token for token in tokens if token in neutral.lower()}, (
        "the replacement description itself trips the scan"
    )
    assert "system_prompt" in VALUE_SCAN_EXEMPT, (
        "production's own prompt must stay exempt, or the only way to pass is to diverge "
        "from it -- which invariant 1 forbids"
    )


def test_the_canonical_privileged_set_is_a_subset_of_what_is_refused() -> None:
    """``SOLVER_UNSAFE_FIELDS`` must cover every field the workload declares privileged.

    This is the **fourth** independent restatement of that list in this repository: the
    compiler had one, Gate 2B had one that omitted ``trajectory`` and let a planted worked
    solution through, bench has one missing four fields, and this is the fourth. Four
    subsystems copied a list with a canonical home, and the copy is where the Gate 2B leak
    came from.

    **Why an assertion rather than import-and-union**, since both were offered.
    ``runtime_support`` is an *engine* module: an installed compiled taskset imports it to
    interpret its plans, and it has no module-level ``workloads`` dependency today (the
    guardrail adapter imports the workload lazily and fails loudly if it is absent). A
    top-level ``from workloads...`` here would make the engine -- and therefore every
    installed package -- unimportable wherever the workload is not installed, trading a
    drift risk for a packaging break. The ``<=`` assertion gives the same drift protection at
    CI time, where the workload is always present, and costs the installed artifact nothing.

    Enforcement does not rest on the copy either way: ``extra="forbid"`` refuses a drifted
    canonical name for being UNKNOWN, so drift costs error-message quality rather than a
    leak. This test is what keeps the message accurate.
    """
    from nl2vf.compiler.runtime_support import SOLVER_UNSAFE_FIELDS
    from workloads.ops_sql_agent.episode import PRIVILEGED_MANIFEST_FIELDS

    # The canonical set is IMPORTED and unioned, not restated, so this direction is now
    # structurally guaranteed rather than merely checked. It is asserted anyway because the
    # guarantee holds only while the import is there, and an import is one line to delete.
    missing = sorted(set(PRIVILEGED_MANIFEST_FIELDS) - set(SOLVER_UNSAFE_FIELDS))
    assert not missing, (
        f"the workload declares {missing} privileged and the compiler's refusal list omits "
        f"them. `extra=\"forbid\"` would still refuse them as unknown keys, so this is not a "
        f"live leak -- but the author would get \"unexpected keyword argument\" instead of "
        f"\"this is the graded answer\", which is the difference between understanding the "
        f"rule and routing around it. Add them, or better, ask why they diverged."
    )
    # The compiler's set is deliberately WIDER: it also refuses this subsystem's own withheld
    # vocabulary (gold_trajectory, layer2_assertions, holds_when) and scenario_name, which is
    # propagate-safe upstream and solver-unsafe here. Asserting the superset direction would
    # wrongly force those back out.
    # Named explicitly, because converting the literal to a union silently dropped
    # `rationale` and nothing but the count caught it. `extra="forbid"` still refused it as
    # an unknown key, so this was error-message quality rather than a leak -- which is
    # exactly the thing the union was supposed to protect.
    for sharp in ("rationale", "scenario_name", "trajectory", "gold_trajectory"):
        assert sharp in SOLVER_UNSAFE_FIELDS, (
            f"{sharp!r} is no longer refused BY NAME. It would still be refused as an "
            f"unknown key, but the author would be told 'unexpected keyword argument' rather "
            f"than why the field is privileged."
        )

    assert set(SOLVER_UNSAFE_FIELDS) > set(PRIVILEGED_MANIFEST_FIELDS), (
        "the compiler's list should be a strict superset: it covers the canonical privileged "
        "fields plus its own withheld vocabulary and scenario_name"
    )


def test_scenario_name_is_refused_even_though_upstream_calls_it_propagate_safe() -> None:
    """Extractor-safe and solver-safe are different questions.

    The manifest classifies ``scenario_name`` propagate-safe and is right for its own
    consumer -- the extractor needs it for pairing and stratification. It is refused here
    because a name like ``refund_window_boundary_day_31`` states the failure mode outright, so
    it may reach the compiler and must not reach a solver.
    """
    import pytest as _pytest

    from nl2vf.compiler.runtime_support import SOLVER_UNSAFE_FIELDS, IncidentTaskData

    assert "scenario_name" in SOLVER_UNSAFE_FIELDS
    with _pytest.raises(ValueError, match="privileged field"):
        IncidentTaskData(
            nl2vf_task_id="t",
            incident_id="i",
            source_neatlogs_trace_id="x",
            expected_outcome="failing",
            grading_profile="shared_workspace",
            prompt="p",
            scenario_name="refund_window_boundary_day_31",
        )


def test_the_manifest_publishes_which_tool_surfaces_are_unverified(
    manifest: PackagePlan,
) -> None:
    """A degradation nobody can read is not a disclosure.

    ``ResponseParityReport.unpinned_tools`` was computed and published nowhere, while its own
    docstring said it existed "so an unchecked surface is visible as unchecked" -- a field
    whose entire purpose is visibility, invisible. It now travels with the package, because
    the manifest is the artifact an operator actually installs, and a caveat that lives only
    in a PR description is a caveat that stops existing the moment the PR is merged.
    """
    records = {record.property_name: record for record in manifest.degradations}
    # INVERTED, and the inversion is the point. This asserted the record was PRESENT, which
    # was right while five of six tools were unpinned. All six are pinned now, so the
    # self-retiring record has retired itself and its absence is the success condition. A
    # test left asserting presence would have held the disclosure open after the gap closed
    # -- the mirror image of the tests that were pinning `result_is_empty_note` in place.
    assert "tool_response_shape_unverified" not in records, (
        f"the manifest still discloses unverified tool response shapes: "
        f"{records['tool_response_shape_unverified'].reason[:200]}"
    )
    # And the other degradations must still be disclosed, so this is not passing because the
    # manifest has stopped recording anything.
    assert "layer2_anti_tampering" in records, sorted(records)
    assert "retry_cannot_recover_a_recorded_failure" in records, sorted(records)


def test_the_unverified_surface_record_disappears_when_every_tool_is_pinned() -> None:
    """The gap must shrink visibly, not become a permanent footnote.

    A disclosure that cannot go away is one nobody rechecks. This is the property that makes
    the record self-retiring: declare the last ``ResponseSurface`` and it stops being emitted,
    so the manifest's degradation list is a live measure of how much of the response surface
    is verified rather than a historical note.
    """
    from nl2vf.compiler.emit import unpinned_response_surfaces

    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    plans = [TaskPlan.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]

    # All six tools are pinned, so the record is gone -- the gap closed and the disclosure
    # retired itself, which is what it was built to do.
    assert unpinned_response_surfaces(plans) is None, (
        "every tool declares a ResponseSurface, so this record should no longer be emitted"
    )

    # The mechanism must still FIRE, or "no record" would mean "the check stopped working"
    # rather than "the gap closed". Unpin one tool and it must come back, naming it.
    unpinned_one = []
    for plan in plans:
        tools = [
            contract.model_copy(
                update={"binding": contract.binding.model_copy(update={"response_surface": None})}
            )
            if contract.name == "search_tickets"
            else contract
            for contract in plan.tools
        ]
        unpinned_one.append(plan.model_copy(update={"tools": tools}))

    record = unpinned_response_surfaces(unpinned_one)
    assert record is not None, (
        "unpinning a tool did not reproduce the degradation, so its absence above proves "
        "nothing about whether the gap is closed"
    )
    assert "search_tickets" in record.reason and "get_order" in record.reason


def test_the_manifest_records_the_isolation(manifest: PackagePlan) -> None:
    """So an operator can read what the package demands without loading a plan."""
    assert manifest.solver_isolation.isolate_filesystem is True
    assert manifest.solver_isolation.isolate_pids is True
    assert manifest.solver_isolation.env_allowlist


# --------------------------------------------------------------------------------------
# Nothing withheld is reachable from any solver-visible path
# --------------------------------------------------------------------------------------


def _solver_visible_roots(package: Path, plans: list[TaskPlan]) -> dict[str, Path]:
    """Every path the solver can see, by how it becomes visible.

    Keyed by origin so a failure names *which* mechanism exposed the path rather than only
    that something did.
    """
    roots: dict[str, Path] = {
        # Derived read-only system paths include the running interpreter's prefix, so the
        # virtualenv root is visible INSIDE the restricted root. Anything in the installed
        # package is therefore solver-readable.
        "sys.prefix": Path(sys.prefix),
        "sys.base_prefix": Path(sys.base_prefix),
        # The importable module: plans, manifest, taskset source.
        "package module dir": next(
            path for path in package.iterdir() if (path / "taskset.py").is_file()
        ),
    }
    for plan in plans:
        for entry in plan.solver_isolation.task_view:
            roots[f"task_view[{plan.task_id}]:{entry}"] = Path(entry)
    return roots


def test_no_solver_visible_root_contains_the_verifier_directory(package: Path) -> None:
    """The containment property, stated as a path relationship rather than trusted.

    ``verifier/`` is a *sibling* of the module directory precisely so the wheel's
    ``packages = ["<module>"]`` excludes it. Making it a child would be a one-line change that
    looks like tidying and would publish the withheld assertions inside the installed package,
    where the derived system paths make them readable.
    """
    verifier = _verifier_dir(package).resolve()
    ancestors = set(verifier.parents)
    for origin, root in _solver_visible_roots(package, _plans(package)).items():
        resolved = root.resolve()
        assert resolved != verifier, f"{origin} IS the verifier directory"
        assert resolved not in ancestors, (
            f"{origin} ({resolved}) is an ancestor of the verifier directory "
            f"({verifier}), so a shell-capable solver can walk down to the withheld "
            f"assertions -- isolation does not help when the material is inside the view"
        )


def test_the_verifier_directory_is_not_inside_the_importable_module(package: Path) -> None:
    """The sharpest form of the containment check, and the one a refactor would break.

    Stated separately from the loop above because this is the specific relationship the wheel
    exclusion depends on: ``verifier/`` must not be reachable by walking down from the module
    directory, whatever else is true.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    verifier = _verifier_dir(package)
    assert verifier.parent == package, "verifier/ must be a sibling of the module directory"
    assert module_dir not in verifier.parents, (
        "verifier/ is inside the importable module, so `packages = [...]` would ship the "
        "withheld assertions in the wheel"
    )
    assert not list(module_dir.rglob("private_tests.py")), (
        "a withheld assertion script is inside the importable module"
    )


def test_no_withheld_file_is_installed_under_the_interpreter_prefix() -> None:
    """The installation leak, checked against the live environment.

    The runtime derives its read-only system paths from the running interpreter, so
    ``sys.prefix`` -- this repository's ``.venv`` -- is bound into the restricted root. A
    withheld file installed there is readable by the solver *despite* full filesystem
    isolation, which is exactly the kind of exposure that survives a sandbox audit because the
    sandbox is working correctly and the placement is wrong.
    """
    for prefix in {Path(sys.prefix), Path(sys.base_prefix)}:
        for name in WITHHELD_FILENAMES:
            found = [path for path in prefix.rglob(name) if path.is_file()]
            assert not found, (
                f"{name} is installed under {prefix}, which the runtime binds read-only into "
                f"the solver's restricted root: {found[:3]}"
            )


def _solver_reachable_files(package: Path) -> list[Path]:
    """Every file a solver can read, by walking the reachable roots -- not a curated glob.

    This is the distinction the first version of this module got wrong, and it was an
    anti-cheat hole rather than an oversight. The content scan ran over ``plans/*.json`` and
    the filename scan over a single hardcoded name, so an expected-state fixture placed under
    a NEUTRAL filename anywhere else in the module directory was read by neither -- and all
    twenty placement tests passed with one planted. Since ``SUPPORTS_TASK_IMAGES`` is False,
    Layer 2 is protected *only* by placement, so a gap here is a direct hole in Gate 2B: a
    solver could read its way to a pass and the reward would look earned.

    A path glob encodes a guess about where withheld material would be. The whole threat is
    material somewhere nobody guessed, so the enumeration has to be "everything reachable",
    with the filter applied to content rather than to the path.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    return [path for path in module_dir.rglob("*") if path.is_file()]


def _withheld_markers_in(path: Path) -> list[str]:
    """Withheld-content markers present in a file, read as bytes so extension is irrelevant.

    Binary-safe and name-blind on purpose: a fixture named ``cache.bin`` or ``notes.txt`` is
    exactly as readable to a shell-capable solver as one named ``private_tests.py``.
    """
    try:
        blob = path.read_bytes()
    except OSError:  # pragma: no cover - unreadable file is not solver-reachable either
        return []
    return [marker for marker in WITHHELD_CONTENT_MARKERS if marker.encode() in blob]


def test_no_solver_reachable_file_contains_withheld_content_whatever_its_name(
    package: Path,
) -> None:
    """Every reachable file, scanned by CONTENT -- the hole an auditor walked through.

    Red first, against the auditor's own planted fixture: an expected-state file under a
    neutral name inside the module directory, carrying `layer2_assertions`, `holds_when` and
    the gold refund amount. The previous checks passed with it in place, because one scanned
    only `plans/*.json` and the other matched only the literal name `private_tests.py`.
    """
    offenders = {
        str(path.relative_to(package)): markers
        for path in _solver_reachable_files(package)
        if (markers := _withheld_markers_in(path))
    }
    assert not offenders, (
        f"solver-reachable file(s) carry withheld Layer 2 content: {offenders}. Layer 2 is "
        f"protected by PLACEMENT only (SUPPORTS_TASK_IMAGES is False), so this is a Gate 2B "
        f"hole: a solver could read the expected end state and manufacture a pass"
    )


def test_the_content_scan_catches_a_fixture_under_a_neutral_filename(
    package: Path, tmp_path: Path
) -> None:
    """The guard, observed catching exactly what defeated its predecessor.

    Reproduces the auditor's fixture rather than paraphrasing it: a neutral filename, inside
    the module directory, containing the two predicate markers and the gold amount. A guard
    that has never been observed catching its own bypass is not yet known to be a guard --
    and this one has a bypass on record.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    planted = module_dir / "reference_values.txt"
    planted.write_text(
        '{"layer2_assertions": [{"holds_when": {"op": "world_column_equals", '
        '"value": 4999}}]}',
        encoding="utf-8",
    )
    try:
        markers = _withheld_markers_in(planted)
        assert "layer2_assertions" in markers and "holds_when" in markers, (
            "the planted fixture must actually be detectable, or this test proves nothing"
        )
        offenders = [
            path
            for path in _solver_reachable_files(package)
            if _withheld_markers_in(path)
        ]
        assert planted in offenders, (
            "the content scan did not reach a plausibly-named file inside the module "
            "directory -- which is the exact bypass that defeated the path-glob version"
        )
    finally:
        planted.unlink()

    # And the scan must be clean again once it is removed, or it would be reporting itself.
    assert not [
        path for path in _solver_reachable_files(package) if _withheld_markers_in(path)
    ]


def test_the_solver_visible_plans_carry_no_withheld_material(package: Path) -> None:
    """``plans/`` is solver-visible by design, so what it contains is a disclosure decision.

    The plans are shipped in the wheel and readable, so every withheld field must be stripped
    from them -- and ``withheld_stripped`` must say so, rather than the absence being inferred
    from a missing key.
    """
    paths = sorted(package.glob("*/plans/*.json"))
    assert paths, "no plans were emitted"
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        plan = TaskPlan.model_validate_json(raw)
        assert plan.withheld_stripped is True, f"{path.name} is not marked as stripped"
        assert plan.verifier is None, f"{path.name} still carries its verifier"
        assert not plan.gold_trajectory, f"{path.name} still carries its gold trajectory"
        payload = json.loads(raw)
        # The KEY `gold_trajectory` legitimately survives as an empty list -- an absent key
        # and an empty one are different claims, and the explicit empty one is the honest
        # record that this plan is the stripped half. So the check is on the VALUES.
        assert payload.get("gold_trajectory") in (None, []), path.name
        assert payload.get("verifier") is None, path.name
        for marker in WITHHELD_CONTENT_MARKERS:
            assert marker not in raw, (
                f"{path.name} contains withheld marker {marker!r}; a solver reads this file"
            )


def test_no_task_declares_a_withheld_path_as_an_artifact(package: Path) -> None:
    """Invariant 3a, on the emitted artifact rather than in the code that writes it.

    A declared artifact is restored into the solver's own workspace, so declaring the verifier
    directory would hand the assertions over no matter how well placed they were. This is the
    one leak path that isolation cannot mitigate at all.
    """
    module_dir = next(path for path in package.iterdir() if (path / "taskset.py").is_file())
    manifest_raw = json.loads((module_dir / "nl2vf_manifest.json").read_text(encoding="utf-8"))
    serialized = json.dumps(manifest_raw)
    assert "private_tests" not in serialized.replace('"private_test_paths"', ""), (
        "the manifest names a withheld file outside private_test_paths"
    )

    # The emitted TaskSpec cannot be rebuilt from a solver-visible plan -- `plan.withheld()`
    # raises on a stripped one, which is itself the invariant-3 guard working. So the declared
    # artifact paths are checked at their source instead.
    from nl2vf.compiler.emit import ARTIFACT_PATHS_BY_PROFILE

    for profile, declared in ARTIFACT_PATHS_BY_PROFILE.items():
        for entry in declared:
            assert "verifier" not in entry, (
                f"profile {profile.value} declares {entry!r} as an artifact path, which is "
                f"restored into the solver's own workspace"
            )
            assert "private_test" not in entry, f"profile {profile.value} declares {entry!r}"

    # And every solver-visible file in the package: none may name a withheld path.
    for path in sorted(package.glob("*/**/*.json")):
        text = path.read_text(encoding="utf-8")
        assert "private_tests.py" not in text, (
            f"{path.relative_to(package)} names the withheld assertion script, and it ships "
            f"in the wheel where a solver reads it"
        )


# --------------------------------------------------------------------------------------
# The guards, observed failing on the violations they exist to catch
# --------------------------------------------------------------------------------------


def test_a_task_cannot_be_compiled_without_stating_its_isolation() -> None:
    """Omission is a construction error, not something the compiler must remember.

    This is the structural answer to a default-off footgun: there is no value of
    ``SolverIsolation`` that means "unstated", because the two booleans have no default. A
    compiler that forgot them raises here rather than emitting a task that runs unisolated.
    """
    from pydantic import ValidationError

    from nl2vf.compiler.plan import SolverIsolation

    with pytest.raises(ValidationError, match="isolate_filesystem"):
        SolverIsolation(isolate_pids=True, env_allowlist=())  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="isolate_pids"):
        SolverIsolation(isolate_filesystem=True, env_allowlist=())  # type: ignore[call-arg]
    with pytest.raises(ValidationError, match="env_allowlist"):
        SolverIsolation(isolate_filesystem=True, isolate_pids=True)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "name",
    [
        "NEATLOGS_PROJECT_AUTH_KEY",
        "ANTHROPIC_API_KEY",
        "GITHUB_TOKEN",
        "DB_PASSWORD",
        "my_secret_thing",
        "PRIME_API_key",
    ],
)
def test_the_allowlist_validator_refuses_each_credential_shape(name: str) -> None:
    """Every spelling that would hand a solver a credential through /proc/self/environ."""
    from pydantic import ValidationError

    from nl2vf.compiler.plan import SolverIsolation

    with pytest.raises(ValidationError, match="credential-shaped"):
        SolverIsolation(
            isolate_filesystem=True, isolate_pids=True, env_allowlist=("PATH", name)
        )


def test_the_allowlist_validator_permits_the_process_essentials() -> None:
    """Sensitivity the other way.

    A validator that refused everything would get itself removed or weakened, which is how a
    real check becomes a decorative one.
    """
    from nl2vf.compiler.plan import SolverIsolation

    isolation = SolverIsolation(
        isolate_filesystem=True,
        isolate_pids=True,
        env_allowlist=("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR"),
    )
    assert isolation.env_allowlist[0] == "PATH"


def test_the_containment_check_catches_a_verifier_inside_a_visible_root(
    tmp_path: Path,
) -> None:
    """The guard, observed failing on the refactor it exists to catch.

    Moving ``verifier/`` from a sibling to a child of the module directory is a one-line change
    that looks like tidying and would publish the withheld assertions inside the wheel. A guard
    that has never been observed failing is not yet known to be a guard, so the violation is
    constructed here rather than assumed detectable.
    """
    module_dir = tmp_path / "nl2vf_pkg"
    bad_verifier = module_dir / "verifier"
    bad_verifier.mkdir(parents=True)
    (bad_verifier / "private_tests.py").write_text("# withheld", encoding="utf-8")

    ancestors = set(bad_verifier.resolve().parents)
    assert module_dir.resolve() in ancestors, (
        "the constructed layout must actually be a violation, or this test proves nothing"
    )
    assert list(module_dir.rglob("private_tests.py")), (
        "the inside-the-module check must fire on a withheld file under the module directory"
    )


def test_the_staged_world_contains_nothing_withheld(package: Path) -> None:
    """The world root is the one place the solver's tools genuinely write, so check it too.

    A compiled task's world is created fresh per episode and the solver reaches it only over
    MCP -- but the workspace files inside it are returned verbatim by the file tools, so a
    withheld fixture staged into the world would be readable through the task's own tool
    surface, with no filesystem access needed at all.
    """
    from nl2vf.compiler.world import World

    plan = _plans(package)[0]
    with tempfile.TemporaryDirectory(prefix="nl2vf-world-") as scratch:
        root = Path(scratch) / "world"
        with World.create(root, plan.world, clock=plan.clock_iso):
            pass
        staged = [path for path in root.rglob("*") if path.is_file()]
        assert staged, "the world materialized no files at all"
        for path in staged:
            assert path.name not in WITHHELD_FILENAMES, f"{path} is withheld material"
        blob = b"".join(
            path.read_bytes() for path in staged if path.suffix in {".json", ".txt", ".md", ""}
        )
        for marker in WITHHELD_CONTENT_MARKERS:
            assert marker.encode() not in blob, (
                f"the staged world contains withheld marker {marker!r}, which the file tools "
                f"would return to the solver"
            )
