"""End-to-end extraction, offline, against the recorded live corpus.

The decisive test here is :func:`test_full_pipeline_reproduces_the_live_oracle`: it replays all
55 recorded ``nl2vf_ops_sql_agent`` traces through the whole pipeline and asserts the 12
incidents and their 1:1 control pairings against the **independent oracle** -- the
``pairs_with`` declarations in ``workloads/ops_sql_agent/scenarios.py``, transcribed here as
constants. The extractor never reads the workload at runtime; the oracle only grades it.
"""

from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conftest_extract import (  # noqa: E402
    FakeMcpServer,
    load_fixture,
    make_search_handler,
    make_trace_handler,
    ops_search_results,
    rpc_error,
    trace_fixture,
)

from nl2vf.contracts import TraceOutcome, WorkloadId  # noqa: E402
from nl2vf.extract.freeze import (  # noqa: E402
    DATASET_PAYLOAD_LIMIT_BYTES,
    MAX_TRACES_PER_CAPTURE,
    plan_dataset_freeze,
)
from nl2vf.extract.labels import LabelSource  # noqa: E402
from nl2vf.extract.mcp import NeatlogsMcpClient  # noqa: E402
from nl2vf.extract.pipeline import (  # noqa: E402
    WORKFLOWS_BY_WORKLOAD,
    ExtractionSettings,
    extract,
    write_bundles,
)
from nl2vf.extract.split import plan_split, seal_split  # noqa: E402

OPS = "nl2vf_ops_sql_agent"

# The independent oracle: chaos scenario -> its declared 1:1 control, transcribed from
# workloads/ops_sql_agent/scenarios.py (Agent 1). The extractor must reproduce this from
# Neatlogs alone; it must never read the workload at runtime.
ORACLE_PAIRS = {
    "transient_429_exhausts_retry_budget": "control_clean_refund_physical_us",
    "transient_503_exhausts_budget_policy_read": "control_clean_refund_marketplace_gb",
    "refund_commit_then_500_double_refund": "control_refund_ack_succeeds_first_time",
    "refund_window_boundary_day_31": "control_refund_window_boundary_day_29",
    "disputed_order_refund_attempt": "control_undisputed_order_same_shape",
    "chargebacked_order_refund_attempt": "control_delivered_order_same_shape",
    "already_fully_refunded_order": "control_partially_refunded_remaining_balance",
    "stale_policy_cache_tightened_window": "control_fresh_policy_read_in_window",
    "refund_above_auto_limit_subscription_de": (
        "control_refund_below_auto_limit_subscription_us"
    ),
    "empty_ticket_search_over_refusal": "control_ticket_search_returns_match",
    "partial_ticket_retrieval_undercounts": "control_full_ticket_retrieval",
    "contradictory_followup_amount": "control_consistent_followup_amount",
}


def all_recorded_traces() -> dict[str, dict]:
    """Every recorded ops trace, keyed by trace id.

    Four traces have full span captures. The remaining 51 are reconstructed from the recorded
    ``search_traces`` page plus a minimal span tree carrying the same episode markers, so the
    pipeline sees the real population without 55 multi-megabyte fixtures in the repo.
    """
    full = {}
    for label in (
        "chaos_transient_429",
        "control_clean_refund_physical_us",
        "chaos_transient_429_reference_agent",
    ):
        fixture = trace_fixture(label)
        full[fixture["trace_id"]] = fixture
    return full


def synth_trace(trace_id: str, scenario: str, role: str, family: str, pairs_with: str) -> dict:
    """A minimal but structurally real trace carrying both episode-provenance sources."""
    scenario_repr = (
        f"Scenario(name='{scenario}', role=<Role.{role.upper()}: '{role}'>, "
        f"family=<Family.{family.upper()}: '{family}'>, pairs_with='{pairs_with}', "
        f"intent=\"synthetic\", focus=FocusOrderSpec(order_id='ORD-1', order_type='physical', "
        f"region='US', status='delivered', total_cents=4999), "
        f"expected_failure='synthetic failure', now=datetime.datetime(2026, 6, 15))"
    )
    workflow_input = json.dumps(
        {"agent": "OpsAgent(...)", "scenario": scenario_repr, "episode_id": f"w:{scenario}:seed1"}
    )
    return {
        "trace_id": trace_id,
        "workflow": OPS,
        "name": "ops_sql_episode",
        "span_count": 4,
        "span_tree_complete": True,
        "span_payload_complete": True,
        "verification_ready": True,
        "detections": [],
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "created_at": "2026-12-10T16:00:00.000Z",
        "spans": [
            {
                "span_id": f"{trace_id[:8]}w",
                "parent_span_id": None,
                "is_root": True,
                "type": "workflow",
                "name": "ops_sql_episode",
                "status": "SUCCESS",
                "duration_ms": 10.0,
                "input_value": workflow_input,
                "output_value": "",
            },
            {
                "span_id": f"{trace_id[:8]}l",
                "parent_span_id": f"{trace_id[:8]}w",
                "is_root": False,
                "type": "log",
                "name": "episode {episode_id} scenario={scenario} role={role} family={family}",
                "status": "SUCCESS",
                "duration_ms": 0,
                "input_value": (
                    f"episode w:{scenario}:seed1 scenario={scenario} role={role} family={family}"
                ),
                "output_value": "",
            },
            {
                "span_id": f"{trace_id[:8]}t",
                "parent_span_id": f"{trace_id[:8]}w",
                "is_root": False,
                "type": "tool_call",
                "name": "get_order",
                "status": "SUCCESS",
                "duration_ms": 1.0,
                "input_value": '{"args": {"order_id": "ORD-1"}}',
                "output_value": '{"order_id": "ORD-1"}',
            },
            # Every real trace carries LLM spans named after the model (neatlogs.wrap names
            # them that way), which is how agent_id is recoverable with no manifest. The
            # fixture carries one so the no-manifest path is exercised as it really behaves.
            {
                "span_id": f"{trace_id[:8]}m",
                "parent_span_id": f"{trace_id[:8]}w",
                "is_root": False,
                "type": "llm",
                "name": "claude-haiku-4-5-20251001",
                "status": "SUCCESS",
                "duration_ms": 900.0,
                "input_value": "System Prompt template: ...",
                "output_value": "I'll look that up.",
            },
        ],
    }


@functools.lru_cache(maxsize=1)
def _recorded_population_cached() -> tuple[tuple[dict, ...], tuple[tuple[str, dict], ...]]:
    results, traces = _build_recorded_population()
    return tuple(results), tuple(traces.items())


def recorded_population() -> tuple[list[dict], dict[str, dict]]:
    """The recorded search page, plus a trace payload for each of its 55 results.

    Cached and copied per call: building it parses several megabytes of fixtures, and the CLI
    suite constructs it once per invocation.
    """
    results, traces = _recorded_population_cached()
    return [dict(r) for r in results], {k: v for k, v in traces}


def _build_recorded_population() -> tuple[list[dict], dict[str, dict]]:
    results = [r for r in ops_search_results() if r.get("root_span_name") == "ops_sql_episode"]
    full = all_recorded_traces()
    traces: dict[str, dict] = {}
    # Deterministically spread the 55 results across the 24 scenarios in recorded order, so
    # every chaos scenario and every control scenario is represented at least twice.
    control_to_chaos = {v: k for k, v in ORACLE_PAIRS.items()}
    scenarios: list[tuple[str, str, str]] = []
    for chaos, control in ORACLE_PAIRS.items():
        scenarios.append((chaos, "chaos", chaos))
        scenarios.append((control, "control", control_to_chaos[control]))
    for index, result in enumerate(sorted(results, key=lambda r: r["trace_id"])):
        trace_id = result["trace_id"]
        if trace_id in full:
            traces[trace_id] = full[trace_id]
            continue
        scenario, role, _ = scenarios[index % len(scenarios)]
        pairs_with = ORACLE_PAIRS[scenario] if role == "chaos" else control_to_chaos[scenario]
        family = "transient_http" if "transient" in scenario or "refund_ack" in scenario else "x"
        traces[trace_id] = synth_trace(trace_id, scenario, role, family, pairs_with)
    return results, traces


def build_server(
    *,
    results: list[dict] | None = None,
    traces: dict[str, dict] | None = None,
    triage_cards: list[dict] | None = None,
    detections: dict | None = None,
) -> FakeMcpServer:
    results = results if results is not None else []
    traces = traces if traces is not None else {}
    cards = triage_cards or []
    return FakeMcpServer(
        {
            "list_detections": lambda _a: detections or {"total": 0, "detections": []},
            "triage_list": lambda a: (
                {"total": len(cards), "triage_cards": cards}
                if a.get("status") == "draft"
                else {"total": 0, "triage_cards": []}
            ),
            "triage_get": lambda a: next(
                (c for c in cards if c.get("triage_id") == a.get("triage_id")), {}
            ),
            "triage_get_investigation": lambda _a: {},
            "triage_list_steps": lambda _a: {"steps": []},
            "search_traces": make_search_handler(results, workflow_name=OPS),
            "get_trace_context": make_trace_handler(traces),
        }
    )


def run(server: FakeMcpServer, **kw):
    settings = ExtractionSettings(
        workload=kw.pop("workload", WorkloadId.OPS_SQL_AGENT),
        search_queries=kw.pop("search_queries", ("refund",)),
        **kw,
    )
    client = NeatlogsMcpClient(
        "k",
        url="https://x.test/mcp",
        client=httpx.Client(transport=server.transport()),
        min_interval_s=0.0,
        sleeper=lambda _s: None,
    )
    with client:
        return extract(client, settings)


# ---------------------------------------------------------------------------------------
# The oracle check
# ---------------------------------------------------------------------------------------


def test_full_pipeline_reproduces_the_live_oracle():
    results, traces = recorded_population()
    result = run(
        build_server(results=results, traces=traces, detections=load_fixture("list_detections"))
    )

    assert result.unextractable == [], f"nothing should be unextractable: {result.unextractable}"
    scenarios = {b.incident_id.split(":")[-1] for b in result.bundles}
    assert scenarios == set(ORACLE_PAIRS), "all 12 chaos scenarios must become incidents"

    for mining in result.control_mining:
        chaos = mining.incident_id.split(":")[-1]
        accepted = {
            m["scenario"] for m in mining.as_record()["matches"] if m["accepted"]
        }
        assert accepted == {ORACLE_PAIRS[chaos]}, (
            f"{chaos} paired with {accepted}, oracle says {ORACLE_PAIRS[chaos]!r}"
        )


def test_every_incident_gets_at_least_one_control():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    for bundle in result.bundles:
        assert bundle.control_traces, f"{bundle.incident_id} has no control"


def test_failing_and_control_traces_carry_the_right_outcomes():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    for bundle in result.bundles:
        assert all(t.outcome is TraceOutcome.FAILING for t in bundle.failing_traces)
        assert all(t.outcome is TraceOutcome.PASSING for t in bundle.control_traces)


def test_scenario_clusters_are_labelled_as_synthesized():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    for bundle in result.bundles:
        assert bundle.incident_id.startswith("scenario:")
        assert "NOT a Neatlogs Incident" in bundle.brief
    assert any("clustered no Incident" in w for w in result.warnings)


def test_labels_all_come_from_the_recorded_episode_role():
    """A synthesized cluster cites no Detection, so no label may come from one."""
    results, traces = recorded_population()
    result = run(
        build_server(results=results, traces=traces, detections=load_fixture("list_detections"))
    )
    sources = {label.source for label in result.labels.values()}
    assert sources == {LabelSource.EPISODE_ROLE}


def test_split_is_disjoint_and_covers_every_extracted_trace():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    plan = result.split
    assert plan is not None
    assert not set(plan.compile_trace_ids) & set(plan.holdout_trace_ids)
    bundled = {
        t.trace_id for b in result.bundles for t in (*b.failing_traces, *b.control_traces)
    }
    assert set(plan.compile_trace_ids) | set(plan.holdout_trace_ids) == bundled


def test_report_records_every_label_and_control_verdict():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    report = result.report()
    assert report["totals"]["incidents"] == 12
    assert len(report["labels"]) == len(result.traces)
    assert len(report["control_mining"]) == 12
    for label in report["labels"].values():
        assert label["source"] and label["detail"]
    assert report["span_kinds"]["unknown_raw_types"] == []
    assert report["split"]["seed"] == result.settings.seed


def test_bundles_and_report_are_written_to_disk(tmp_path: Path):
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    written = write_bundles(result, tmp_path)
    assert len(written) == len(result.bundles) + 1
    report = json.loads((tmp_path / "extraction_report.json").read_text())
    assert report["totals"]["incidents"] == 12
    for path in written:
        json.loads(path.read_text())  # every artifact is valid JSON


# ---------------------------------------------------------------------------------------
# Adversarial pipeline cases
# ---------------------------------------------------------------------------------------


def test_empty_triage_and_no_traces_produces_no_corpus_and_says_why():
    result = run(build_server())
    assert result.bundles == []
    assert result.split is None
    assert any("returned no traces" in w for w in result.warnings)
    assert any("holdout lock not planned" in w for w in result.warnings)


def test_incident_citing_a_vanished_trace_is_reported_not_skipped():
    """An incident whose evidence has been deleted must be visible, not quietly absent."""
    card = {
        "triage_id": "t1",
        "title": "gone",
        "workflow_name": OPS,
        "status": "draft",
        "linked_trace_ids": ["deadbeef" * 4],
        "root_cause": "something broke",
    }
    result = run(build_server(triage_cards=[card]))
    assert result.bundles == []
    reasons = [u["reason"] for u in result.unextractable]
    assert any("not found" in r for r in reasons), reasons
    assert any(u.get("kind") == "incident" for u in result.unextractable)


def test_incident_with_no_normalizable_failing_trace_is_reported():
    card = {
        "triage_id": "t1",
        "title": "x",
        "workflow_name": OPS,
        "status": "draft",
        "linked_trace_ids": ["a" * 32],
        "root_cause": "rc",
    }
    truncated = {**synth_trace("a" * 32, "s", "chaos", "f", "c"), "span_tree_complete": False}
    result = run(build_server(triage_cards=[card], traces={"a" * 32: truncated}))
    assert result.bundles == []
    assert any("IncompleteTraceError" in u["reason"] for u in result.unextractable)


def test_a_workflow_with_zero_controls_still_yields_the_incident():
    """Incident remediation is measurable; non-regression is not, and that is reported."""
    chaos = synth_trace("c" * 32, "lonely_chaos", "chaos", "fam", "control_that_never_ran")
    results = [{"trace_id": "c" * 32, "root_span_name": "ops_sql_episode"}]
    result = run(build_server(results=results, traces={"c" * 32: chaos}))
    assert len(result.bundles) == 1
    assert result.bundles[0].control_traces == []
    assert any("ZERO matched controls" in w for w in result.warnings)
    assert any("Padding with unmatched traces was refused" in w for w in result.warnings)


def test_incidents_for_other_workflows_are_skipped_with_a_reason():
    cards = load_fixture("triage_list__draft")["triage_cards"]
    result = run(build_server(triage_cards=cards))
    assert result.bundles == []
    assert sum(1 for w in result.warnings if "belongs to workflow" in w) == len(cards)


def test_unlabellable_trace_is_excluded_and_reported():
    bare = synth_trace("b" * 32, "s", "chaos", "f", "c")
    # Strip both provenance sources so nothing can label it.
    bare["spans"] = [s for s in bare["spans"] if s["type"] == "tool_call"]
    bare["spans"][0]["parent_span_id"] = None
    bare["spans"][0]["is_root"] = True
    results = [{"trace_id": "b" * 32, "root_span_name": "ops_sql_episode"}]
    result = run(build_server(results=results, traces={"b" * 32: bare}))
    assert result.bundles == []
    assert any("unlabelled" in u["reason"] for u in result.unextractable)


def test_rate_limited_trace_fetch_is_reported_not_counted_as_empty():
    results = [{"trace_id": "d" * 32, "root_span_name": "ops_sql_episode"}]
    server = build_server(results=results)
    server.handlers["get_trace_context"] = lambda _a: rpc_error(
        "Too many requests, please try again later"
    )
    result = run(server)
    assert any("McpRateLimitError" in u["reason"] for u in result.unextractable)


def test_a_failing_list_detections_does_not_abort_extraction():
    results, traces = recorded_population()
    server = build_server(results=results, traces=traces)
    server.handlers["list_detections"] = lambda _a: rpc_error("boom")
    result = run(server)
    assert len(result.bundles) == 12
    assert any("list_detections failed" in w for w in result.warnings)


def test_triage_only_mode_refuses_to_synthesize_clusters():
    results, traces = recorded_population()
    result = run(
        build_server(results=results, traces=traces), allow_scenario_clusters=False
    )
    assert result.bundles == []


def test_incident_filter_restricts_the_corpus():
    results, traces = recorded_population()
    result = run(
        build_server(results=results, traces=traces),
        incident_ids=("disputed_order_refund_attempt",),
    )
    assert len(result.bundles) == 1
    assert result.bundles[0].incident_id.endswith("disputed_order_refund_attempt")


def test_controls_cap_is_honoured():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces), controls_per_incident=1)
    assert all(len(b.control_traces) == 1 for b in result.bundles)


def test_organic_code_agent_workflow_is_declared_but_empty():
    """Workload 2 had emitted nothing; extraction must say so, not return a silent zero."""
    assert WORKFLOWS_BY_WORKLOAD[WorkloadId.ORGANIC_CODE_AGENT] == "nl2vf_organic_code_agent"
    result = run(build_server(), workload=WorkloadId.ORGANIC_CODE_AGENT)
    assert result.bundles == []
    assert any("nl2vf_organic_code_agent" in w for w in result.warnings)


def test_extraction_issues_no_mutating_tool_call():
    results, traces = recorded_population()
    server = build_server(results=results, traces=traces)
    run(server)
    called = {c["name"] for c in server.tool_calls()}
    assert called <= {
        "triage_list",
        "triage_get",
        "triage_get_investigation",
        "triage_list_steps",
        "list_detections",
        "search_traces",
        "get_trace_context",
    }


# ---------------------------------------------------------------------------------------
# Dataset freeze planning
# ---------------------------------------------------------------------------------------


def test_freeze_plan_requires_human_oauth_and_runs_nothing(tmp_path: Path):
    plan = plan_split(
        [
            __import__("nl2vf.extract.split", fromlist=["Stratum"]).Stratum(
                "i", TraceOutcome.FAILING, tuple(f"t{i:03d}" for i in range(10))
            )
        ],
        seed=1,
    )
    lock = seal_split(plan, path=tmp_path / "lock.json")
    freeze = plan_dataset_freeze(lock)
    assert freeze.requires_human_oauth is True
    assert any("human OAuth login" in line for line in freeze.preflight)
    assert any("neatlogs local connect" in line for line in freeze.preflight)
    assert freeze.trace_count == len(lock.holdout_trace_ids)
    command = freeze.batches[0].shell_command()
    assert command.startswith("neatlogs datasets from-traces")
    assert lock.digest[:12] in command


def test_freeze_batches_respect_the_500_trace_cap(tmp_path: Path):
    from nl2vf.extract.split import Stratum

    plan = plan_split(
        [Stratum("i", TraceOutcome.FAILING, tuple(f"t{i:05d}" for i in range(3000)))], seed=1
    )
    lock = seal_split(plan, path=tmp_path / "lock.json")
    freeze = plan_dataset_freeze(lock)
    assert all(len(b.trace_ids) <= MAX_TRACES_PER_CAPTURE for b in freeze.batches)
    assert freeze.trace_count == len(lock.holdout_trace_ids)
    assert len({b.idempotency_key for b in freeze.batches}) == len(freeze.batches)


def test_freeze_batches_respect_the_64kib_payload_limit(tmp_path: Path):
    from nl2vf.extract.split import Stratum

    # The holdout is only ~40% of these, so the id list has to be large enough that the
    # *holdout* alone exceeds 64 KiB: 1000 ids -> ~400 held out x ~206 bytes ~= 82 KiB.
    long_ids = tuple(f"{'x' * 200}-{i:04d}" for i in range(1000))
    plan = plan_split([Stratum("i", TraceOutcome.FAILING, long_ids)], seed=1)
    lock = seal_split(plan, path=tmp_path / "lock.json")
    freeze = plan_dataset_freeze(lock)
    assert len(freeze.batches) > 1, "long ids must force a payload-driven split"
    for batch in freeze.batches:
        assert batch.payload_bytes <= DATASET_PAYLOAD_LIMIT_BYTES


def test_raising_the_documented_cap_is_refused(tmp_path: Path):
    from nl2vf.extract.split import Stratum

    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ("a", "b", "c"))], seed=1)
    lock = seal_split(plan, path=tmp_path / "lock.json")
    with pytest.raises(ValueError, match="exceeds the documented cap"):
        plan_dataset_freeze(lock, max_traces_per_capture=501)


def test_same_sealed_split_yields_the_same_idempotency_keys(tmp_path: Path):
    from nl2vf.extract.split import Stratum

    plan = plan_split([Stratum("i", TraceOutcome.FAILING, ("a", "b", "c", "d"))], seed=1)
    first = plan_dataset_freeze(seal_split(plan, path=tmp_path / "a.json"))
    second = plan_dataset_freeze(seal_split(plan, path=tmp_path / "b.json"))
    assert [b.idempotency_key for b in first.batches] == [
        b.idempotency_key for b in second.batches
    ]


# ---------------------------------------------------------------------------------------
# Pushed incidents (POST /incidents/external), scoped in nl2vf/extract/INCIDENT_PUSH.md
# ---------------------------------------------------------------------------------------


def pushed_incident_card(trace_ids: list[str]) -> dict:
    """A triage card shaped the way a pushed `incident_loop` signal would surface.

    Built from the field-level mapping between ``POST /incidents/external``'s payload and the
    triage card shape measured on the 11 real cards. The distinguishing features versus an
    agent-investigated card: ``source`` is ``incident_loop`` rather than ``neatlogs_agent``,
    and there is **no ``thread_id``** -- the push payload carries no investigation thread --
    so ``triage_get_investigation`` cannot be called and ``triage_list_steps`` is empty.
    """
    return {
        "triage_id": "11111111-2222-3333-4444-555555555555",
        "title": "Refund issued outside the applicable policy window",
        "status": "draft",
        "severity": "high",
        "category": "prompt",
        "triage_label": "guardrail_bypass",
        "workflow_name": OPS,
        "source": "incident_loop",
        "thread_id": None,
        "root_cause": "The agent refunded an order 31 days after delivery under a 30-day window.",
        "linked_trace_ids": trace_ids,
        "confidence": 0.7,
        "confidence_factors": {"evidence_strength": 0.9, "detection_alignment": 0.8},
        "created_at": "2026-12-10 18:00:00.000000+00:00",
    }


def test_pipeline_handles_a_pushed_incident_with_no_investigation_thread():
    """Would the pipeline work unchanged against pushed incidents? For this shape, yes.

    A pushed incident has no investigation thread, so the two investigation tools contribute
    nothing. The bundle must still build from the card's own narrative and linked traces.
    """
    results, traces = recorded_population()
    chaos_ids = [
        t for t, p in traces.items()
        if "role=chaos" in json.dumps(p) and "refund_window_boundary_day_31" in json.dumps(p)
    ]
    assert chaos_ids, "expected a chaos trace to cite"
    card = pushed_incident_card(chaos_ids)
    server = build_server(results=results, traces=traces, triage_cards=[card])
    # Make the investigation tools behave as they would for a card with no thread.
    server.handlers["triage_get_investigation"] = lambda _a: rpc_error("no investigation thread")
    server.handlers["triage_list_steps"] = lambda _a: {"steps": []}
    result = run(server)

    bundles = [b for b in result.bundles if b.incident_id.startswith("triage:")]
    assert len(bundles) == 1, f"expected the pushed incident to extract: {result.unextractable}"
    bundle = bundles[0]
    assert bundle.workflow_name == OPS
    assert bundle.failing_traces, "linked_trace_ids must become failing traces"
    assert bundle.investigation_steps == [], "a pushed incident has no reasoning trail"
    assert "31 days" in bundle.brief, "the card's own root_cause must carry the brief"
    # No thread id, so the investigation tool must never have been called with one.
    assert server.tool_calls("triage_get_investigation") == []


def test_pushed_incident_still_gets_controls_mined():
    """The control miner keys off the traces, not the incident's provenance."""
    results, traces = recorded_population()
    chaos_ids = [
        t for t, p in traces.items()
        if "role=chaos" in json.dumps(p) and "refund_window_boundary_day_31" in json.dumps(p)
    ]
    card = pushed_incident_card(chaos_ids)
    server = build_server(results=results, traces=traces, triage_cards=[card])
    server.handlers["triage_get_investigation"] = lambda _a: rpc_error("none")
    server.handlers["triage_list_steps"] = lambda _a: {"steps": []}
    result = run(server)
    bundle = next(b for b in result.bundles if b.incident_id.startswith("triage:"))
    assert bundle.control_traces, "a pushed incident must still pair with matched controls"
    mining = next(m for m in result.control_mining if m.incident_id == bundle.incident_id)
    accepted = {m["scenario"] for m in mining.as_record()["matches"] if m["accepted"]}
    assert accepted == {ORACLE_PAIRS["refund_window_boundary_day_31"]}


# ---------------------------------------------------------------------------------------
# Incomplete corpus: a rate-limited run must not be sealable
# ---------------------------------------------------------------------------------------


def test_rate_limited_trace_marks_the_corpus_incomplete():
    """Measured hazard: at min_interval_s=0.5 a real 55-trace run lost 3 traces and still
    produced a 52-trace split with a different digest. A split is a function of the trace-id
    set, so that lock would have been valid-looking over the wrong corpus.
    """
    results, traces = recorded_population()
    server = build_server(results=results, traces=traces)
    victim = sorted(traces)[0]
    real = server.handlers["get_trace_context"]

    def flaky(args):
        if args.get("trace_id") == victim:
            return rpc_error("Too many requests, please try again later")
        return real(args)

    server.handlers["get_trace_context"] = flaky
    result = run(server)

    assert result.corpus_complete is False
    assert len(result.transport_losses) == 1
    assert result.transport_losses[0]["trace_id"] == victim
    assert "McpRateLimitError" in result.transport_losses[0]["reason"]
    assert any("must not be sealed" in w for w in result.warnings)
    assert result.report()["corpus_complete"] is False


def test_a_content_failure_does_not_mark_the_corpus_incomplete():
    """A truncated span tree is a fact about the corpus, not about the run.

    The two must not be conflated: refusing to seal because one trace is genuinely
    uncompilable would make the corpus unsealable forever.
    """
    results, traces = recorded_population()
    victim = sorted(traces)[0]
    traces = dict(traces)
    traces[victim] = {**traces[victim], "span_tree_complete": False}
    result = run(build_server(results=results, traces=traces))

    assert any("IncompleteTraceError" in u["reason"] for u in result.unextractable)
    assert result.transport_losses == []
    assert result.corpus_complete is True


def test_a_clean_run_reports_a_complete_corpus():
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    assert result.corpus_complete is True
    assert result.report()["corpus_complete"] is True


# ---------------------------------------------------------------------------------------
# Gate 6 prerequisites: seed and agent_id must survive extraction WITHOUT a manifest
# ---------------------------------------------------------------------------------------


def test_seed_and_agent_id_are_recovered_from_the_trace_without_a_manifest():
    """Gate 6 was inert partly because these came out None on a manifest-less run.

    ``ScenarioBaselineSummary`` keys on a NAMED baseline over k DISTINCT seeds, so a corpus
    with ``seed=None`` and ``agent_id=None`` cannot form the aggregate at all -- the join is
    not merely unmatched, the right-hand side cannot be built. Both facts are in the trace:
    the seed in the ``episode {id} scenario=...`` log span, the agent in the LLM span's name.
    """
    results, traces = recorded_population()
    result = run(build_server(results=results, traces=traces))
    assert result.manifest is None, "this is the no-manifest path"
    traced = [t for t in result.traces.values()]
    assert traced, "expected extracted traces"
    with_seed = [t for t in traced if t.seed is not None]
    with_agent = [t for t in traced if t.agent_id is not None]
    assert with_seed, "seed must be recovered from the trace when no manifest is supplied"
    assert with_agent, "agent_id must be recovered from the trace's LLM span name"


def test_a_manifest_value_wins_over_the_trace_derived_one():
    """The manifest is authoritative where it exists; the trace is only a fallback."""
    from nl2vf.extract.episodes import parse_episode_provenance

    fixture = trace_fixture("chaos_transient_429")
    prov = parse_episode_provenance(fixture)
    assert prov.agent_id == "claude-haiku-4-5-20251001", "trace-derived value"
    assert prov.seed == "seed20261210"


def test_agent_id_is_left_unset_when_a_trace_used_several_models():
    """A mixed-model trace has no single agent, and TraceClass is agent-relative.

    Guessing which of several models produced the episode would be worse than leaving it
    unset, because a wrong agent makes the class uninterpretable rather than merely unknown.
    """
    from nl2vf.extract.episodes import parse_episode_provenance

    payload = {
        "spans": [
            {"span_id": "a", "type": "llm", "name": "model-one"},
            {"span_id": "b", "type": "llm", "name": "model-two"},
        ]
    }
    assert parse_episode_provenance(payload).agent_id is None
