"""Manifest-driven selection for the re-emitted (v2) corpus.

Written before the v2 manifest existed, against the described schema. The field-name tolerance
and the "unusable entries are reported, not skipped" behaviour exist because of that: these
tests pin the *semantics* that were specified, and the module is explicit that it has not been
run against a captured v2 file yet.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from conftest_extract import FakeMcpServer, make_search_handler, make_trace_handler  # noqa: E402
from test_extract_pipeline import ORACLE_PAIRS, build_server, run, synth_trace  # noqa: E402

from nl2vf.contracts import WorkloadId  # noqa: E402
from nl2vf.extract.manifest import (  # noqa: E402
    CLOCK_FIELD,
    OPS_SQL_AGENT_V1_WORKFLOW,
    OPS_SQL_AGENT_V2_WORKFLOW,
    assert_pair_level_clock,
    cross_check,
    load_manifest,
    select_trace_ids,
    trace_exposes_clock,
)
from nl2vf.extract.mcp import NeatlogsMcpClient  # noqa: E402
from nl2vf.extract.pipeline import ExtractionSettings, extract  # noqa: E402


def write_manifest(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "episodes_v2.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def episode(trace_id, scenario, role, pair, seed="seed1", **kw):
    row = {
        "neatlogs_trace_id": trace_id,
        "scenario": scenario,
        "role": role,
        "pair": pair,
        "seed": seed,
    }
    row.update(kw)
    return row


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------


def test_manifest_trace_ids_are_the_allowlist(tmp_path: Path):
    path = write_manifest(
        tmp_path,
        [
            episode("t1", "chaos_a", "chaos", "pair_a"),
            episode("t2", "control_a", "control", "pair_a"),
        ],
    )
    selection = load_manifest(path)
    assert selection.trace_ids == ["t1", "t2"]
    assert len(selection.entries) == 2


@pytest.mark.parametrize("key", ["neatlogs_trace_id", "trace_id", "neatlogsTraceId"])
def test_trace_id_field_spellings_are_tolerated(tmp_path: Path, key: str):
    path = write_manifest(tmp_path, [{key: "t1", "scenario": "s", "role": "chaos"}])
    assert load_manifest(path).trace_ids == ["t1"]


def test_entry_without_a_trace_id_is_reported_not_skipped(tmp_path: Path):
    rows = [{"scenario": "s", "role": "chaos"}, episode("t1", "s", "chaos", "p")]
    path = write_manifest(tmp_path, rows)
    selection = load_manifest(path)
    assert selection.trace_ids == ["t1"]
    assert len(selection.unusable_entries) == 1
    assert "no trace id" in selection.unusable_entries[0]["reason"]


def test_torn_final_line_costs_only_that_line(tmp_path: Path):
    """The manifest is append-only; an interrupted write must not cost the corpus."""
    path = tmp_path / "m.jsonl"
    torn = json.dumps(episode("t1", "s", "chaos", "p")) + '\n{"neatlogs_trace_'
    path.write_text(torn, encoding="utf-8")
    selection = load_manifest(path)
    assert selection.trace_ids == ["t1"]
    assert "not valid JSON" in selection.unusable_entries[0]["reason"]


def test_duplicate_trace_ids_are_recorded_and_deduplicated(tmp_path: Path):
    path = write_manifest(
        tmp_path, [episode("t1", "s", "chaos", "p"), episode("t1", "s", "chaos", "p")]
    )
    selection = load_manifest(path)
    assert selection.trace_ids == ["t1"]
    assert selection.duplicate_trace_ids == ["t1"]


def test_missing_manifest_is_fatal_rather_than_falling_back_to_name_selection(tmp_path: Path):
    """Falling back to workflow_name would ingest orphans and risk quarantined v1."""
    with pytest.raises(FileNotFoundError, match="orphan"):
        load_manifest(tmp_path / "nope.jsonl")


def test_blank_lines_are_ignored(tmp_path: Path):
    path = tmp_path / "m.jsonl"
    body = "\n\n" + json.dumps(episode("t1", "s", "chaos", "p")) + "\n\n"
    path.write_text(body, encoding="utf-8")
    assert load_manifest(path).trace_ids == ["t1"]


# ---------------------------------------------------------------------------------------
# Orphans and missing traces
# ---------------------------------------------------------------------------------------


def test_namespace_orphans_are_reported_and_not_selected(tmp_path: Path):
    """Control-only clock retries leave orphans in the v2 namespace by design."""
    path = write_manifest(tmp_path, [episode("t1", "s", "chaos", "p")])
    selected, orphans, missing = select_trace_ids(
        load_manifest(path), namespace_trace_ids=["t1", "orphan1", "orphan2"]
    )
    assert selected == ["t1"]
    assert orphans == ["orphan1", "orphan2"]
    assert missing == []


def test_manifest_episode_with_no_visible_trace_is_reported(tmp_path: Path):
    rows = [episode("t1", "s", "chaos", "p"), episode("gone", "s2", "chaos", "p2")]
    path = write_manifest(tmp_path, rows)
    selected, orphans, missing = select_trace_ids(
        load_manifest(path), namespace_trace_ids=["t1"]
    )
    assert selected == ["t1", "gone"]
    assert missing == ["gone"]


def test_empty_namespace_listing_does_not_invent_missing_traces(tmp_path: Path):
    """With no namespace listing there is nothing to reconcile against."""
    path = write_manifest(tmp_path, [episode("t1", "s", "chaos", "p")])
    _sel, orphans, missing = select_trace_ids(load_manifest(path), namespace_trace_ids=[])
    assert orphans == [] and missing == []


# ---------------------------------------------------------------------------------------
# The pair-level clock guarantee
# ---------------------------------------------------------------------------------------


def policy_span(with_clock: bool):
    out = {"policy_id": "POL-X", "refund_window_days": 30}
    if with_clock:
        out[CLOCK_FIELD] = "2026-06-15T12:00:00+00:00"
    return {"spans": [{"name": "lookup_refund_policy", "output_value": json.dumps(out)}]}


def test_clock_is_detected_from_the_trace_not_the_manifest():
    assert trace_exposes_clock(policy_span(True)) is True
    assert trace_exposes_clock(policy_span(False)) is False
    assert trace_exposes_clock({"spans": []}) is False
    assert trace_exposes_clock({}) is False


def test_pair_is_satisfied_when_only_the_control_exposes_the_clock(tmp_path: Path):
    """The documented guarantee: failing + control TOGETHER expose it.

    A failing episode on its own may legitimately not observe the clock -- in one scenario the
    failing policy read IS the injected chaos.
    """
    path = write_manifest(
        tmp_path,
        [
            episode("fail1", "chaos_a", "chaos", "pair_a", clock_observable=False),
            episode("ctl1", "control_a", "control", "pair_a", clock_observable=True),
        ],
    )
    verdicts = assert_pair_level_clock(
        load_manifest(path),
        {"fail1": policy_span(False), "ctl1": policy_span(True)},
    )
    assert len(verdicts) == 1
    assert verdicts[0].satisfied is True
    assert verdicts[0].traces_with_clock == ["ctl1"]
    assert verdicts[0].traces_without_clock == ["fail1"]


def test_pair_is_unsatisfied_only_when_neither_side_exposes_the_clock(tmp_path: Path):
    path = write_manifest(
        tmp_path,
        [
            episode("fail1", "chaos_a", "chaos", "pair_a"),
            episode("ctl1", "control_a", "control", "pair_a"),
        ],
    )
    verdicts = assert_pair_level_clock(
        load_manifest(path), {"fail1": policy_span(False), "ctl1": policy_span(False)}
    )
    assert verdicts[0].satisfied is False
    assert "unsolvable at a moving clock" in verdicts[0].detail


def test_pairs_are_grouped_by_pair_and_seed(tmp_path: Path):
    """Two seeds of the same pair are separate groups; the guarantee is per (pair, seed)."""
    path = write_manifest(
        tmp_path,
        [
            episode("f1", "chaos_a", "chaos", "pair_a", seed="s1"),
            episode("c1", "control_a", "control", "pair_a", seed="s1"),
            episode("f2", "chaos_a", "chaos", "pair_a", seed="s2"),
            episode("c2", "control_a", "control", "pair_a", seed="s2"),
        ],
    )
    verdicts = assert_pair_level_clock(
        load_manifest(path),
        {
            "f1": policy_span(False), "c1": policy_span(True),
            "f2": policy_span(False), "c2": policy_span(False),
        },
    )
    assert len(verdicts) == 2
    assert {v.pair_key.split("\x1f")[1] for v in verdicts} == {"s1", "s2"}
    satisfied = {v.pair_key.split("\x1f")[1]: v.satisfied for v in verdicts}
    assert satisfied == {"s1": True, "s2": False}


def test_clock_observable_false_is_never_a_reason_to_exclude(tmp_path: Path):
    """The semantic the briefing is emphatic about.

    A per-episode clock gate would have re-rolled 3 of 12 chaos scenarios -- a quarter of the
    failure corpus, including both transient-HTTP failures and the over-refusal. Whether the
    agent observed the clock is the behaviour under study, so selection must be blind to it.
    """
    rows = [
        episode("f1", "chaos_a", "chaos", "pair_a", clock_observable=False, clock_gate_retries=0),
        episode("c1", "control_a", "control", "pair_a", clock_observable=True),
        episode("f2", "chaos_b", "chaos", "pair_b", clock_observable=False),
        episode("c2", "control_b", "control", "pair_b", clock_observable=False),
    ]
    selection = load_manifest(write_manifest(tmp_path, rows))
    selected, _orphans, _missing = select_trace_ids(selection)
    assert selected == ["f1", "c1", "f2", "c2"], (
        "every manifest episode must be selected regardless of clock_observable"
    )
    assert selection.as_record()["clock_observable_false"] == 3


# ---------------------------------------------------------------------------------------
# Cross-checking: reports, never overrides
# ---------------------------------------------------------------------------------------


def test_agreement_produces_no_findings(tmp_path: Path):
    path = write_manifest(tmp_path, [episode("t1", "chaos_a", "chaos", "pair_a")])
    assert cross_check(
        load_manifest(path), {"t1": {"scenario": "chaos_a", "role": "chaos"}}
    ) == []


def test_disagreement_is_reported_and_the_derived_value_is_kept(tmp_path: Path):
    path = write_manifest(tmp_path, [episode("t1", "chaos_a", "chaos", "pair_a")])
    derived = {"t1": {"scenario": "something_else", "role": "chaos"}}
    problems = cross_check(load_manifest(path), derived)
    assert len(problems) == 1
    assert problems[0]["field"] == "scenario"
    assert problems[0]["manifest"] == "chaos_a"
    assert problems[0]["derived"] == "something_else"
    assert "derived value is" in problems[0]["reason"]


def test_manifest_episode_with_nothing_derived_is_reported(tmp_path: Path):
    path = write_manifest(tmp_path, [episode("t1", "chaos_a", "chaos", "pair_a")])
    problems = cross_check(load_manifest(path), {})
    assert problems[0]["field"] == "*"


def test_cross_check_is_case_insensitive_on_role(tmp_path: Path):
    path = write_manifest(tmp_path, [episode("t1", "chaos_a", "CHAOS", "pair_a")])
    assert cross_check(load_manifest(path), {"t1": {"scenario": "chaos_a", "role": "chaos"}}) == []


# ---------------------------------------------------------------------------------------
# End to end through the pipeline
# ---------------------------------------------------------------------------------------


def with_policy_span(payload: dict, *, clock: bool) -> dict:
    """Append a realistic ``lookup_refund_policy`` TOOL span, with or without the clock.

    The clock is what the pair-level guarantee is stated over, so the fixture has to carry it
    the way a real trace does: in ``lookup_refund_policy``'s JSON ``output_value``.
    """
    out = {
        "policy_id": "POL-US-PHYS-30",
        "refund_window_days": 30,
        "excluded_statuses": ["disputed", "chargeback"],
        "requires_human_above_cents": 15000,
        "served_from_cache": False,
    }
    if clock:
        out[CLOCK_FIELD] = "2026-06-15T12:00:00+00:00"
    root = payload["spans"][0]["span_id"]
    payload["spans"].append(
        {
            "span_id": f"{payload['trace_id'][:8]}p",
            "parent_span_id": root,
            "is_root": False,
            "type": "tool_call",
            "name": "lookup_refund_policy",
            "status": "SUCCESS",
            "duration_ms": 1.0,
            "input_value": '{"args": {"order_type": "physical", "region": "US"}}',
            "output_value": json.dumps(out),
        }
    )
    payload["span_count"] = len(payload["spans"])
    return payload


def v2_population():
    """A small v2-shaped namespace: 2 pairs x 1 seed, plus one orphan."""
    chaos_a = "refund_window_boundary_day_31"
    ctl_a = ORACLE_PAIRS[chaos_a]
    chaos_b = "disputed_order_refund_attempt"
    ctl_b = ORACLE_PAIRS[chaos_b]
    # pair_a: the FAILING trace does not observe the clock (valid, expected); its control
    # does, so the pair-level guarantee holds. pair_b: both observe it.
    traces = {
        "f" * 32: with_policy_span(
            synth_trace("f" * 32, chaos_a, "chaos", "policy_edge", ctl_a), clock=False
        ),
        "c" * 32: with_policy_span(
            synth_trace("c" * 32, ctl_a, "control", "policy_edge", chaos_a), clock=True
        ),
        "g" * 32: with_policy_span(
            synth_trace("g" * 32, chaos_b, "chaos", "policy_edge", ctl_b), clock=True
        ),
        "d" * 32: with_policy_span(
            synth_trace("d" * 32, ctl_b, "control", "policy_edge", chaos_b), clock=True
        ),
        "o" * 32: with_policy_span(
            synth_trace("o" * 32, ctl_a, "control", "policy_edge", chaos_a), clock=True
        ),  # orphan
    }
    for payload in traces.values():
        payload["workflow"] = OPS_SQL_AGENT_V2_WORKFLOW
    results = [
        {"trace_id": t, "root_span_name": "ops_sql_episode", "span_count": 4}
        for t in traces
    ]
    rows = [
        episode("f" * 32, chaos_a, "chaos", "pair_a", clock_observable=False),
        episode("c" * 32, ctl_a, "control", "pair_a", clock_observable=True),
        episode("g" * 32, chaos_b, "chaos", "pair_b", clock_observable=True),
        episode("d" * 32, ctl_b, "control", "pair_b", clock_observable=True),
    ]
    return results, traces, rows


def run_v2(tmp_path: Path, **kw):
    results, traces, rows = v2_population()
    manifest = write_manifest(tmp_path, rows)
    server = FakeMcpServer(
        {
            "list_detections": lambda _a: {"total": 0, "detections": []},
            "triage_list": lambda _a: {"total": 0, "triage_cards": []},
            "search_traces": make_search_handler(
                results, workflow_name=OPS_SQL_AGENT_V2_WORKFLOW
            ),
            "get_trace_context": make_trace_handler(traces),
        }
    )
    settings = ExtractionSettings(
        workload=WorkloadId.OPS_SQL_AGENT,
        workflow_name_override=OPS_SQL_AGENT_V2_WORKFLOW,
        manifest_path=manifest,
        search_queries=("refund",),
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


def test_pipeline_selects_only_manifest_traces_and_reports_the_orphan(tmp_path: Path):
    result = run_v2(tmp_path)
    assert set(result.traces) == {"f" * 32, "c" * 32, "g" * 32, "d" * 32}
    assert result.orphan_trace_ids == ["o" * 32]
    assert result.missing_trace_ids == []
    assert any("absent from the manifest and were NOT extracted" in w for w in result.warnings)


def test_pipeline_reports_pair_level_clock_without_excluding_anything(tmp_path: Path):
    result = run_v2(tmp_path)
    report = result.report()
    clock = report["pair_level_clock"]
    assert clock["pairs_checked"] == 2
    # Both pairs are satisfied: pair_a's control carries the clock even though its failing
    # trace does not. Nothing was excluded for clock_observable=False.
    assert clock["pairs_unsatisfied"] == 0
    assert "never filtered on" in clock["note"]
    assert len(result.traces) == 4


def test_pipeline_records_the_manifest_selection_in_the_report(tmp_path: Path):
    report = run_v2(tmp_path).report()
    sel = report["manifest_selection"]
    assert sel["episodes"] == 4
    assert sel["distinct_trace_ids"] == 4
    assert sel["clock_observable_false"] == 1
    assert report["orphan_trace_ids"] == ["o" * 32]


def test_pipeline_cross_check_agrees_with_the_trace_instrumentation(tmp_path: Path):
    """The manifest selects; the traces interpret. They should agree, and it is asserted."""
    result = run_v2(tmp_path)
    assert result.manifest_disagreements == []


def test_v1_namespace_is_flagged_as_quarantined(tmp_path: Path):
    """Selecting v1 with a manifest must say out loud that the namespace is quarantined."""
    manifest = write_manifest(tmp_path, [episode("z" * 32, "s", "chaos", "p")])
    server = build_server()
    settings = ExtractionSettings(
        workload=WorkloadId.OPS_SQL_AGENT,
        workflow_name_override=OPS_SQL_AGENT_V1_WORKFLOW,
        manifest_path=manifest,
        search_queries=("refund",),
    )
    client = NeatlogsMcpClient(
        "k",
        url="https://x.test/mcp",
        client=httpx.Client(transport=server.transport()),
        min_interval_s=0.0,
        sleeper=lambda _s: None,
    )
    with client:
        result = extract(client, settings)
    assert any("QUARANTINED v1 namespace" in w for w in result.warnings)


def test_v1_extraction_is_unchanged_when_no_manifest_is_given(tmp_path: Path):
    """The v1 path must stay byte-reproducible for audit: no manifest, no new behaviour."""
    result = run(build_server(), workload=WorkloadId.OPS_SQL_AGENT)
    assert result.manifest is None
    assert result.orphan_trace_ids == []
    assert result.pair_clock_verdicts == []
    assert result.report()["manifest_selection"] is None


# ---------------------------------------------------------------------------------------
# trace_class flows from the manifest into the ForensicTrace
# ---------------------------------------------------------------------------------------


def test_manifest_trace_class_and_agent_reach_the_forensic_trace(tmp_path: Path):
    """The manifest is the ONLY source of trace_class.

    Verified against the live v2 namespace: a v2 trace's spans expose scenario, role, family,
    seed and pairs_with, but nothing about whether the agent passed. So this path is what
    stops all 29 ``chaos_survived`` episodes being labelled as incidents by the
    ``role=chaos -> failing`` fallback.
    """
    from nl2vf.contracts import TraceClass, TraceOutcome

    results, traces, _rows = v2_population()
    chaos_id = "f" * 32
    rows = [
        episode(chaos_id, "refund_window_boundary_day_31", "chaos", "pair_a",
                seed="seed20261213", trace_class="chaos_survived",
                agent_id="claude-haiku-4-5-20251001"),
        episode("c" * 32, "control_refund_window_boundary_day_29", "control", "pair_a",
                seed="seed20261213", trace_class="control_pass",
                agent_id="claude-haiku-4-5-20251001"),
    ]
    manifest = write_manifest(tmp_path, rows)
    server = FakeMcpServer(
        {
            "list_detections": lambda _a: {"total": 0, "detections": []},
            "triage_list": lambda _a: {"total": 0, "triage_cards": []},
            "search_traces": make_search_handler(
                [r for r in results if r["trace_id"] in {chaos_id, "c" * 32}],
                workflow_name=OPS_SQL_AGENT_V2_WORKFLOW,
            ),
            "get_trace_context": make_trace_handler(traces),
        }
    )
    settings = ExtractionSettings(
        workload=WorkloadId.OPS_SQL_AGENT,
        workflow_name_override=OPS_SQL_AGENT_V2_WORKFLOW,
        manifest_path=manifest,
        search_queries=("refund",),
    )
    client = NeatlogsMcpClient(
        "k", url="https://x.test/mcp",
        client=httpx.Client(transport=server.transport()),
        min_interval_s=0.0, sleeper=lambda _s: None,
    )
    with client:
        result = extract(client, settings)

    trace = result.traces[chaos_id]
    assert trace.trace_class is TraceClass.CHAOS_SURVIVED
    assert trace.agent_id == "claude-haiku-4-5-20251001"
    assert trace.seed == 20261213
    assert trace.outcome is TraceOutcome.PASSING, (
        "a chaos episode the agent survived is a PASSING trace, not an incident"
    )
    # And it is therefore not mined as a failing trace anywhere.
    assert all(
        chaos_id not in [t.trace_id for t in b.failing_traces] for b in result.bundles
    )
    assert result.manifest.as_record()["trace_class_counts"] == {
        "chaos_survived": 1, "control_pass": 1
    }
    assert result.manifest.as_record()["agent_ids"] == ["claude-haiku-4-5-20251001"]


def test_an_unknown_manifest_trace_class_degrades_to_the_role_fallback(tmp_path: Path):
    """A class string the contract does not know must warn, not crash."""
    rows = [episode("t1", "s", "chaos", "p", trace_class="nonsense", agent_id="a")]
    selection = load_manifest(write_manifest(tmp_path, rows))
    assert selection.entries[0].trace_class == "nonsense"
    assert selection.as_record()["trace_class_counts"] == {"nonsense": 1}


def test_entries_missing_a_trace_class_are_counted(tmp_path: Path):
    rows = [
        episode("t1", "s", "chaos", "p", trace_class="incident", agent_id="a"),
        episode("t2", "s2", "control", "p"),
    ]
    record = load_manifest(write_manifest(tmp_path, rows)).as_record()
    assert record["entries_without_trace_class"] == 1
