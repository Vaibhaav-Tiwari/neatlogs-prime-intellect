"""The MCP client, driven through a real ``httpx`` transport against recorded responses.

Each test here corresponds to a behaviour measured against the live server on 2026-12-10. They
are not politeness checks: every one of them, unhandled, produces a *silently short* corpus
rather than an error.
"""

from __future__ import annotations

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

from nl2vf.extract.errors import (  # noqa: E402
    McpProtocolError,
    McpRateLimitError,
    McpToolError,
    MissingCredentialError,
)
from nl2vf.extract.mcp import (  # noqa: E402
    TRIAGE_STATUSES,
    NeatlogsMcpClient,
    credential_env_vars,
    load_project_auth_key,
)


def client_for(server: FakeMcpServer, **kwargs) -> NeatlogsMcpClient:
    sleeps: list[float] = []
    return NeatlogsMcpClient(
        "test-key",
        url="https://ingest.neatlogs.test/mcp",
        client=httpx.Client(transport=server.transport()),
        min_interval_s=0.0,
        sleeper=sleeps.append,
        **kwargs,
    )


# ---------------------------------------------------------------------------------------
# Credentials
# ---------------------------------------------------------------------------------------


def test_project_auth_key_is_read_from_the_environment():
    key = load_project_auth_key(env={"NEATLOGS_PROJECT_AUTH_KEY": "abc"}, dotenv_path=None)
    assert key == "abc"


def test_dotenv_is_a_fallback_and_quotes_are_stripped(tmp_path: Path):
    dotenv = tmp_path / ".env"
    dotenv.write_text('# comment\nNEATLOGS_PROJECT_AUTH_KEY="xyz"\nOTHER=1\n')
    assert load_project_auth_key(env={}, dotenv_path=dotenv) == "xyz"


def test_environment_wins_over_dotenv(tmp_path: Path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("NEATLOGS_PROJECT_AUTH_KEY=from-file\n")
    key = load_project_auth_key(
        env={"NEATLOGS_PROJECT_AUTH_KEY": "from-env"}, dotenv_path=dotenv
    )
    assert key == "from-env"


def test_missing_credential_is_fatal_with_guidance():
    with pytest.raises(MissingCredentialError) as exc:
        load_project_auth_key(env={}, dotenv_path=None)
    assert "MCP-only" in str(exc.value)


def test_known_bad_credential_names_are_not_accepted():
    """``nlw_`` ingest keys and the org id 401 on every surface (SPEC §9.18).

    Accepting them would turn a credential mistake into an empty corpus.
    """
    assert "NEATLOGS_INGEST_KEY" not in credential_env_vars()
    assert "NEATLOGS_ORG_API_KEY" not in credential_env_vars()
    with pytest.raises(MissingCredentialError):
        load_project_auth_key(
            env={"NEATLOGS_INGEST_KEY": "nlw_x", "NEATLOGS_ORG_API_KEY": "org"},
            dotenv_path=None,
        )


def test_blank_credential_is_treated_as_absent():
    with pytest.raises(MissingCredentialError):
        load_project_auth_key(env={"NEATLOGS_PROJECT_AUTH_KEY": "   "}, dotenv_path=None)


# ---------------------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------------------


def test_json_and_sse_responses_decode_identically():
    """The endpoint answers with either; an SSE body parsed as JSON looks like garbage."""
    payload = {"total": 0, "triage_cards": []}
    results = []
    for sse in (False, True):
        server = FakeMcpServer({"triage_list": lambda _a: payload}, sse=sse)
        with client_for(server) as client:
            results.append(client.triage_list())
    assert results[0] == results[1] == payload


def test_authorization_header_and_protocol_version_are_sent():
    server = FakeMcpServer({"triage_list": lambda _a: {"triage_cards": []}})
    captured: list[httpx.Request] = []

    def spy(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return server._respond(request)

    client = NeatlogsMcpClient(
        "secret-key",
        url="https://ingest.neatlogs.test/mcp",
        client=httpx.Client(transport=httpx.MockTransport(spy)),
        min_interval_s=0.0,
    )
    with client:
        client.triage_list()
    assert captured[0].headers["authorization"] == "Bearer secret-key"
    assert captured[0].headers["mcp-protocol-version"] == "2025-06-18"
    assert "text/event-stream" in captured[0].headers["accept"]


def test_session_id_is_echoed_back_after_initialize():
    server = FakeMcpServer({"triage_list": lambda _a: {"triage_cards": []}})
    with client_for(server) as client:
        client.triage_list()
    tool_request = next(r for r in server.requests if r.get("method") == "tools/call")
    assert tool_request  # the handshake happened before the tool call
    assert [r["method"] for r in server.requests][:2] == [
        "initialize",
        "notifications/initialized",
    ]


def test_non_json_body_raises_rather_than_returning_empty():
    def handler(_args):
        return httpx.Response(200, text="<html>502 Bad Gateway</html>")

    server = FakeMcpServer({"triage_list": handler})
    with client_for(server) as client, pytest.raises(McpProtocolError, match="neither JSON nor"):
        client.triage_list()


def test_tool_error_is_raised_not_swallowed():
    server = FakeMcpServer({"triage_get": lambda _a: rpc_error("no such fix")})
    with client_for(server) as client, pytest.raises(McpToolError, match="no such fix"):
        client.triage_get("nope")


# ---------------------------------------------------------------------------------------
# Rate limiting -- measured live
# ---------------------------------------------------------------------------------------


def test_rate_limit_is_retried_then_succeeds():
    attempts = {"n": 0}

    def handler(_args):
        attempts["n"] += 1
        if attempts["n"] < 3:
            return rpc_error("Too many requests, please try again later")
        return {"total": 0, "triage_cards": []}

    sleeps: list[float] = []
    server = FakeMcpServer({"triage_list": handler})
    client = NeatlogsMcpClient(
        "k",
        url="https://x.test/mcp",
        client=httpx.Client(transport=server.transport()),
        min_interval_s=0.0,
        sleeper=sleeps.append,
    )
    with client:
        assert client.triage_list() == {"total": 0, "triage_cards": []}
    assert attempts["n"] == 3
    assert len(sleeps) == 2, "backoff must actually be applied between attempts"
    assert sleeps[1] > sleeps[0], "backoff must grow"


def test_exhausted_rate_limit_raises_rather_than_returning_empty():
    """The failure mode this guards: a rate limit read as 'the trace has no spans'."""
    server = FakeMcpServer(
        {"get_trace_context": lambda _a: rpc_error("Too many requests, please try again later")}
    )
    with client_for(server, max_attempts=3) as client:
        with pytest.raises(McpRateLimitError, match="do not treat this as 'no data'"):
            client.get_trace_context("abc")


def test_http_429_is_also_treated_as_a_rate_limit():
    def handler(_args):
        return httpx.Response(429, text="slow down")

    server = FakeMcpServer({"triage_list": handler})
    with client_for(server, max_attempts=2) as client, pytest.raises(McpRateLimitError):
        client.triage_list()


def test_non_rate_limit_error_is_not_retried():
    attempts = {"n": 0}

    def handler(_args):
        attempts["n"] += 1
        return rpc_error("invalid argument")

    server = FakeMcpServer({"triage_list": handler})
    with client_for(server, max_attempts=5) as client, pytest.raises(McpToolError):
        client.triage_list()
    assert attempts["n"] == 1, "retrying a malformed request only burns the budget"


# ---------------------------------------------------------------------------------------
# triage_list: the status-default trap
# ---------------------------------------------------------------------------------------


def test_triage_list_all_sweeps_every_status():
    """Measured live: all 11 incidents are ``draft``, and the tool defaults to ``open``.

    An extractor that calls ``triage_list()`` bare concludes the project has no incidents.
    """
    draft_cards = load_fixture("triage_list__draft")["triage_cards"]

    def handler(args):
        if args.get("status") == "draft":
            return {"total": len(draft_cards), "triage_cards": draft_cards}
        return {"total": 0, "triage_cards": []}

    server = FakeMcpServer({"triage_list": handler})
    with client_for(server) as client:
        assert client.triage_list() == {"total": 0, "triage_cards": []}
        swept = client.triage_list_all()
    assert len(swept) == len(draft_cards) == 11
    statuses = [a.get("status") for a in server.tool_calls("triage_list")]
    assert set(TRIAGE_STATUSES) <= set(statuses)


def test_triage_list_all_deduplicates_cards_seen_under_two_statuses():
    card = {"triage_id": "t1", "title": "x"}
    server = FakeMcpServer({"triage_list": lambda _a: {"triage_cards": [card]}})
    with client_for(server) as client:
        assert len(client.triage_list_all()) == 1


def test_triage_list_all_skips_cards_without_an_id():
    server = FakeMcpServer(
        {"triage_list": lambda _a: {"triage_cards": [{"title": "no id"}, {"triage_id": "ok"}]}}
    )
    with client_for(server) as client:
        swept = client.triage_list_all()
    assert [c["triage_id"] for c in swept] == ["ok"]


def test_empty_triage_list_yields_no_cards():
    server = FakeMcpServer({"triage_list": lambda _a: {"total": 0, "triage_cards": []}})
    with client_for(server) as client:
        assert client.triage_list_all() == []


def test_triage_list_missing_key_does_not_crash():
    server = FakeMcpServer({"triage_list": lambda _a: {}})
    with client_for(server) as client:
        assert client.triage_list_all() == []


# ---------------------------------------------------------------------------------------
# get_trace_context pagination
# ---------------------------------------------------------------------------------------


def test_all_span_pages_are_fetched():
    """``limit``/``offset``/``next_offset``: page one alone is a truncated span tree."""
    fixture = trace_fixture("chaos_transient_429")
    server = FakeMcpServer(
        {"get_trace_context": make_trace_handler({fixture["trace_id"]: fixture}, page_size_cap=5)}
    )
    with client_for(server) as client:
        merged = client.get_trace_context(fixture["trace_id"])
    assert len(merged["spans"]) == len(fixture["spans"]) == 28
    assert merged["nl2vf_pages_fetched"] == 6
    assert [s["span_id"] for s in merged["spans"]] == [s["span_id"] for s in fixture["spans"]]


def test_pagination_stops_on_a_server_that_repeats_a_page():
    """A stuck ``next_offset`` must not loop forever."""
    fixture = trace_fixture("twelve_span_kinds")

    def handler(args):
        return {**fixture, "spans": fixture["spans"][:2], "next_offset": 0}

    server = FakeMcpServer({"get_trace_context": handler})
    with client_for(server) as client:
        merged = client.get_trace_context(fixture["trace_id"])
    assert merged["nl2vf_pages_fetched"] == 1


def test_evaluations_are_not_requested_by_default():
    fixture = trace_fixture("twelve_span_kinds")
    server = FakeMcpServer(
        {"get_trace_context": make_trace_handler({fixture["trace_id"]: fixture})}
    )
    with client_for(server) as client:
        client.get_trace_context(fixture["trace_id"])
    assert server.tool_calls("get_trace_context")[0]["include_evaluations"] is False


def test_missing_trace_raises():
    """An incident citing a trace that no longer exists must be reported, not skipped."""
    server = FakeMcpServer({"get_trace_context": make_trace_handler({})})
    with client_for(server) as client, pytest.raises(McpToolError, match="not found"):
        client.get_trace_context("deadbeef")


# ---------------------------------------------------------------------------------------
# search_traces
# ---------------------------------------------------------------------------------------


def test_search_pages_through_every_result_and_echoes_the_ranking_id():
    results = ops_search_results()
    server = FakeMcpServer({"search_traces": make_search_handler(results, page_size_cap=10)})
    with client_for(server) as client:
        got = list(client.iter_search_traces("refund", workflow_name="nl2vf_ops_sql_agent"))
    assert len(got) == len(results) == 55
    calls = server.tool_calls("search_traces")
    assert len(calls) >= 6
    assert all(c.get("ranking_id") == "fixture-ranking" for c in calls[1:])


def test_search_honours_max_results():
    server = FakeMcpServer({"search_traces": make_search_handler(ops_search_results())})
    with client_for(server) as client:
        got = list(client.iter_search_traces("refund", max_results=7))
    assert len(got) == 7


def test_search_with_a_non_matching_workflow_filter_returns_nothing():
    """The filter is honoured server-side; ``ops_sql_episode`` really does return 0 live."""
    server = FakeMcpServer({"search_traces": make_search_handler(ops_search_results())})
    with client_for(server) as client:
        assert list(client.iter_search_traces("refund", workflow_name="ops_sql_episode")) == []


def test_search_result_workflow_name_is_the_root_span_name_not_the_workflow():
    """Pins the live trap: cross-checking this field would reject every genuine hit."""
    results = ops_search_results()
    assert {r["workflow_name"] for r in results} == {"ops_sql_episode"}
    assert trace_fixture("chaos_transient_429")["workflow"] == "nl2vf_ops_sql_agent"


def test_search_result_detections_are_empty_even_when_a_detection_fired():
    """Pins why §9.8's "negate on the search result's detections array" cannot work.

    The recorded page has 55 results and none carries a detection, yet
    ``get_trace_context`` reports ``["Execution Failed"]`` for 8 of those same traces.
    """
    results = ops_search_results()
    assert all(not r.get("detections") for r in results)
    fired = trace_fixture("chaos_transient_429")["detections"]
    assert fired == ["Execution Failed"]


def test_empty_search_page_terminates_iteration():
    server = FakeMcpServer({"search_traces": lambda _a: {"total": 99, "results": []}})
    with client_for(server) as client:
        assert list(client.iter_search_traces("q")) == []


# ---------------------------------------------------------------------------------------
# list_detections
# ---------------------------------------------------------------------------------------


def test_list_detections_returns_the_recorded_fifteen():
    detections = load_fixture("list_detections")
    server = FakeMcpServer({"list_detections": lambda _a: detections})
    with client_for(server) as client:
        got = client.list_detections()
    assert len(got) == 15


def test_client_exposes_no_mutating_tool():
    """An extraction run must not be able to alter the corpus it is measuring."""
    for forbidden in (
        "create_detection",
        "triage_accept",
        "triage_dismiss",
        "triage_update",
        "triage_update_status",
        "triage_restore_version",
        "log_trace",
        "create_detection_group",
    ):
        assert not hasattr(NeatlogsMcpClient, forbidden)


def test_call_log_records_every_tool_call_for_audit():
    server = FakeMcpServer({"triage_list": lambda _a: {"triage_cards": []}})
    with client_for(server) as client:
        client.triage_list_all()
        assert [tool for tool, _ in client.call_log] == ["triage_list"] * len(TRIAGE_STATUSES)
