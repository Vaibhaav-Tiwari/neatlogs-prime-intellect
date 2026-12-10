"""Neatlogs instrumentation discipline (invariant 4) — asserted offline, with no network.

These tests pin the four rules invariant 4 and SPEC.md §9.7/§9.18 impose, and they pin the two
*measured corrections* to the documentation so neither can be quietly lost:

1. ``LLM`` is genuinely rejected as a span kind — so LLM calls must go through
   ``neatlogs.wrap``, which is what the workload does.
2. ``GUARDRAIL`` is, contrary to SPEC.md §9.7 and PREFLIGHT §6.1, *accepted* by the installed
   SDK's own validator. The workload deliberately does not use it anyway, because Agent 2's
   span normalizer is written against the seven kinds §9.7 permits. Both halves are asserted:
   the finding is recorded, and the workload's compliance with the stricter rule is enforced.

No test here contacts the ingest endpoint or the MCP server: a session without a credential is
inert by construction, which is also the behaviour that keeps CI hermetic.
"""

from __future__ import annotations

import pytest

from workloads.ops_sql_agent import instrumentation as instr
from workloads.ops_sql_agent.instrumentation import (
    INGEST_KEY_ENV,
    REJECTED_SPAN_KINDS,
    SPAN_KINDS,
    SPEC_PERMITTED_SPAN_KINDS,
    WORKFLOW_NAME,
    NeatlogsSession,
    SpanKinds,
    TraceDelivery,
    TraceDeliveryError,
    load_dotenv,
    sdk_accepted_span_kinds,
)
from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPReader

# --------------------------------------------------------------------------------------
# Workflow name
# --------------------------------------------------------------------------------------


def test_workflow_name_is_the_stable_greppable_value() -> None:
    """Agent 2's extractor mines traces by workflow, so this string is an interface."""
    assert WORKFLOW_NAME == "nl2vf_ops_sql_agent"


def test_episode_runner_traces_under_that_workflow_name() -> None:
    from workloads.ops_sql_agent.episode import EpisodeRunner
    from workloads.ops_sql_agent.reference_agents import competent_factory
    from workloads.ops_sql_agent.scenarios import get_scenario

    runner = EpisodeRunner(llm_factory=competent_factory, sleeper=lambda _: None)
    result = runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert result.as_manifest_entry()["workflow_name"] == WORKFLOW_NAME


# --------------------------------------------------------------------------------------
# Span kinds
# --------------------------------------------------------------------------------------


def test_workload_only_uses_kinds_the_spec_permits() -> None:
    assert SPAN_KINDS <= SPEC_PERMITTED_SPAN_KINDS
    assert SPEC_PERMITTED_SPAN_KINDS == {
        "WORKFLOW",
        "AGENT",
        "CHAIN",
        "TOOL",
        "RETRIEVER",
        "EMBEDDING",
        "MCP_TOOL",
    }


def test_the_validator_gate_is_a_chain_span_not_a_guardrail_one() -> None:
    """SPEC.md §9.7 forbids GUARDRAIL; CHAIN is the permitted kind for a step like this."""
    assert SpanKinds.VALIDATOR_GATE == "CHAIN"
    assert "GUARDRAIL" not in SPAN_KINDS


def test_every_kind_the_workload_uses_is_accepted_by_the_installed_sdk() -> None:
    accepted = sdk_accepted_span_kinds()
    assert accepted is not None, "could not probe the SDK's validator"
    assert SPAN_KINDS <= accepted


def test_llm_is_rejected_by_the_sdk_so_wrap_is_the_only_llm_path() -> None:
    import neatlogs

    assert REJECTED_SPAN_KINDS == {"LLM"}
    with pytest.raises(ValueError, match="Invalid span kind"):
        neatlogs.span(kind="LLM")
    # The workload's own wrapper refuses it with a pointer to the supported path.
    with pytest.raises(ValueError, match="neatlogs.wrap"):
        instr.span(kind="LLM", name="nope")


def test_measured_correction_guardrail_is_actually_accepted_by_the_sdk() -> None:
    """Records the discrepancy with SPEC.md §9.7 / PREFLIGHT §6.1 as an executable fact.

    §9.7 states "There is no guardrail span kind at all". The installed SDK's validator
    accepts twelve kinds, including GUARDRAIL; only LLM is rejected. The workload still avoids
    GUARDRAIL (see the test above) for consumer-compatibility reasons, so this test documents
    the finding without depending on it.

    If a future SDK really does drop GUARDRAIL, this test fails and the finding is retired —
    which is the correct outcome, not a regression.
    """
    accepted = sdk_accepted_span_kinds()
    assert accepted is not None
    assert "GUARDRAIL" in accepted
    assert "LLM" not in accepted
    assert len(accepted) == 12
    # The seven the docs describe are a strict subset of what is really accepted.
    assert SPEC_PERMITTED_SPAN_KINDS < accepted


def test_span_decorator_is_innermost_on_every_tool_body(harness_spec) -> None:
    """Invariant 4: ``@neatlogs.span`` closest to ``def``.

    Checked structurally: each tool handler is the span wrapper itself, so no other decorator
    sits between the span and the function body.
    """
    import inspect

    from workloads.ops_sql_agent.tools import ToolBox

    source = inspect.getsource(ToolBox)
    for tool in harness_spec.tools:
        marker = f'@instr.span(kind=SpanKinds.{{}}, name="{tool.name}")'
        tool_marker = marker.format("TOOL")
        retriever_marker = marker.format("RETRIEVER")
        assert tool_marker in source or retriever_marker in source, tool.name
        decorated = tool_marker if tool_marker in source else retriever_marker
        after = source.split(decorated, 1)[1].lstrip()
        assert after.startswith("def "), (
            f"{tool.name}: another decorator sits between @instr.span and def"
        )


def test_search_tickets_is_a_retriever_span() -> None:
    """Retrieval is a RETRIEVER span, as SPEC.md §5.A.1 specifies."""
    import inspect

    from workloads.ops_sql_agent.tools import ToolBox

    source = inspect.getsource(ToolBox)
    assert '@instr.span(kind=SpanKinds.RETRIEVER, name="search_tickets")' in source


# --------------------------------------------------------------------------------------
# log() outside a span
# --------------------------------------------------------------------------------------


def test_log_outside_a_span_reports_failure_instead_of_being_dropped() -> None:
    """PREFLIGHT §6.2: a log outside a span is dropped silently. Here it is not silent."""
    assert instr.current_trace_id() is None
    assert instr.log("this would vanish", level="info", marker="x") is False


def test_log_without_an_initialised_sdk_is_reported_as_dropped() -> None:
    """Even inside a span, an uninitialised SDK has no active trace, so nothing is logged.

    This is the untraced-run case, and reporting ``False`` is the honest answer: the log really
    did not go anywhere.
    """
    results: list[bool] = []

    @instr.span(kind=SpanKinds.CHAIN, name="log_probe")
    def body() -> None:
        results.append(instr.log("inside a span {marker}", marker="y"))

    body()
    assert results == [False]


def test_log_is_emitted_when_a_trace_is_active(monkeypatch) -> None:
    """The guard is exactly "is there an active trace id", asserted without the network."""
    import neatlogs

    emitted: list[tuple[str, dict]] = []
    monkeypatch.setattr(instr, "current_trace_id", lambda: "abc123")
    monkeypatch.setattr(
        neatlogs, "current_trace_id", lambda: "abc123", raising=False
    )
    monkeypatch.setattr(
        neatlogs,
        "log",
        lambda template, /, level="info", **data: emitted.append((template, data)),
        raising=False,
    )
    assert instr.log("hello {who}", who="world") is True
    assert emitted == [("hello {who}", {"who": "world"})]


# --------------------------------------------------------------------------------------
# Delivery verification
# --------------------------------------------------------------------------------------


def test_a_session_without_a_credential_is_inert(monkeypatch) -> None:
    """No key means no traces, and — crucially — no claim that traces were delivered."""
    monkeypatch.delenv(INGEST_KEY_ENV, raising=False)
    monkeypatch.setattr(instr, "load_dotenv", lambda *a, **k: {})
    session = NeatlogsSession()
    assert session.enabled is False
    assert session.active is False
    delivery = session.verify_delivery("whatever")
    assert delivery.retrievable is False
    assert delivery.ok() is False
    assert "disabled" in (delivery.note or "")


def test_flush_return_value_is_never_trusted() -> None:
    """PREFLIGHT §6.3 / §9.18: ``flush()`` returns True even when every batch 401s.

    The session's flush path returns the diagnostics counters, not the boolean, so a caller
    cannot accidentally rely on the misleading value.
    """
    import inspect

    source = inspect.getsource(NeatlogsSession.flush)
    assert "neatlogs.flush(timeout_millis=timeout_millis)" in source
    assert "return bool" not in source
    assert "span_export_failures" in source


def test_delivery_is_not_ok_when_exports_failed() -> None:
    delivery = TraceDelivery(
        trace_id="abc",
        span_export_failures=2,
        log_export_failures=1,
        retrievable=False,
    )
    assert delivery.ok() is False


def test_delivery_is_not_ok_when_the_trace_is_unretrievable() -> None:
    """Zero export failures is not enough; the trace has to actually come back."""
    delivery = TraceDelivery(
        trace_id="abc", span_export_failures=0, log_export_failures=0, retrievable=False
    )
    assert delivery.ok() is False
    delivery.retrievable = True
    assert delivery.ok() is True


def _session(*, readback: bool, attempts: int = 6, **counters) -> NeatlogsSession:
    """An active session whose delivery counters are supplied, not fetched."""
    session = NeatlogsSession(
        api_key="x",
        verify_readback=readback,
        readback_attempts=attempts,
        readback_sleeper=lambda _: None,
        diagnostics_hook=lambda: {
            "span_export_failures": 0,
            "log_export_failures": 0,
            "span_queue_drops": 0,
            "log_queue_drops": 0,
            **counters,
        },
    )
    session._started = True  # noqa: SLF001 - active without touching the network
    return session


def test_verify_delivery_raises_when_export_failures_are_reported() -> None:
    session = _session(readback=False, span_export_failures=3)
    with pytest.raises(TraceDeliveryError, match="was not delivered"):
        session.verify_delivery("deadbeef")


def test_verify_delivery_raises_on_queue_drops() -> None:
    """A dropped span never reached the exporter, so zero export failures is misleading."""
    session = _session(readback=False, span_queue_drops=4)
    with pytest.raises(TraceDeliveryError):
        session.verify_delivery("deadbeef")


def test_verify_delivery_raises_when_no_trace_id_was_produced() -> None:
    """Tracing on but no trace id means the root span never opened — a silent total failure."""
    session = _session(readback=False)
    with pytest.raises(TraceDeliveryError, match="no Neatlogs trace id"):
        session.verify_delivery(None)


def test_verify_delivery_requires_a_readback_credential(monkeypatch) -> None:
    session = _session(readback=True)
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: False))
    with pytest.raises(TraceDeliveryError, match="cannot be verified"):
        session.verify_delivery("deadbeef")


def test_incomplete_readback_is_a_delivery_failure(monkeypatch) -> None:
    """SPEC.md §9.8: a truncated span tree reads back fine but compiles wrong."""
    session = _session(readback=True)
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "get_trace_context",
        lambda self, trace_id: {
            "trace_id": trace_id,
            "span_count": 9,
            "verification_ready": True,
            "span_tree_complete": False,
            "span_payload_complete": True,
        },
    )
    with pytest.raises(TraceDeliveryError, match="read back incomplete"):
        session.verify_delivery("deadbeef")


def test_an_empty_trace_is_a_delivery_failure(monkeypatch) -> None:
    session = _session(readback=True)
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "get_trace_context",
        lambda self, trace_id: {"trace_id": trace_id, "span_count": 0},
    )
    with pytest.raises(TraceDeliveryError, match="contains no spans"):
        session.verify_delivery("deadbeef")


def test_a_mismatched_trace_id_is_a_delivery_failure(monkeypatch) -> None:
    session = _session(readback=True)
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "get_trace_context",
        lambda self, trace_id: {"trace_id": "somethingelse", "span_count": 3},
    )
    with pytest.raises(TraceDeliveryError, match="returned trace"):
        session.verify_delivery("deadbeef")


def test_a_complete_readback_is_accepted(monkeypatch) -> None:
    session = _session(readback=True)
    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "get_trace_context",
        lambda self, trace_id: {
            "trace_id": trace_id,
            "span_count": 11,
            "verification_ready": True,
            "span_tree_complete": True,
            "span_payload_complete": True,
        },
    )
    delivery = session.verify_delivery("deadbeef")
    assert delivery.ok() is True
    assert delivery.span_count == 11
    assert delivery.verified_over == "mcp:get_trace_context"


# --------------------------------------------------------------------------------------
# Credentials
# --------------------------------------------------------------------------------------


def test_the_ingest_credential_is_the_project_auth_key() -> None:
    """SPEC.md §9.18: the ``nlw_`` ingest key 401s; only the project auth key works."""
    assert INGEST_KEY_ENV == "NEATLOGS_PROJECT_AUTH_KEY"


def test_no_credential_is_committed_anywhere_in_the_workload() -> None:
    """A committed credential would be a real incident.

    Matches key *values* (a prefix followed by a long opaque token), not the bare prefixes,
    which legitimately appear in prose explaining which credential does and does not work.
    """
    import re
    from pathlib import Path

    secret = re.compile(r"\b(?:nlw|nlsa|nloa)_[A-Za-z0-9_-]{16,}")
    # The 32-char project auth key has no prefix, so also catch a bare high-entropy literal
    # assigned to anything that looks like a key.
    assignment = re.compile(
        r"(?i)(?:api_key|auth_key|ingest_key|token|secret)\s*[=:]\s*[\"\']([A-Za-z0-9_-]{24,})[\"\']"
    )
    allowed = {"proxy-managed"}
    workload = Path(instr.__file__).parent
    for path in workload.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not secret.search(text), f"{path} contains something shaped like a credential"
        for candidate in assignment.findall(text):
            assert candidate in allowed, f"{path} assigns a literal credential: {candidate[:6]}..."


def test_dotenv_loader_does_not_clobber_the_environment(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text('FOO_TOKEN="from-file"\nBAR=plain\n# comment\n\n', encoding="utf-8")
    monkeypatch.setenv("FOO_TOKEN", "from-env")
    loaded = load_dotenv(env_file)
    assert loaded == {"FOO_TOKEN": "from-file", "BAR": "plain"}
    import os

    assert os.environ["FOO_TOKEN"] == "from-env", "an existing value must win by default"
    assert os.environ["BAR"] == "plain"


def test_dotenv_loader_can_override_when_asked(tmp_path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("FOO_TOKEN=from-file\n", encoding="utf-8")
    monkeypatch.setenv("FOO_TOKEN", "from-env")
    load_dotenv(env_file, override=True)
    import os

    assert os.environ["FOO_TOKEN"] == "from-file"


def test_mcp_reader_is_unconfigured_without_a_key(monkeypatch) -> None:
    monkeypatch.delenv("NEATLOGS_PROJECT_AUTH_KEY", raising=False)
    assert NeatlogsMCPReader().configured is False
    assert NeatlogsMCPReader(api_key="k").configured is True


def test_mcp_reader_refuses_to_call_without_a_key(monkeypatch) -> None:
    from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError

    monkeypatch.delenv("NEATLOGS_PROJECT_AUTH_KEY", raising=False)
    reader = NeatlogsMCPReader()
    with pytest.raises(NeatlogsMCPError, match="not set"):
        reader.get_trace_context("abc")


def test_mcp_reader_targets_the_verified_endpoint() -> None:
    """The Public API is unreachable with every credential we hold (§9.18); reads go via MCP."""
    assert NeatlogsMCPReader().url == "https://ingest.neatlogs.com/mcp"


# --------------------------------------------------------------------------------------
# Eventual consistency on readback
# --------------------------------------------------------------------------------------


def test_readback_polls_until_the_trace_is_finalized(monkeypatch) -> None:
    """Ingest is eventually consistent: a trace is addressable before its tree is finalized.

    Measured against the live endpoint: an immediate readback returned
    ``span_count: 0`` for a trace that had in fact delivered 17 spans. Polling is the fix;
    accepting a zero-span trace would have been the bug.
    """
    session = _session(readback=True)
    calls: list[int] = []

    def staged(self, trace_id: str) -> dict:
        calls.append(1)
        if len(calls) < 3:
            return {"trace_id": trace_id, "span_count": 0, "span_tree_complete": False}
        return {
            "trace_id": trace_id,
            "span_count": 17,
            "span_tree_complete": True,
            "span_payload_complete": True,
            "verification_ready": True,
        }

    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(NeatlogsMCPReader, "get_trace_context", staged)
    delivery = session.verify_delivery("deadbeef")
    assert delivery.ok() is True
    assert delivery.span_count == 17
    assert len(calls) == 3, "should have stopped polling as soon as the tree was complete"


def test_readback_stops_polling_once_complete(monkeypatch) -> None:
    session = _session(readback=True)
    calls: list[int] = []

    def immediate(self, trace_id: str) -> dict:
        calls.append(1)
        return {
            "trace_id": trace_id,
            "span_count": 4,
            "span_tree_complete": True,
            "span_payload_complete": True,
            "verification_ready": True,
        }

    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(NeatlogsMCPReader, "get_trace_context", immediate)
    assert session.verify_delivery("deadbeef").ok() is True
    assert len(calls) == 1


def test_a_trace_that_never_finalizes_fails_loudly(monkeypatch) -> None:
    """The budget is bounded: patience must not turn into a silent pass."""
    session = _session(readback=True, attempts=3)
    calls: list[int] = []

    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(
        NeatlogsMCPReader,
        "get_trace_context",
        lambda self, trace_id: (
            calls.append(1),
            {"trace_id": trace_id, "span_count": 0, "span_tree_complete": False},
        )[1],
    )
    with pytest.raises(TraceDeliveryError, match="still contains no spans"):
        session.verify_delivery("deadbeef")
    assert len(calls) == 3, "must exhaust the declared budget before failing"


def test_transient_mcp_errors_are_retried_then_surfaced(monkeypatch) -> None:
    from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError

    session = _session(readback=True, attempts=3)
    calls: list[int] = []

    def always_fail(self, trace_id: str) -> dict:
        calls.append(1)
        raise NeatlogsMCPError("HTTP 503 Service Unavailable")

    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(NeatlogsMCPReader, "get_trace_context", always_fail)
    with pytest.raises(TraceDeliveryError, match="could not be read back"):
        session.verify_delivery("deadbeef")
    assert len(calls) == 3


def test_an_mcp_error_that_clears_is_tolerated(monkeypatch) -> None:
    from workloads.ops_sql_agent.neatlogs_mcp import NeatlogsMCPError

    session = _session(readback=True)
    calls: list[int] = []

    def flaky(self, trace_id: str) -> dict:
        calls.append(1)
        if len(calls) == 1:
            raise NeatlogsMCPError("HTTP 503 Service Unavailable")
        return {
            "trace_id": trace_id,
            "span_count": 5,
            "span_tree_complete": True,
            "span_payload_complete": True,
            "verification_ready": True,
        }

    monkeypatch.setattr(NeatlogsMCPReader, "configured", property(lambda self: True))
    monkeypatch.setattr(NeatlogsMCPReader, "get_trace_context", flaky)
    assert session.verify_delivery("deadbeef").ok() is True
