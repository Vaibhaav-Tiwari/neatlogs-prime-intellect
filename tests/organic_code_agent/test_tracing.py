"""Tests for instrumentation and, above all, for the delivery verification.

The three traps these tests pin down were each measured on real infrastructure:

* ``flush()`` returns ``True`` while every span was rejected (SPEC.md §9.7, §9.18).
* ``neatlogs.log()`` outside a span is dropped silently, with no diagnostic counter.
* initialising after ``claude_agent_sdk`` is imported yields zero spans, silently.

A regression in any of them would make the workload *look* instrumented while recording
nothing, so each has an explicit failing-path test.
"""

from __future__ import annotations

import inspect
import re
import sys
import types
from typing import Any

import httpx
import pytest

from workloads.organic_code_agent.tracing import (
    VALID_SPAN_KINDS,
    WORKFLOW_NAME,
    NeatlogsEmitter,
    NeatlogsReader,
    RecordingEmitter,
    TraceNotRetrievableError,
    TraceVerificationInconclusive,
    TracingError,
    init_tracing,
    verify_trace_retrievable,
)


def _fake_neatlogs(
    *,
    span_export_failures: int = 0,
    log_export_failures: int = 0,
    span_queue_drops: int = 0,
    flush_returns: bool = True,
    trace_id: str | None = "abc",
) -> types.ModuleType:
    module = types.ModuleType("neatlogs")
    module.logged = []  # type: ignore[attr-defined]
    module.init_kwargs = {}  # type: ignore[attr-defined]

    def init(**kwargs: Any) -> None:
        module.init_kwargs = kwargs  # type: ignore[attr-defined]

    def span(**kwargs: Any):
        def decorate(fn):
            return fn

        return decorate

    module.init = init  # type: ignore[attr-defined]
    module.span = span  # type: ignore[attr-defined]
    module.log = lambda template, level="info", **data: module.logged.append(  # type: ignore[attr-defined]
        (template, level, data)
    )
    module.current_trace_id = lambda: trace_id  # type: ignore[attr-defined]
    module.flush = lambda timeout_millis=30000: flush_returns  # type: ignore[attr-defined]
    module.shutdown = lambda timeout_millis=30000: True  # type: ignore[attr-defined]
    module.get_delivery_diagnostics = lambda: {  # type: ignore[attr-defined]
        "span_export_failures": span_export_failures,
        "log_export_failures": log_export_failures,
        "span_queue_drops": span_queue_drops,
    }
    return module


class TestSpanKinds:
    def test_comes_from_the_shared_contract_not_a_local_copy(self) -> None:
        from nl2vf.contracts import DECORATOR_ACCEPTED_KINDS

        assert VALID_SPAN_KINDS == {k.value for k in DECORATOR_ACCEPTED_KINDS}
        assert len(VALID_SPAN_KINDS) == 12

    def test_the_sdk_really_accepts_all_twelve(self) -> None:
        """Guards against the error this module once shipped.

        An earlier version hard-coded seven kinds, taken from the decorator's docstring.
        Its runtime ``valid_kinds`` set accepts twelve. Read the implementation, not the
        prose -- so this asserts against the SDK itself.
        """
        import neatlogs.decorators.orchestration as orch

        source = inspect.getsource(orch)
        start = source.index("valid_kinds = {")
        sdk_kinds = set(re.findall(r'"([A-Z_]+)"', source[start : source.index("}", start)]))
        assert sdk_kinds == VALID_SPAN_KINDS

    def test_guardrail_is_emittable_and_llm_is_not(self) -> None:
        """GUARDRAIL is valid (my earlier claim that it was not is retracted in SPEC §9.21)."""
        emitter = RecordingEmitter()
        emitter.span("GUARDRAIL", "check", lambda **_: None)
        assert emitter.roots[0].kind == "GUARDRAIL"

        with pytest.raises(TracingError, match="not a valid neatlogs span kind"):
            emitter.span("LLM", "x", lambda **_: None)

    def test_llm_is_receivable_but_not_emittable(self) -> None:
        """The asymmetry is the real rule: LLM spans come from auto-instrumentation."""
        from nl2vf.contracts import RECEIVABLE_KINDS, SpanKind

        receivable = {str(getattr(k, "value", k)) for k in RECEIVABLE_KINDS}
        assert SpanKind.LLM.value in receivable
        assert SpanKind.LLM.value not in VALID_SPAN_KINDS

    def test_workflow_name_is_the_stable_agreed_value(self) -> None:
        assert WORKFLOW_NAME == "nl2vf_organic_code_agent"

    def test_workload_id_matches_the_shared_contract(self) -> None:
        from nl2vf.contracts import WorkloadId
        from workloads.organic_code_agent.tracing import WORKLOAD_ID

        assert WORKLOAD_ID == WorkloadId.ORGANIC_CODE_AGENT.value


class TestRecordingEmitter:
    def test_builds_a_nested_tree(self) -> None:
        emitter = RecordingEmitter()

        def inner(**_: Any) -> str:
            emitter.log("inner ran")
            return "value"

        def outer(**_: Any) -> str:
            return emitter.span("TOOL", "child", inner)

        assert emitter.span("WORKFLOW", "root", outer) == "value"
        root = emitter.roots[0]
        assert root.kind == "WORKFLOW"
        assert [c.kind for c in root.children] == ["TOOL"]
        assert root.children[0].logs[0]["template"] == "inner ran"

    def test_inputs_are_passed_to_the_body_and_captured(self) -> None:
        emitter = RecordingEmitter()
        seen = {}

        def body(**kwargs: Any) -> None:
            seen.update(kwargs)

        emitter.span("CHAIN", "c", body, inputs={"a": 1})
        assert seen == {"a": 1}
        assert emitter.roots[0].inputs == {"a": 1}

    def test_a_raising_body_marks_the_span_failed_and_propagates(self) -> None:
        emitter = RecordingEmitter()

        def boom(**_: Any) -> None:
            raise RuntimeError("nope")

        with pytest.raises(RuntimeError, match="nope"):
            emitter.span("WORKFLOW", "root", boom)
        assert emitter.roots[0].failed
        assert emitter.current_trace_id() is None  # stack unwound

    def test_log_outside_a_span_raises_instead_of_being_dropped(self) -> None:
        emitter = RecordingEmitter()
        with pytest.raises(TracingError, match="no active span"):
            emitter.log("orphan")

    def test_outline_renders_the_tree(self) -> None:
        emitter = RecordingEmitter()
        emitter.span("WORKFLOW", "root", lambda **_: emitter.span("TOOL", "t", lambda **__: None))
        assert emitter.roots[0].outline() == "[WORKFLOW] root\n  [TOOL] t"


class TestNeatlogsEmitter:
    def test_log_outside_a_span_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs(trace_id=None))
        with pytest.raises(TracingError, match="silently dropped"):
            NeatlogsEmitter().log("orphan")

    def test_log_inside_a_span_is_forwarded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _fake_neatlogs(trace_id="t1")
        monkeypatch.setitem(sys.modules, "neatlogs", fake)
        NeatlogsEmitter().log("hello {x}", x=1)
        assert fake.logged == [("hello {x}", "info", {"x": 1})]

    def test_invalid_kind_is_refused_before_reaching_the_sdk(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs())
        with pytest.raises(TracingError, match="not a valid neatlogs span kind"):
            NeatlogsEmitter().span("LLM", "x", lambda **_: None)

    def test_flush_true_with_export_failures_still_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """THE trap: a green flush() is not evidence of delivery (SPEC.md §9.18)."""
        monkeypatch.setitem(
            sys.modules, "neatlogs", _fake_neatlogs(span_export_failures=3, flush_returns=True)
        )
        with pytest.raises(TracingError, match="span_export_failures=3"):
            NeatlogsEmitter().flush_and_check()

    def test_log_export_failures_also_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs(log_export_failures=2))
        with pytest.raises(TracingError, match="log_export_failures=2"):
            NeatlogsEmitter().flush_and_check()

    def test_queue_drops_also_raise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs(span_queue_drops=1))
        with pytest.raises(TracingError, match="span_queue_drops=1"):
            NeatlogsEmitter().flush_and_check()

    def test_clean_counters_pass(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs())
        assert NeatlogsEmitter().flush_and_check()["span_export_failures"] == 0


class TestInitTracing:
    def test_rejects_a_pre_existing_claude_agent_sdk_import(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Measured: patching misses and the run yields ZERO spans, with no error."""
        monkeypatch.setitem(sys.modules, "claude_agent_sdk", types.ModuleType("claude_agent_sdk"))
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs())
        with pytest.raises(TracingError, match="ZERO spans"):
            init_tracing("key")

    def test_pre_existing_import_is_fine_when_not_instrumenting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "claude_agent_sdk", types.ModuleType("claude_agent_sdk"))
        fake = _fake_neatlogs()
        monkeypatch.setitem(sys.modules, "neatlogs", fake)
        init_tracing("key", instrument_claude_agent_sdk=False)
        assert fake.init_kwargs["instrumentations"] is None

    @pytest.mark.parametrize("key", ["", "   "])
    def test_missing_key_is_refused_with_the_nlw_warning(
        self, monkeypatch: pytest.MonkeyPatch, key: str
    ) -> None:
        monkeypatch.delitem(sys.modules, "claude_agent_sdk", raising=False)
        monkeypatch.setitem(sys.modules, "neatlogs", _fake_neatlogs())
        with pytest.raises(TracingError, match="no Neatlogs ingest key"):
            init_tracing(key.strip())

    def test_capture_logs_is_enabled_and_workflow_name_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delitem(sys.modules, "claude_agent_sdk", raising=False)
        fake = _fake_neatlogs()
        monkeypatch.setitem(sys.modules, "neatlogs", fake)
        init_tracing("key")
        assert fake.init_kwargs["capture_logs"] is True  # invariant 4
        assert fake.init_kwargs["workflow_name"] == WORKFLOW_NAME
        assert fake.init_kwargs["instrumentations"] == ["claude_agent_sdk"]


class _StubReader:
    """Stands in for NeatlogsReader so verification logic is tested without network."""

    def __init__(self, payload: dict[str, Any] | Exception) -> None:
        self._payload = payload
        self.calls: list[str] = []

    def get_trace_context(self, trace_id: str, *, limit: int = 200) -> dict[str, Any]:
        self.calls.append(trace_id)
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def _good_context(trace_id: str = "t1", **overrides: Any) -> dict[str, Any]:
    context = {
        "trace_id": trace_id,
        "workflow": WORKFLOW_NAME,
        "span_count": 13,
        "root_span_count": 1,
        "span_tree_complete": True,
        "span_payload_complete": True,
    }
    context.update(overrides)
    return context


class TestVerifyTraceRetrievable:
    def test_a_complete_trace_is_accepted(self) -> None:
        reader = _StubReader(_good_context())
        assert verify_trace_retrievable(reader, "t1")["span_count"] == 13
        assert reader.calls == ["t1"]

    def test_absent_trace_is_refused(self) -> None:
        with pytest.raises(TraceNotRetrievableError, match="not found in the project"):
            verify_trace_retrievable(_StubReader({"trace_id": None}), "t1")

    def test_mcp_failure_is_refused(self) -> None:
        with pytest.raises(TraceNotRetrievableError, match="could not be read back"):
            verify_trace_retrievable(_StubReader(TracingError("upstream down")), "t1")

    def test_transport_error_is_inconclusive_not_a_verdict(self) -> None:
        """The reader failed, so the trace is unknown -- not known to be missing."""
        with pytest.raises(TraceVerificationInconclusive, match="status is unknown"):
            verify_trace_retrievable(_StubReader(httpx.ConnectError("boom")), "t1")

    def test_timeout_is_inconclusive(self) -> None:
        with pytest.raises(TraceVerificationInconclusive, match="status is unknown"):
            verify_trace_retrievable(_StubReader(httpx.ReadTimeout("slow")), "t1")

    def test_endpoint_404_is_inconclusive_not_a_missing_trace(self) -> None:
        """A missing trace arrives as a 200 with trace_id=null; a 404 is a stale session.

        Measured: three complete traces (31 spans each) were reported as unretrievable
        because the long-lived MCP session outlived its TTL once episodes got longer.
        """
        request = httpx.Request("POST", "https://example.invalid")
        error = httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(404, request=request)
        )
        with pytest.raises(TraceVerificationInconclusive, match="HTTP 404"):
            verify_trace_retrievable(_StubReader(error), "t1")

    def test_a_genuinely_missing_trace_still_is_a_real_verdict(self) -> None:
        """The payload path, not the HTTP path, is how absence is reported."""
        with pytest.raises(TraceNotRetrievableError, match="not found in the project"):
            verify_trace_retrievable(_StubReader({"trace_id": None}), "t1")

    @pytest.mark.parametrize("status", [429, 500, 503])
    def test_rate_limit_and_server_errors_are_inconclusive(self, status: int) -> None:
        """Measured: a 429 once flagged a trace that was in fact complete (23 spans)."""
        request = httpx.Request("POST", "https://example.invalid")
        error = httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(status, request=request)
        )
        with pytest.raises(TraceVerificationInconclusive, match=f"HTTP {status}"):
            verify_trace_retrievable(_StubReader(error), "t1")

    @pytest.mark.parametrize("status", [401, 403])
    def test_only_auth_failures_are_a_real_verdict(self, status: int) -> None:
        """Nothing can be read at all under a rejected credential, so that is actionable."""
        request = httpx.Request("POST", "https://example.invalid")
        error = httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(status, request=request)
        )
        with pytest.raises(TraceNotRetrievableError, match="could not be read back"):
            verify_trace_retrievable(_StubReader(error), "t1")

    def test_inconclusive_is_not_a_not_retrievable_error(self) -> None:
        """They must not be catchable as one another, or the distinction is cosmetic."""
        assert not issubclass(TraceVerificationInconclusive, TraceNotRetrievableError)
        assert not issubclass(TraceNotRetrievableError, TraceVerificationInconclusive)

    def test_wrong_workflow_is_refused(self) -> None:
        reader = _StubReader(_good_context(workflow="someone-elses-workflow"))
        with pytest.raises(TraceNotRetrievableError, match="workflow is"):
            verify_trace_retrievable(reader, "t1")

    def test_flat_single_span_trace_is_refused(self) -> None:
        """A flat trace is useless to Subsystem B, so it does not count as recorded."""
        with pytest.raises(TraceNotRetrievableError, match="not informative"):
            verify_trace_retrievable(_StubReader(_good_context(span_count=1)), "t1")

    def test_truncated_tree_is_refused(self) -> None:
        with pytest.raises(TraceNotRetrievableError, match="span_tree_complete"):
            verify_trace_retrievable(_StubReader(_good_context(span_tree_complete=False)), "t1")

    def test_truncated_payload_is_refused(self) -> None:
        with pytest.raises(TraceNotRetrievableError, match="span_payload_complete"):
            verify_trace_retrievable(_StubReader(_good_context(span_payload_complete=False)), "t1")

    def test_multiple_roots_are_refused(self) -> None:
        with pytest.raises(TraceNotRetrievableError, match="root_span_count"):
            verify_trace_retrievable(_StubReader(_good_context(root_span_count=2)), "t1")

    def test_all_problems_are_reported_together(self) -> None:
        reader = _StubReader(_good_context(span_count=1, root_span_count=3, workflow="x"))
        with pytest.raises(TraceNotRetrievableError) as excinfo:
            verify_trace_retrievable(reader, "t1")
        message = str(excinfo.value)
        assert "workflow is" in message
        assert "not informative" in message
        assert "root_span_count" in message


class TestStaleSessionRecovery:
    """A stale `mcp-session-id` must be re-established, not reported as a failure."""

    def _reader(self, handler):
        reader = NeatlogsReader("key")
        reader._client = httpx.Client(transport=httpx.MockTransport(handler))
        reader._initialize()
        return reader

    @pytest.mark.parametrize("status", [400, 404])
    def test_a_session_shaped_4xx_is_retried_after_reinitialising(self, status: int) -> None:
        state = {"calls": 0, "inits": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.read().decode()
            if '"initialize"' in body:
                state["inits"] += 1
                return httpx.Response(
                    200,
                    text='data: {"result":{}}\n',
                    headers={"mcp-session-id": f"s{state['inits']}"},
                )
            if '"notifications/initialized"' in body:
                return httpx.Response(202, text="")
            state["calls"] += 1
            if state["calls"] == 1:  # stale session on the first tool call
                return httpx.Response(status, text="session no longer accepted")
            return httpx.Response(
                200,
                text='data: {"result":{"content":[{"text":"{\\"trace_id\\":\\"t1\\"}"}]}}\n',
            )

        reader = self._reader(handler)
        assert reader.get_trace_context("t1") == {"trace_id": "t1"}
        assert reader.reinitialized == 1
        assert state["inits"] == 2  # re-established
        assert reader._session_id == "s2"
        reader.close()

    def test_both_session_statuses_are_declared(self) -> None:
        from workloads.organic_code_agent.tracing import SESSION_RESET_STATUSES

        assert SESSION_RESET_STATUSES == {400, 404}

    def test_a_persistent_404_eventually_surfaces(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = request.read().decode()
            if '"initialize"' in body:
                return httpx.Response(
                    200, text='data: {"result":{}}\n', headers={"mcp-session-id": "s"}
                )
            if '"notifications/initialized"' in body:
                return httpx.Response(202, text="")
            return httpx.Response(404, text="gone")

        reader = self._reader(handler)
        with pytest.raises(httpx.HTTPStatusError):
            reader.get_trace_context("t1")
        assert reader.reinitialized == 1  # retried exactly once, not forever
        reader.close()

    def test_other_statuses_are_not_retried(self) -> None:
        state = {"calls": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.read().decode()
            if '"initialize"' in body:
                return httpx.Response(
                    200, text='data: {"result":{}}\n', headers={"mcp-session-id": "s"}
                )
            if '"notifications/initialized"' in body:
                return httpx.Response(202, text="")
            state["calls"] += 1
            return httpx.Response(429, text="slow down")

        reader = self._reader(handler)
        with pytest.raises(httpx.HTTPStatusError):
            reader.get_trace_context("t1")
        assert reader.reinitialized == 0
        assert state["calls"] == 1
        reader.close()


class TestNeatlogsReader:
    def test_needs_a_key(self) -> None:
        with pytest.raises(TracingError, match="needs the project auth key"):
            NeatlogsReader("")

    def test_use_outside_the_context_manager_is_refused(self) -> None:
        with pytest.raises(TracingError, match="outside its context manager"):
            NeatlogsReader("k").call_tool("ping", {})

    def test_parses_sse_frames(self) -> None:
        response = httpx.Response(
            200,
            text='event: message\ndata: {"result":{"ok":true}}\n\n',
            request=httpx.Request("POST", "https://example.invalid"),
        )
        assert NeatlogsReader._parse(response) == {"result": {"ok": True}}

    def test_parses_plain_json(self) -> None:
        response = httpx.Response(
            200,
            text='{"result":{"ok":1}}',
            request=httpx.Request("POST", "https://example.invalid"),
        )
        assert NeatlogsReader._parse(response) == {"result": {"ok": 1}}

    def test_empty_body_parses_to_empty_dict(self) -> None:
        response = httpx.Response(
            200, text="   ", request=httpx.Request("POST", "https://example.invalid")
        )
        assert NeatlogsReader._parse(response) == {}

    def test_session_id_is_captured_and_tool_errors_raise(self) -> None:
        """Drives the real client over a mock transport, including the isError path."""
        posts: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.read().decode()
            posts.append({"body": body, "session": request.headers.get("mcp-session-id")})
            if '"initialize"' in body:
                return httpx.Response(
                    200,
                    text='data: {"result":{"protocolVersion":"2025-06-18"}}\n',
                    headers={"mcp-session-id": "sess-1"},
                )
            if '"notifications/initialized"' in body:
                return httpx.Response(202, text="")
            error_frame = (
                'data: {"result":{"isError":true,'
                '"content":[{"text":"{\\"error\\":\\"nope\\"}"}]}}\n'
            )
            return httpx.Response(200, text=error_frame)

        reader = NeatlogsReader("key")
        reader._client = httpx.Client(transport=httpx.MockTransport(handler))
        reader._initialize()
        assert reader._session_id == "sess-1"
        with pytest.raises(TracingError, match="MCP get_trace_context failed"):
            reader.get_trace_context("t1")
        assert posts[-1]["session"] == "sess-1"
        reader.close()

    def test_successful_tool_call_returns_parsed_payload(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if '"initialize"' in request.read().decode():
                return httpx.Response(
                    200, text='data: {"result":{}}\n', headers={"mcp-session-id": "s"}
                )
            return httpx.Response(
                200,
                text='data: {"result":{"content":[{"text":"{\\"trace_id\\":\\"t1\\"}"}]}}\n',
            )

        reader = NeatlogsReader("key")
        reader._client = httpx.Client(transport=httpx.MockTransport(handler))
        reader._initialize()
        assert reader.get_trace_context("t1") == {"trace_id": "t1"}
        reader.close()

    def test_non_json_tool_text_is_surfaced_raw(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if '"initialize"' in request.read().decode():
                return httpx.Response(
                    200, text='data: {"result":{}}\n', headers={"mcp-session-id": "s"}
                )
            return httpx.Response(
                200, text='data: {"result":{"content":[{"text":"not json at all"}]}}\n'
            )

        reader = NeatlogsReader("key")
        reader._client = httpx.Client(transport=httpx.MockTransport(handler))
        reader._initialize()
        assert reader.call_tool("ping", {}) == {"raw": "not json at all"}
        reader.close()
