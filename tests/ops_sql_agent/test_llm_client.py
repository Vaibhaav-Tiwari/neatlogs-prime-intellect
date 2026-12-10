"""The LLM client seam: the scripted fake, and the real backend's request shape.

The payload test here exists because of a real failure. The first live run died with
``TypeError: Messages.create() got an unexpected keyword argument 'temperature'`` — the
installed ``anthropic`` 2.x removed ``temperature`` from ``Messages.create()``. That is exactly
the class of bug a test can catch for free by checking the payload keys against the installed
SDK's own signature, instead of discovering it after burning a batch of episodes.

Nothing here makes a network call.
"""

from __future__ import annotations

import inspect

import pytest

from workloads.ops_sql_agent.llm import (
    DEFAULT_MODEL,
    AnthropicLLMClient,
    LLMResponse,
    Message,
    ScriptedLLMClient,
    ScriptExhaustedError,
    TextBlock,
    ToolDefinition,
    ToolResultBlock,
    ToolUseBlock,
    call_tool,
    say,
)

# --------------------------------------------------------------------------------------
# Real backend request shape
# --------------------------------------------------------------------------------------


@pytest.fixture
def client() -> AnthropicLLMClient:
    # Constructing the client does not call out; it only builds an SDK object.
    return AnthropicLLMClient(api_key="placeholder", base_url="http://127.0.0.1:1")


def test_every_payload_key_is_accepted_by_the_installed_sdk(client, harness_spec) -> None:
    """The regression guard for the ``temperature`` failure."""
    import anthropic

    accepted = set(
        inspect.signature(anthropic.resources.messages.Messages.create).parameters
    )
    payload = client.build_payload(
        system="be careful",
        messages=[Message.user_text("refund ORD-100482")],
        tools=[
            ToolDefinition(name=t.name, description=t.description, input_schema=t.json_schema)
            for t in harness_spec.tools
        ],
    )
    unsupported = sorted(set(payload) - accepted)
    assert not unsupported, (
        f"payload keys the installed anthropic SDK does not accept: {unsupported}"
    )


def test_payload_does_not_pass_temperature(client) -> None:
    payload = client.build_payload(
        system="s", messages=[Message.user_text("hi")], tools=[]
    )
    assert "temperature" not in payload
    assert payload["model"] == DEFAULT_MODEL
    assert payload["max_tokens"] > 0


def test_payload_omits_tools_when_there_are_none(client) -> None:
    payload = client.build_payload(system="s", messages=[Message.user_text("hi")], tools=[])
    assert "tools" not in payload, "an empty tools list would be a schema error"


def test_payload_passes_the_yaml_schemas_through_unchanged(client, harness_spec) -> None:
    payload = client.build_payload(
        system="s",
        messages=[Message.user_text("hi")],
        tools=[
            ToolDefinition(name=t.name, description=t.description, input_schema=t.json_schema)
            for t in harness_spec.tools
        ],
    )
    by_name = {tool["name"]: tool for tool in payload["tools"]}
    for tool in harness_spec.tools:
        assert by_name[tool.name]["input_schema"] == tool.json_schema
        assert by_name[tool.name]["description"] == tool.description


def test_default_model_is_the_one_verified_to_work() -> None:
    """SPEC.md §9.17: current-generation ids are 429-throttled through the relay."""
    assert DEFAULT_MODEL == "claude-haiku-4-5-20251001"


def test_tool_results_round_trip_into_provider_shape(client) -> None:
    payload = client.build_payload(
        system="s",
        messages=[
            Message.user_text("refund it"),
            Message(
                role="assistant",
                blocks=(
                    TextBlock("looking"),
                    ToolUseBlock(id="c1", name="get_order", arguments={"order_id": "ORD-1"}),
                ),
            ),
            Message(
                role="user",
                blocks=(ToolResultBlock(tool_use_id="c1", content="{}", is_error=False),),
            ),
        ],
        tools=[],
    )
    assistant = payload["messages"][1]["content"]
    assert assistant[0] == {"type": "text", "text": "looking"}
    assert assistant[1] == {
        "type": "tool_use",
        "id": "c1",
        "name": "get_order",
        "input": {"order_id": "ORD-1"},
    }
    assert payload["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "c1",
        "content": "{}",
        "is_error": False,
    }


def test_transient_transport_classification() -> None:
    from workloads.ops_sql_agent.llm import _is_transient_transport

    class Boom(Exception):
        status_code = 429

    class Fatal(Exception):
        status_code = 401

    class APIConnectionError(Exception):
        pass

    assert _is_transient_transport(Boom()) is True
    assert _is_transient_transport(Fatal()) is False
    assert _is_transient_transport(APIConnectionError()) is True
    assert _is_transient_transport(ValueError("nope")) is False


def test_transport_retries_are_bounded_and_do_not_sleep_forever() -> None:
    """A provider hiccup must not become an unbounded loop inside an episode."""
    slept: list[float] = []
    client = AnthropicLLMClient(
        api_key="placeholder",
        base_url="http://127.0.0.1:1",
        transport_attempts=3,
        sleeper=slept.append,
    )

    class Flaky(Exception):
        status_code = 503

    calls: list[int] = []

    class FakeMessages:
        def create(self, **_):
            calls.append(1)
            raise Flaky("upstream down")

    class FakeClient:
        messages = FakeMessages()

    client.attach(FakeClient())
    from workloads.ops_sql_agent.llm import LLMTransportError

    with pytest.raises(LLMTransportError):
        client.complete(system="s", messages=[Message.user_text("hi")], tools=[])
    assert len(calls) == 3
    assert len(slept) == 2


def test_non_transient_transport_errors_are_not_retried() -> None:
    client = AnthropicLLMClient(
        api_key="placeholder", base_url="http://127.0.0.1:1", sleeper=lambda _: None
    )
    calls: list[int] = []

    class Unauthorized(Exception):
        status_code = 401

    class FakeMessages:
        def create(self, **_):
            calls.append(1)
            raise Unauthorized("bad key")

    class FakeClient:
        messages = FakeMessages()

    client.attach(FakeClient())
    from workloads.ops_sql_agent.llm import LLMTransportError

    with pytest.raises(LLMTransportError):
        client.complete(system="s", messages=[Message.user_text("hi")], tools=[])
    assert len(calls) == 1


def test_response_parsing_handles_text_and_tool_use() -> None:
    from workloads.ops_sql_agent.llm import _from_anthropic_response

    class Block:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    class Usage:
        input_tokens = 120
        output_tokens = 44

    class Raw:
        content = [
            Block(type="text", text="I'll look it up."),
            Block(type="tool_use", id="c1", name="get_order", input={"order_id": "ORD-1"}),
        ]
        usage = Usage()
        stop_reason = "tool_use"
        model = "claude-haiku-4-5-20251001"

    parsed = _from_anthropic_response(Raw())
    assert parsed.text == "I'll look it up."
    assert parsed.wants_tools() is True
    assert parsed.tool_calls[0].name == "get_order"
    assert parsed.tool_calls[0].arguments == {"order_id": "ORD-1"}
    assert parsed.input_tokens == 120
    assert parsed.output_tokens == 44


def test_response_parsing_recovers_a_json_string_tool_input() -> None:
    """Some providers hand back arguments as a JSON string rather than an object."""
    from workloads.ops_sql_agent.llm import _from_anthropic_response

    class Block:
        type = "tool_use"
        id = "c1"
        name = "get_order"
        input = '{"order_id": "ORD-2"}'

    class Raw:
        content = [Block()]
        usage = None
        stop_reason = "tool_use"
        model = "m"

    parsed = _from_anthropic_response(Raw())
    assert parsed.tool_calls[0].arguments == {"order_id": "ORD-2"}


def test_unparseable_tool_input_is_surfaced_not_swallowed() -> None:
    from workloads.ops_sql_agent.llm import _from_anthropic_response

    class Block:
        type = "tool_use"
        id = "c1"
        name = "get_order"
        input = "not json at all"

    class Raw:
        content = [Block()]
        usage = None
        stop_reason = "tool_use"
        model = "m"

    parsed = _from_anthropic_response(Raw())
    # Kept verbatim so schema validation rejects it loudly rather than it vanishing.
    assert parsed.tool_calls[0].arguments == {"__unparsed__": "not json at all"}


# --------------------------------------------------------------------------------------
# Scripted fake
# --------------------------------------------------------------------------------------


def test_scripted_client_replays_in_order() -> None:
    client = ScriptedLLMClient(
        steps=[call_tool("get_order", {"order_id": "ORD-100482"}), say("done")]
    )
    first = client.complete(system="s", messages=[], tools=[])
    second = client.complete(system="s", messages=[], tools=[])
    assert first.tool_calls[0].name == "get_order"
    assert second.text == "done"
    assert client.consumed == 2


def test_scripted_client_raises_when_the_script_runs_out() -> None:
    """Silence would let a diverging agent loop pass the test it was meant to fail."""
    client = ScriptedLLMClient(steps=[say("only one")])
    client.complete(system="s", messages=[], tools=[])
    with pytest.raises(ScriptExhaustedError):
        client.complete(system="s", messages=[], tools=[])


def test_scripted_client_supports_a_callable_step() -> None:
    def echo(messages) -> LLMResponse:
        return say(f"saw {len(messages)} message(s)")

    client = ScriptedLLMClient(steps=[echo])
    assert client.complete(
        system="s", messages=[Message.user_text("a"), Message.user_text("b")], tools=[]
    ).text == "saw 2 message(s)"


def test_scripted_client_records_what_it_was_asked(harness_spec) -> None:
    client = ScriptedLLMClient(steps=[say("ok")])
    client.complete(system="SYS", messages=[Message.user_text("hello")], tools=[])
    assert client.calls[0][0] == "SYS"
    assert client.calls[0][1][0].blocks[0].text == "hello"


def test_scripted_client_satisfies_the_llm_client_protocol() -> None:
    from workloads.ops_sql_agent.llm import LLMClient

    assert isinstance(ScriptedLLMClient(steps=[]), LLMClient)


def test_reference_agents_satisfy_the_llm_client_protocol() -> None:
    from workloads.ops_sql_agent.llm import LLMClient
    from workloads.ops_sql_agent.reference_agents import CarelessAgent, CompetentAgent
    from workloads.ops_sql_agent.scenarios import get_scenario

    scenario = get_scenario("control_clean_refund_physical_us")
    assert isinstance(CompetentAgent(scenario=scenario), LLMClient)
    assert isinstance(CarelessAgent(scenario=scenario), LLMClient)
