"""Invariant 1, enforced: the model's system prompt IS ``harness_spec.yaml``.

SPEC.md §3 invariant 1 requires zero harness drift between the production agent and the
evaluated harness. The failure mode is invisible at runtime -- a harness that prepends
two sentences of framing still produces a plausible-looking rollout -- so it has to be
caught here instead.

Two real precedents this file exists to prevent, both measured (``docs/PREFLIGHT.md``
§12.3-§12.4):

* ``verifiers``' built-in ``bash`` harness prepends "You are a coding agent. You have
  access to a bash tool for running shell commands." ahead of the task prompt.
* The real ``claude-code`` harness, run outside a container, handed the evaluated agent
  32 tools -- 10 of them the *host* session's own (``CronCreate``, ``Monitor``,
  ``SendMessage``, ...), none of them in ``harness_spec.yaml``.

If either pattern is ever reintroduced, these tests fail loudly.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from nl2vf.harness import load_harness_spec, loads_harness_spec
from nl2vf.runtime.spec_adapter import initial_messages, openai_tools, system_prompt

HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None

NEEDS_VF = "needs `verifiers` installed: uv sync --locked (PREFLIGHT 12.9a)"
"""Why a test skipped. `verifiers` installs under a bare sync since #7 put it in
`[tool.uv] default-groups`, so in CI this reason should never appear."""

# Framing strings that must never reach the model from our side. The first two are the
# built-in `bash` harness's; the rest are generic wrappers that would signal drift.
FORBIDDEN_FRAMING = (
    "You are a coding agent",
    "You also have an edit tool",
    "You have access to a bash tool",
    "[situation]",
)


def test_system_prompt_is_byte_identical_to_the_artifact(repo_root: Path) -> None:
    """The headline guarantee: verbatim passthrough, byte for byte."""
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    delivered = system_prompt(spec)

    assert delivered == spec.system_prompt
    assert delivered.encode("utf-8") == spec.system_prompt.encode("utf-8")
    # Not merely equal after normalisation: identical, including leading/trailing bytes.
    assert len(delivered) == len(spec.system_prompt)
    assert not delivered.startswith(" ") and not delivered.endswith("\n\n")


def test_system_prompt_survives_the_yaml_round_trip(repo_root: Path) -> None:
    """Loading the real file yields the exact text the file contains.

    Guards the other half of invariant 1: the serializer must not reflow the prompt, or
    "byte-identical to the spec object" would still drift from the file on disk.
    """
    from nl2vf.harness import dumps_harness_spec

    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    reloaded = loads_harness_spec(dumps_harness_spec(spec))
    assert reloaded.system_prompt == spec.system_prompt


def test_initial_messages_system_content_is_unmodified(repo_root: Path) -> None:
    """The assembled conversation carries the prompt as its own, unaltered message."""
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    messages = initial_messages(spec, "Refund ORD-100482 please.")

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == spec.system_prompt
    assert messages[-1] == {"role": "user", "content": "Refund ORD-100482 please."}


def test_no_framing_is_prepended_or_appended(repo_root: Path) -> None:
    """Catch the specific regression: harness framing leaking into the system prompt."""
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    delivered = system_prompt(spec)
    for framing in FORBIDDEN_FRAMING:
        assert framing not in delivered, (
            f"harness framing {framing!r} reached the system prompt; invariant 1 requires "
            f"the prompt to be exactly harness_spec.yaml's system_prompt"
        )


def test_exemplars_do_not_inflate_the_system_prompt(repo_root: Path) -> None:
    """Few-shot exemplars must ride as messages, not as prompt text.

    ``harness_spec.yaml`` ships multi-step exemplars; folding them into the system
    prompt is the obvious shortcut and would silently break byte-equality.
    """
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    assert spec.exemplars, "fixture precondition: the real spec has exemplars"

    delivered = system_prompt(spec)
    for exemplar in spec.exemplars:
        assert exemplar.user_input not in delivered
        assert exemplar.final_response not in delivered

    messages = initial_messages(spec, "task")
    rendered = "\n".join(str(m["content"]) for m in messages[1:-1])
    for exemplar in spec.exemplars:
        assert exemplar.user_input in rendered
        assert exemplar.final_response in rendered


def test_model_tool_surface_is_exactly_the_declared_tools(repo_root: Path) -> None:
    """No tool reaches the model that ``harness_spec.yaml`` does not declare.

    The claude-code host-leak regression in reverse: the tool surface is a function of
    the artifact and nothing else.
    """
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    rendered = openai_tools(spec)

    assert [t["function"]["name"] for t in rendered] == [t.name for t in spec.tools]
    # Tools observed leaking from a host Claude Code session; none may ever appear.
    host_tools = {
        "CronCreate",
        "CronDelete",
        "CronList",
        "Monitor",
        "SendMessage",
        "ScheduleWakeup",
        "ReportFindings",
        "ListAgents",
        "Bash",
        "Edit",
    }
    assert not host_tools.intersection({t["function"]["name"] for t in rendered})


def test_tool_schemas_are_passed_through_unchanged(repo_root: Path) -> None:
    """The Tier 3 boundary guard and the model must see the same schema object."""
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    by_name = {t["function"]["name"]: t for t in openai_tools(spec)}
    for tool in spec.tools:
        assert by_name[tool.name]["function"]["parameters"] == tool.json_schema


def test_rendered_tools_are_independent_copies(repo_root: Path) -> None:
    """A caller mutating the rendered tools cannot corrupt the loaded spec."""
    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    rendered = openai_tools(spec)
    rendered[0]["function"]["parameters"]["properties"] = {"hacked": {}}
    assert spec.tools[0].json_schema != {"properties": {"hacked": {}}}
    assert openai_tools(spec)[0]["function"]["parameters"] == spec.tools[0].json_schema


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_harness_resolve_prompt_is_byte_identical(repo_root: Path) -> None:
    """End-to-end through the real ``verifiers`` harness object.

    ``Nl2vfHarness.resolve_prompt`` is what ``verifiers`` calls, and its first return
    value is what becomes the system message. It must be the artifact, verbatim.
    """
    import verifiers.v1 as vf

    from nl2vf.runtime.harness import Nl2vfHarness, Nl2vfHarnessConfig

    spec = load_harness_spec(repo_root / "harness_spec.yaml")
    harness = Nl2vfHarness(
        Nl2vfHarnessConfig(id="nl2vf-harness", harness_spec_path=repo_root / "harness_spec.yaml")
    )
    delivered, _ = harness.resolve_prompt(vf.TaskData(prompt="Refund ORD-100482."))
    assert delivered == spec.system_prompt


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_harness_declares_no_container_and_emits_its_own_system_prompt() -> None:
    """The two flags that make invariant 1 hold and keep the harness container-free."""
    from nl2vf.runtime.harness import Nl2vfHarness

    assert Nl2vfHarness.NEEDS_CONTAINER is False
    # False would make verifiers fold the prompt into the user turn, and the
    # byte-equality guarantee above would become untestable.
    assert Nl2vfHarness.APPENDS_SYSTEM_PROMPT is True
    assert Nl2vfHarness.SUPPORTS_MCP is True


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_harness_id_resolves_through_the_top_level_shim() -> None:
    """``--env.agent.harness.id nl2vf-harness`` must actually resolve."""
    from verifiers.v1.utils.loaders import harness_class

    from nl2vf.runtime.harness import Nl2vfHarness

    assert harness_class("nl2vf-harness") is Nl2vfHarness


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_local_tools_are_off_by_default() -> None:
    """Built-in bash/edit are undeclared tools, so they must not be on by default."""
    from nl2vf.runtime.harness import Nl2vfHarnessConfig

    assert Nl2vfHarnessConfig(id="nl2vf-harness").local_tools is False


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_the_framework_network_notice_cannot_hijack_the_prompt(repo_root: Path) -> None:
    """Enabling Tier 4 must not silently change the prompt.

    Measured behaviour: when a network policy is active, ``verifiers`` rewrites
    ``TaskData.system_prompt`` to ``"<task prompt>\\n\\nExternal network access is
    disabled."`` *before* the harness is called (``rollout.py``). A harness that let the
    task value win would ship a different prompt the moment Tier 4 was switched on, with
    no symptom except changed agent behaviour. The artifact must win.
    """
    import verifiers.v1 as vf

    from nl2vf.runtime.harness import Nl2vfHarness, Nl2vfHarnessConfig

    spec_path = repo_root / "harness_spec.yaml"
    spec = load_harness_spec(spec_path)
    harness = Nl2vfHarness(Nl2vfHarnessConfig(id="nl2vf-harness", harness_spec_path=spec_path))

    notice = "External network access is disabled."
    contaminated = vf.TaskData(
        prompt="Refund ORD-100482.",
        system_prompt=f"{spec.system_prompt}\n\n{notice}",
    )
    delivered, _ = harness.resolve_prompt(contaminated)
    assert delivered == spec.system_prompt
    assert notice not in delivered
    # ...and the dropped addition is reported rather than hidden.
    assert harness.prompt_contamination(contaminated) == notice


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_prompt_contamination_is_none_for_a_clean_task(repo_root: Path) -> None:
    import verifiers.v1 as vf

    from nl2vf.runtime.harness import Nl2vfHarness, Nl2vfHarnessConfig

    spec_path = repo_root / "harness_spec.yaml"
    spec = load_harness_spec(spec_path)
    harness = Nl2vfHarness(Nl2vfHarnessConfig(id="nl2vf-harness", harness_spec_path=spec_path))

    assert harness.prompt_contamination(vf.TaskData(prompt="x")) is None
    assert (
        harness.prompt_contamination(vf.TaskData(prompt="x", system_prompt=spec.system_prompt))
        is None
    )


@pytest.mark.skipif(not HAS_VERIFIERS, reason=NEEDS_VF)
def test_task_prompt_override_is_opt_in(repo_root: Path) -> None:
    """An optimizer may trial a candidate prompt, but only by asking explicitly."""
    import verifiers.v1 as vf

    from nl2vf.runtime.harness import Nl2vfHarness, Nl2vfHarnessConfig

    spec_path = repo_root / "harness_spec.yaml"
    spec = load_harness_spec(spec_path)
    candidate = "CANDIDATE PROMPT UNDER TRIAL"
    task = vf.TaskData(prompt="x", system_prompt=candidate)

    default = Nl2vfHarness(Nl2vfHarnessConfig(id="nl2vf-harness", harness_spec_path=spec_path))
    assert default.resolve_prompt(task)[0] == spec.system_prompt

    opted_in = Nl2vfHarness(
        Nl2vfHarnessConfig(
            id="nl2vf-harness", harness_spec_path=spec_path, allow_task_prompt_override=True
        )
    )
    assert opted_in.resolve_prompt(task)[0] == candidate
