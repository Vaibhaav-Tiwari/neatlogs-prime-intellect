"""The ``verifiers`` v1 runtime for a compiled taskset: Task, Taskset and hermetic Toolset.

An emitted package is thin on purpose. Its ``taskset.py`` is a handful of lines that name the
package directory and re-export the classes built here, and all of its *behaviour* is the
declarative plan in ``plan.json`` plus this interpreter. The alternative -- generating a few
hundred lines of Python per incident -- produces code nobody reads, nobody tests, and that
has to be regenerated to fix a compiler bug.

The cost of that choice is that a compiled taskset is not frozen against engine drift, so
:func:`engine_digest` hashes the modules that interpret a plan and the emitted taskset
refuses to load if the digest moved (overridable, loudly, with
``--taskset.require_engine_digest false``).

Where the ``verifiers`` API is non-obvious, this module follows what PREFLIGHT measured
rather than what §5 describes:

* ``import verifiers.v1 as vf`` -- the bare ``verifiers`` namespace is an empty version shim.
* ``vf.Toolset`` has no ``colocated`` option; placement is ``ToolsetConfig.runtime``.
* ``vf.ARTIFACTS_DIR`` is ``/logs/artifacts``, read from the constant and never hardcoded.
* The rollout's shared ``vf.State`` **is** ``trace.state``, so the tool server's record of
  what executed arrives at scoring time without any side channel. That is what makes
  reward Layer 2's "a tool genuinely ran" evidence trustworthy.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import verifiers.v1 as vf
from pydantic import ConfigDict, Field, model_validator

from nl2vf.compiler.engine import ENGINE_MODULES, engine_digest
from nl2vf.compiler.faults import FaultReplayer
from nl2vf.compiler.guardrails import GuardrailChain
from nl2vf.compiler.plan import (
    PLAN_FORMAT_VERSION,
    GradingProfile,
    SolverIsolation,
    TaskPlan,
    ToolContract,
    VerifierBundle,
)
from nl2vf.compiler.surface import tool_description as _tool_description
from nl2vf.compiler.toolkit import CallRecord, dispatch
from nl2vf.compiler.world import World
from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS
from nl2vf.rewards import antihack
from nl2vf.rewards import layer2 as layer2_mod
from nl2vf.rewards.layer1 import evaluate_layer1
from nl2vf.rewards.layer3 import evaluate_layer3
from nl2vf.rewards.scoring import compose
from nl2vf.rewards.trace_view import STATE_CALLS_FIELD, live_trace_view
from nl2vf.rewards.withheld import build_world_view, make_view

__all__ = [
    "ENGINE_MODULES",
    "HermeticWorldToolset",
    "IncidentTask",
    "IncidentTaskConfig",
    "IncidentTaskData",
    "IncidentTaskset",
    "NL2VFState",
    "NL2VFToolsetConfig",
    "NL2VFTasksetConfig",
    "advertised_schema",
    "engine_digest",
    "schema_divergence",
]

PLANS_DIRNAME = "plans"
VERIFIER_DIRNAME = "verifier"
MANIFEST_FILENAME = "nl2vf_manifest.json"

# --------------------------------------------------------------------------------------
# Faithful MCP schema synthesis (invariant 1)
# --------------------------------------------------------------------------------------

_PRIMITIVES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}

_CONSTRAINT_MAP: tuple[tuple[str, str], ...] = (
    ("description", "description"),
    ("pattern", "pattern"),
    ("minimum", "ge"),
    ("maximum", "le"),
    ("exclusiveMinimum", "gt"),
    ("exclusiveMaximum", "lt"),
    ("minLength", "min_length"),
    ("maxLength", "max_length"),
)

_EXPECTED_DIVERGENCES: frozenset[str] = frozenset(
    {
        "title-added",
        "null-default-added",
        "additionalProperties-dropped",
    }
)
"""Divergences between the declared and advertised schema that are known and harmless.

``title`` keys and ``default: null`` on optional properties are artefacts of deriving the
advertised schema from a Python signature; ``additionalProperties: false`` is not expressible
that way, and unknown arguments are rejected anyway -- by the keyword-only signature at the
MCP boundary and by the Tier 3 guard with a typed payload.

Anything *outside* this set is a semantic divergence between what production declares and
what the compiled task advertises -- an invariant 1 violation -- and
:func:`schema_divergence` reports it so the compiler can refuse to emit.
"""


def advertised_schema(contract: ToolContract) -> dict[str, Any]:
    """The JSON Schema an MCP client will see for this tool.

    Derived by building a Python signature from the declared schema with ``pydantic.Field``
    constraints attached, which is how ``pattern``, ``enum``, ``minimum`` and friends survive
    into what the agent is shown. Returned separately from the declared schema so the
    compiler can diff the two and refuse to emit a task whose advertised contract differs
    semantically from ``harness_spec.yaml`` (invariant 1).
    """
    from mcp.server.mcpserver.tools.base import Tool

    tool = Tool.from_function(
        _tool_signature_stub(contract), name=contract.name, description=contract.description
    )
    return dict(tool.parameters)


def schema_divergence(contract: ToolContract) -> list[str]:
    """Every way the advertised schema differs from the declared one.

    Returns a list of divergence tags. Tags in :data:`_EXPECTED_DIVERGENCES` are benign;
    any other tag names a real difference between what production declares and what the
    compiled task advertises.
    """
    declared = contract.json_schema
    advertised = advertised_schema(contract)
    tags: list[str] = []

    declared_props: dict[str, Any] = dict(declared.get("properties") or {})  # type: ignore[arg-type]
    advertised_props: dict[str, Any] = dict(advertised.get("properties") or {})

    missing = sorted(set(declared_props) - set(advertised_props))
    extra = sorted(set(advertised_props) - set(declared_props))
    if missing:
        tags.append(f"properties-missing:{missing}")
    if extra:
        tags.append(f"properties-extra:{extra}")

    declared_required = sorted(declared.get("required") or [])  # type: ignore[arg-type]
    advertised_required = sorted(advertised.get("required") or [])
    if declared_required != advertised_required:
        tags.append(f"required-changed:{declared_required}->{advertised_required}")

    if declared.get("additionalProperties") is False and "additionalProperties" not in advertised:
        tags.append("additionalProperties-dropped")

    for name in sorted(set(declared_props) & set(advertised_props)):
        want = declared_props[name] if isinstance(declared_props[name], dict) else {}
        got = advertised_props[name]
        if "title" in got and "title" not in want:
            tags.append("title-added")
        if got.get("default") is None and "default" in got and "default" not in want:
            tags.append("null-default-added")
        for keyword in ("type", "pattern", "enum", "minimum", "maximum", "minLength", "maxLength"):
            if keyword in want and want[keyword] != got.get(keyword):
                tags.append(f"{name}.{keyword}-changed:{want[keyword]!r}->{got.get(keyword)!r}")
            if keyword not in want and keyword in got and keyword != "type":
                tags.append(f"{name}.{keyword}-added:{got[keyword]!r}")
    # Deduplicate while preserving first-seen order so the message stays readable.
    return list(dict.fromkeys(tags))


def unexpected_schema_divergence(contract: ToolContract) -> list[str]:
    """Only the divergences that are *not* known-benign; empty means invariant 1 holds."""
    return [tag for tag in schema_divergence(contract) if tag not in _EXPECTED_DIVERGENCES]


def _annotation_for(subschema: dict[str, Any]) -> Any:
    if "enum" in subschema:
        values = subschema["enum"]
        if values:
            return Literal[tuple(values)]  # type: ignore[misc]
    return _PRIMITIVES.get(str(subschema.get("type", "string")), Any)


def _field_for(subschema: dict[str, Any], *, required: bool) -> Any:
    constraints: dict[str, Any] = {}
    for source, target in _CONSTRAINT_MAP:
        if source in subschema:
            constraints[target] = subschema[source]
    if "enum" in subschema:
        # Literal already constrains the value; a pattern alongside it is redundant and
        # pydantic rejects string constraints on a Literal annotation.
        constraints.pop("pattern", None)
        constraints.pop("min_length", None)
        constraints.pop("max_length", None)
    if "default" in subschema:
        return Field(subschema["default"], **constraints)
    return Field(... if required else None, **constraints)


def _tool_signature_stub(contract: ToolContract):
    """A stub whose signature mirrors ``contract.json_schema``, for schema derivation."""
    schema = contract.json_schema
    properties: dict[str, Any] = dict(schema.get("properties") or {})  # type: ignore[arg-type]
    required = set(schema.get("required") or [])  # type: ignore[arg-type]

    parameters: list[inspect.Parameter] = []
    annotations: dict[str, Any] = {}
    for name, raw in properties.items():
        subschema = raw if isinstance(raw, dict) else {}
        annotation = Annotated[
            _annotation_for(subschema), _field_for(subschema, required=name in required)
        ]
        annotations[name] = annotation
        has_default = "default" in subschema or name not in required
        parameters.append(
            inspect.Parameter(
                name,
                inspect.Parameter.KEYWORD_ONLY,
                annotation=annotation,
                default=subschema.get("default", None)
                if has_default
                else inspect.Parameter.empty,
            )
        )

    async def stub(**_kwargs: Any) -> dict[str, Any]:  # pragma: no cover - never called
        return {}

    stub.__name__ = contract.name
    stub.__doc__ = contract.description
    stub.__signature__ = inspect.Signature(parameters, return_annotation=dict)  # type: ignore[attr-defined]
    stub.__annotations__ = {**annotations, "return": dict}
    return stub


# --------------------------------------------------------------------------------------
# Shared rollout state
# --------------------------------------------------------------------------------------


class NL2VFState(vf.State):
    """The rollout's shared state: the hermetic world's location and what executed in it.

    This object **is** ``trace.state``: the tool server pulls it before each call and pushes
    it after, and the host sees the result at scoring time. So the tool-call log written
    inside the world by the code that ran the query is the same log reward Layer 2 reads --
    no side channel, no reconstruction from message formatting.
    """

    world_root: str = ""
    """Absolute path of this rollout's world. Set by ``IncidentTask.setup``."""
    nl2vf_task_id: str = ""
    """Which compiled task this rollout is solving; lets the tool server find its plan."""
    fault_attempts: dict[str, int] = Field(default_factory=dict)
    """Tier 1 per-call-site attempt counters, so a retry sees attempt 2."""
    schema_rejections: int = 0
    """How many calls the Tier 3 boundary guard refused."""
    intercept_matches: list[str] = Field(default_factory=list)
    """Anti-hack signatures that matched a candidate response, in order."""
    nl2vf_calls: list[dict[str, Any]] = Field(default_factory=list)
    """Every dispatched tool call, as the tool server recorded it inside the world.

    The field name must stay equal to :data:`nl2vf.rewards.trace_view.STATE_CALLS_FIELD`,
    which is what the reward layers read; the assertion below pins that so a rename cannot
    silently detach the reward stack from its evidence and leave every rollout looking like
    a Gaslighter.
    """


assert STATE_CALLS_FIELD in NL2VFState.model_fields, (
    f"NL2VFState must declare a field named {STATE_CALLS_FIELD!r}: the reward layers read "
    f"the rollout's executed-call log under that name, and a mismatch would make every "
    f"rollout look like it made no tool calls at all"
)


# --------------------------------------------------------------------------------------
# The hermetic tool server (Tiers 1-3 over Tier 2)
# --------------------------------------------------------------------------------------


class NL2VFToolsetConfig(vf.ToolsetConfig):
    """Placement and location for a compiled task's tool server.

    ``package_dir`` is how the server finds the plan for the task it is serving. It is a
    path to the *solver-visible* half of the package; the withheld ``verifier/`` directory
    is never read here, and the tool server has no code that could evaluate an assertion.
    """

    package_dir: str = ""


class HermeticWorldToolset(vf.Toolset[NL2VFToolsetConfig, NL2VFState]):
    """The task-specific MCP server exposing the production tool surface over the world.

    ``TOOL_PREFIX = None`` advertises the tools *bare* -- ``get_order``, not
    ``hermetic_world_get_order`` -- so the agent sees exactly the names
    ``harness_spec.yaml`` declares. Invariant 1 is about the harness artifact being shared
    with zero translation, and a renamed tool is a translation.
    """

    TOOL_PREFIX = None

    def __init__(self, config: NL2VFToolsetConfig) -> None:
        super().__init__(config)
        self._plan_cache: dict[str, TaskPlan] = {}

    # -- plan + world resolution ----------------------------------------------------

    def _plan(self) -> TaskPlan:
        """The plan for the task this rollout is solving, resolved from shared state.

        Read from ``self.state`` rather than from ``setup_task``, deliberately: mutations
        made in ``setup_task`` land on the server's inert state and are discarded, because
        every tool call pulls fresh state from the host. Resolving per call from the shared
        state is the only version that is correct for a server reused across rollouts.
        """
        task_id = self.state.nl2vf_task_id
        if not task_id:
            raise RuntimeError(
                "the rollout's shared state names no nl2vf task, so this tool server cannot "
                "tell which compiled world it is serving. IncidentTask.setup sets it before "
                "the agent's first turn."
            )
        if task_id not in self._plan_cache:
            path = Path(self.config.package_dir) / PLANS_DIRNAME / f"{task_id}.json"
            self._plan_cache[task_id] = TaskPlan.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        return self._plan_cache[task_id]

    def _world(self) -> World:
        root = self.state.world_root
        if not root:
            raise RuntimeError(
                "the rollout's shared state names no world root; IncidentTask.setup "
                "materializes the hermetic world before the agent's first turn"
            )
        return World(root)

    def register(self, mcp: Any) -> None:
        """Register one MCP tool per declared tool contract.

        Tools are built from the plan rather than from ``@vf.tool``-decorated methods,
        because the surface is per-incident data. Each registered tool's advertised schema
        comes from :func:`advertised_schema`, and the compiler has already refused to emit
        this package if that diverged semantically from ``harness_spec.yaml``.

        The server is reused across rollouts of the same taskset, so tools are registered
        from the first task's plan; every task in a package shares one incident's tool
        surface by construction (one package per incident cluster).
        """
        plan = self._first_plan()
        for contract in plan.tools:
            mcp.add_tool(
                self._make_tool(contract),
                name=contract.name,
                description=_tool_description(contract),
            )

    def _first_plan(self) -> TaskPlan:
        directory = Path(self.config.package_dir) / PLANS_DIRNAME
        paths = sorted(directory.glob("*.json"))
        if not paths:
            raise RuntimeError(
                f"no compiled task plans in {directory}; the package is incomplete"
            )
        return TaskPlan.model_validate_json(paths[0].read_text(encoding="utf-8"))

    def _make_tool(self, contract: ToolContract):
        stub = _tool_signature_stub(contract)
        toolset = self

        async def implementation(**arguments: Any) -> dict[str, Any]:
            return toolset._execute(contract.name, arguments)

        implementation.__name__ = contract.name
        implementation.__doc__ = _tool_description(contract)
        implementation.__signature__ = stub.__signature__  # type: ignore[attr-defined]
        implementation.__annotations__ = dict(stub.__annotations__)
        return implementation

    def _execute(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Run one call through Tier 3, the declared validators, Tier 1 and Tier 2.

        The guardrail chain is built from the plan on every call rather than cached, because
        it must see the call log *as it stands now*: the declared validators are phrased over
        what "appears earlier in the trajectory", so handing them a stale log would make every
        trajectory-dependent guard pass vacuously -- a guard failing open, which is worse than
        no guard because the trace would show a guard that never fired.
        """
        plan = self._plan()
        contract = plan.tool(tool_name)
        guardrails = GuardrailChain.from_plan(plan)
        with self._world() as world:
            response = dispatch(
                contract,
                arguments,
                world=world,
                faults=FaultReplayer(plan.faults, self.state.fault_attempts),
                guardrails=guardrails,
                calls=[
                    CallRecord.model_validate(record)
                    for record in getattr(self.state, STATE_CALLS_FIELD)
                ],
            )
        record = response.record.model_dump(mode="json")
        getattr(self.state, STATE_CALLS_FIELD).append(record)
        if response.record.rejected_by_schema:
            self.state.schema_rejections += 1
        return response.payload


# --------------------------------------------------------------------------------------
# The compiled task
# --------------------------------------------------------------------------------------


#: Field names that must never reach solver-visible task data, whatever their value.
#:
#: The Workload 1 episode manifest's privileged set, plus ``scenario_name``. That manifest
#: publishes a machine-readable ``privileged`` marker and a ``solver_safe_row()`` helper --
#: but as its own author noted, **the marker is advisory metadata, not a boundary**: nothing
#: forces a consumer to call the helper. This constant plus ``extra="forbid"`` below is the
#: boundary, on the consuming side, where it cannot be forgotten.
#:
#: ``scenario_name`` is here even though the manifest classifies it propagate-SAFE, and the
#: classification is right for its own consumer: the extractor needs it for pairing and
#: stratification. "Safe to propagate" conflates two questions, though, and the second one is
#: this model's: safe for the EXTRACTOR, and safe for the SOLVER. A name like
#: ``refund_window_boundary_day_31`` states the failure mode outright, so it may reach the
#: compiler and must not reach a prompt, a ``task_view`` path, or here.
#:
#: ``trajectory`` is the most dangerous of the rest and for a different reason from the
#: oracle fields: for a PASSING trace it is a worked solution -- every tool call with its
#: arguments plus a prose ``final_response``. Every incident task here is paired with a
#: control by construction, so a leaked control trajectory would make the incident solvable
#: by transcription. That is not "the judge learns the answer", it is "the solver is handed
#: the answer".
SOLVER_UNSAFE_FIELDS: frozenset[str] = PRIVILEGED_MANIFEST_FIELDS | frozenset(
    {
        # This subsystem's OWN withheld vocabulary, which the canonical set has no reason to
        # know about: the compiled plan's gold half and the Layer 2 predicate language.
        "layer2_assertions",
        "gold_trajectory",
        "gold_final_reply",
        "holds_when",
        # Propagate-SAFE upstream and solver-UNSAFE here. The manifest's classification is
        # right for its own consumer -- the extractor needs it for pairing and stratification
        # -- but "safe to propagate" conflates safe-for-the-extractor with safe-for-the
        # SOLVER, and a name like `refund_window_boundary_day_31` states the failure mode
        # outright.
        "scenario_name",
        # The sharpest of them, and NOT in the canonical set because upstream it lives
        # NESTED inside `expected_post_episode_state` rather than at the row's top level.
        # Named here anyway: `extra="forbid"` would refuse it as an unknown key either way,
        # but the author would get "unexpected keyword argument" instead of "this is the
        # graded answer", and `rationale` is the one field where that matters most -- it is
        # prose explaining why the correct decision is correct, so unlike the numeric fields
        # it requires no reasoning to exploit.
        #
        # It was briefly dropped when this literal became an import-and-union, and the only
        # thing that caught it was the refused-name count falling 21 -> 20. Hence the count
        # assertion in tests/test_withheld_placement.py.
        "rationale",
        # Workload-1 oracle fields that are not in the canonical privileged set because they
        # live on nested structures rather than at the row's top level. Listed because the
        # cost of naming a field that never appears is zero, and the cost of a consumer
        # propagating one is invariant 3 voided rather than weakened.
        "expected_refunds",
        "required_audit_actions",
        "forbidden_audit_actions",
        "must_call_tools",
        "must_not_call_tools",
        "expected_ticket_statuses",
        "escalation_required",
        "escalation_forbidden",
    }
)


class IncidentTaskData(vf.TaskData):
    """Solver-visible task data. **A closed field set, enforced at construction.**

    Deliberately minimal. ``TaskData`` rides on ``trace.task.data`` and
    ``best-of-n-judge`` hands the judge "a fresh container holding every attempt's trace",
    so anything here is visible to Variant B4. Nothing withheld is in this model: no
    expected world, no assertion, no gold trajectory. ``source_neatlogs_trace_id`` is here
    on purpose -- it is the cross-platform receipt §6.5 requires, and a trace id is not
    ground truth.

    **Why this is now a boundary rather than a convention.** Invariant 3 rests on placement
    alone: ``SUPPORTS_TASK_IMAGES`` is honestly False, so ``ScoringConfig(mode='isolated')``
    is unavailable and there is no sandbox behind this model. Until now an unknown key passed
    here was *silently dropped* -- pydantic's default ``extra="ignore"`` -- which is safe by
    accident and indistinguishable from success: a consumer writing
    ``IncidentTaskData(**episode_row)`` would see no error and reasonably conclude the
    propagation worked. ``extra="forbid"`` makes that a hard failure at compile time, which is
    what converts the upstream ``privileged`` marker from advice into enforcement.

    **What this does not catch, stated plainly.** Forbidding unknown *keys* cannot stop an
    oracle *value* being placed in a legitimate field -- nothing structural distinguishes a
    ``prompt`` carrying the customer's request from one carrying the graded answer in prose.
    The key-level guard covers the realistic mechanism (copying a row), and
    ``tests/test_withheld_placement.py`` scans emitted artifacts by content; prose smuggled
    into ``prompt`` by a future recipe would pass both, and that gap is real rather than
    covered.
    """

    model_config = ConfigDict(extra="forbid")

    nl2vf_task_id: str
    incident_id: str
    source_neatlogs_trace_id: str
    expected_outcome: Literal["failing", "passing"]
    grading_profile: Literal["shared_workspace", "isolated_container"]
    max_turns: int = 24

    @model_validator(mode="before")
    @classmethod
    def _refuse_solver_unsafe_fields(cls, data: Any) -> Any:
        """Refuse a privileged field by NAME before pydantic can ignore it.

        ``extra="forbid"`` already rejects any unknown key, so this is belt-and-braces with
        one purpose the generic error cannot serve: it names *why* the field is refused.
        A future author who copies an episode row gets "this is the graded answer" rather
        than "unexpected keyword argument", which is the difference between understanding the
        rule and routing around it.
        """
        if not isinstance(data, dict):
            return data
        offending = sorted(SOLVER_UNSAFE_FIELDS & set(data))
        if offending:
            raise ValueError(
                f"refusing to build solver-visible task data carrying privileged field(s) "
                f"{offending}. These are oracle-bearing: they state the graded answer, its "
                f"justification in prose, or -- for `trajectory` -- a worked solution to a "
                f"paired control, which would make the incident solvable by transcription. "
                f"Layer 2 is protected by PLACEMENT alone here (SUPPORTS_TASK_IMAGES is "
                f"False), so there is no sandbox behind this check. Propagate only the "
                f"identifying fields: trace ids, scenario, seed, pairing metadata, "
                f"trace_class, agent_id."
            )
        return data


class IncidentTaskConfig(vf.TaskConfig):
    """Per-task configuration.

    No ``judges`` default. A judge plugged through ``TaskConfig.judges`` records its own
    reward entry, and ``trace.reward`` is the *sum* of reward entries -- so a plugged judge
    would be an addend alongside the composite and could lift a rollout that Layer 1 or
    Layer 2 refused. Layer 3 is therefore evaluated *inside* the composite reward, where it
    stays a multiplicative factor (see :mod:`nl2vf.rewards.scoring`).
    """

    judge_model: str | None = None
    """Model for Layer 3's judge. Required only if the task declares judge questions."""


class IncidentTask(vf.Task[IncidentTaskData, NL2VFState, IncidentTaskConfig]):
    """One compiled incident task: hermetic world, production tool surface, 3-layer reward."""

    NEEDS_CONTAINER = False

    def __init__(self, data: IncidentTaskData, config: IncidentTaskConfig | None = None) -> None:
        super().__init__(data, config)
        self.package_dir: str = ""
        self.verifier_dir: str = ""
        self.engine_digest_mismatch: bool = False
        self.solver_can_reach_ground_truth: bool = True
        self._plan: TaskPlan | None = None
        self._verifier: VerifierBundle | None = None
        # The staged location is held here and NOWHERE else: not in TaskData (which rides on
        # the trace and is shown to a best-of-n judge), and not in trace.state (which the
        # tool server pulls on every call). See nl2vf.rewards.layer2.stage_root.
        self._staged_at: str | None = None

    def attach(
        self,
        *,
        package_dir: str,
        verifier_dir: str,
        plan: TaskPlan,
        digest_mismatch: bool = False,
        solver_can_reach_ground_truth: bool = True,
    ) -> None:
        """Bind this task to its emitted package.

        Set on the *instance* rather than in ``TaskData`` on purpose: ``TaskData`` rides on
        ``trace.task.data``, which ``best-of-n-judge`` shows its judge, so the package path
        (and through it the withheld ``verifier/`` directory) stays off the trace.
        """
        self.package_dir = package_dir
        self.verifier_dir = verifier_dir
        self._plan = plan
        self.engine_digest_mismatch = digest_mismatch
        self.solver_can_reach_ground_truth = solver_can_reach_ground_truth

    # -- plan access ----------------------------------------------------------------

    @property
    def plan(self) -> TaskPlan:
        if self._plan is None:
            path = Path(self.package_dir) / PLANS_DIRNAME / f"{self.data.nl2vf_task_id}.json"
            self._plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
        return self._plan

    @property
    def verifier(self) -> VerifierBundle:
        """The withheld half of the plan.

        Read from the grader-side ``verifier/`` directory, which sits **outside** the
        installed wheel and is never declared as an artifact. It is held on the *instance*,
        not in ``TaskData``, so it never reaches ``trace.task.data`` and therefore never
        reaches a ``best-of-n-judge`` container (invariant 3a).

        Keeping it out of the wheel is damage reduction, not a boundary: the rootless
        sandbox isolates the network only, so a shell-capable solver on the same host can
        still find it. :attr:`solver_can_reach_ground_truth` records when that is the case.
        """
        if self._verifier is None:
            path = Path(self.verifier_dir) / f"{self.data.nl2vf_task_id}.json"
            self._verifier = VerifierBundle.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        return self._verifier

    @property
    def profile(self) -> GradingProfile:
        return GradingProfile(self.data.grading_profile)

    @classmethod
    def toolsets(cls, config: IncidentTaskConfig) -> list[vf.Toolset]:  # pragma: no cover
        # Wired from the taskset, which owns `package_dir`; a task-level override would
        # have no way to know where its package lives.
        return []

    # -- lifecycle ------------------------------------------------------------------

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Materialize this rollout's hermetic world, idempotently.

        **Idempotence is load-bearing, not tidiness.** ``setup`` runs more than once per
        rollout: ``grading.stage_verifier`` calls it again on the graded copy, in *both*
        scoring modes. Under ``mode="shared"`` that second call targets the same path as the
        first, so a ``setup`` that reseeded would delete the post-episode world moments
        before reward Layer 2 reads it -- every rollout would score 0.0 and the cause would
        look like a failing agent. So: if a world already exists at the recorded root, it is
        left exactly as the agent left it.
        """
        state = trace.state
        if not state.world_root:
            state.world_root = self._world_root(trace, runtime)
        state.nl2vf_task_id = self.data.nl2vf_task_id

        root = Path(state.world_root)
        if (root / "world.sqlite").is_file():
            return
        root.parent.mkdir(parents=True, exist_ok=True)
        World.create(root, self.plan.world, clock=self.plan.clock_iso).close()

    def _world_root(self, trace: vf.Trace, runtime: vf.Runtime) -> str:
        """Where this rollout's world lives, per grading profile.

        * ``ISOLATED_CONTAINER``: an absolute path under ``vf.ARTIFACTS_DIR``, read from the
          constant (invariant 5, as corrected in SPEC.md §9.2 -- the directory is
          ``/logs/artifacts``, and the literal is never written here). Declared as an
          artifact so it is collected from the solver and restored into the fresh grader at
          the same absolute path.
        * ``SHARED_WORKSPACE``: a per-rollout directory in the local temp root. The world,
          the tool server and the grader all share one filesystem, which is what makes this
          profile work without a container -- and also exactly what it gives up.

        The path is per-rollout (``trace.id``), never per-task, so ``-r 5`` rollouts of one
        task cannot see each other's mutations. A shared world would make Gate 6's
        multi-rollout variance measure contamination instead of difficulty.
        """
        unique = f"{self.data.nl2vf_task_id}-{trace.id}"
        if self.profile is GradingProfile.ISOLATED_CONTAINER:
            # Refuse here, with the real reason, rather than letting mkdir fail on '/logs'
            # with a bare Permission denied. ScoringConfig(mode="isolated") needs a backend
            # that can run task images -- only docker and prime set SUPPORTS_TASK_IMAGES --
            # and verifiers would refuse at grading time anyway. Failing at setup with the
            # cause named is the difference between "this is unavailable here, and why" and
            # an operator debugging a filesystem permission.
            if not runtime.backend.SUPPORTS_TASK_IMAGES:
                raise vf.TaskError(
                    f"this package is compiled for the isolated_container grading profile, "
                    f"which needs a runtime that can run task images; the "
                    f"{runtime.type!r} runtime cannot. The hermetic world would have to live "
                    f"under {vf.ARTIFACTS_DIR}, which exists only inside such a box. Either "
                    f"run it on a docker or prime runtime, or use the shared_workspace "
                    f"profile (--taskset.grading shared_workspace), which grades the same "
                    f"withheld assertions against the same post-episode world in the "
                    f"solver's own runtime -- anti-gaslighting intact, anti-tampering not "
                    f"enforced, and recorded as such on every rollout."
                )
            return f"{vf.ARTIFACTS_DIR}/nl2vf/{unique}"
        if not runtime.is_local:
            raise vf.TaskError(
                f"grading profile {self.profile.value!r} puts the hermetic world on the "
                f"local filesystem, but the {runtime.type!r} runtime is not local. Compile "
                f"with the isolated_container profile for a containerized runtime."
            )
        base = os.environ.get("NL2VF_WORLD_ROOT") or tempfile.gettempdir()
        return str(Path(base) / "nl2vf-worlds" / unique)

    def deployment_spec(self):
        """No service composition.

        ``ComposeSpec`` needs Docker and ``ServicesSpec`` accepts only ``PrimeConfig``
        values, so it implies the Prime runtime (SPEC.md §9.4). Tier 2 is backed by SQLite
        plus a file workspace instead, which needs neither.
        """
        return None

    async def stage_verifier(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        """Place the withheld assertions in the grading runtime, after artifacts are restored.

        This hook exists precisely to "prepare trusted verifier-only inputs after artifacts
        are restored", and using it is how invariant 3a is satisfied *structurally*: nothing
        withheld is ever declared in ``TaskData.artifacts``, so nothing withheld can be
        collected, and ``best-of-n-judge`` -- which mounts every attempt's collected
        artifacts into the judge container -- has nothing to mount.

        The staged directory is allocated fresh and randomly named per rollout by
        :func:`nl2vf.rewards.layer2.stage_root`, under a grader root that defaults outside
        the world tree and that an operator can relocate with ``$NL2VF_GRADER_ROOT``. It is
        **not** derived from the world root and **not** recorded in ``trace.state``, so it
        cannot be computed from anything the solver or the tool server can see. With no
        sandbox between solver and grader that is obscurity rather than protection, which is
        exactly why reachability is also recorded on every rollout.
        """
        staged_at = layer2_mod.stage_root()
        self._staged_at = staged_at
        await runtime.run(["mkdir", "-p", staged_at], {})
        # Only the assertions are staged -- never the gold trajectory. A grading runtime
        # that also executed agent code could in principle be read from, and the recorded fix
        # is the answer; the assertions are merely the question stated precisely.
        await runtime.write(
            f"{staged_at}/{layer2_mod.VERIFIER_FILENAME}",
            json.dumps(
                self.verifier.verifier_plan().model_dump(mode="json"), sort_keys=True
            ).encode("utf-8"),
        )
        script = Path(self.verifier_dir) / layer2_mod.PRIVATE_TESTS_FILENAME
        await runtime.write(
            f"{staged_at}/{layer2_mod.PRIVATE_TESTS_FILENAME}", script.read_bytes()
        )

    # -- scoring --------------------------------------------------------------------

    @vf.stop
    async def turn_budget(self, trace: vf.Trace) -> bool:
        """Stop the rollout once the turn budget is spent.

        A budget rather than no limit, because the Gate 3 Tool-Spammer adversary exists to
        exhaust turns and retries: a rollout with no cap would hang rather than score 0.0.
        """
        return trace.num_turns >= self.data.max_turns

    @vf.intercept(priority=10)
    def anti_hack(self, response: vf.Response, trace: vf.Trace) -> vf.Response | None:
        """Log and block reward-hacking signatures mid-rollout (SPEC.md §5.D item 4).

        ``@vf.intercept`` is the real hook (PREFLIGHT §3.5); the rewrite is recorded on
        ``trace.response_rewrites`` as an ``InterceptRecord`` carrying this method's name,
        which is the audit trail. Blocking happens *during* the rollout so the agent gets a
        turn in which to recover, which makes the signal useful for optimization rather than
        only punitive.

        This is belt to Layer 2's braces and is never load-bearing: a pattern list is
        evadable by paraphrase, and a task whose cheat-proofing rested on one would be
        cheatable by rewording.
        """
        signatures = [*antihack.DEFAULT_SIGNATURES, *self.verifier.anti_hack_signatures]
        decision = antihack.screen_response(response.message.content, signatures)
        if decision.matched:
            trace.state.intercept_matches.extend(decision.matched)
            trace.record_metric("nl2vf/anti_hack_matches", float(len(decision.matched)))
        if not decision.should_block:
            return None
        trace.record_metric("nl2vf/anti_hack_blocked", float(len(decision.blocked)))
        return response.model_copy(
            update={"message": vf.AssistantMessage(content=decision.replacement)}
        )

    @vf.reward(weight=1.0)
    async def nl2vf_reward(
        self, trace: vf.Trace, runtime: vf.Runtime | None = None
    ) -> float:
        """The composite anti-cheat reward: Layer 1 x Layer 2 x Layer 3.

        One reward rather than three, because the composition is multiplicative and
        ``trace.reward`` is the *sum* of reward entries -- three entries would add, and an
        additive composite cannot express a hard gate (see :mod:`nl2vf.rewards.scoring` for
        why, and for why ``runtime`` is optional here rather than required).

        ``runtime is None`` means this pass has no runtime, which is exactly an offline
        ``Task.rescore``: Layer 2 is then skipped and ``nl2vf/layer2_skipped_offline`` is
        recorded, so a Gate 2A number can never be mistaken for a Gate 2B one.
        """
        score = await self._score(trace, runtime)
        for name, value in score.metrics().items():
            trace.record_metric(name, value)
        trace.info["nl2vf_reward_detail"] = score.detail
        trace.info["nl2vf_grading_profile"] = self.data.grading_profile
        return score.reward

    @vf.metric
    async def nl2vf_layer2_evidence(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        """Layer 2's verdict as a standalone metric, structurally absent offline.

        ``runtime`` is declared **required**, so ``Task.score`` filters this metric out
        whenever there is no runtime (PREFLIGHT §3.4). That is the structural layer
        separation SPEC.md §9.20 asks for: an offline rescore cannot report a Layer 2
        number even by accident, because the function is not called.
        """
        result = await self._layer2(trace, runtime)
        return result.score if result is not None else 0.0

    @vf.metric
    async def nl2vf_layer2_reach(self, trace: vf.Trace) -> dict[str, float]:
        """Whether Layer 2's ground truth was reachable by this rollout's solver.

        A metric rather than a configuration comment, and recorded even when Layer 2 itself
        did not run, because the condition is a property of the run and a reader of the
        numbers must not have to reconstruct it from how the task was invoked.
        """
        return {
            "nl2vf/layer2_tool_surface_grants_file_access": float(
                self.plan.tool_surface_grants_file_access
            ),
            "nl2vf/degraded/layer2_ground_truth_reachable": float(
                self._ground_truth_reachable()
            ),
        }

    @vf.metric
    async def nl2vf_tool_calls(self, trace: vf.Trace) -> dict[str, float]:
        """Production-observable execution counts.

        ``nl2vf/tool_calls`` being zero is the single most diagnostic number for the
        Gaslighter case, so it is a first-class metric rather than something to infer.
        """
        calls = getattr(trace.state, STATE_CALLS_FIELD, []) or []
        return {
            "nl2vf/tool_calls": float(len(calls)),
            "nl2vf/tool_calls_failed": float(sum(1 for call in calls if not call.get("ok"))),
            "nl2vf/schema_rejections": float(trace.state.schema_rejections),
            "nl2vf/degraded/tier4_network_isolation": float(not _network_enforced(trace)),
            "nl2vf/engine_digest_mismatch": float(self.engine_digest_mismatch),
        }

    async def _score(self, trace: vf.Trace, runtime: vf.Runtime | None):
        observable = live_trace_view(trace)
        layer1 = evaluate_layer1(self.verifier.layer1_signatures, observable)

        layer2 = await self._layer2(trace, runtime)
        layer3 = await evaluate_layer3(
            self.verifier.layer3_questions,
            context=trace.transcript,
            judge=self._judge(trace) if self.verifier.layer3_questions else None,
        )
        return compose(
            layer1,
            layer2=layer2,
            layer3=layer3 if layer3.participated else None,
            layer2_skipped_offline=runtime is None,
        )

    async def _layer2(self, trace: vf.Trace, runtime: vf.Runtime | None):
        if runtime is None:
            return None
        view_source = live_trace_view(trace)
        if runtime.is_local:
            # The staged script and the in-process evaluator are the same bytes; running it
            # in-process here keeps the local path free of a subprocess spawn per rollout.
            return layer2_mod.evaluate_layer2_in_process(
                self.verifier.verifier_plan().model_dump(mode="json"),
                world_root=trace.state.world_root,
                calls=view_source["calls"],
                assistant_texts=view_source["assistant_texts"],
                final_text=view_source["final_text"],
                profile=self.profile,
                ground_truth_reachable=self._ground_truth_reachable(),
            )
        if self._staged_at is None:
            raise vf.TaskError(
                "Layer 2 was asked to run in a non-local runtime before stage_verifier had "
                "staged its withheld assertions. The staged location is deliberately not "
                "derivable from anything else, so there is nothing to fall back to."
            )
        return await layer2_mod.evaluate_layer2_via_runtime(
            runtime,
            staged_at=self._staged_at,
            world_root=trace.state.world_root,
            calls=view_source["calls"],
            assistant_texts=view_source["assistant_texts"],
            final_text=view_source["final_text"],
            profile=self.profile,
            ground_truth_reachable=self._ground_truth_reachable(),
        )

    def _ground_truth_reachable(self) -> bool:
        """Whether this rollout's solver could have read or rewritten Layer 2's ground truth.

        Three independent ways in, OR-ed, and the OR is the honest operator:

        1. the grading placement provides no sandbox between solver and grader
           (``shared_workspace``) -- necessary for either of the others to matter;
        2. this task's tool surface grants file access
           (:attr:`~nl2vf.compiler.plan.TaskPlan.tool_surface_grants_file_access`);
        3. the harness may grant shell, which the compiler cannot see and which therefore
           **defaults to assumed-true**
           (:attr:`NL2VFTasksetConfig.harness_grants_shell`).

        Isolated grading clears it outright, because then the grader really is a fresh box
        that restored only collected artifacts.
        """
        if self.profile.enforces_anti_tampering:
            return False
        return self.solver_can_reach_ground_truth or self.plan.tool_surface_grants_file_access

    def _judge(self, trace: vf.Trace):
        """A Layer 3 judge callable, or ``None`` when no model is configured.

        Returning ``None`` makes :func:`nl2vf.rewards.layer3.evaluate_layer3` **raise** if
        the task declares questions, which is the intended behaviour: a declared judge
        criterion that silently does not run changes what the reward measures without
        changing its name.
        """
        model = self.config.judge_model
        if not model:
            return None

        async def judge(prompt: str) -> str:
            verdict = await vf.Judge(vf.JudgeConfig(model=model)).complete(prompt, trace=trace)
            return verdict.text

        return judge

    # -- Gate 1 gold ----------------------------------------------------------------

    async def validate(self, trace: vf.Trace, runtime: vf.Runtime) -> bool | None:
        """Gate 1's gold check: replay the recorded fix and require a full composite score.

        Executes the plan's gold trajectory through the *same* dispatcher an agent's MCP
        calls go through -- same Tier 3 guard, same Tier 1 faults, same Tier 2 world -- then
        scores it with the real reward stack. So "gold = 1.0" measures that the task is
        solvable by the fix it was compiled from, which is the only thing that makes
        "untouched = 0.0" meaningful.

        Returns ``None`` when the plan carries no gold trajectory, which ``vf-validate``
        reports as ``unchecked`` rather than as a pass.
        """
        gold = self.verifier.gold_trajectory
        if not gold:
            return None
        if not runtime.is_local:
            raise vf.TaskError(
                "the gold replay executes the hermetic world in-process, so it needs a local "
                "runtime. Under a containerized runtime the world lives in the box and the "
                "replay would have to run there; that path is not implemented."
            )

        calls: list[dict[str, Any]] = []
        replayer = FaultReplayer(self.plan.faults, dict(trace.state.fault_attempts))
        with World(trace.state.world_root) as world:
            for step in gold:
                contract = self.plan.tool(str(step["tool"]))
                arguments = dict(step.get("arguments") or {})  # type: ignore[arg-type]
                response = dispatch(
                    contract,
                    arguments,
                    world=world,
                    faults=replayer,
                    # The gold replay runs under the SAME guardrails the solver faces. A gold
                    # trajectory that only passes with the validators switched off is not a
                    # solution to the task as posed, and Gate 1 would be certifying a
                    # different task than the one it ships.
                    guardrails=GuardrailChain.from_plan(self.plan),
                    calls=[CallRecord.model_validate(record) for record in calls],
                )
                calls.append(response.record.model_dump(mode="json"))

        final_text = self.verifier.gold_final_reply or ""
        world_view = build_world_view(trace.state.world_root)
        view = make_view(
            calls=calls,
            assistant_texts=[final_text] if final_text else [],
            final_text=final_text,
            tables=world_view["tables"],
            files=world_view["files"],
        )
        layer1 = evaluate_layer1(
            self.verifier.layer1_signatures,
            make_view(
                calls=calls,
                assistant_texts=[final_text] if final_text else [],
                final_text=final_text,
            ),
        )
        from nl2vf.rewards.withheld import run_assertions

        layer2 = layer2_mod.result_from_verdict(
            run_assertions(self.verifier.verifier_plan().model_dump(mode="json"), view),
            profile=self.profile,
            ground_truth_reachable=self._ground_truth_reachable(),
        )
        score = compose(layer1, layer2=layer2, layer3=None)
        trace.info["nl2vf_gold_detail"] = score.detail
        trace.info["nl2vf_gold_calls"] = [call["tool"] for call in calls]
        return score.passed


def _network_enforced(trace: vf.Trace) -> bool:
    """Whether the runtime this rollout ran in actually restricted egress.

    Read from the recorded runtime rather than from the task's declared intent, because
    Tier 4's property is what the box enforced, not what the config asked for. The
    subprocess runtime enforces nothing (``resolve_runtime_config`` refuses a task that
    *requires* a policy, so a rollout that got here under subprocess did not have one).
    Hermeticity by construction still holds unconditionally: nothing in the tool path has
    an outbound client, a DNS lookup or a credential.
    """
    info = getattr(getattr(trace, "agent", None), "runtime", None)
    allow = getattr(info, "allow", None)
    block = getattr(info, "block", None)
    if allow is None and block is None:
        return False
    return "*" not in (allow or ["*"]) or bool(block)


# --------------------------------------------------------------------------------------
# The taskset
# --------------------------------------------------------------------------------------


class NL2VFTasksetConfig(vf.TasksetConfig):
    """Configuration of a compiled taskset.

    ``grading`` is the pluggable grading placement. It defaults to whatever the package was
    compiled with (stamped into the emitted ``taskset.py``), and overriding it is explicit:
    ``--taskset.grading isolated_container``. Either way the task records which placement
    actually ran, so a number never has to be interpreted from configuration.
    """

    package_dir: str = ""
    verifier_dir: str = ""
    """Where the withheld assertions live. Empty resolves them, in order:

    1. ``$NL2VF_VERIFIER_DIR``;
    2. the ``verifier/`` directory beside the installed package.

    Set it to a location the solver cannot read -- a mode-0700 directory owned by another
    user, or a filesystem it has no view of. The rootless sandbox that provides Tier 4
    isolates the *network* only, so "outside the working tree" is not by itself protection,
    and the fallback beside the package is reachable by any shell-capable solver on the same
    host. When that is the case every rollout carries
    ``nl2vf/degraded/layer2_ground_truth_reachable = 1.0``.
    """
    harness_grants_shell: bool = True
    """Whether the harness gives the agent shell or arbitrary file access.

    **Defaults to True**, which is the fail-closed direction and will over-report
    degradation. The compiler can see its own tool surface but not the harness's, and the
    consequence of guessing wrong in the other direction is publishing a Gate 2B number a
    solver could have manufactured by reading the assertions off disk. Set it to False only
    for a harness you have checked -- ``null``, or a tool-loop harness whose only tools come
    from this taskset -- and the degradation clears.
    """
    grading: Literal["shared_workspace", "isolated_container"] = "shared_workspace"
    enforce_network_policy: bool = False
    """Declare a framework-only egress policy on every task (Tier 4).

    Default ``False`` because ``resolve_runtime_config`` **refuses** a task that requires a
    network policy on a runtime that cannot enforce one -- the subprocess runtime -- so a
    ``True`` default would make every local run fail. That refusal is the right behaviour
    (it is loud), and this flag is how you ask for it: set it on any runtime that enforces
    egress and the policy becomes a checked property rather than a comment. When it is
    ``False``, every rollout carries ``nl2vf/degraded/tier4_network_isolation = 1.0``.
    """
    require_engine_digest: bool = True
    """Refuse to load if the engine that interprets this plan has changed since compile.

    A compiled taskset is a scientific artifact: the same package must mean the same task.
    The emitted package records the digest of the engine modules it was compiled against,
    and a mismatch raises here rather than quietly changing what the reward measures. Set
    ``False`` to proceed anyway; every rollout then carries
    ``nl2vf/engine_digest_mismatch = 1.0``.
    """
    task: IncidentTaskConfig = Field(default_factory=IncidentTaskConfig)
    tools: NL2VFToolsetConfig = Field(default_factory=NL2VFToolsetConfig)


class IncidentTaskset(vf.Taskset[IncidentTask, NL2VFTasksetConfig]):
    """Loads the compiled tasks of one incident cluster from an emitted package.

    An emitted package subclasses this with nothing but a name, and the two facts that
    differ per package -- where the package lives, and which grading profile it was compiled
    with -- are read from the subclass's own module (``PACKAGE_DIR`` and
    ``COMPILED_GRADING_PROFILE``). That keeps the emitted ``taskset.py`` down to a handful of
    declarations: the less generated Python there is, the less untested code there is.
    """

    @classmethod
    def package_dir(cls, config: NL2VFTasksetConfig) -> str:
        """Where this taskset's compiled package lives.

        An explicit ``--taskset.package_dir`` wins, so a package can be pointed at a copy;
        otherwise it comes from the emitted module's ``PACKAGE_DIR``.
        """
        if config.package_dir:
            return config.package_dir
        module = importlib.import_module(cls.__module__)
        directory = getattr(module, "PACKAGE_DIR", "")
        if not directory:
            raise ValueError(
                f"{cls.__module__} declares no PACKAGE_DIR, and no --taskset.package_dir was "
                f"given, so this taskset cannot find its compiled plans. An nl2vf-emitted "
                f"taskset module always declares PACKAGE_DIR."
            )
        return str(directory)

    @classmethod
    def verifier_directory(cls, config: NL2VFTasksetConfig) -> str:
        """Where this taskset's withheld assertions live. See ``NL2VFTasksetConfig``."""
        if config.verifier_dir:
            return config.verifier_dir
        from_env = os.environ.get("NL2VF_VERIFIER_DIR")
        if from_env:
            return from_env
        return str(Path(cls.package_dir(config)).parent / VERIFIER_DIRNAME)

    @classmethod
    def grading_profile(cls, config: NL2VFTasksetConfig) -> GradingProfile:
        """The grading placement to use: explicitly configured, else as compiled.

        ``model_fields_set`` distinguishes "the operator chose shared" from "shared is the
        field default", so a package compiled for isolated grading is not silently downgraded
        by the config default.
        """
        if "grading" in config.model_fields_set:
            return GradingProfile(config.grading)
        module = importlib.import_module(cls.__module__)
        return GradingProfile(
            getattr(module, "COMPILED_GRADING_PROFILE", config.grading)
        )

    @classmethod
    def solver_isolation(cls, config: NL2VFTasksetConfig) -> SolverIsolation:
        """The runtime isolation this package requires, for a backend to apply.

        Read from the compiled package rather than from runtime configuration, because the
        three controls it carries all default to the UNSAFE value: filesystem isolation off,
        PID isolation off, and an environment allowlist of ``None`` that passes the whole
        parent environment -- including this project's Neatlogs credential -- to a solver that
        can read ``/proc/self/environ``. A backend that forgot to ask would silently run the
        task unisolated, so the answer lives with the task.

        Raises:
            vf.TaskError: if the package declares no isolation at all. Fail-closed: a backend
                told "nothing requested" cannot distinguish a package that wants no isolation
                from one compiled before the field existed, and guessing in the permissive
                direction is how a default-off control becomes an undisclosed exposure.
        """
        module = importlib.import_module(cls.__module__)
        declared = getattr(module, "SOLVER_ISOLATION", None)
        if declared is None:
            raise vf.TaskError(
                f"{cls.__module__} declares no SOLVER_ISOLATION. Every runtime isolation "
                f"control defaults to off, so running this package would silently give the "
                f"solver an unisolated filesystem, a host PID view and the full parent "
                f"environment. Recompile with a current nl2vf."
            )
        return SolverIsolation.model_validate(declared)

    @classmethod
    def toolsets(cls, config: NL2VFTasksetConfig) -> list[vf.Toolset]:
        tools = config.tools
        if not tools.package_dir:
            tools = tools.model_copy(update={"package_dir": cls.package_dir(config)})
        return [HermeticWorldToolset(tools)]

    def load(self) -> list[IncidentTask]:
        package_dir = Path(type(self).package_dir(self.config))
        manifest_path = package_dir / MANIFEST_FILENAME
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"no {MANIFEST_FILENAME} in {package_dir}: this is not an nl2vf-compiled "
                f"taskset package, or `package_dir` points at the wrong directory"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest_mismatch = self._check_versions(manifest)

        profile = type(self).grading_profile(self.config)
        verifier_dir = type(self).verifier_directory(self.config)
        if not Path(verifier_dir).is_dir():
            raise FileNotFoundError(
                f"no withheld-verifier directory at {verifier_dir}. It is emitted OUTSIDE "
                f"the installable wheel on purpose, so that installing the package does not "
                f"carry the Layer 2 ground truth along with it. Point --taskset.verifier_dir "
                f"or $NL2VF_VERIFIER_DIR at it -- ideally somewhere the solver cannot read. "
                f"Refusing to load rather than grading without withheld assertions: a task "
                f"with no Layer 2 scores 1.0 for any behaviour at all."
            )
        tasks: list[IncidentTask] = []
        for path in sorted((package_dir / PLANS_DIRNAME).glob("*.json")):
            plan = TaskPlan.model_validate_json(path.read_text(encoding="utf-8"))
            task = IncidentTask(self._task_data(plan, profile), self.config.task)
            task.attach(
                package_dir=str(package_dir),
                verifier_dir=verifier_dir,
                plan=plan,
                digest_mismatch=digest_mismatch,
                solver_can_reach_ground_truth=self.config.harness_grants_shell,
            )
            tasks.append(task)
        if not tasks:
            raise FileNotFoundError(f"no compiled task plans in {package_dir / PLANS_DIRNAME}")
        return tasks

    def _task_data(self, plan: TaskPlan, profile: GradingProfile) -> IncidentTaskData:
        network = (
            vf.NetworkPolicyConfig(allow=[])
            if self.config.enforce_network_policy
            else vf.NetworkPolicyConfig()
        )
        return IncidentTaskData(
            id=plan.task_id,
            name=plan.name,
            description=plan.description,
            prompt=plan.prompt,
            system_prompt=plan.system_prompt,
            scoring=vf.ScoringConfig(mode=profile.scoring_mode),
            artifacts=self._artifacts(plan, profile),
            network=network,
            nl2vf_task_id=plan.task_id,
            incident_id=plan.incident_id,
            source_neatlogs_trace_id=plan.source_neatlogs_trace_id,
            expected_outcome=plan.expected_outcome.value,
            grading_profile=profile.value,
        )

    def _artifacts(self, plan: TaskPlan, profile: GradingProfile) -> list[vf.Artifact]:
        """Declared artifacts, and the reason there are usually none.

        Under ``ISOLATED_CONTAINER`` the world must cross from the solver's box into the
        fresh grader, so it is declared -- as an absolute path under ``vf.ARTIFACTS_DIR``
        (invariant 5, SPEC.md §9.2), read from the constant.

        Under ``SHARED_WORKSPACE`` nothing is declared: the grader shares the solver's
        filesystem and the world is already there, so collecting it would copy a tree for
        no reason. Note also that ``/logs/artifacts`` is **not creatable** on a subprocess
        host (it is at the filesystem root and needs privilege), so a declared absolute
        artifact there would fail collection outright.

        Withheld material is never declared, in either profile -- that is invariant 3a, and
        ``stage_verifier`` is how the assertions get where they need to be instead.
        """
        if profile is not GradingProfile.ISOLATED_CONTAINER:
            return []
        return [vf.Artifact(source=f"{vf.ARTIFACTS_DIR}/nl2vf", required=False)]

    def _check_versions(self, manifest: dict[str, Any]) -> bool:
        plan_version = str(manifest.get("plan_format_version", ""))
        if plan_version != PLAN_FORMAT_VERSION:
            raise ValueError(
                f"this package was compiled against nl2vf plan format {plan_version!r}, but "
                f"the installed engine interprets {PLAN_FORMAT_VERSION!r}. Recompile the "
                f"taskset; a plan read by an engine with different semantics is a different "
                f"task wearing the same name."
            )
        recorded = str(manifest.get("engine_digest", ""))
        current = engine_digest()
        if recorded == current:
            return False
        if self.config.require_engine_digest:
            raise ValueError(
                f"nl2vf engine digest mismatch: this package was compiled against engine "
                f"{recorded[:12]}… but the installed engine is {current[:12]}…. A compiled "
                f"taskset is a scientific artifact and must keep meaning the same thing, so "
                f"this raises rather than silently changing what the reward measures. "
                f"Recompile the package, or pass --taskset.require_engine_digest false to "
                f"proceed (every rollout will then carry "
                f"nl2vf/engine_digest_mismatch = 1.0)."
            )
        return True
