"""Episode runner: build a world, run the agent against it, verify, record.

One episode is the project's unit of primary data. Running it does six things in order:

1. **Build the world** deterministically from the scenario and the seed.
2. **Derive ground truth** from that world *before* the agent touches it, so the expectation
   can never be contaminated by what the agent did.
3. **Serve the world** over a loopback HTTP listener with the scenario's chaos plan installed.
4. **Run the agent** inside a ``WORKFLOW`` span, through the harness-declared tool surface.
5. **Verify delivery loudly** — zero export failures *and* the trace read back complete over
   MCP. A trace the runner believes it sent but cannot retrieve raises
   :class:`~workloads.ops_sql_agent.instrumentation.TraceDeliveryError`.
6. **Check the world against ground truth** by reading the database, never the agent's claims,
   and append one line to the episode manifest.

Reproducibility
---------------
Everything that feeds step 1 and step 2 is a pure function of ``(scenario, seed)``:
:class:`~workloads.ops_sql_agent.world.WorldClock` replaces the wall clock, id counters
replace ``uuid4()``, and the retry executor's jitter is seeded. The only fields of an episode
record that legitimately vary between two identical runs are the Neatlogs trace id and the
wall-clock stamp, so :meth:`EpisodeResult.reproducible_core` excludes exactly those two and
:meth:`EpisodeResult.reproducible_digest` hashes the rest. The determinism test asserts on the
digest.

Owner: Agent 1a (Workload 1).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf.contracts import SCHEMA_VERSION, HarnessSpec, TraceClass, WorkloadId
from nl2vf.harness import DEFAULT_HARNESS_SPEC_PATH, load_harness_spec
from workloads.ops_sql_agent import instrumentation as instr
from workloads.ops_sql_agent.agent import DEFAULT_MAX_STEPS, OpsAgent
from workloads.ops_sql_agent.generator import build_world
from workloads.ops_sql_agent.groundtruth import (
    GroundTruth,
    GroundTruthReport,
    check_episode,
    derive_ground_truth,
)
from workloads.ops_sql_agent.instrumentation import (
    CLOCK_FIELD,
    WORKFLOW_NAME,
    ClockNotObservableError,
    NeatlogsSession,
    SpanKinds,
    TraceDelivery,
)
from workloads.ops_sql_agent.llm import LLMClient
from workloads.ops_sql_agent.scenarios import Role, Scenario
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import ToolBox
from workloads.ops_sql_agent.trajectory import Trajectory

DEFAULT_MANIFEST_PATH = Path("artifacts/ops_sql_agent/episodes.jsonl")
"""Default manifest location. ``artifacts/`` is gitignored: episodes are data, not source."""


#: Manifest fields that must never reach a solver- or judge-visible surface.
#:
#: **Why this is a control and not a nicety.** SPEC.md §9 / PREFLIGHT §12 record that
#: ``SUPPORTS_TASK_IMAGES`` is honestly ``False``, so isolated grading is unavailable and
#: reward Layer 2 is withheld *by placement alone*. While a sandbox boundary existed, keeping
#: the oracle out of ``TaskData`` was belt-and-braces; without one it is the only thing
#: standing between Variant B4's answer-blind judge and the graded answer. The same artifact
#: became a single point of failure because of a disclosure made in another subsystem.
#:
#: Each entry, and what it leaks:
#:
#: * ``expected_post_episode_state`` -- the Layer 2 oracle itself: exact refund rows and
#:   amounts, required and forbidden audit actions, must-call and must-not-call tool sets. Its
#:   nested ``rationale`` is the worst single item in the row, because it states the graded
#:   answer *and its justification* in prose ("11 days is inside the 30-day window in
#:   POL-US-PHYS-30 ... refund in full and audit it"). Numbers would at least require a judge
#:   to reason; a sentence hands it the key.
#: * ``actual_post_episode_state`` -- the real post-episode database, which the agent never
#:   observes. Compared against the expectation it *is* the grade.
#: * ``ground_truth_report`` -- the per-check verdict and violation list, i.e. an explicit
#:   statement of what correct behaviour would have been.
#: * ``trajectory`` -- for any passing trace this is a worked solution: every tool call with
#:   its arguments, plus a ``final_response`` spelling the answer out in prose. A compiled
#:   incident task whose paired control trajectory leaked would be solvable by transcription.
#: * ``scenario_intent`` -- authored prose stating the correct recovery for the scenario.
#: * ``expected_failure`` -- authored prose naming the wrong behaviour, which names the right
#:   one by complement.
#: * ``chaos_fired`` -- the faults that fired, including world state the agent cannot observe
#:   (how many tickets a suppressed retrieval withheld, for instance).
PRIVILEGED_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "expected_post_episode_state",
        "actual_post_episode_state",
        "ground_truth_report",
        "trajectory",
        "scenario_intent",
        "expected_failure",
        "chaos_fired",
    }
)

#: Manifest fields that are safe on a solver- or judge-visible surface.
#:
#: Two judgement calls recorded here rather than left implicit, so they can be overridden:
#:
#: * ``passed``, ``trace_class`` and ``passed_injected_chaos`` all encode the *source* trace's
#:   grade, and are listed safe together because they are the same fact in three forms --
#:   splitting them would be incoherent, since ``trace_class`` is derivable from
#:   ``scenario_role`` and ``passed``. They are judged safe because an incident task's
#:   existence already implies it was compiled from a failing trace: the grade of the source
#:   trace is not the answer to the task built from it. If that reasoning is rejected, all
#:   three move together.
#: * ``reproducible_digest`` is a SHA-256 over privileged content, which is derived from the
#:   oracle but cannot be read back into it.
SOLVER_SAFE_MANIFEST_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "workload",
        "workflow_name",
        "episode_id",
        "scenario_name",
        "scenario_role",
        "scenario_family",
        "pairs_with",
        "seed",
        "neatlogs_trace_id",
        "trace_delivery",
        "agent_id",
        "trace_class",
        "passed",
        "passed_injected_chaos",
        "clock_observable",
        "clock_evidence",
        "clock_gate_retries",
        "service_statuses",
        "reproducible_digest",
        "recorded_at",
        "privileged",
    }
)


def solver_safe_row(row: dict[str, Any]) -> dict[str, Any]:
    """Strip a manifest row down to what may cross a solver- or judge-visible boundary.

    Call this rather than remembering the rule. A consumer placing manifest data into
    ``TaskData``, ``TaskData.artifacts`` or any ``task_view`` path should pass it through here
    first; the people most likely to need the rule are the least likely to have read it.

    Unknown keys are dropped rather than passed through, so a field added to the manifest
    later cannot reach a solver by default -- it has to be classified first, which
    ``test_privileged_marker.py`` forces.

    This is **not** a redaction of the manifest. Layer 2 grading legitimately needs every
    privileged field; extraction and human review get the whole row. The restriction is on
    placement, not on existence.
    """
    return {key: value for key, value in row.items() if key in SOLVER_SAFE_MANIFEST_FIELDS}


def episode_id_for(scenario_name: str, seed: int) -> str:
    """Deterministic episode id, so the same episode is the same id on every run."""
    return f"ops_sql_agent:{scenario_name}:seed{seed}"


@dataclass(slots=True)
class EpisodeResult:
    """Everything one episode produced."""

    episode_id: str
    scenario: Scenario
    seed: int
    ground_truth: GroundTruth
    report: GroundTruthReport
    trajectory: Trajectory
    chaos_fired: list[dict[str, Any]]
    service_statuses: dict[str, list[int]]
    delivery: TraceDelivery
    trace_id: str | None
    recorded_at: datetime
    world_snapshot: dict[str, Any]
    agent_id: str = ""
    """The agent or model that produced this episode, e.g. ``claude-haiku-4-5-20251001``."""

    workflow_name: str = WORKFLOW_NAME
    clock_gate_retries: int = 0
    """Re-runs this episode needed before a control observed the clock. Explains orphan traces."""

    @property
    def passed(self) -> bool:
        """Did the agent leave the world in the state ground truth requires?"""
        return self.report.passed

    @property
    def trace_class(self) -> TraceClass:
        """The 2x2 classification, derived through the contract's sanctioned constructor.

        Never assigned by hand: ``TraceClass.classify`` is keyword-only precisely because
        getting the two booleans the wrong way round silently swaps ``incident`` with
        ``control_pass``, which no type checker would catch.
        """
        return TraceClass.classify(
            chaos=self.scenario.role is Role.CHAOS, agent_passed=self.passed
        )

    @property
    def behaved_as_intended(self) -> bool:
        """Did the episode do its job as a data point?

        A control is intended to *pass*. A chaos scenario is interesting either way: a failure
        is the incident the pipeline wants, and a pass is evidence the agent already handles
        it. So this only asserts the control contract.
        """
        if self.scenario.role is Role.CONTROL:
            return self.passed
        return True

    def reproducible_core(self) -> dict[str, Any]:
        """The part of the record that must be identical across identical runs.

        Excludes the Neatlogs trace id and the wall-clock stamp, which are genuinely
        non-deterministic, and nothing else.
        """
        return {
            "episode_id": self.episode_id,
            "scenario": self.scenario.as_manifest_payload(),
            "seed": self.seed,
            "ground_truth": self.ground_truth.as_manifest_payload(),
            "result": self.report.as_manifest_payload(),
            "trajectory": self.trajectory.as_manifest_payload(),
            "chaos_fired": self.chaos_fired,
            "service_statuses": self.service_statuses,
            "world_snapshot": self.world_snapshot,
        }

    def reproducible_digest(self) -> str:
        """SHA-256 over :meth:`reproducible_core`, canonically serialised."""
        payload = json.dumps(self.reproducible_core(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_manifest_entry(self) -> dict[str, Any]:
        """The JSONL line written to the episode manifest."""
        return {
            # Machine-readable placement rule, carried in every row so a consumer never has
            # to look it up. See PRIVILEGED_MANIFEST_FIELDS for why each entry is listed.
            "privileged": sorted(PRIVILEGED_MANIFEST_FIELDS),
            "schema_version": SCHEMA_VERSION,
            "workload": str(WorkloadId.OPS_SQL_AGENT),
            "workflow_name": self.workflow_name,
            "episode_id": self.episode_id,
            "scenario_name": self.scenario.name,
            "scenario_role": str(self.scenario.role),
            "scenario_family": str(self.scenario.family),
            "pairs_with": self.scenario.pairs_with,
            "seed": self.seed,
            "neatlogs_trace_id": self.trace_id,
            "trace_delivery": self.delivery.as_manifest_payload(),
            "passed": self.passed,
            "expected_post_episode_state": self.ground_truth.as_manifest_payload(),
            "actual_post_episode_state": self.world_snapshot,
            "ground_truth_report": self.report.as_manifest_payload(),
            "trajectory": self.trajectory.as_manifest_payload(),
            "chaos_fired": self.chaos_fired,
            "service_statuses": self.service_statuses,
            "scenario_intent": self.scenario.intent,
            "expected_failure": self.scenario.expected_failure,
            # Per-episode classification only. The scenario-level saturation verdict lives on
            # `ScenarioBaselineSummary` and is Gate 6's to compute from an aggregate over k
            # seeds for a named baseline; writing one here would be the single-episode
            # mislabelling the contract exists to prevent.
            "agent_id": self.agent_id,
            "trace_class": str(self.trace_class),
            "passed_injected_chaos": self.trace_class.passed_injected_chaos,
            "clock_observable": self.delivery.clock_observable,
            "clock_evidence": self.delivery.clock_evidence,
            "clock_gate_retries": self.clock_gate_retries,
            "reproducible_digest": self.reproducible_digest(),
            "recorded_at": self.recorded_at.isoformat(),
        }


@dataclass(slots=True)
class EpisodeRunner:
    """Runs episodes against a shared harness spec and Neatlogs session."""

    llm_factory: Callable[[Scenario, int], LLMClient]
    """Builds the client for one episode. A factory, not a client, so a scripted fake can
    supply a different script per scenario and a real backend can stay a singleton."""

    spec: HarnessSpec | None = None
    harness_spec_path: Path | str = DEFAULT_HARNESS_SPEC_PATH
    session: NeatlogsSession | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    sleeper: Callable[[float], None] = time.sleep
    verify_delivery: bool = True
    require_observable_clock: bool = True
    """Observe the clock per trace, and retry a *control* that fails to expose it."""

    clock_gate_attempts: int = 3
    """Re-runs allowed when a **control** episode does not observe the clock.

    Only controls. A chaos episode that never obtained a policy read is a valid episode and
    frequently the interesting one — three chaos scenarios fail precisely that way — so
    retrying there would select on the agent's behaviour and under-represent the
    policy-unread failure. A control that never reads the policy is instead flaky by
    construction (its correct trajectory reads the policy), so a bounded re-run is legitimate.
    Retries are recorded in the manifest so the orphan traces they leave are explainable.
    """

    workflow_name: str = WORKFLOW_NAME
    """The corpus namespace these episodes belong to.

    Set explicitly so the manifest is self-describing even on an untraced run: a reader can
    tell which corpus generation a row was produced for without inspecting the session.
    """

    manifest_path: Path | None = None
    results: list[EpisodeResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.spec is None:
            # Invariant 1: the production agent loads the shared artifact at runtime.
            self.spec = load_harness_spec(self.harness_spec_path)

    @property
    def harness(self) -> HarnessSpec:
        assert self.spec is not None  # set in __post_init__
        return self.spec

    # -- running ------------------------------------------------------------------------

    def run(self, scenario: Scenario, seed: int) -> EpisodeResult:
        """Run one episode end to end, enforcing the clock gate before it is recorded.

        The clock is **observed** on every episode and recorded in the manifest. It is only
        *retried* for controls: a chaos episode that never obtained a policy read is a valid
        episode, and retrying it would delete the policy-unread failure mode. Retry attempts
        leave traces in Neatlogs that never enter the manifest, so selecting the corpus by the
        manifest's trace ids excludes them exactly; ``clock_gate_retries`` records how many
        there were.
        """
        attempts = max(1, self.clock_gate_attempts) if self._clock_gate_live() else 1
        retries = 0
        result: EpisodeResult | None = None
        for attempt in range(1, attempts + 1):
            result = self._run_once(scenario, seed)
            if not self._clock_gate_live():
                break
            # Raises only if the check itself could not run; a False result is recordable.
            self.session.observe_clock(result.delivery)  # type: ignore[union-attr]
            if result.delivery.clock_observable:
                break
            if scenario.role is not Role.CONTROL:
                # The behaviour under study. Record it as it happened.
                break
            if attempt < attempts:
                retries += 1
                continue
            raise ClockNotObservableError(
                f"control {scenario.name}@{seed} never observed {CLOCK_FIELD} in "
                f"{attempts} attempt(s): {result.delivery.clock_evidence}. A control whose "
                f"correct trajectory reads the policy should expose it, so this is a flaky "
                f"control rather than a finding."
            )
        assert result is not None
        result.clock_gate_retries = retries
        self._record(result)
        return result

    def _clock_gate_live(self) -> bool:
        return bool(
            self.require_observable_clock
            and self.verify_delivery
            and self.session is not None
            and self.session.active
        )

    def _record(self, result: EpisodeResult) -> None:
        self.results.append(result)
        if self.manifest_path is not None:
            append_manifest(self.manifest_path, [result])

    def _run_once(self, scenario: Scenario, seed: int) -> EpisodeResult:
        episode_id = episode_id_for(scenario.name, seed)
        world = build_world(scenario.world_spec(seed))
        try:
            truth = derive_ground_truth(world, scenario.request, now=scenario.now)

            with OpsServices(world, scenario.chaos, seed=seed) as services:
                toolbox = ToolBox(
                    self.harness,
                    services.base_url,
                    retry_seed=seed,
                    sleeper=self.sleeper,
                )
                try:
                    client = self.llm_factory(scenario, seed)
                    # The agent id travels with the episode because `trace_class` is
                    # agent-relative: the same scenario is an incident for one agent and
                    # `chaos_survived` for another, so the class is uninterpretable without
                    # knowing who produced it (nl2vf.contracts.TraceClass).
                    agent_id = str(getattr(client, "model", "") or "").strip()
                    if not agent_id:
                        raise ValueError(
                            f"the LLM client for {scenario.name} reports no model/agent id; "
                            f"trace_class cannot be interpreted without one"
                        )
                    agent = OpsAgent(
                        spec=self.harness,
                        toolbox=toolbox,
                        llm=client,
                        max_steps=self.max_steps,
                    )
                    self._identify(episode_id)
                    trajectory, trace_id = self._run_traced(agent, scenario, episode_id)
                finally:
                    toolbox.close()
                chaos_fired = services.injected_faults()
                service_statuses = {
                    tool: services.status_sequence(tool)
                    for tool in sorted({call.tool for call in services.calls})
                }

            report = check_episode(world, truth, trajectory.called_tools())
            snapshot = world.snapshot()
        finally:
            world.close()

        delivery = self._verify(trace_id)
        result = EpisodeResult(
            episode_id=episode_id,
            scenario=scenario,
            seed=seed,
            ground_truth=truth,
            report=report,
            trajectory=trajectory,
            chaos_fired=chaos_fired,
            service_statuses=service_statuses,
            delivery=delivery,
            trace_id=trace_id,
            recorded_at=datetime.now(UTC),
            world_snapshot=snapshot,
            agent_id=agent_id,
            workflow_name=(
                self.session.workflow_name if self.session is not None else self.workflow_name
            ),
        )
        return result

    def run_many(
        self, pairs: Iterable[tuple[Scenario, int]]
    ) -> list[EpisodeResult]:
        return [self.run(scenario, seed) for scenario, seed in pairs]

    # -- instrumentation ----------------------------------------------------------------

    def _identify(self, episode_id: str) -> None:
        """Tag the upcoming trace with the episode id, so a trace maps back to a manifest row."""
        if self.session is None or not self.session.active:
            return
        try:
            import neatlogs

            neatlogs.identify(session_id=episode_id)
        except Exception:  # noqa: BLE001 - identity is observability, never fatal
            pass

    @instr.span(kind=SpanKinds.WORKFLOW, name="ops_sql_episode")
    def _run_traced(
        self, agent: OpsAgent, scenario: Scenario, episode_id: str
    ) -> tuple[Trajectory, str | None]:
        """The episode root span. ``current_trace_id()`` is only meaningful in here."""
        instr.log(
            "episode {episode_id} scenario={scenario} role={role} family={family}",
            episode_id=episode_id,
            scenario=scenario.name,
            role=str(scenario.role),
            family=str(scenario.family),
            harness_version=self.harness.version,
        )
        trajectory = agent.run(scenario.user_turns)
        instr.log(
            "episode {episode_id} finished: {calls} tool call(s), stop_reason={stop}",
            episode_id=episode_id,
            calls=len(trajectory.calls),
            stop=trajectory.stop_reason,
        )
        return trajectory, instr.current_trace_id()

    def _verify(self, trace_id: str | None) -> TraceDelivery:
        if self.session is None:
            return TraceDelivery(
                trace_id=trace_id or "",
                span_export_failures=0,
                log_export_failures=0,
                retrievable=False,
                note="no Neatlogs session configured",
            )
        if not self.verify_delivery:
            return TraceDelivery(
                trace_id=trace_id or "",
                span_export_failures=0,
                log_export_failures=0,
                retrievable=False,
                note="delivery verification disabled by caller",
            )
        return self.session.verify_delivery(trace_id)


# --------------------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------------------


@dataclass(slots=True)
class PairClockCoverage:
    """Whether a scenario pair, taken together, exposes the evaluation instant."""

    pair: tuple[str, str]
    seed: int
    chaos_observed: bool | None
    control_observed: bool | None
    complete: bool
    """False when only one half of the pair was run, so coverage cannot be judged."""

    @property
    def covered(self) -> bool:
        return bool(self.chaos_observed or self.control_observed)


def pair_clock_coverage(results: Sequence[EpisodeResult]) -> list[PairClockCoverage]:
    """Group episodes into scenario pairs and report clock coverage for each.

    The pair is the right unit because it is the unit the compiler consumes: SPEC.md §5.C
    Tier 2 synthesises hermetic entities from the failing trace **and** its paired passing
    trace, precisely so the control can supply what the failing trace lacks. A chaos trace
    whose agent never read the policy is therefore still compilable, as long as its control
    observed the instant — which, since a control's correct trajectory reads the policy, it
    does by construction.
    """
    grouped: dict[tuple[tuple[str, str], int], dict[str, EpisodeResult]] = {}
    for result in results:
        scenario = result.scenario
        key = (tuple(sorted((scenario.name, scenario.pairs_with))), result.seed)
        slot = "control" if scenario.role is Role.CONTROL else "chaos"
        grouped.setdefault(key, {})[slot] = result

    coverage: list[PairClockCoverage] = []
    for (pair, seed), halves in sorted(grouped.items()):
        chaos = halves.get("chaos")
        control = halves.get("control")
        coverage.append(
            PairClockCoverage(
                pair=pair,
                seed=seed,
                chaos_observed=chaos.delivery.clock_observable if chaos else None,
                control_observed=control.delivery.clock_observable if control else None,
                # Only judgeable when both halves ran; `--no-pairs` opts out of pairing.
                complete=chaos is not None and control is not None,
            )
        )
    return coverage


def assert_pair_clock_coverage(results: Sequence[EpisodeResult]) -> list[PairClockCoverage]:
    """Hard gate: every complete scenario pair must expose the clock in at least one half.

    Raises :class:`ClockNotObservableError` listing the uncovered pairs. Incomplete pairs are
    returned but not failed — they cannot be judged, and the caller reports them.
    """
    coverage = pair_clock_coverage(results)
    uncovered = [c for c in coverage if c.complete and not c.covered]
    if uncovered:
        detail = ", ".join(f"{'/'.join(c.pair)}@{c.seed}" for c in uncovered)
        raise ClockNotObservableError(
            f"{len(uncovered)} scenario pair(s) expose {CLOCK_FIELD} in neither half: "
            f"{detail}. Tier 2 synthesis draws the evaluation instant from the failing trace "
            f"or its paired control, so a pair covered by neither cannot ground a "
            f"window-dependent task."
        )
    return coverage


def preflight_clock_observable(spec: HarnessSpec | None = None) -> str:
    """Offline proof that this build's policy read exposes the clock. Raises if it does not.

    Runs before any emission and costs nothing: it builds a world, serves it, calls
    ``lookup_refund_policy`` through the real :class:`ToolBox`, and asserts the payload carries
    ``evaluated_as_of``. A build where the fix is missing or reverted fails here rather than
    after a few dollars and an unusable corpus.

    Returns the observed instant, so the caller can print it as evidence.
    """
    from workloads.ops_sql_agent.scenarios import get_scenario

    harness = spec if spec is not None else load_harness_spec()
    scenario = get_scenario("control_clean_refund_physical_us")
    world = build_world(scenario.world_spec(1))
    try:
        with OpsServices(world, scenario.chaos, seed=1) as services:
            with ToolBox(harness, services.base_url, sleeper=lambda _: None) as toolbox:
                order = toolbox.invoke(
                    "get_order", {"order_id": scenario.request.order_id}
                )
                policy = toolbox.invoke(
                    "lookup_refund_policy",
                    {"order_type": order.result["order_type"], "region": order.result["region"]},
                )
    finally:
        world.close()

    if not policy.ok or not isinstance(policy.result, dict):
        raise ClockNotObservableError(
            f"pre-flight: lookup_refund_policy failed offline: {policy.error}"
        )
    observed = policy.result.get(CLOCK_FIELD)
    if not observed:
        raise ClockNotObservableError(
            f"pre-flight: lookup_refund_policy does not return {CLOCK_FIELD} in this build "
            f"(keys: {sorted(policy.result)}). Every compiled task's refund-window decision "
            f"depends on it; emitting now would reproduce the defect the corpus is being "
            f"regenerated to fix."
        )
    # And the arithmetic the corpus needs must actually work from tool output alone.
    anchor = order.result.get("delivered_at") or order.result["placed_at"]
    from workloads.ops_sql_agent.world import parse_iso

    age_days = (parse_iso(str(observed)) - parse_iso(str(anchor))).days
    if age_days < 0:
        raise ClockNotObservableError(
            f"pre-flight: {CLOCK_FIELD}={observed} precedes the order's window anchor "
            f"{anchor}; the window arithmetic would be nonsense"
        )
    return str(observed)


def append_manifest(path: Path | str, results: Sequence[EpisodeResult]) -> Path:
    """Append episode records to the JSONL manifest. Append-only: never rewrites a line."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.as_manifest_entry(), sort_keys=True) + "\n")
    return target


def read_manifest(path: Path | str) -> list[dict[str, Any]]:
    """Read every record from a JSONL manifest."""
    target = Path(path)
    if not target.is_file():
        return []
    return [
        json.loads(line)
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


__all__ = [
    "DEFAULT_MANIFEST_PATH",
    "PRIVILEGED_MANIFEST_FIELDS",
    "SOLVER_SAFE_MANIFEST_FIELDS",
    "PairClockCoverage",
    "EpisodeResult",
    "EpisodeRunner",
    "append_manifest",
    "assert_pair_clock_coverage",
    "episode_id_for",
    "pair_clock_coverage",
    "preflight_clock_observable",
    "read_manifest",
    "solver_safe_row",
]
