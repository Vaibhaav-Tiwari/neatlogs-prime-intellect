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
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nl2vf import contracts as _contracts
from nl2vf.contracts import (
    SCHEMA_VERSION,
    HarnessSpec,
    TraceClass,
    WorkloadId,
    derive_scenario_id,
)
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
    TraceDeliveryError,
)
from workloads.ops_sql_agent.llm import LLMClient
from workloads.ops_sql_agent.scenarios import Role, Scenario
from workloads.ops_sql_agent.services import OpsServices
from workloads.ops_sql_agent.tools import ToolBox
from workloads.ops_sql_agent.trajectory import Trajectory

DEFAULT_MANIFEST_PATH = Path("artifacts/ops_sql_agent/episodes.jsonl")
"""Default manifest location. ``artifacts/`` is gitignored: episodes are data, not source."""


# The canonical set lives in `nl2vf.contracts` (invariant 7): the compiler, the gauntlet
# and bench all need it, so it is a cross-subsystem contract and cannot live in one
# workload. Re-exported here so this module's existing callers keep working.
PRIVILEGED_MANIFEST_FIELDS = _contracts.PRIVILEGED_MANIFEST_FIELDS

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
        # The opaque Gate 6 join key. Safe by construction -- it is a keyed digest with no
        # readable semantics, which is the whole reason `derive_scenario_id` exists. Carried
        # explicitly so the extractor joins on it rather than parsing it back out of
        # `episode_id`, which would be a second derivation by another name.
        "scenario_id",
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
        "delivery_retries",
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


def scenario_id_for(scenario_name: str) -> str:
    """This workload's **single** scenario-id derivation site.

    Everything in Workload 1 that needs the opaque Gate 6 join key goes through here --
    ``episode_id_for``, the manifest row, and the band-input summary -- so the module count
    the Gate 6 carrier guard enumerates stays at one rather than growing with each new caller.
    That is the point of the guard: deriving is legitimate only where the key *originates*, and
    adding call sites to an allowlist is the slow way to lose track of where that is.
    """
    return derive_scenario_id(
        workload=WorkloadId.OPS_SQL_AGENT, scenario_name=scenario_name
    )


def episode_id_for(scenario_name: str, seed: int) -> str:
    """Deterministic, **opaque** episode id: the same episode is the same id on every run.

    This id is not a private key. It is handed to ``neatlogs.identify(session_id=...)``, so it
    appears on the trace -- including on the public trace receipts SPEC.md §8 lists as a
    Definition-of-Done deliverable. It used to read ``ops_sql_agent:<scenario_name>:seed<n>``,
    which put the failure mode in a world-readable artefact permanently.

    The leak was in the **value, not the key**, which is why no field-name guard would have
    caught it: ``episode_id`` is an unimpeachable field name carrying
    ``refund_window_boundary_day_31``.

    The scenario component is now :func:`~nl2vf.contracts.derive_scenario_id` -- imported, never
    re-derived, because a second derivation is well-formed-but-divergent and joins to nothing.
    The seed stays readable: it identifies *which* repetition, not what goes wrong, and the
    extractor needs it for the k-seed join.

    Mapping an id back to a scenario name is deliberately a privileged operation with no
    reverse function in contracts. The episode manifest is the authority for it (SPEC.md
    §9.26), which is exactly where a privileged mapping belongs.
    """
    return f"{scenario_id_for(scenario_name)}:seed{seed}"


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
    delivery_retries: int = 0
    """Re-emissions this episode needed before its trace became readable.

    Non-zero means Neatlogs lost the earlier trace(s), not that the agent did anything
    different: the orphans are the lost ones, and this row is the delivered one.
    """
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
            "scenario_id": scenario_id_for(self.scenario.name),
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
            "delivery_retries": self.delivery_retries,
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

    delivery_attempts: int = 3
    """Emission attempts per episode when the trace is never readable back.

    Three, against a measured ~6% loss rate, leaves a residual per-episode failure chance
    around 0.02% -- so a 480-episode emission completes without manual intervention roughly
    nine times in ten. Bounded, and still fails loudly when the budget expires.
    """

    delivery_backoff_seconds: float = 3.0
    """Linear backoff between emission attempts, to let a congested exporter drain."""

    manifest_path: Path | None = None
    results: list[EpisodeResult] = field(default_factory=list)
    _record_lock: Any = field(default_factory=threading.Lock, init=False, repr=False)
    """Guards `results` and the manifest append; see :meth:`_record`."""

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
        """Run one episode, re-emitting on trace loss, then enforce the clock gate.

        **Delivery is retried; the clock gate is not retried for chaos.** The two look alike
        and are not, and conflating them would bias the corpus.

        Neatlogs ingest silently loses traces. Measured over 46 traced episodes: ~6% were
        never readable back even though ``flush()`` reported zero export failures, which is
        exactly the hazard the readback check exists for. A 480-episode emission therefore
        meets ~30 losses and cannot complete without re-emitting them.

        Retrying a *lost trace* cannot bias anything: delivery loss is an infrastructure event
        independent of what the agent did, so the re-run samples the same distribution. That
        is the opposite of retrying a chaos episode that failed to read the policy, where the
        absent read *is* the behaviour under study -- selecting on it would delete the
        policy-unread failure mode. Hence ``delivery_retries`` is unconditional and
        ``clock_gate_retries`` is controls-only.

        Every retry leaves an orphan trace in Neatlogs that never enters the manifest, so
        selecting the corpus by the manifest's trace ids excludes them exactly. Both counters
        are recorded so those orphans are explainable rather than mysterious.
        """
        last: TraceDeliveryError | None = None
        for attempt in range(1, max(1, self.delivery_attempts) + 1):
            try:
                result = self._run_with_clock_gate(scenario, seed)
            except TraceDeliveryError as exc:
                last = exc
                if attempt == max(1, self.delivery_attempts):
                    break
                self.sleeper(self.delivery_backoff_seconds * attempt)
                continue
            result.delivery_retries = attempt - 1
            self._record(result)
            return result
        assert last is not None
        raise TraceDeliveryError(
            f"{scenario.name}@{seed}: trace never became readable in "
            f"{self.delivery_attempts} emission attempt(s). Last: {last}"
        ) from last

    def _run_with_clock_gate(self, scenario: Scenario, seed: int) -> EpisodeResult:
        """One delivery attempt, enforcing the clock gate before it is returned.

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
        return result

    def _clock_gate_live(self) -> bool:
        return bool(
            self.require_observable_clock
            and self.verify_delivery
            and self.session is not None
            and self.session.active
        )

    def _record(self, result: EpisodeResult) -> None:
        """Record one episode. Safe to call from several threads at once.

        The lock is not defensive habit, it is load-bearing for concurrent emission. A manifest
        row averages ~6.5 KB and runs to ~7.7 KB, well past the 4096-byte ``PIPE_BUF`` below
        which an ``O_APPEND`` write is atomic -- so two threads appending at once can interleave
        mid-line and produce a row that is not valid JSON. The corruption would appear at
        extraction time, long after the traces were paid for, and would look like a parser bug
        rather than a race. ``list.append`` is separately unsafe under free-threading.
        """
        with self._record_lock:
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
                    with self._identify(episode_id):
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

    @contextmanager
    def _identify(self, episode_id: str) -> Iterator[None]:
        """Bind the episode id as the trace's session id, for the duration of the episode.

        **This must be a `with` block.** ``neatlogs.identify`` is itself a
        ``@contextmanager`` over ``contextvars``, so calling it bare -- as this code did until
        now -- builds the context manager, discards it, and never runs the generator body:
        ``_session_id.set()`` never happens and the id is never attached to anything. Paired
        with a bare ``except Exception: pass`` it failed in complete silence, which is why it
        went unnoticed. The SDK stamps identity on the **root span only**, so the binding also
        has to be open while the root span is created, not merely before it.

        Identity is per-request and ``contextvars``-backed, not process-global, so it
        propagates per thread and per async task. Concurrent episodes therefore cannot
        cross-attribute their session ids.

        Still non-fatal: identity is observability. But the failure is now narrowed to the
        import and the bind, rather than swallowing anything the episode itself raises.
        """
        if self.session is None or not self.session.active:
            yield
            return
        try:
            import neatlogs

            binding = neatlogs.identify(session_id=episode_id)
        except Exception:  # noqa: BLE001 - identity is observability, never fatal
            yield
            return
        with binding:
            yield

    @instr.span(kind=SpanKinds.WORKFLOW, name="ops_sql_episode")
    def _run_traced(
        self, agent: OpsAgent, scenario: Scenario, episode_id: str
    ) -> tuple[Trajectory, str | None]:
        """The episode root span. ``current_trace_id()`` is only meaningful in here."""
        # Deliberately carries the opaque episode id and the harness version, and NOTHING
        # that names the scenario.
        #
        # This line used to interpolate `scenario=`, `role=` and `family=`. With
        # `capture_logs=True` that becomes a log span in the trace, so a public receipt stated
        # the scenario name, its failure family, and -- worst -- `role=chaos`, which tells a
        # judge outright whether it is reading the failing or the healthy arm of a pair. The
        # id being opaque would not have helped while this line spelled it out beside it.
        #
        # Debuggability is not lost: the manifest maps `episode_id` to the scenario name, and
        # that mapping is privileged, which is the correct place for it.
        instr.log(
            "episode {episode_id} starting",
            episode_id=episode_id,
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

    # `get_order` must carry it too, and this is a hard gate rather than a nicety.
    #
    # The v2 corpus proved one clock is not enough. A trace that never reads the policy then
    # has no observable instant at all, and "refund without reading the applicable policy" is
    # a failure mode this corpus deliberately produces -- so exactly the new traffic would be
    # emitted un-gradeable. A live clock here is also the only thing a cache-served policy read
    # can be contradicted by, which is what makes staleness derivable from a trace. If this
    # regressed, emission would silently reproduce the defect the corpus is being regenerated
    # to fix, which is the whole reason the check runs before anything is spent.
    if not order.ok or not isinstance(order.result, dict):
        raise ClockNotObservableError(f"pre-flight: get_order failed offline: {order.error}")
    if not order.result.get(CLOCK_FIELD):
        raise ClockNotObservableError(
            f"pre-flight: get_order does not return {CLOCK_FIELD} in this build "
            f"(keys: {sorted(order.result)}). A trace that never reads the policy would then "
            f"carry no observable instant, and its refund-window reasoning would not be "
            f"gradeable -- the exact v2 defect, reintroduced one tool over."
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
    "scenario_id_for",
    "pair_clock_coverage",
    "preflight_clock_observable",
    "read_manifest",
    "solver_safe_row",
]
