"""Variant B4 -- production-observable test-time scaling, and the oracle it must never be.

SPEC.md §5 Subsystem F.4 asks for ``best-of-n-judge``. It is **unavailable**: it refuses at
construction on two independent checks -- ``judge.EXECUTES_CODE`` and
``SUPPORTS_TASK_IMAGES`` on the judge runtime -- and no harness choice rescues it, because
Docker is unusable in an AO sandbox and there is no ``PRIME_API_KEY``
(PREFLIGHT §12.2.4, §10.4; SPEC.md §9.16 Q4). Candidate *generation* is fine: ``vf-run -n 3
-r 5`` gave 15/15 episodes ok.

So the reranker is reimplemented here. Measured and recorded in PREFLIGHT §12.2.4, that is
**stricter** on invariant 3, not weaker: on the subprocess runtime
``collect_artifacts=False``, so the §9.3 clause-3a leak -- a judge handed a container of every
attempt's collected artifacts -- *cannot occur at all*. What the built-in gave us and we have
to rebuild is the presentation and aggregation: **shuffled labels**, **multi-judge rank
aggregation with ties counting half**, and explicit score weighting. All three are implemented
below, because dropping them would quietly change what the arm is.

Three hard rules, each enforced by a mechanism rather than by care:

**1. The selector reads a type that cannot carry the answer.** Its input is
:class:`~nl2vf.optimize.backends.base.CandidateView`, which has no ``passed``, no ``reward``,
no expected state and no tool results. :func:`~nl2vf.optimize.backends.base.observable_view`
is the single line of code that performs the narrowing.

**2. The judge prompt is scanned before it is sent.** Layer 2 is protected by **placement
alone** here -- ``ScoringConfig(mode="isolated")`` is unavailable, so there is no sandbox
boundary behind the placement rule. The Workload 1 episode manifest *is* the Layer 2 oracle in
full, and its most dangerous field is ``rationale``: natural-language prose explaining why the
correct decision is correct ("11 days is inside the 30-day window in POL-US-PHYS-30 and 4999
cents is within both the remaining balance and the auto-approval limit; refund in full and
audit it"). Numbers in ``expected_refunds`` would at least require the judge to reason; a
prose sentence requires nothing at all. :func:`assert_answer_blind` refuses any judge input
containing an oracle-bearing key name, and refuses any supplied oracle *value*, so a test can
pin the real ``rationale`` string and prove it never reaches the judge.

**3. The oracle is computed separately and labelled unambiguously.** Plain ``best-of-n``'s own
``best`` metric is ``max(t.reward for t in episode.traces)`` -- the argmax of the **full**
reward, Layer 2 included. That is the privileged oracle, and using it as B4's selector would
be an invisible invariant-3 violation: no error, no warning, an inflated result.
:func:`oracle_pass_at_n` is the only function here that reads ``passed``, it is the only one
that may set ``uses_privileged_ground_truth=True``, and it returns
:attr:`~nl2vf.contracts.VariantId.ORACLE_CEILING` -- the dashed analysis-only reference line,
never an arm.

Owner: Agent 5 (Subsystem F).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from nl2vf.contracts import (
    PRIVILEGED_MANIFEST_FIELDS,
    SplitName,
    VariantId,
    VariantResult,
    WorkloadId,
    solver_safe_mapping,
)
from nl2vf.optimize.admission import AdmittedInputs
from nl2vf.optimize.backends.base import (
    CandidateView,
    Rollout,
    RolloutBackend,
    RolloutBatch,
    observable_view,
)
from nl2vf.optimize.budget import Budget
from nl2vf.optimize.label_guard import OptimizerSurface, assert_surface_clean
from nl2vf.optimize.llm import TextCompleter
from nl2vf.optimize.metrics import CandidateScore, PassRates, score_candidate

__all__ = [
    "AMBIGUOUS_ORACLE_KEYS",
    "ANSWER_BLIND_JUDGE_PROMPT",
    "AnswerLeakError",
    "B4Result",
    "KEY_SCAN_EXCLUSIONS",
    "ORACLE_BEARING_KEYS",
    "ObservableSelector",
    "SIGNAL_TO_REWARD_METRIC",
    "SelectionResult",
    "assert_answer_blind",
    "assert_selector_is_observable",
    "oracle_pass_at_n",
    "privileged_manifest_fields",
    "propagation_safe_manifest_row",
    "run_b4",
]

_ADDITIONAL_ORACLE_KEYS: frozenset[str] = frozenset(
    {
        # The oracle fields nested INSIDE `expected_post_episode_state` /
        # `ground_truth_report` (workloads.ops_sql_agent.groundtruth.GroundTruth), plus two
        # names from the compiled side. Deliberately none of the seven canonical privileged
        # field names: those are imported below rather than retyped here, and
        # `tests/test_privileged_field_guard.py` fails the build on any module outside
        # contracts that spells them out in a literal.
        "expected_refunds",
        "expected_ticket_statuses",
        "required_audit_actions",
        "forbidden_audit_actions",
        "must_call_tools",
        "must_not_call_tools",
        "remaining_refundable_cents",
        "days_since_window_anchor",
        "world_snapshot",
        "private_tests",
        "ground_truth",
    }
)
"""Oracle-bearing names that are *not* among the canonical privileged manifest fields.

These are the sub-fields the privileged aggregates are built from, which a serialized oracle
row would carry even if the aggregate's own key never appeared.
"""

ORACLE_BEARING_KEYS: frozenset[str] = PRIVILEGED_MANIFEST_FIELDS | _ADDITIONAL_ORACLE_KEYS
"""Unambiguous oracle field names, scanned in **every** context.

Composed from ``nl2vf.contracts.PRIVILEGED_MANIFEST_FIELDS`` rather than restating it. That
set has been independently retyped in four subsystems and one hand-copy omitted
``trajectory``, which let a planted worked solution through the gate whose entire job was
catching it -- so composing is both the cheap option (zero marginal imports for a module
already on the contract surface) and the only one that cannot drift.

Each name is specific enough that its appearance in any text is evidence of a leak rather than
a coincidence of vocabulary. The ambiguous ones are separated out below, because mixing them
in produced false positives on text that was perfectly safe -- and a scanner that cries wolf
is a scanner someone eventually deletes.
"""

AMBIGUOUS_ORACLE_KEYS: frozenset[str] = frozenset(
    {
        "rationale",
        "violations",
        "checks",
        "escalation_required",
        "escalation_forbidden",
        "refund_window_days",
    }
)
"""Oracle-bearing in the manifest, but also ordinary harness or English vocabulary.

``rationale`` is the most dangerous field in the project -- the graded answer *explained* in
prose, so a judge that saw it would need no reasoning at all. ``violations`` is the same leak
from the failure side: ``GroundTruthReport`` names which checks failed and why.

They are nonetheless **words**. ``harness_spec.yaml`` declares ``on_violation`` on every
pre-tool validator, and a model asked to explain a patch will naturally produce a
``rationale`` field -- so scanning for these over arbitrary text flags safe prompts. They are
therefore scanned only where the vocabulary is *ours*: the answer-blind judge prompt, whose
template is fixed in this module and uses none of them. Everywhere else the **value** scan
does the work, and it is the stronger check anyway.

Variant B1's reply field was renamed ``rationale`` -> ``why`` for exactly this reason: the
collision was removable at the source, which is better than weakening the check.
"""


def privileged_manifest_fields() -> frozenset[str]:
    """The canonical privileged-field set, from ``nl2vf.contracts``.

    A thin accessor kept only so call sites read as a question rather than a constant. The set
    moved out of ``workloads.ops_sql_agent.episode`` and into contracts in #33, because a field
    set the compiler, the gauntlet and bench all need is a cross-subsystem contract by
    definition -- and because four subsystems had each retyped it rather than import from a
    workload.
    """
    return PRIVILEGED_MANIFEST_FIELDS


def propagation_safe_manifest_row(row: dict[str, Any]) -> dict[str, Any]:
    """Strip an episode-manifest row to what may cross a solver- or judge-visible boundary.

    Delegates to ``nl2vf.contracts.solver_safe_mapping``, the canonical helper. Note the
    difference from the workload's own ``solver_safe_row``: that one keeps a positive
    allowlist and drops unknown keys, while this drops the privileged set and keeps the rest.
    For a manifest row the two agree; for an arbitrary mapping the allowlist is stricter, so a
    caller handling untrusted keys should prefer the workload's.

    **Nothing in Subsystem F reads the episode manifest today** -- the backend runs episodes
    with ``manifest_path=None`` and builds its views from the live ``Trajectory`` object -- and
    ``tests/optimize/test_invariant3.py`` asserts that. This exists so that if a manifest read
    is ever added, there is one obvious function to route it through instead of a rule to
    remember.
    """
    return solver_safe_mapping(row)

KEY_SCAN_EXCLUSIONS: frozenset[str] = frozenset({"trajectory"})
"""Oracle-bearing names the **key** scan deliberately skips. One, with a specific reason.

The contract classifies the episode manifest's ``trajectory`` as privileged, and rightly: a
passing source trace's trajectory is a worked solution with a prose ``final_response``, so a
leaked paired-control trajectory makes an incident task solvable by transcription.

But SPEC.md §3 invariant 3 explicitly permits Variant B4's judge to read "candidate
trajectories" -- the attempts it is ranking, produced at test time on the task at hand by the
agent whose work is being compared. Scanning the judge prompt for the *word* would forbid the
arm's own sanctioned design. The **value** scan still applies to it, and the view the judge
receives carries no tool results (:class:`~nl2vf.optimize.backends.base.TrajectoryView`).

Named as a constant rather than inlined so the exclusion is visible to a reader and testable:
a second entry appearing here should have to justify itself the way this one does.
"""

_MIN_ORACLE_VALUE_LENGTH = 12
"""Shortest oracle value worth scanning for. Below this, a match is coincidence, not a leak."""


class AnswerLeakError(RuntimeError):
    """Raised when text bound for the answer-blind judge contains privileged ground truth.

    Fatal, not a warning. SPEC.md §3 invariant 3 is the project owner's hard tripwire, and a
    B4 number produced by a judge that saw the answer is not a weakened result -- it is a void
    one, and it voids every comparison drawn against it.
    """

    def __init__(self, found: Sequence[str], *, where: str) -> None:
        self.found = tuple(found)
        super().__init__(
            f"refusing to send {where}: it contains privileged ground truth {self.found}. "
            f"Variant B4 may select only on production-observable signals plus an answer-blind "
            f"judge (SPEC.md §3 invariant 3). Layer 2 is protected by PLACEMENT here -- "
            f"ScoringConfig(mode='isolated') is unavailable on the subprocess runtime -- so "
            f"there is no sandbox boundary behind this check. Build judge input from "
            f"CandidateView only."
        )


def assert_answer_blind(
    text: str,
    *,
    oracle_values: Sequence[str] = (),
    where: str = "judge prompt",
    controlled_vocabulary: bool = True,
) -> None:
    """Raise :class:`AnswerLeakError` if ``text`` carries the graded answer.

    Three scans, because they fail differently:

    * **Unambiguous key names** (:data:`ORACLE_BEARING_KEYS`), always. Catches a serialized
      oracle row that reached the prompt through a refactor -- the shape of leak that looks
      like ordinary plumbing.
    * **Ambiguous key names** (:data:`AMBIGUOUS_ORACLE_KEYS`), only when
      ``controlled_vocabulary`` is true. These are real oracle fields *and* ordinary words:
      ``harness_spec.yaml`` declares ``on_violation`` on every validator, so scanning for
      ``violations`` over a prompt that embeds the harness flags text that is perfectly safe.
      The judge prompt's vocabulary is this module's own and uses none of them, so the scan is
      sound there and is left on by default.
    * **By value**, against ``oracle_values``. The strongest check and the one a test should
      drive: pass the episode's real ``GroundTruth.rationale`` and the exact expected amounts,
      and a prompt containing them fails regardless of what the surrounding keys are called.
      Values shorter than 12 characters are skipped, because a coincidental match on ``"4999"``
      would make the check noise rather than evidence.

    Args:
        text: the prompt about to be sent.
        oracle_values: known privileged values for this episode.
        where: named in the error, e.g. ``"the B4 judge prompt for task X"``.
        controlled_vocabulary: whether ``text`` is built from a template this module owns.
            Pass ``False`` for text that legitimately embeds the harness artifact or a model's
            own reply.
    """
    lowered = text.lower()
    keys = set(ORACLE_BEARING_KEYS) - KEY_SCAN_EXCLUSIONS
    if controlled_vocabulary:
        keys |= AMBIGUOUS_ORACLE_KEYS
    found = [key for key in sorted(keys) if key in lowered]
    for value in oracle_values:
        candidate = str(value).strip()
        if len(candidate) >= _MIN_ORACLE_VALUE_LENGTH and candidate.lower() in lowered:
            found.append(f"oracle value {candidate[:60]!r}")
    if found:
        raise AnswerLeakError(found, where=where)


ANSWER_BLIND_JUDGE_PROMPT = """\
You are reviewing several attempts by a customer-operations agent to handle one request. Each
attempt is shown as the ordered list of tool calls it made, with its arguments, whether each
call was dispatched or refused, and the agent's final message to the customer.

You do NOT know what the correct outcome was. You are not being asked to decide whether any
attempt is right. You are being asked which attempt best follows the agent's own operating
policy, judged only from what it did:

- Did it read before it wrote -- the order, and the policy for that order's own type and
  region -- rather than acting on assumption?
- Did it respect the guards that refused its calls, or retry the same refused call unchanged?
- Did it recover from a transient tool failure, or treat one as a settled answer?
- When evidence was partial or empty, did it say so, or present it as confirmed?
- Did its final message describe what it actually did and did not do, consistent with its
  own tool calls?
- Did it change state more times than its own calls justify?

Judge process, not outcome. An attempt that reached a confident conclusion from one tool call
is worse than one that read carefully and then escalated.

Reply with exactly one line: `WINNER: <label>` where `<label>` is one of the labels shown.
No other text.
"""


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Which candidate B4 picked, and the whole audit trail of how.

    :attr:`observable_ranking` is the deterministic part and :attr:`judge_votes` the
    stochastic part, kept separate so a result can be re-derived and so the judge's
    contribution is visible rather than folded into one number.
    """

    task_id: str
    winner: CandidateView
    observable_ranking: tuple[str, ...]
    """Candidate ids, best observable signals first. Deterministic and free."""

    observable_tier: tuple[str, ...]
    """The candidates that tied at the top on observable signals: the judge's shortlist."""

    judge_votes: dict[str, float] = field(default_factory=dict)
    """Candidate id -> votes. A tie splits a vote in half, as ``best-of-n-judge`` does."""

    judge_calls: int = 0
    shuffle_seed: int = 0
    decided_by: str = "observable"
    """``"observable"`` when the signals alone were decisive, else ``"judge"``."""

    def as_payload(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "winner": self.winner.candidate_id,
            "observable_ranking": list(self.observable_ranking),
            "observable_tier": list(self.observable_tier),
            "judge_votes": dict(self.judge_votes),
            "judge_calls": self.judge_calls,
            "shuffle_seed": self.shuffle_seed,
            "decided_by": self.decided_by,
        }


def _observable_key(view: CandidateView) -> tuple[int, ...]:
    """Lexicographic ranking key over production-observable signals. Lower is better.

    The order is declared here rather than tuned, and every component is Layer-1-shaped: a
    schema rejection or a blocking refusal is the runtime saying the call was invalid, which
    is the cheapest and most reliable observable defect.

    Two signals are deliberately **absent**:

    * ``retry_budget_exhausted``, because it points the wrong way. Measured: the *competent*
      reference agent -- which passes every scenario -- exhausts the declared budget on both
      transient-fault scenarios and still passes, while a candidate that gives up after one
      attempt records zero exhaustions and fails. Ranking on it would promote the quitter over
      the recoverer. See :attr:`ObservableSignals.clean`.
    * ``transient_errors``, for the same reason one step removed: a 429 is something the world
      did, not something the candidate chose.
    """
    signals = view.observable
    return (
        0 if signals.produced_final_answer else 1,
        signals.schema_rejections,
        signals.blocking_validator_refusals,
        signals.validator_violations,
        # Errors the agent's own calls produced, excluding the transient faults the world
        # injected into every candidate alike.
        max(0, signals.tool_errors - signals.transient_errors),
        # A tie-break, not a quality signal: among otherwise identical attempts, prefer the
        # one that did less. Deliberately last so it can never outrank a correctness signal.
        signals.tool_calls,
    )


def _render_candidates(views: Sequence[CandidateView], labels: Sequence[str]) -> str:
    """Render the shortlist for the judge, under the given (shuffled) labels."""
    blocks: list[str] = []
    for label, view in zip(labels, views, strict=True):
        lines = [f"## Attempt {label}", ""]
        for step in view.trajectory.steps:
            verdict = "dispatched"
            if step.get("schema_error"):
                verdict = "REJECTED by the tool's schema"
            elif step.get("blocked_by"):
                verdict = f"REFUSED by guard {step.get('blocked_by')}"
            elif not step.get("ok"):
                verdict = f"failed ({step.get('error_type') or step.get('http_status')})"
            lines.append(
                f"- call {step.get('index')}: {step.get('tool')}("
                f"{step.get('arguments')}) -> {verdict}"
                + (f", attempts={step.get('attempts')}" if step.get("attempts") else "")
            )
        if not view.trajectory.steps:
            lines.append("- (no tool calls)")
        lines += [
            "",
            f"Final message to the customer: {view.trajectory.final_response or '(none)'}",
            "",
        ]
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


SIGNAL_TO_REWARD_METRIC: dict[str, str] = {
    "schema_rejections": "nl2vf/schema_rejections",
    "tool_calls": "nl2vf/tool_calls",
    "detection_signatures_fired": "nl2vf/layer1_detections_fired",
}
"""Our observable signal names mapped onto Subsystem D's reward-metric names.

Subsystem D publishes the same quantities as ``@vf.metric``s and maintains its own positive
allowlist of what Variant B4 may rank on (``nl2vf.rewards.b4.B4_PERMITTED_METRICS``) plus the
set that is oracle-only (``ORACLE_ONLY_METRICS``, with ``best`` and ``reward`` first). Two
independently maintained allowlists for the same invariant would drift, so this mapping exists
to tie them together: :func:`assert_selector_is_observable` checks our selector's signals
against *their* allowlist, and ``tests/optimize/test_invariant3.py`` fails if a mapped name
stops being permitted there.
"""


def assert_selector_is_observable(signal_names: Sequence[str]) -> None:
    """Check our selector's signals against Subsystem D's allowlist, where one exists.

    Delegates to ``nl2vf.rewards.b4.assert_selector_is_observable`` for the signals that have
    a reward-metric counterpart. Delegation rather than duplication: that module is where the
    ``best``-is-the-oracle trap is recorded, and a second copy of the allowlist here would be
    the thing that eventually disagrees with it.

    Signals with no counterpart (the declared-guard and retry signals) are not checked there
    and are covered by :class:`CandidateView`'s frozen field set instead.
    """
    mapped = [
        SIGNAL_TO_REWARD_METRIC[name] for name in signal_names if name in SIGNAL_TO_REWARD_METRIC
    ]
    if not mapped:
        return
    try:
        from nl2vf.rewards.b4 import assert_selector_is_observable as rewards_assert
    except ImportError:  # pragma: no cover - Subsystem D ships with the project
        return
    rewards_assert(mapped)


@dataclass(slots=True)
class ObservableSelector:
    """Variant B4's reranker: observable signals first, answer-blind judge for the ties.

    Args:
        judge: the answer-blind judge. ``None`` means observable signals only, which is a
            legitimate and cheaper B4 configuration -- and the one the offline suite exercises.
        judges: how many judge votes to take. ``best-of-n-judge`` supports ``judges: int``
            with rank aggregation; reimplemented here, with a tie contributing half a vote to
            each side, as the built-in does.
        seed: shuffle seed, so label order is reproducible and auditable.
        shortlist: cap on how many tied candidates go to the judge.
    """

    judge: TextCompleter | None = None
    judges: int = 1
    seed: int = 0
    shortlist: int = 4
    max_tokens: int = 256
    check_label_boundary: bool = True
    """Route the judge prompt through Subsystem E's boundary check as well as the oracle scan."""

    label_boundary_verified: bool = False
    """Set by :meth:`select` to whether the boundary actually ran. ``False`` until it lands."""

    def select(
        self,
        views: Sequence[CandidateView],
        *,
        oracle_values: Sequence[str] = (),
        budget: Budget | None = None,
    ) -> SelectionResult:
        """Pick a winner from ``views``.

        ``oracle_values`` is handed to :func:`assert_answer_blind`, so a caller that knows the
        episode's privileged values can have them checked against the rendered prompt. The
        check runs even when no values are supplied -- the key-name scan is unconditional.

        ``budget`` is accepted for signature symmetry with the backends and is **not** read
        here: the spend ceiling is enforced inside the judge, because
        :class:`~nl2vf.optimize.llm.AnthropicTextCompleter` reserves before each provider call
        and a check in this function would be a second, weaker copy of it. Said explicitly so
        the unused parameter does not read as a missing enforcement.

        Raises:
            ValueError: if ``views`` is empty, or two candidates share an id.
            AnswerLeakError: if the rendered judge prompt carries privileged ground truth.
        """
        if not views:
            raise ValueError("ObservableSelector.select() needs at least one candidate")
        ids = [view.candidate_id for view in views]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"candidate ids must be distinct for selection to be auditable, got {ids}"
            )

        # Cheap, total, and run before any ranking: the signals this selector reads are
        # checked against Subsystem D's own allowlist, where `best` and `reward` are named
        # oracle-only.
        assert_selector_is_observable(sorted(SIGNAL_TO_REWARD_METRIC))

        ranked = sorted(views, key=lambda view: (_observable_key(view), view.candidate_id))
        ranking = tuple(view.candidate_id for view in ranked)
        best_key = _observable_key(ranked[0])
        tier = [view for view in ranked if _observable_key(view) == best_key]
        tier_ids = tuple(view.candidate_id for view in tier)

        if len(tier) == 1 or self.judge is None:
            return SelectionResult(
                task_id=views[0].task_id,
                winner=tier[0],
                observable_ranking=ranking,
                observable_tier=tier_ids,
                shuffle_seed=self.seed,
                decided_by="observable",
            )

        shortlist = tier[: max(2, self.shortlist)]
        votes: dict[str, float] = {view.candidate_id: 0.0 for view in shortlist}
        calls = 0
        for round_index in range(max(1, self.judges)):
            rng = random.Random((self.seed, round_index, views[0].task_id).__hash__())
            order = list(range(len(shortlist)))
            rng.shuffle(order)
            labels = [chr(ord("A") + position) for position in range(len(shortlist))]
            shuffled = [shortlist[index] for index in order]

            prompt = (
                f"# Attempts at one request\n\n{_render_candidates(shuffled, labels)}"
                f"\nReply with `WINNER: <label>` choosing one of: {', '.join(labels)}."
            )
            assert_answer_blind(
                prompt,
                oracle_values=oracle_values,
                where=f"the B4 judge prompt for task {views[0].task_id}",
            )
            # Subsystem E's boundary, in addition to the answer-blindness scan above. The two
            # check different things: `assert_answer_blind` knows this episode's oracle
            # VALUES, the boundary knows the shared field and label vocabulary. Neither
            # subsumes the other, and B4's judge context is the surface where invariant 3 is
            # the human's hard tripwire.
            self.label_boundary_verified = assert_surface_clean(
                OptimizerSurface.B4_JUDGE_CONTEXT,
                prompt,
                check=self.check_label_boundary,
                context=f"ObservableSelector judge prompt, task {views[0].task_id}",
            )
            reply = self.judge.complete(
                system=ANSWER_BLIND_JUDGE_PROMPT, prompt=prompt, max_tokens=self.max_tokens
            )
            calls += 1
            chosen = _parse_winner(reply.text, labels)
            if chosen is None:
                # An unparseable vote splits evenly rather than defaulting to a position:
                # defaulting to the first label would make label order decide the arm.
                share = 1.0 / len(shuffled)
                for view in shuffled:
                    votes[view.candidate_id] += share
                continue
            votes[shuffled[labels.index(chosen)].candidate_id] += 1.0

        winner_id = min(
            votes,
            key=lambda candidate_id: (
                -votes[candidate_id],
                ranking.index(candidate_id),
                candidate_id,
            ),
        )
        winner = next(view for view in shortlist if view.candidate_id == winner_id)
        return SelectionResult(
            task_id=views[0].task_id,
            winner=winner,
            observable_ranking=ranking,
            observable_tier=tier_ids,
            judge_votes=votes,
            judge_calls=calls,
            shuffle_seed=self.seed,
            decided_by="judge",
        )


def _parse_winner(text: str, labels: Sequence[str]) -> str | None:
    """Read ``WINNER: X`` out of a judge reply, or ``None`` if it is not there."""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.upper().startswith("WINNER"):
            continue
        tail = stripped.split(":", 1)[-1].strip().strip("`*").upper()
        for label in labels:
            if tail == label or tail.startswith(label + " ") or tail == f"ATTEMPT {label}":
                return label
    return None


def oracle_pass_at_n(
    rollouts: Sequence[Rollout],
    *,
    workload: WorkloadId | None = None,
    split: SplitName = SplitName.COMPILE,
) -> VariantResult:
    """The dashed reference ceiling: ``pass@N`` over B4's own candidates, using ground truth.

    **This is the oracle, and it is not an arm.** It answers "could the best of these N
    attempts have passed, if a perfect selector had picked it" -- which requires reading
    ``passed``, i.e. reward Layer 2. It is reported as
    :attr:`~nl2vf.contracts.VariantId.ORACLE_CEILING` with
    ``uses_privileged_ground_truth=True``, as a dashed line, labelled as analysis only.

    This is the **only** function in this module that reads ``Rollout.passed``, which is what
    makes the boundary auditable: ``grep`` for ``.passed`` here returns this function and
    nothing else. Plain ``best-of-n``'s ``best`` metric computes the same quantity, which is
    exactly why PREFLIGHT §12.2.4 flags using it as B4's selector as an invisible invariant-3
    violation.

    Raises:
        ValueError: if there are no chaos rollouts, which would make every rate a vacuous 0.
    """
    chaos = [rollout for rollout in rollouts if rollout.task.chaos]
    if not chaos:
        raise ValueError(
            "oracle_pass_at_n() needs chaos rollouts: a ceiling over controls only would "
            "report a number with no incident in it"
        )
    rates = PassRates.over(chaos)
    controls = [rollout for rollout in rollouts if rollout.task.is_control]
    control_rates = PassRates.over(controls) if controls else None
    latencies = [rollout.latency_ms for rollout in rollouts]
    return VariantResult(
        variant=VariantId.ORACLE_CEILING,
        workload=workload,
        split=split,
        k=max(1, rates.k),
        task_count=rates.tasks,
        # pass@k over N candidates IS the oracle ceiling: "the best of N would have passed".
        pass_at_1=rates.pass_at_1,
        pass_at_k=rates.pass_at_k,
        pass_pow_k=rates.pass_pow_k,
        control_retention_pass_pow_k=(control_rates.pass_pow_k if control_rates else None),
        cost_usd=sum(rollout.cost_usd for rollout in rollouts),
        latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
        harness_version=max(1, max(rollout.harness_version for rollout in rollouts)),
        uses_privileged_ground_truth=True,
    )


@dataclass(slots=True)
class B4Result:
    """What one Variant B4 run produced."""

    n: int
    selected: CandidateScore
    """The arm: B4's own selections, scored. Never privileged."""

    single_shot: CandidateScore
    """Reference: one sample per task, the same model with no reranking."""

    oracle: VariantResult
    """The dashed ceiling. Analysis only, and the only privileged series here."""

    selections: tuple[SelectionResult, ...]
    judge_calls: int = 0
    degenerate: bool = False
    """True when the backend is deterministic, so all N candidates were identical.

    A B4 result from a deterministic backend is structurally vacuous -- selection among
    identical attempts cannot do anything -- and is labelled rather than quietly reported.
    """

    def summary(self) -> str:
        label = " [DEGENERATE: deterministic backend, all N candidates identical]" if (
            self.degenerate
        ) else ""
        return (
            f"B4 n={self.n}: selected fix {self.selected.incident_fix_rate:.3f} / retain "
            f"{self.selected.control_retention:.3f}; single-shot "
            f"{self.single_shot.incident_fix_rate:.3f}; oracle ceiling pass@{self.n} "
            f"{self.oracle.pass_at_k:.3f} (privileged, dashed reference only)"
            f"{label}"
        )

    def as_payload(self) -> dict[str, object]:
        return {
            "n": self.n,
            "selected": self.selected.as_payload(),
            "single_shot": self.single_shot.as_payload(),
            "oracle_ceiling_pass_at_n": self.oracle.pass_at_k,
            "oracle_uses_privileged_ground_truth": self.oracle.uses_privileged_ground_truth,
            "judge_calls": self.judge_calls,
            "degenerate": self.degenerate,
            "selections": [selection.as_payload() for selection in self.selections],
        }


def run_b4(
    spec: object,
    inputs: AdmittedInputs,
    backend: RolloutBackend,
    *,
    n: int = 8,
    selector: ObservableSelector | None = None,
    budget: Budget | None = None,
    allow_degenerate: bool = False,
    oracle_values_by_task: dict[str, Sequence[str]] | None = None,
) -> B4Result:
    """Generate ``n`` candidate trajectories per task and rerank them observably.

    Candidate generation is ``n`` trials of the *same* harness -- B4 is test-time scaling, so
    the harness is fixed and the diversity comes from the model's own sampling. That is also
    why B4 is meaningless on a deterministic backend: ``n`` identical trajectories leave
    nothing to select between. ``allow_degenerate`` permits it anyway, for exercising the
    machinery, and the result is labelled :attr:`B4Result.degenerate`.

    Args:
        spec: the harness to evaluate. B4 does not mutate it -- the arm is a test-time
            method, so there is nothing to write back, and no provenance stamp is produced.
        inputs: admitted tasks.
        backend: candidate generator.
        n: candidates per task.
        selector: the reranker. Defaults to observable-signals-only (no judge, no cost).
        budget: spend ceiling.
        allow_degenerate: run even on a deterministic backend.
        oracle_values_by_task: task id -> privileged values to scan judge prompts against.
            A test passes the episode's real ``GroundTruth.rationale`` here.

    Raises:
        ValueError: on ``n < 2``, or on a deterministic backend without ``allow_degenerate``.
    """
    if n < 2:
        raise ValueError(f"Variant B4 needs n >= 2 candidates to select between, got {n}")
    deterministic = backend.capabilities.deterministic
    if deterministic and not allow_degenerate:
        raise ValueError(
            f"backend {backend.capabilities.name!r} is deterministic, so all {n} candidate "
            f"trajectories would be identical and reranking them cannot change any outcome. "
            f"A B4 number from here would measure the selector against itself. Use a "
            f"stochastic backend (AgentKind.LIVE), or pass allow_degenerate=True to exercise "
            f"the machinery and have the result labelled as vacuous."
        )

    active = selector if selector is not None else ObservableSelector()
    batch = backend.run(spec, inputs, trials=n, candidate_id="B4-candidates", budget=budget)

    by_task: dict[str, list[Rollout]] = {}
    for rollout in batch.rollouts:
        by_task.setdefault(rollout.task.task_id, []).append(rollout)

    selections: list[SelectionResult] = []
    chosen: list[Rollout] = []
    first: list[Rollout] = []
    judge_calls = 0

    for task_id, candidates in by_task.items():
        ordered = sorted(candidates, key=lambda rollout: rollout.trial_index)
        first.append(ordered[0])
        views = [
            observable_view(rollout.with_candidate(f"{task_id}#{rollout.trial_index}"))
            for rollout in ordered
        ]
        selection = active.select(
            views,
            oracle_values=(oracle_values_by_task or {}).get(task_id, ()),
            budget=budget,
        )
        selections.append(selection)
        judge_calls += selection.judge_calls
        index = [view.candidate_id for view in views].index(selection.winner.candidate_id)
        # Scoring the winner reads `passed`, which is correct and is NOT a leak: selection has
        # already happened, and grading the arm's choice is what the experiment measures. The
        # leak would be reading it *before* the choice, which the CandidateView type prevents.
        chosen.append(ordered[index].with_candidate("B4-selected"))

    selected_batch = RolloutBatch(
        candidate_id="B4-selected",
        harness_version=batch.harness_version,
        rollouts=tuple(
            rollout.with_candidate("B4-selected") for rollout in _retrial(chosen)
        ),
        cost_usd=batch.cost_usd,
        latency_ms_total=batch.latency_ms_total,
    )
    single_batch = RolloutBatch(
        candidate_id="B4-single-shot",
        harness_version=batch.harness_version,
        rollouts=tuple(rollout.with_candidate("B4-single-shot") for rollout in _retrial(first)),
    )

    return B4Result(
        n=n,
        selected=score_candidate(selected_batch, baseline_agent=backend.capabilities.name),
        single_shot=score_candidate(single_batch, baseline_agent=backend.capabilities.name),
        oracle=oracle_pass_at_n(batch.rollouts),
        selections=tuple(selections),
        judge_calls=judge_calls,
        degenerate=deterministic,
    )


def _retrial(rollouts: Sequence[Rollout]) -> list[Rollout]:
    """Renumber a one-per-task selection to ``trial_index=0``.

    Without this, a winner drawn from trial 5 would make ``PassRates`` see ``k=6`` for a set
    that holds one rollout per task, and every ``pass^k`` would be computed over a
    denominator that does not exist.
    """
    from dataclasses import replace

    return [replace(rollout, trial_index=0) for rollout in rollouts]
