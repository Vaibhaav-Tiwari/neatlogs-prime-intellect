"""Neatlogs Experiments bridge: the Python task file ``neatlogs evals run`` executes.

SPEC.md §6 asked for a JavaScript ``bench/eval-task.mjs`` plus a localhost HTTP hop, on the
premise that ``neatlogs evals run`` can only execute a JS module. §9.10 (PREFLIGHT §8.3, §9.13)
disproved the premise: the CLI branches on ``extname(file) === ".py"`` and runs Python task
files through ``neatlogs.evals.cli:main``, which requires the same module-level
``task(input, context)`` callable. The JS path is in fact the *weaker* one -- it gates on
``sdk.LOCAL_ROUND_TRACKING_VERSION !== 1`` and the published JS SDK v1.1.31 reports
``undefined``, so ``--experiment``/``--round`` raise ``SDK_ROUND_TRACKING_UNAVAILABLE``. The
Python runner has no such gate. So this module is the bridge, and there is no ``.mjs``.

Invocation (see :func:`invocation_command` for the exact argv)::

    neatlogs evals run bench/eval_task.py \\
      --dataset <dataset> --label <label> \\
      --form-version-id <uuid> --evaluator-id <uuid> --trials 5

What this bridge is *for*, and what it is not
---------------------------------------------

**Neatlogs Experiments is a receipts and registry layer here, not the source of the verdict.**
The verdict §6 asks for (``B wins`` / ``Keep A`` / ``Tie``) depends on quality gates
(``new_failures``, ``pass_rate(question)``, ``delta(question)``) that need saved question pass
rules the public API cannot configure -- they return ``UNCONFIGURED_PASS_RULE`` rather than a
false pass. Only ``cost_per_item`` and ``error_rate`` are usable programmatically. So the
numbers come from :mod:`bench.run_matrix`, locally, under an explicit and recorded denominator
policy, and this bridge registers them with their receipts. See ``bench/README.md`` for the
full §9.11 mapping proposal and the reasoning behind each part of it.

Two hard constraints the design has to respect
-----------------------------------------------

**A round has exactly two variants, ``A`` and ``B``.** The identity is
``{experimentId, roundId, variant: enum["A","B"], attempt: 1..100}``, so the five §6 arms plus
an oracle reference cannot be one round's variants. :data:`PAIRWISE_ROUNDS` maps them onto four
A-vs-B rounds against a single frozen baseline.

**Nothing privileged may be uploaded.** ``EvalContext.expected`` and ``metadata`` are
graded-side data that the runner transmits, and Layer 2 is protected by *placement alone*
(``RootlessBackend.SUPPORTS_TASK_IMAGES`` is ``False``). So everything leaving this module
passes :func:`bench.holdout.assert_no_oracle_fields` first. Uploading a ``rationale`` would put
a prose statement of the correct answer into a hosted dataset.

Status: **runnable but not yet runnable here.** ``evals run`` requires ``--form-version-id``
and at least one ``--evaluator-id``, both UUIDs that must already exist in the project, plus a
long-lived ``neatlogs local connect`` session. Those need human OAuth we do not hold
(PREFLIGHT §10.1, §10.2). :func:`preflight` reports exactly what is missing rather than
failing somewhere less informative.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.holdout import assert_no_oracle_fields, propagation_safe_episode_rows
from bench.worker_server import (
    RecordedExecutor,
    RolloutRequest,
    VariantRegistry,
    VariantWorker,
)
from nl2vf.contracts import EXPERIMENTAL_VARIANTS, VariantId

__all__ = [
    "PAIRWISE_ROUNDS",
    "BridgeNotConfiguredError",
    "RoundMapping",
    "TaskInput",
    "configure",
    "invocation_command",
    "preflight",
    "round_for",
    "task",
]


class BridgeNotConfiguredError(RuntimeError):
    """Raised when ``task()`` is called before :func:`configure` has supplied a worker.

    ``neatlogs evals run`` imports this module and calls ``task`` directly, so the module has
    to carry its own state. Raising here beats defaulting to something: a task file that
    silently evaluated a stand-in harness would upload results attributed to an arm that never
    ran.
    """


@dataclass(frozen=True, slots=True)
class RoundMapping:
    """One A/B round: the frozen baseline in slot ``A``, one experimental arm in slot ``B``."""

    round_label: str
    variant_a: VariantId
    variant_b: VariantId

    def slot_for(self, variant: VariantId) -> str:
        if variant is self.variant_a:
            return "A"
        if variant is self.variant_b:
            return "B"
        raise ValueError(
            f"variant {variant.value} is in neither slot of round {self.round_label!r} "
            f"({self.variant_a.value} vs {self.variant_b.value})"
        )


PAIRWISE_ROUNDS: tuple[RoundMapping, ...] = tuple(
    RoundMapping(round_label=f"A-vs-{arm.value}", variant_a=VariantId.A, variant_b=arm)
    for arm in EXPERIMENTAL_VARIANTS
    if arm is not VariantId.A
)
"""The §6 five-way matrix expressed as four A/B rounds of one experiment.

Baseline A occupies slot ``A`` of every round and is **measured once**, then referenced four
times. The alternative -- re-running A per round -- produces four different baseline numbers
for the same arm, which means every reported delta is against a different denominator and the
headline "Variant A" figure is ambiguous. It also quadruples the baseline's share of the
budget. One measurement referenced four times is both cheaper and the more honest of the two,
provided it is labelled as such, which is why :func:`round_for` exists rather than a bare dict.

The oracle ceiling is deliberately **not** a round and **not** a slot. Putting it in slot ``B``
would make the platform emit a ``B wins`` verdict for a series that is not an arm (SPEC.md §3
invariant 3). It is attached to the B4 round as an annotation instead.
"""


def round_for(variant: VariantId) -> RoundMapping:
    """The round in which ``variant`` is the B slot.

    Raises:
        ValueError: for :attr:`VariantId.A` (it is the comparator in every round, not the
            subject of any) and for :attr:`VariantId.ORACLE_CEILING` (not an arm).
    """
    if variant is VariantId.ORACLE_CEILING:
        raise ValueError(
            "the oracle pass@N ceiling is not an experimental arm and has no round: it is a "
            "post-hoc rescoring of Variant B4's candidates with the withheld Layer 2 "
            "assertions, reported as a dashed reference line (SPEC.md §6, §3 invariant 3)"
        )
    if variant is VariantId.A:
        raise ValueError(
            "Variant A is the comparator in every round rather than the subject of one; it is "
            "measured once and referenced by all four rounds"
        )
    for mapping in PAIRWISE_ROUNDS:
        if mapping.variant_b is variant:
            return mapping
    raise ValueError(f"no round maps variant {variant.value}")


@dataclass(frozen=True, slots=True)
class TaskInput:
    """What one dataset row must carry. Propagation-safe by construction.

    Every field here is on the MAY list of the Layer 2 placement rule: ids, scenario, seed,
    and which arm to run. The *prompt* is the task's own input, which the solver is supposed
    to see. Nothing derived from ground truth appears, and :func:`task` re-checks that before
    returning anything to the runner.
    """

    task_id: str
    variant: VariantId
    trial_index: int
    prompt: str
    scenario_id: str | None = None
    seed: int | None = None
    source_neatlogs_trace_id: str | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> TaskInput:
        try:
            return cls(
                task_id=str(payload["task_id"]),
                variant=VariantId(str(payload["variant"])),
                trial_index=int(payload.get("trial_index", 0)),
                prompt=str(payload.get("prompt", "")),
                scenario_id=payload.get("scenario_id"),
                seed=payload.get("seed"),
                source_neatlogs_trace_id=payload.get("source_neatlogs_trace_id"),
            )
        except KeyError as exc:
            raise ValueError(
                f"dataset row is missing {exc.args[0]!r}; bench.eval_task needs at least "
                f"task_id and variant to know which arm to run on which task"
            ) from exc


_WORKER: VariantWorker | None = None
_ROUND_LABEL: str | None = None


def configure(worker: VariantWorker, *, round_label: str | None = None) -> None:
    """Install the worker ``task()`` will drive. Call before ``neatlogs evals run`` imports this.

    In practice this happens in a small wrapper module, or by setting
    ``NL2VF_BENCH_ROLLOUTS`` so :func:`_worker_from_env` can build a replay worker.
    """
    global _WORKER, _ROUND_LABEL
    _WORKER = worker
    _ROUND_LABEL = round_label


def _worker_from_env() -> VariantWorker | None:
    """Build a replay worker from ``NL2VF_BENCH_ROLLOUTS`` / ``NL2VF_BENCH_VARIANTS``.

    Lets the bridge be exercised end to end against recorded rollouts, with no inference and
    no spend, which is the only way it can be tested before the OAuth blockers clear.
    ``NL2VF_BENCH_VARIANTS`` is ``A=path,B1=path,...``.
    """
    rollouts_path = os.environ.get("NL2VF_BENCH_ROLLOUTS")
    variants_spec = os.environ.get("NL2VF_BENCH_VARIANTS")
    if not rollouts_path or not variants_spec:
        return None

    from bench.run_matrix import load_jsonl
    from nl2vf.contracts import RolloutResult

    paths = {}
    for pair in variants_spec.split(","):
        name, _, raw = pair.partition("=")
        paths[VariantId(name.strip())] = Path(raw.strip())
    rollouts = [RolloutResult.model_validate(row) for row in load_jsonl(rollouts_path)]
    return VariantWorker(VariantRegistry.from_paths(paths), RecordedExecutor(rollouts))


def task(input: Any, context: Any = None) -> dict[str, Any]:  # noqa: A002 - SDK signature
    """Run one holdout rollout. The callable ``neatlogs evals run`` requires.

    Args:
        input: the dataset row -- see :class:`TaskInput`.
        context: ``EvalContext(expected, metadata, trial, params, metrics)``. **Only
            ``trial`` is read.** ``expected`` is the graded answer, and a task body that
            consulted it would be scoring itself; it is ignored here deliberately and
            explicitly rather than by omission.

    Returns:
        A propagation-safe result dict. Checked with
        :func:`bench.holdout.assert_no_oracle_fields` before it is returned, because whatever
        this function returns is uploaded.

    Raises:
        BridgeNotConfiguredError: if no worker has been installed.
    """
    worker = _WORKER or _worker_from_env()
    if worker is None:
        raise BridgeNotConfiguredError(
            "bench.eval_task has no worker. Call bench.eval_task.configure(worker) from a "
            "wrapper module, or set NL2VF_BENCH_ROLLOUTS and NL2VF_BENCH_VARIANTS to replay "
            "recorded rollouts. Refusing to evaluate a stand-in harness: the results would "
            "be uploaded under an arm that never ran (SPEC.md §3 invariant 1)."
        )

    payload = input if isinstance(input, dict) else getattr(input, "__dict__", {})
    parsed = TaskInput.from_payload(dict(payload))
    trial_index = parsed.trial_index
    if context is not None and getattr(context, "trial", None) is not None:
        # `--trials 5` supplies k; the dataset row need not encode it.
        trial_index = max(int(context.trial) - 1, 0)

    result = worker.run(
        RolloutRequest(
            variant=parsed.variant,
            task_id=parsed.task_id,
            trial_index=trial_index,
        )
    )
    mapping = (
        None if parsed.variant is VariantId.A else round_for(parsed.variant)
    )
    output = {
        "task_id": result.task_id,
        "variant": result.variant.value,
        "round_label": _ROUND_LABEL or (mapping.round_label if mapping else None),
        "ab_slot": "A" if parsed.variant is VariantId.A else "B",
        "trial_index": result.trial_index,
        "passed": result.passed,
        "reward": result.reward,
        "cost_usd": result.cost_usd,
        "latency_ms": result.latency_ms,
        "harness_version": result.harness_version,
        "seed": parsed.seed,
        "source_neatlogs_trace_id": parsed.source_neatlogs_trace_id,
    }
    # Whatever this returns is transmitted to a hosted project. Layer 2 is protected by
    # placement alone, so the check runs on the way out rather than being assumed.
    assert_no_oracle_fields(output, context="bench.eval_task.task() upload payload")
    return output


def dataset_rows(
    tasks: Any, *, variant: VariantId, prompts: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Build propagation-safe dataset rows for one arm from a holdout task index.

    ``prompts`` maps task id to the replayed user request. Absent, the row carries an empty
    prompt and the worker is expected to source it from the compiled task -- which is the
    normal case, since the prompt lives in the compiled ``TaskSpec``.

    **No scenario label is uploaded.** These rows go to a hosted dataset the eval runs over
    and Variant B4's answer-blind judge reads candidate traces from, so a scenario name here
    would be the failure mode in plain text on a solver-visible surface --
    ``refund_window_boundary_day_31`` states the answer. The row carries ``task_id``, which is
    the join key and the only identifier anything downstream needs; the readable name stays in
    the local report, which is a human artifact.
    """
    rows = [
        {
            "task_id": item.task_id,
            "variant": variant.value,
            "trial_index": 0,
            "prompt": (prompts or {}).get(item.task_id, ""),
            "seed": item.seed,
            "source_neatlogs_trace_id": item.source_neatlogs_trace_id,
        }
        for item in tasks
    ]
    assert_no_oracle_fields(rows, context="bench.eval_task.dataset_rows")
    return rows


def safe_metadata(episode_row: dict[str, Any]) -> dict[str, Any]:
    """Project an episode-manifest row for upload as dataset metadata.

    A thin alias for :func:`bench.holdout.propagation_safe_episode_rows` on one row, provided
    so the bridge has an obvious right answer at the point where it is tempting to attach
    "just a bit more context" to an uploaded row.
    """
    [safe] = propagation_safe_episode_rows([episode_row])
    return safe


def invocation_command(
    *,
    dataset: str,
    label: str,
    form_version_id: str,
    evaluator_ids: list[str],
    trials: int = 5,
    task_file: str = "bench/eval_task.py",
) -> list[str]:
    """The exact ``neatlogs evals run`` argv, with the required options.

    ``--dataset`` and ``--label`` are required, and the CLI refuses to load the task without
    **both** ``--form-version-id`` and at least one ``--evaluator-id`` (1--20 UUIDs). All of
    them must already exist in the project.

    ``--trace-evidence`` is deliberately absent: the Python path rejects it
    (``if (python && options.traceEvidence) invalidArguments()``), so including it would make
    every invocation fail.

    Raises:
        ValueError: if no evaluator id is supplied, or more than 20 are.
    """
    if not 1 <= len(evaluator_ids) <= 20:
        raise ValueError(
            f"neatlogs evals run requires between 1 and 20 evaluator ids, got "
            f"{len(evaluator_ids)}; `_validate_grading` enforces exactly "
            f"{{formVersionId, evaluatorIds}}"
        )
    argv = [
        "neatlogs",
        "evals",
        "run",
        task_file,
        "--dataset",
        dataset,
        "--label",
        label,
        "--form-version-id",
        form_version_id,
    ]
    for evaluator in evaluator_ids:
        argv += ["--evaluator-id", evaluator]
    argv += ["--trials", str(trials)]
    return argv


def preflight() -> dict[str, Any]:
    """Report what the bridge still needs, instead of failing somewhere less informative.

    Every blocker here is a human action nobody on this side can perform (PREFLIGHT §10.1,
    §10.2), so the useful behaviour is a precise manifest of what is missing -- not an
    attempt that dies inside the CLI with a 401.
    """
    form_version = os.environ.get("NEATLOGS_FORM_VERSION_ID")
    evaluators = [e for e in os.environ.get("NEATLOGS_EVALUATOR_IDS", "").split(",") if e]
    dataset = os.environ.get("NEATLOGS_DATASET")

    blockers: list[str] = []
    if not form_version:
        blockers.append(
            "NEATLOGS_FORM_VERSION_ID is unset: `evals run` refuses to load the task without "
            "--form-version-id, and an evaluation form version is a dashboard action a human "
            "with `evaluation:write` must take (PREFLIGHT §10.2)."
        )
    if not evaluators:
        blockers.append(
            "NEATLOGS_EVALUATOR_IDS is unset: at least one evaluator UUID is required and "
            "must already exist in the project (PREFLIGHT §10.2)."
        )
    if not dataset:
        blockers.append("NEATLOGS_DATASET is unset: --dataset is required.")
    blockers.append(
        "`neatlogs local connect` must be running in a dedicated long-lived terminal for the "
        "duration of the rounds (PATCH /experiments/local-connection records the session). A "
        "one-shot command cannot satisfy this (PREFLIGHT §10.2)."
    )
    blockers.append(
        "The Public API is unreachable with the credentials we hold: 12 credential x carrier "
        "combinations tested, all 401. Human OAuth device-flow sign-in with the six scopes is "
        "required, and `--allow-file-credentials` is mandatory in these sandboxes "
        "(PREFLIGHT §10.1, SPEC.md §9.24)."
    )

    return {
        "ready": False,
        "blockers": blockers,
        "rounds": [
            {"label": m.round_label, "A": m.variant_a.value, "B": m.variant_b.value}
            for m in PAIRWISE_ROUNDS
        ],
        "oracle_ceiling": (
            "attached to the A-vs-B4 round as an annotation; never a slot, never a round "
            "(SPEC.md §3 invariant 3)"
        ),
        "verdict_source": (
            "bench.run_matrix, locally. Neatlogs quality gates (new_failures, "
            "pass_rate(question), delta(question)) need saved question pass rules the public "
            "API cannot configure and return UNCONFIGURED_PASS_RULE; only cost_per_item and "
            "error_rate are usable programmatically (PREFLIGHT §8.3)."
        ),
        "command_when_unblocked": shlex.join(
            invocation_command(
                dataset=dataset or "<dataset>",
                label="<round-label>",
                form_version_id=form_version or "<form-version-uuid>",
                evaluator_ids=evaluators or ["<evaluator-uuid>"],
            )
        ),
    }


if __name__ == "__main__":  # pragma: no cover - diagnostic entrypoint
    import json

    print(json.dumps(preflight(), indent=2))
