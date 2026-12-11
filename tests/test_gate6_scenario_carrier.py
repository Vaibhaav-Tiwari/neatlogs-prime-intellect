"""`TaskPlan` carries the opaque scenario id, and carries it rather than deriving it.

Gate 6 -- the Optimization Signal Band -- joins a compiled task to its k-seed
:class:`~nl2vf.contracts.ScenarioBaselineSummary` on ``scenario_id``. Without the key it
reports SKIPPED and the gauntlet runs six gates rather than seven, and SPEC §9.25's
denominator rule keys off that gate.

Two properties, and the second is the one that needed thought.

**Carried, not derived.** ``derive_scenario_id()`` in ``nl2vf.contracts`` is the single
authority, and ``scenario_id_violation()`` exists precisely so the extractor, the compiler and
the gauntlet can apply the rule without any of them restating it. A second derivation in the
compiler would be a fifth restatement of the kind just eliminated from this repository -- and
worse than a stylistic duplication, because two independently-derived keys that disagree
produce a join that silently matches nothing, which is indistinguishable from "no data".

**Opaque, and the readable alternative was available.** This is the same constraint #32 closed
on ``TaskData.description``, one level down in identifiers rather than fields:

* ``scenario_name`` is solver-unsafe -- ``refund_window_boundary_day_31`` states the failure
  mode outright, so an id built from it leaks into every compiled task id, uploaded dataset
  row and public Neatlogs receipt that quotes it;
* ``workflow_name`` is one value for an entire bundle, so joining on it would map every task
  to the same aggregate. Gate 6 would report a verdict rather than SKIP -- **worse** than the
  current hole, because inert is visible and mis-joined is not;
* ``episode_id_for()`` embeds the scenario name verbatim, so anything derived from it carries
  the leak.

All three are refused by the validator rather than left to judgement, which is what makes the
shortcut fail loudly instead of depending on the next person noticing.

Owner: Agent 3 (Subsystems C and D).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nl2vf.compiler.plan import TaskPlan
from nl2vf.contracts import (
    SCENARIO_ID_PATTERN,
    WorkloadId,
    derive_scenario_id,
    scenario_id_violation,
)
from tests.conftest import REPO_ROOT

CANONICAL = derive_scenario_id(
    workload=WorkloadId.OPS_SQL_AGENT, scenario_name="refund_window_boundary_day_31"
)


def _plans() -> list[TaskPlan]:
    paths = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/plans/*.json"))
    assert paths, "no compiled taskset is committed"
    return [TaskPlan.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]


def test_task_plan_has_a_scenario_id_carrier() -> None:
    """The field must exist, or Gate 6 cannot join at all."""
    assert "scenario_id" in TaskPlan.model_fields, (
        "TaskPlan carries no scenario_id, so Gate 6 cannot map a task to its k-seed "
        "aggregate and the gauntlet runs six gates rather than seven"
    )


#: Modules that legitimately CALL `derive_scenario_id`, enumerated so that derivation
#: happens *exactly* here rather than merely "not in the compiler".
#:
#: Each entry produces the AGGREGATE side of the Gate 6 join -- the
#: `ScenarioBaselineSummary` rows and the fixtures that stand in for them. That side has no
#: choice but to derive: `ScenarioBaselineSummary.scenario_id` is validated by
#: `scenario_id_violation()`, which rejects a readable name, so an aggregate can only be
#: constructed from a derived key.
DERIVATION_CALL_SITES: frozenset[str] = frozenset(
    {
        "nl2vf/validation/corpus.py",
        "nl2vf/validation/fixtures.py",
        "bench/holdout.py",
        "bench/taxonomy.py",
        # Workload 1 is where the key ORIGINATES, upstream of the extractor entirely.
        #
        # `episode.py` stamps it into the episode manifest, and the manifest is the authority
        # for mapping an id back to a scenario name -- `derive_scenario_id` deliberately ships
        # no reverse lookup and names the manifest as its home (SPEC.md §9.26). Nothing
        # upstream of the manifest exists to carry the key *from*, so deriving here is the
        # only option; the alternative would be a second derivation elsewhere, which is the
        # hole the checksum exists to detect.
        "workloads/ops_sql_agent/episode.py",
        # `prescreen.py` is an aggregate producer in the Gate 6 sense: the calibration funnel
        # is a per-scenario baseline record over k pilot seeds, which is precisely the
        # aggregate side the join reads. It derives rather than carries because screening runs
        # *before* any trace is emitted, so no extractor output exists yet.
        "workloads/ops_sql_agent/prescreen.py",
    }
)

#: Shipped packages, per `pyproject.toml`'s `packages`. Scanned together on purpose: the
#: original version of the guard below globbed `nl2vf/` alone, so `bench/` -- which is just
#: as much a shipped package, and which derives in two modules -- escaped by directory layout
#: rather than by any principle.
SHIPPED_PACKAGES: tuple[str, ...] = ("nl2vf", "workloads", "bench")


def _modules_calling_the_derivation(root: Path) -> set[str]:
    """Repo-relative paths under ``root`` containing a call to ``derive_scenario_id``."""
    found: set[str] = set()
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
                "derive_scenario_id"
            ):
                found.add(path.relative_to(REPO_ROOT).as_posix())
                break
    return found


def test_the_compiler_does_not_re_derive_the_scenario_id() -> None:
    """The compiler must call no derivation of its own.

    Source-level, because the property is about there being ONE authority rather than about
    any particular value: a compiler that computed its own key could agree with the extractor
    today and diverge silently tomorrow, and the join would then match nothing while looking
    exactly like an un-extracted corpus.

    **Scoped to ``nl2vf/compiler/`` specifically, and the scope is the point.** The first
    version globbed all of ``nl2vf/`` and so flagged the gauntlet's
    ``nl2vf/validation/{corpus,fixtures}.py``, which is wrong: the AGGREGATE side of the join
    *must* derive, because `ScenarioBaselineSummary.scenario_id` is validated by
    `scenario_id_violation()` and a readable key is rejected -- so forbidding every module
    under ``nl2vf/`` from deriving would make the aggregate side impossible to construct
    inside the package at all. A guard that makes a required construction impossible is
    contradicting an invariant rather than protecting one. The single-authority property is
    that **the compiler** does not re-derive, not that nobody derives; the gauntlet's task
    side satisfies it independently, since `scenario_id_for_task` reads `plan.scenario_id`
    and never derives.
    """
    offenders = sorted(_modules_calling_the_derivation(REPO_ROOT / "nl2vf" / "compiler"))
    assert not offenders, (
        f"the compiler calls the derivation instead of carrying the key: {offenders}. The "
        f"extractor is the only component that knows the episode-to-scenario mapping; two "
        f"derivations that disagree produce a join that silently matches nothing."
    )


def test_the_derivation_happens_in_exactly_the_enumerated_modules() -> None:
    """The stronger form: not "the compiler is clean" but "derivation happens exactly here".

    "This directory contains no call" is satisfiable by moving the call one directory over,
    which is precisely how `bench/` came to derive in two modules while a guard named for the
    same property reported clean -- it globbed `nl2vf/` and `bench/` is a sibling. Enumerating
    the call sites across every shipped package converts a negative claim into a positive one,
    and a new deriver anywhere now has to be justified by editing this set.
    """
    actual: set[str] = set()
    for package in SHIPPED_PACKAGES:
        actual |= _modules_calling_the_derivation(REPO_ROOT / package)

    unexpected = sorted(actual - DERIVATION_CALL_SITES)
    vanished = sorted(DERIVATION_CALL_SITES - actual)
    assert not unexpected, (
        f"new module(s) {unexpected} call derive_scenario_id. Deriving is legitimate only on "
        f"the AGGREGATE side of the Gate 6 join; the task side must CARRY the key from the "
        f"extractor. If this is an aggregate producer, add it to DERIVATION_CALL_SITES with "
        f"the reason; if it is a consumer, read the carried `scenario_id` instead."
    )
    assert not vanished, (
        f"module(s) {vanished} no longer call derive_scenario_id. This list can only shrink "
        f"by deletion, like _KNOWN_GAPS: an entry that outlives the call it records makes the "
        f"enumeration read as broader than it is."
    )


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("the descriptive scenario name", "refund_window_boundary_day_31"),
        ("workflow_name (one per bundle)", "nl2vf_ops_sql_agent"),
        ("episode_id_for() format", "ops_sql_agent:refund_window_boundary_day_31:seed3"),
        ("shape-valid but never derived", "scn_" + "0" * 16),
        ("an empty string", ""),
    ],
)
def test_the_carrier_refuses_every_shortcut(label: str, value: str) -> None:
    """Each refusal is a shortcut someone could plausibly take, not a synthetic case."""
    plan = _plans()[0]
    payload = {**plan.model_dump(mode="json"), "scenario_id": value}
    with pytest.raises(ValueError):
        TaskPlan.model_validate(payload)


def test_the_carrier_accepts_a_canonically_derived_id() -> None:
    """Sensitivity: a validator that refused everything would make the carrier useless."""
    plan = _plans()[0]
    payload = {**plan.model_dump(mode="json"), "scenario_id": CANONICAL}
    carried = TaskPlan.model_validate(payload)
    assert carried.scenario_id == CANONICAL
    assert SCENARIO_ID_PATTERN.match(carried.scenario_id)
    assert scenario_id_violation(carried.scenario_id) is None


def test_the_opaque_id_reveals_nothing_about_the_scenario() -> None:
    """The point of opacity, asserted rather than assumed.

    An id that happened to contain a readable fragment would leak exactly as much as the name.
    """
    assert "refund" not in CANONICAL and "window" not in CANONICAL
    assert "boundary" not in CANONICAL and "day" not in CANONICAL
    assert CANONICAL.startswith("scn_")


def test_the_carrier_is_absent_from_solver_visible_task_data() -> None:
    """A join key is for the grader; the solver has no use for it.

    Opaque, so carrying it would leak nothing semantically -- but the closed field set exists
    so that each addition is a decision, and nothing about Gate 6 needs the solver to see it.
    """
    from nl2vf.compiler.runtime_support import IncidentTaskData

    assert "scenario_id" not in IncidentTaskData.model_fields, (
        "the scenario join key reached solver-visible task data; it is grader-side metadata"
    )


def test_every_committed_plan_carries_a_valid_or_absent_key() -> None:
    """Absent is honest while the corpus predates re-extraction; invalid never is.

    Gate 6 reports an absent key as inert rather than as a match, because "no key" and "a key
    that matches nothing" are different claims -- the distinction this project has now paid
    for several times.
    """
    for plan in _plans():
        if plan.scenario_id is None:
            continue
        assert scenario_id_violation(plan.scenario_id) is None, plan.task_id


def test_the_manifest_publishes_the_scenario_ids_for_the_join() -> None:
    """So Gate 6 can join without loading a plan, and an empty list reads as inert."""
    import json

    from nl2vf.compiler.plan import PackagePlan

    manifests = sorted((REPO_ROOT / "compiled_tasksets").glob("*/*/nl2vf_manifest.json"))
    assert manifests
    for path in manifests:
        manifest = PackagePlan.model_validate(json.loads(path.read_text(encoding="utf-8")))
        assert isinstance(manifest.scenario_ids, list)
        for value in manifest.scenario_ids:
            assert scenario_id_violation(value) is None, value
