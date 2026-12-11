"""Repo-wide guard: privileged field names must be IMPORTED, never restated as a literal.

Why this exists rather than four separate fixes. `PRIVILEGED_MANIFEST_FIELDS` was
independently retyped in four subsystems — the compiler, Gate 2B in the gauntlet, bench's
`_ORACLE_BEARING_FIELDS`, and a 21-name literal in the compiler's follow-up — and one of
those hand-copies omitted ``trajectory``, which let a planted worked solution through the
gate whose entire job was catching it. When four independent agents make the same mistake,
the mistake is in the affordance, not in the four of them: the set used to live inside a
*workload*, and a compiler or bench module cannot reasonably import from
``workloads.ops_sql_agent``. Retyping was the least-bad option available.

So the set moved to `nl2vf.contracts` (invariant 7) and this test closes the class rather
than the instance — the same shape as the firewall's reflection test that reddens when a new
unguarded entrypoint appears, Workload 1's partition test that fails on an unclassified
field, and `_KNOWN_GAPS`, whose list can only shrink.

**Scope: non-test source only.** A test that spells the names out is usually *pinning* the
canonical set, which is a guard rather than a restatement, and the leaks this closes all
happened in production code paths. Tests are therefore not scanned; see
``SCANNED_PACKAGES``.

**Opting a module out.** If a module genuinely needs its own superset — a broader list that
happens to contain these names — put the marker comment on the assignment's first line:

    MY_WIDER_SET = {  # nl2vf: allow-privileged-literal - superset for X, see <reason>
        ...
    }
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[1]

SCANNED_PACKAGES = ("nl2vf", "workloads", "bench")
"""Source trees scanned. `tests/` is excluded on purpose — see the module docstring."""

CANONICAL_DEFINITION = REPO_ROOT / "nl2vf" / "contracts.py"
"""The one file allowed to contain the literal, because it *is* the definition."""

OPT_OUT_MARKER = "nl2vf: allow-privileged-literal"
"""Explicit, commented escape hatch for a module that needs its own superset."""

MIN_NAMES_FOR_A_RESTATEMENT = 2
"""How many privileged names in one literal count as a restatement rather than a reference.

One name is a reference — ``if key == "trajectory"`` or a dict with a single such key — and
flagging it would make this guard noisy enough to be disabled, which is how a guard stops
protecting anything. Two or more is a list, and a list is what drifts.
"""


@dataclass(frozen=True)
class Restatement:
    """One literal collection that restates privileged field names."""

    path: Path
    line: int
    names: frozenset[str]

    @property
    def relative(self) -> str:
        """Repo-relative path, or the absolute one for a file outside the repo.

        The fallback matters because this scanner's own unit tests point it at `tmp_path`,
        and a guard whose reporting crashes on an unexpected input is a guard that reports
        nothing.
        """
        try:
            return str(self.path.relative_to(REPO_ROOT))
        except ValueError:
            return str(self.path)

    def describe(self) -> str:
        return (
            f"{self.relative}:{self.line} restates {sorted(self.names)}\n"
            f"      fix: delete the literal and "
            f"`from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS` instead "
            f"(or solver_safe_mapping / solver_safe_fields / privileged_fields / "
            f"assert_no_privileged_fields, which need no literal at all).\n"
            f"      if this module genuinely needs its own superset, mark the assignment's "
            f"first line `# {OPT_OUT_MARKER} - <reason>`."
        )


def _string_members(node: ast.AST) -> set[str]:
    """String constants directly inside a set/list/tuple literal, or a frozenset()/set() call."""
    elements: list[ast.expr] = []
    if isinstance(node, ast.Set | ast.List | ast.Tuple):
        elements = list(node.elts)
    elif isinstance(node, ast.Call):
        callee = node.func
        name = getattr(callee, "id", None) or getattr(callee, "attr", None)
        if name in {"frozenset", "set"} and len(node.args) == 1:
            return _string_members(node.args[0])
    # ast.Dict is deliberately NOT handled. A dict literal whose keys include these names is
    # the manifest *producer* constructing its own data structure -- you cannot build a dict
    # without naming its keys -- so flagging it would fire on code that cannot be changed,
    # and a guard that fires on unfixable code gets disabled. What drifts is a set/list/tuple
    # of names used as a filter, which is what this catches. A dict used as a lookup table of
    # these names would slip through; that trade is taken knowingly.
    return {
        element.value
        for element in elements
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    }


def find_restatements(path: Path) -> list[Restatement]:
    """Every literal collection in ``path`` that restates privileged names."""
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    opted_out = {number for number, text in enumerate(lines, start=1) if OPT_OUT_MARKER in text}
    tree = ast.parse(source, filename=str(path))

    # `frozenset({...})` matches twice: once as the Call, once as the Set inside it. Dedupe
    # by node identity rather than by line adjacency -- an earlier version compared adjacent
    # lines and silently swallowed a second, genuinely distinct restatement that happened to
    # sit on the next line and be a subset of the first. Structure, not proximity.
    wrapped: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            name = getattr(callee, "id", None) or getattr(callee, "attr", None)
            if name in {"frozenset", "set"} and len(node.args) == 1:
                wrapped.add(id(node.args[0]))

    found: list[Restatement] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Set | ast.List | ast.Tuple | ast.Call):
            continue
        if id(node) in wrapped:
            continue
        names = _string_members(node) & PRIVILEGED_MANIFEST_FIELDS
        if len(names) < MIN_NAMES_FOR_A_RESTATEMENT:
            continue
        line = node.lineno
        # The marker may sit on the literal's own line or on the statement that opens it,
        # which for a multi-line set literal is the line above its first element.
        if line in opted_out or (line - 1) in opted_out:
            continue
        found.append(Restatement(path, line, frozenset(names)))
    return sorted(found, key=lambda r: (r.line, sorted(r.names)))


def scanned_files() -> list[Path]:
    files: list[Path] = []
    for package in SCANNED_PACKAGES:
        root = REPO_ROOT / package
        if root.is_dir():
            files.extend(
                path
                for path in sorted(root.rglob("*.py"))
                if path != CANONICAL_DEFINITION and "__pycache__" not in path.parts
            )
    return files


# --------------------------------------------------------------------------------------
# The guard itself
# --------------------------------------------------------------------------------------


KNOWN_RESTATEMENTS: dict[str, str] = {
    # Empty, and that is the intended end state rather than a gap. The last entry --
    # `nl2vf/compiler/runtime_support.py`'s `SOLVER_UNSAFE_FIELDS` -- was the fourth
    # independent restatement of the privileged names and the family the Gate 2B leak came
    # from (a hand-copy that omitted `trajectory`). It now reads
    # `PRIVILEGED_MANIFEST_FIELDS | {<its own extra names>}`, so it restates nothing, and
    # this entry was deleted because `test_recorded_restatements_still_exist` demanded it.
    #
    # An empty list means the guard below is the only thing standing between the repo and a
    # fifth copy. Do not add an entry here to silence it: a module that genuinely needs its
    # own superset uses the commented opt-out, which is a statement about the code rather
    # than about the schedule.
}
"""Restatements that predate this guard, named so the guard can land without breaking `main`.

The same shape as `_KNOWN_GAPS`: **this list can only shrink.** A file that stops restating
fails :func:`test_recorded_restatements_still_exist` until its entry is deleted, so the list
cannot outlive the debt it records. Adding an entry is not a way to silence the guard — a
module that genuinely needs its own superset uses the commented opt-out instead, which is a
statement about the code rather than about the schedule.
"""


def test_no_module_restates_the_privileged_field_names() -> None:
    """The guard. Fails naming the file, the line, and what to do instead."""
    restatements = [
        r
        for path in scanned_files()
        for r in find_restatements(path)
        if r.relative not in KNOWN_RESTATEMENTS
    ]
    assert not restatements, (
        "privileged field names are restated instead of imported "
        f"({len(restatements)} literal(s)):\n"
        + "\n".join(f"  - {r.describe()}" for r in restatements)
    )


def test_the_scan_actually_covers_the_repo() -> None:
    """A guard that scans nothing passes vacuously; assert it is looking at real files."""
    files = scanned_files()
    assert len(files) > 20, f"only {len(files)} files scanned - is SCANNED_PACKAGES right?"
    assert CANONICAL_DEFINITION not in files
    covered = {path.parts[len(REPO_ROOT.parts)] for path in files}
    assert "nl2vf" in covered and "workloads" in covered


def test_the_canonical_definition_is_the_only_literal() -> None:
    """contracts.py must still contain the literal, or there is nothing to import."""
    found = find_restatements(CANONICAL_DEFINITION)
    assert found, "the canonical literal vanished from nl2vf/contracts.py"
    assert PRIVILEGED_MANIFEST_FIELDS == frozenset(
        {
            "expected_post_episode_state",
            "actual_post_episode_state",
            "ground_truth_report",
            "trajectory",
            "scenario_intent",
            "expected_failure",
            "chaos_fired",
        }
    ), "the canonical set changed; update every consumer deliberately"


def test_the_workload_re_exports_rather_than_restates() -> None:
    """The move that made importing possible: one object, two names."""
    from workloads.ops_sql_agent import episode

    assert episode.PRIVILEGED_MANIFEST_FIELDS is PRIVILEGED_MANIFEST_FIELDS


# --------------------------------------------------------------------------------------
# The guard's own tests — a detector nobody tested is worse than none
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        'X = {"trajectory", "ground_truth_report"}',
        'X = ["trajectory", "ground_truth_report"]',
        'X = ("trajectory", "ground_truth_report")',
        'X = frozenset({"trajectory", "ground_truth_report"})',
        'X = frozenset(["trajectory", "ground_truth_report"])',
        'X = set(("trajectory", "ground_truth_report"))',
        'def f():\n    return {"trajectory", "chaos_fired"}',
        'X = {"a", "trajectory", "b", "scenario_intent", "c"}',
    ],
    ids=[
        "set",
        "list",
        "tuple",
        "frozenset-set",
        "frozenset-list",
        "set-call",
        "nested-in-function",
        "mixed-with-innocent-names",
    ],
)
def test_the_detector_catches_every_literal_form(snippet: str, tmp_path: Path) -> None:
    path = tmp_path / "offender.py"
    path.write_text(snippet, encoding="utf-8")
    found = find_restatements(path)
    assert found, f"missed a restatement in: {snippet!r}"
    assert len(found[0].names) >= MIN_NAMES_FOR_A_RESTATEMENT


@pytest.mark.parametrize(
    "snippet",
    [
        'X = {"trajectory"}',
        'if key == "trajectory":\n    pass',
        'X = {"unrelated", "names", "entirely"}',
        'MANIFEST = {"trajectory": t, "ground_truth_report": r}',
        "from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS\nX = PRIVILEGED_MANIFEST_FIELDS",
    ],
    ids=[
        "single-name-is-a-reference",
        "comparison",
        "innocent-literal",
        "dict-is-a-producer-not-a-restatement",
        "the-correct-way",
    ],
)
def test_the_detector_does_not_cry_wolf(snippet: str, tmp_path: Path) -> None:
    """Including the dict case: a manifest producer must name its own keys.

    Flagging that would fire on code nobody can change — you cannot build a dict without
    naming its keys — and a guard that fires on unfixable code gets disabled.
    """
    path = tmp_path / "innocent.py"
    path.write_text(snippet, encoding="utf-8")
    assert not find_restatements(path)


def test_the_opt_out_marker_works_and_must_be_explicit(tmp_path: Path) -> None:
    path = tmp_path / "superset.py"
    offending = 'WIDER = {\n    "trajectory",\n    "ground_truth_report",\n}\n'
    path.write_text(offending, encoding="utf-8")
    assert find_restatements(path), "sanity: this should be flagged without the marker"

    path.write_text(
        f"WIDER = {{  # {OPT_OUT_MARKER} - deliberately wider, see ADR-7\n"
        '    "trajectory",\n    "ground_truth_report",\n}\n',
        encoding="utf-8",
    )
    assert not find_restatements(path), "the commented opt-out should silence it"

    # A bare comment is not the marker: the escape hatch has to be explicit.
    path.write_text(
        'WIDER = {  # these are fine honestly\n    "trajectory",\n    "ground_truth_report",\n}\n',
        encoding="utf-8",
    )
    assert find_restatements(path), "an unmarked comment must not silence the guard"


def test_the_failure_message_tells_the_fifth_person_what_to_do(tmp_path: Path) -> None:
    """Being told 'no' without being told 'instead' is how a guard gets worked around."""
    path = tmp_path / "offender.py"
    path.write_text('X = {"trajectory", "ground_truth_report"}', encoding="utf-8")
    message = find_restatements(path)[0].describe()
    assert "offender.py:1" in message
    assert "from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS" in message
    assert "solver_safe_mapping" in message
    assert OPT_OUT_MARKER in message
    assert "trajectory" in message


def test_recorded_restatements_still_exist() -> None:
    """A fixed restatement must be deleted from KNOWN_RESTATEMENTS, not left as cover."""
    still_restating = {r.relative for path in scanned_files() for r in find_restatements(path)}
    fixed = sorted(set(KNOWN_RESTATEMENTS) - still_restating)
    assert not fixed, (
        "these files no longer restate the privileged names -- remove them from "
        "KNOWN_RESTATEMENTS so the list cannot go stale:\n"
        + "\n".join(f"  - {name}: {KNOWN_RESTATEMENTS[name]}" for name in fixed)
    )


# --------------------------------------------------------------------------------------
# Importing the set must stay cheap, because this guard makes the import mandatory
# --------------------------------------------------------------------------------------

MAX_MODULES_TO_IMPORT_THE_SET = 350
"""Ceiling on modules pulled in by importing the privileged set on a cold interpreter.

Measured at **208** when the set moved into `nl2vf.contracts` (pydantic alone is 70 of
those). The ceiling leaves headroom for pydantic version drift while still catching anything
genuinely heavy.

Why this is pinned at all. The set used to live in `workloads/ops_sql_agent/episode.py`, next
to the workload runtime, where importing it cost **832 modules, ~560ms, and dragged in
`neatlogs`, `opentelemetry`, `httpx` and `google`** — to read a frozenset of strings. Bench
worked around that with a lazy import so `nl2vf report --help` would not construct an OTel
exporter, and four other subsystems retyped the names instead. That cost *was* the incentive
to hand-copy.

So the move only helps while this stays cheap, and the AST guard above makes the import
**mandatory**. A heavy dependency added to `nl2vf.contracts` would therefore not just restore
the old penalty, it would force every subsystem through it — a worse outcome than the copies,
because it is enforced. Hence a test rather than a hope.
"""

HEAVY_PACKAGES = frozenset(
    {"neatlogs", "opentelemetry", "httpx", "httpcore", "google", "grpc", "anthropic"}
)
"""Packages that must not be reachable from the privileged set's import.

Named explicitly as well as counted: the count is a canary for weight nobody predicted, but
these are the specific ones whose presence caused the original problem, and a named assertion
says *which* dependency broke the property rather than just that something did.
"""


def _measure_import(statement: str) -> dict[str, object]:
    """Run ``statement`` on a cold interpreter and report what it pulled in.

    A subprocess is essential: this test process has already imported half the repo, so an
    in-process measurement would report nothing and pass vacuously.
    """
    probe = (
        "import sys, json\n"
        "baseline = set(sys.modules)\n"
        f"{statement}\n"
        "added = set(sys.modules) - baseline\n"
        "print(json.dumps({'count': len(added), "
        "'roots': sorted({m.split('.')[0] for m in added})}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    return json.loads(result.stdout)


def test_importing_the_privileged_set_pulls_no_heavy_dependency() -> None:
    """The property that makes the canonical home the right one."""
    measured = _measure_import("from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS")
    offenders = sorted(HEAVY_PACKAGES & set(measured["roots"]))
    assert not offenders, (
        f"importing the privileged set now pulls {offenders}. It lives in nl2vf.contracts "
        f"precisely so a subsystem can read a frozenset of strings without constructing an "
        f"SDK client or an OTel exporter — and the AST guard above makes that import "
        f"mandatory, so this cost would be forced on every caller. Either drop the "
        f"dependency from nl2vf.contracts, or move the set to a dedicated leaf module."
    )


def test_importing_the_privileged_set_stays_cheap() -> None:
    """Canary for weight that HEAVY_PACKAGES does not name."""
    measured = _measure_import("from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS")
    count = measured["count"]
    assert isinstance(count, int)
    assert count <= MAX_MODULES_TO_IMPORT_THE_SET, (
        f"importing the privileged set now costs {count} modules, over the "
        f"{MAX_MODULES_TO_IMPORT_THE_SET} ceiling. See MAX_MODULES_TO_IMPORT_THE_SET: the "
        f"old home cost 832 and that expense is what made four subsystems retype the names. "
        f"Raising the ceiling is the wrong fix unless the weight is genuinely needed by the "
        f"contract surface."
    )


def test_an_existing_contracts_consumer_pays_nothing_extra() -> None:
    """The first caller doing it right must not be punished for it.

    Bench deleted its own `_ORACLE_BEARING_FIELDS` and imports the canonical set. Anything
    that already touches the contract surface — `nl2vf.cli` does — gets the privileged set
    for free, which is the property that makes importing strictly better than copying.
    """
    probe = (
        "import sys, json\n"
        "import nl2vf.cli\n"
        "before = set(sys.modules)\n"
        "from nl2vf.contracts import PRIVILEGED_MANIFEST_FIELDS\n"
        "print(json.dumps({'extra': len(set(sys.modules) - before)}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert json.loads(result.stdout)["extra"] == 0


def test_two_distinct_restatements_on_adjacent_lines_are_both_reported(
    tmp_path: Path,
) -> None:
    """Regression: line-adjacency dedupe swallowed the second of two real restatements.

    The first version skipped a hit whose line was one past an existing hit and whose names
    were a subset of it — intended to collapse `frozenset({...})`'s double match, but it also
    hid a genuinely distinct literal that happened to sit on the next line. Deduping by node
    identity instead means proximity no longer hides anything.
    """
    path = tmp_path / "adjacent.py"
    path.write_text(
        'A = {"trajectory", "ground_truth_report", "scenario_intent"}\n'
        'B = {"trajectory", "ground_truth_report"}\n',
        encoding="utf-8",
    )
    found = find_restatements(path)
    assert [r.line for r in found] == [1, 2], f"both lines must be reported, got {found}"
    assert found[1].names == frozenset({"trajectory", "ground_truth_report"})


def test_a_wrapped_literal_is_still_reported_exactly_once(tmp_path: Path) -> None:
    """The case the dedupe exists for, pinned so the fix did not reintroduce double-counting."""
    path = tmp_path / "wrapped.py"
    path.write_text(
        'X = frozenset({\n    "trajectory",\n    "ground_truth_report",\n})\n',
        encoding="utf-8",
    )
    found = find_restatements(path)
    assert len(found) == 1, f"one literal, one report; got {found}"
