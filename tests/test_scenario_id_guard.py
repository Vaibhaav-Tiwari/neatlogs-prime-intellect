"""Repo-wide guard: `scn_` values must be DERIVED, never constructed.

The hole this closes was found by audit, and it is the one `derive_scenario_id`'s own
docstring warns about. `SCENARIO_ID_PATTERN` proves a value *looks* like a scenario id; it
cannot prove the value *came from* the canonical derivation. A divergent-but-well-formed
restatement — `'scn_' + sha256(name)[:16]`, omitting the format tag and the workload —
matched the pattern, passed both model validators, reported `is_aggregatable=True`, and then
joined to **nothing**. Silently.

Two independent defences now, because the runtime one and the review-time one fail
differently:

1. **Runtime provenance.** A scenario id carries a checksum over its identity half under a
   separate domain tag, so `scenario_id_violation` rejects a value that merely has the right
   shape. That catches an id built in a notebook, read from a config file, or produced by a
   path no static scan sees.
2. **This guard.** Nothing outside `nl2vf/contracts.py` should be *building* an `scn_` value
   at all, so a second derivation fails at review and CI rather than at join time — which is
   the only moment a silent non-join would otherwise be noticed, by nobody.

Same shape as `tests/test_privileged_field_guard.py` against a different target. The two
scanners share an idiom and could be factored into one helper once both have landed; that is
a follow-up, not a blocker, and duplicating ~30 lines of AST walking is cheaper than coupling
two in-flight branches.

What this scanner does NOT catch, chosen rather than overlooked
--------------------------------------------------------------

Five phrasings build an ``scn_`` value and pass this scan:

1. ``"".join(["scn_", digest])``
2. ``"scn_%s" % digest``
3. ``"scn_{}".format(digest)``
4. ``b"scn_" + digest`` -- bytes rather than str
5. ``PREFIX + digest`` where a *variable* holds ``"scn_"``, as this module's own ``PREFIX``
   does

All five are a direct consequence of the bare-``"scn_"`` exemption, and that exemption is
what buys **zero false positives across 69 real source files**: without it, every
``value.startswith("scn_")`` and ``len("scn_")`` in the repo would be flagged, and a guard
that cries wolf on correct code gets deleted. Chasing these five would mean tracking string
values through variables -- dataflow analysis, in a test -- for phrasings nobody has written.

The trade is safe because **the defences cover each other**, which is the whole reason there
are two. Every one of these five produces an id the *checksum* rejects, because none of them
reproduces the format-tagged identity digest plus its separately-tagged check. So a phrasing
this scan misses fails loudly at validation instead of joining to nothing; and conversely, a
correctly-checksummed value minted by someone who read this module passes validation and is
caught here. Neither defence is complete alone, and the gaps do not overlap.

If one of these five ever appears in real code, the fix is to add it here, not to widen the
bare-prefix rule.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from nl2vf.contracts import (
    SCENARIO_ID_PATTERN,
    WorkloadId,
    derive_scenario_id,
    scenario_id_violation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

SCANNED_PACKAGES = ("nl2vf", "workloads", "bench")
"""Source trees scanned. `tests/` is excluded: a test that builds a bad id on purpose — as
this file does — is demonstrating the guard, not evading it."""

CANONICAL_DEFINITION = REPO_ROOT / "nl2vf" / "contracts.py"
"""The one file allowed to construct an `scn_` value, because it *is* the derivation."""

OPT_OUT_MARKER = "nl2vf: allow-scenario-id-literal"
"""Explicit, commented escape hatch — for a fixture or a doc example, not for a derivation."""

PREFIX = "scn_"


@dataclass(frozen=True)
class Construction:
    """One place where an `scn_` value is built rather than derived."""

    path: Path
    line: int
    detail: str

    @property
    def relative(self) -> str:
        try:
            return str(self.path.relative_to(REPO_ROOT))
        except ValueError:
            return str(self.path)

    def describe(self) -> str:
        return (
            f"{self.relative}:{self.line} constructs a scenario id ({self.detail})\n"
            f"      fix: call `nl2vf.contracts.derive_scenario_id(workload=..., "
            f"scenario_name=...)`. A hand-built key can match SCENARIO_ID_PATTERN, pass "
            f"validation, and then join to NOTHING — which is the failure the single "
            f"derivation exists to prevent.\n"
            f"      if this is a fixture or a doc example rather than a derivation, mark the "
            f"line `# {OPT_OUT_MARKER} - <reason>`."
        )


def find_constructions(path: Path) -> list[Construction]:
    """Every place in ``path`` that builds an ``scn_`` value instead of deriving one."""
    source = path.read_text(encoding="utf-8")
    opted_out = {
        number for number, text in enumerate(source.splitlines(), start=1) if OPT_OUT_MARKER in text
    }
    found: list[Construction] = []

    for node in ast.walk(ast.parse(source, filename=str(path))):
        detail: str | None = None

        # A literal or f-string prefix: "scn_..." / f"scn_{digest}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.startswith(PREFIX) and len(node.value) > len(PREFIX):
                detail = f"string literal {node.value!r}"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            # `"scn_" + digest`. A bare "scn_" alone is innocent — it is a prefix check or a
            # length — so the signal is the concatenation, not the constant. Context, not
            # substring: the same literal is a construction here and a comparison elsewhere.
            operands = (node.left, node.right)
            if any(
                isinstance(side, ast.Constant)
                and isinstance(side.value, str)
                and side.value.startswith(PREFIX)
                for side in operands
            ):
                detail = "concatenation onto 'scn_'"
        elif isinstance(node, ast.JoinedStr):
            first = node.values[0] if node.values else None
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.startswith(PREFIX)
            ):
                detail = "f-string beginning 'scn_'"

        if detail is None or node.lineno in opted_out:
            continue
        found.append(Construction(path, node.lineno, detail))
    return sorted(found, key=lambda c: (c.line, c.detail))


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
# The guard
# --------------------------------------------------------------------------------------


def test_no_module_constructs_a_scenario_id() -> None:
    """Only contracts may build one. Everyone else derives."""
    constructions = [c for path in scanned_files() for c in find_constructions(path)]
    assert not constructions, (
        "scenario ids are constructed instead of derived "
        f"({len(constructions)} site(s)):\n"
        + "\n".join(f"  - {c.describe()}" for c in constructions)
    )


def test_the_scan_covers_the_repo() -> None:
    files = scanned_files()
    assert len(files) > 20, f"only {len(files)} files scanned - is SCANNED_PACKAGES right?"
    assert CANONICAL_DEFINITION not in files


def test_the_canonical_derivation_is_where_the_prefix_lives() -> None:
    """If contracts stopped building the prefix there would be nothing to derive."""
    assert find_constructions(CANONICAL_DEFINITION), (
        "nl2vf/contracts.py no longer constructs the scn_ prefix"
    )


# --------------------------------------------------------------------------------------
# Runtime provenance: the second-derivation attack must fail loudly
# --------------------------------------------------------------------------------------


def test_the_second_derivation_attack_is_rejected() -> None:
    """The audit's attack, pinned.

    `'scn_' + sha256(name)[:16]` is well-formed, matches the pattern, and omits both the
    format tag and the workload. Before the checksum it validated and joined to nothing.
    """
    import hashlib

    name = "stale_policy_refund"
    forged = PREFIX + hashlib.sha256(name.encode()).hexdigest()[:16]
    assert SCENARIO_ID_PATTERN.match(forged), "the attack is shape-valid; that is the point"

    problem = scenario_id_violation(forged)
    assert problem is not None, "a divergent derivation must not validate"
    assert "provenance" in problem
    assert "derive_scenario_id" in problem
    assert "join to NOTHING" in problem

    legitimate = derive_scenario_id(workload=WorkloadId.OPS_SQL_AGENT, scenario_name=name)
    assert scenario_id_violation(legitimate) is None
    assert forged != legitimate


def test_naive_derivations_are_rejected_in_bulk() -> None:
    """One rejection could be luck; the checksum should reject essentially all of them."""
    import hashlib

    rejected = sum(
        1
        for index in range(2000)
        if scenario_id_violation(
            PREFIX + hashlib.sha256(f"scenario_{index}".encode()).hexdigest()[:16]
        )
        is not None
    )
    assert rejected == 2000, f"only {rejected}/2000 naive derivations rejected"


def test_a_corrupted_legitimate_id_is_rejected() -> None:
    """Flipping one identity character must break the checksum."""
    good = derive_scenario_id(
        workload=WorkloadId.OPS_SQL_AGENT, scenario_name="stale_policy_refund"
    )
    flipped = "0" if good[4] != "0" else "1"
    corrupted = good[:4] + flipped + good[5:]
    assert corrupted != good
    assert scenario_id_violation(corrupted) is not None


def test_the_checksum_is_a_mistake_detector_not_a_security_boundary() -> None:
    """Stated as a test so the claim cannot quietly inflate.

    Anyone reading contracts can compute a valid checksum — that is expected and fine. The
    failure guarded against is an honest divergent reimplementation, not an adversary, which
    is exactly why the AST guard above exists as well.
    """
    from nl2vf.contracts import _scenario_id_checksum

    body = "abcdef012345"
    handmade = PREFIX + body + _scenario_id_checksum(body)
    assert scenario_id_violation(handmade) is None, (
        "someone who reads the module can mint a valid id; the guard against that is the "
        "AST scan, not the checksum"
    )


# --------------------------------------------------------------------------------------
# The scanner's own tests
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "snippet",
    [
        'KEY = "scn_0f9c1e292edb2532"',
        'KEY = f"scn_{digest}"',
        'KEY = "scn_" + digest',
        'def f():\n    return "scn_abcdef012345ffff"',
    ],
    ids=["literal-id", "f-string", "concatenation", "nested"],
)
def test_the_scanner_catches_constructions(snippet: str, tmp_path: Path) -> None:
    path = tmp_path / "offender.py"
    path.write_text(snippet, encoding="utf-8")
    assert find_constructions(path), f"missed a construction in {snippet!r}"


@pytest.mark.parametrize(
    "snippet",
    [
        "from nl2vf.contracts import derive_scenario_id\n"
        "KEY = derive_scenario_id(workload=w, scenario_name=n)",
        'KEY = "scenario_id"',
        'PREFIX_LEN = len("scn_")',
        'if value.startswith("scn_"):\n    pass',
    ],
    ids=["the-correct-way", "unrelated-string", "bare-prefix", "prefix-check"],
)
def test_the_scanner_does_not_cry_wolf(snippet: str, tmp_path: Path) -> None:
    """A bare `"scn_"` is a prefix check or a length, not a constructed id."""
    path = tmp_path / "innocent.py"
    path.write_text(snippet, encoding="utf-8")
    assert not find_constructions(path)


def test_the_opt_out_must_be_explicit(tmp_path: Path) -> None:
    path = tmp_path / "fixture.py"
    path.write_text('KEY = "scn_0f9c1e292edb2532"\n', encoding="utf-8")
    assert find_constructions(path)

    path.write_text(
        f'KEY = "scn_0f9c1e292edb2532"  # {OPT_OUT_MARKER} - frozen fixture\n',
        encoding="utf-8",
    )
    assert not find_constructions(path)

    path.write_text('KEY = "scn_0f9c1e292edb2532"  # it is fine\n', encoding="utf-8")
    assert find_constructions(path), "an unmarked comment must not silence the guard"


def test_the_message_tells_the_next_person_what_to_do(tmp_path: Path) -> None:
    path = tmp_path / "offender.py"
    path.write_text('KEY = f"scn_{digest}"', encoding="utf-8")
    message = find_constructions(path)[0].describe()
    assert "offender.py:1" in message
    assert "derive_scenario_id" in message
    assert "join to NOTHING" in message
    assert OPT_OUT_MARKER in message
