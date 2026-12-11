"""The holdout firewall's blind spot: leakage by DATA COPY rather than by id.

``nl2vf.firewall.assert_no_leakage`` guards trace **ids** crossing a compiler or optimizer
entrypoint. It is structurally blind to holdout **content** sitting in a committed file, where
any test, compile-time consumer or future agent can read it. That is the one leak this project
cannot afford, and it arrives by the one route the in-process firewall cannot see.

This happened for real. The first version of this PR committed
``tests/fixtures/mcp/get_trace_context__control_clean_refund_physical_us.json`` -- a full
22-span capture of holdout trace ``87c0cb8c…``, every input, output and the whole trajectory --
plus a ``search_traces`` recording carrying all 25 holdout ids and 239 snippets of holdout
trajectory text. Nothing in the repository noticed, because nothing was looking.

So this module closes the **class**, not the instance: it scans every file git tracks for every
id in ``holdout_lock.json`` and fails naming the file and the id. It is cheap, it runs forever,
and it is the only thing standing between the project and someone innocently committing a
holdout capture six weeks from now.

If one of these fails, **do not** re-seal the lock to make the id legal. Remove or redact the
file. Re-sealing to accommodate leaked content is the move invariant 2 exists to prevent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nl2vf.firewall import DEFAULT_HOLDOUT_LOCK_PATH, load_holdout_lock

REPO_ROOT = Path(__file__).resolve().parent.parent

ALLOWED_TO_NAME_HOLDOUT_IDS: frozenset[str] = frozenset(
    {
        # The lock IS the list of holdout ids. It is the one file that must contain them.
        "holdout_lock.json",
    }
)
"""Files permitted to contain holdout trace ids.

Deliberately a one-entry allowlist. Adding to it is almost always the wrong fix: a *name* may
occasionally be defensible, but holdout **content** never is, and the two are hard to tell
apart by review. Prefer redacting the file.
"""

_BINARY_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".whl", ".so"})


def _tracked_files() -> list[Path]:
    """Every file git tracks, so the guard covers exactly what a clone would receive."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [REPO_ROOT / name for name in result.stdout.split("\0") if name]


@pytest.fixture(scope="module")
def holdout_ids() -> frozenset[str]:
    lock_path = REPO_ROOT / DEFAULT_HOLDOUT_LOCK_PATH
    if not lock_path.is_file():
        pytest.skip("no holdout_lock.json committed yet; nothing to protect")
    return frozenset(load_holdout_lock(lock_path).holdout_trace_ids)


@pytest.fixture(scope="module")
def compile_ids() -> frozenset[str]:
    lock_path = REPO_ROOT / DEFAULT_HOLDOUT_LOCK_PATH
    if not lock_path.is_file():
        pytest.skip("no holdout_lock.json committed yet")
    return frozenset(load_holdout_lock(lock_path).compile_trace_ids)


def _scan(holdout_ids: frozenset[str]) -> dict[Path, list[str]]:
    """Map each offending tracked file to the holdout ids it contains."""
    offenders: dict[Path, list[str]] = {}
    for path in _tracked_files():
        relative = path.relative_to(REPO_ROOT).as_posix()
        if relative in ALLOWED_TO_NAME_HOLDOUT_IDS:
            continue
        if path.suffix.lower() in _BINARY_SUFFIXES or not path.is_file():
            continue
        try:
            blob = path.read_text(encoding="utf-8", errors="replace")
        except OSError:  # pragma: no cover - unreadable tracked file
            continue
        found = sorted(trace_id for trace_id in holdout_ids if trace_id in blob)
        if found:
            offenders[path] = found
    return offenders


def test_no_committed_file_contains_a_holdout_trace_id(holdout_ids: frozenset[str]) -> None:
    """The guard. Fails naming the file and the id, so the fix is obvious."""
    offenders = _scan(holdout_ids)
    if offenders:
        lines = [
            f"{len(offenders)} committed file(s) contain frozen holdout trace id(s). This is "
            f"holdout leakage by data copy, which assert_no_leakage cannot see:",
        ]
        for path, ids in sorted(offenders.items()):
            relative = path.relative_to(REPO_ROOT).as_posix()
            lines.append(f"  {relative}: {ids}")
        lines.append(
            "Remove or redact the file. Do NOT re-seal holdout_lock.json to make the id legal, "
            "and do NOT add the file to ALLOWED_TO_NAME_HOLDOUT_IDS -- re-sealing to "
            "accommodate leaked content is exactly what SPEC.md §3 invariant 2 forbids."
        )
        pytest.fail("\n".join(lines))


def test_guard_actually_detects_a_planted_holdout_id(
    holdout_ids: frozenset[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A guard nobody has seen fail is a guard nobody knows works.

    Plants a holdout id in a tracked-looking file and asserts the scanner reports it, so the
    passing test above is evidence of absence rather than evidence of a broken scanner.
    """
    planted = tmp_path / "innocent_fixture.json"
    victim = sorted(holdout_ids)[0]
    planted.write_text(json.dumps({"trace_id": victim, "spans": []}), encoding="utf-8")
    # Patch this module's own globals; `tests` is not a package, so a dotted target would not
    # resolve.
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_tracked_files", lambda: [planted])
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    offenders = _scan(holdout_ids)
    assert planted in offenders
    assert offenders[planted] == [victim]


def test_every_committed_trace_capture_is_on_the_compile_side(
    holdout_ids: frozenset[str], compile_ids: frozenset[str]
) -> None:
    """Structural check on the fixtures specifically, independent of the text scan.

    A capture could in principle carry holdout content while naming a different trace id, so
    the ids of the committed ``get_trace_context`` captures are asserted directly rather than
    inferred from a substring search.
    """
    captures = sorted((REPO_ROOT / "tests" / "fixtures" / "mcp").glob("get_trace_context__*.json"))
    assert captures, "expected committed trace captures"
    for path in captures:
        payload = json.loads(path.read_text(encoding="utf-8"))
        trace_id = payload.get("trace_id")
        assert trace_id not in holdout_ids, (
            f"{path.name} is a full span capture of HOLDOUT trace {trace_id}. Replace it with a "
            f"compile-side trace."
        )
        # A capture of a trace outside the lock entirely (e.g. the span-kind probe trace) is
        # fine; what must never happen is a capture of a holdout trace.
        assert trace_id is not None


def test_search_fixture_carries_no_holdout_snippets(holdout_ids: frozenset[str]) -> None:
    """The recorded ``search_traces`` page must carry no holdout trajectory text.

    ``matched_spans[].snippet`` held 239 fragments of holdout trajectories in the first
    version of this fixture, including refund amounts and policy-window reasoning.
    """
    path = REPO_ROOT / "tests" / "fixtures" / "mcp" / "search_traces__ops_sql_agent.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload.get("_redaction"), "the redaction must be documented in the fixture itself"
    for result in payload["results"]:
        if not result.get("_redacted"):
            continue
        assert result["trace_id"].startswith("redacted-holdout-"), result["trace_id"]
        assert result["matched_spans"] == [], "redacted results must carry no snippets"
        assert not result["input_preview"] and not result["output_preview"]
    # The fixture is a v1-corpus recording; the live lock is now over the v2 corpus, so the
    # redacted count is deliberately NOT compared against the current holdout size. What must
    # hold is that no id from the CURRENT lock appears here at all, which
    # test_no_committed_file_contains_a_holdout_trace_id enforces across every tracked file.
    redacted = [r for r in payload["results"] if r.get("_redacted")]
    assert redacted, "the recording must still carry its redacted rows"
    blob = path.read_text(encoding="utf-8")
    assert not [t for t in holdout_ids if t in blob], "a current holdout id leaked in"


def test_fixtures_still_contain_real_trace_ids(holdout_ids: frozenset[str]) -> None:
    """Sanity check that the guard is not simply forbidding all trace ids.

    Non-holdout ids and content are legitimately committable -- that is the whole point of the
    split -- so the fixtures should and do contain real 32-hex Neatlogs trace ids. If this
    fails, the guard has become a blanket ban and the fixtures have lost their evidentiary
    value.

    Deliberately NOT asserted against the current lock's *compile* list: the fixtures are v1
    recordings and the live lock is over the v2 corpus, so there is no overlap by design. What
    matters is that real ids survive and none of them is a current holdout id.
    """
    import re

    blob = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in (REPO_ROOT / "tests" / "fixtures" / "mcp").glob("*.json")
    )
    real_ids = set(re.findall(r"\b[0-9a-f]{32}\b", blob))
    assert real_ids, "no real trace id appears in any fixture; expected real recordings"
    assert not (real_ids & holdout_ids), "a current holdout id appears in a fixture"
