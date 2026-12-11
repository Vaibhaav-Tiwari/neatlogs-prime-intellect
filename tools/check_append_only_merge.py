#!/usr/bin/env python3
"""Verify a merge of the append-only research log lost nothing and resurrected nothing.

``research_log/iterations.jsonl`` is strictly append-only, and **a union merge is not a safe
resolution for it.** Union looks obviously right -- "keep everything, lose nothing" -- but it
cannot distinguish "the other side ADDED this record" from "my own history REPLACED this
record", so it silently un-deletes exactly the entries that were deliberately superseded.
That has already happened once on this repository: a union merge resurrected 12 superseded
legacy records.

Checking that nothing was dropped is only half the check. The other half is that nothing was
resurrected, and that half is the one a careful human reviewer still misses, because a
resurrected record looks exactly like a record that was always there.

So this script states the rule as arithmetic over multisets of records, and checks both
directions::

    removed  = (base - ours) | (base - theirs)      # records a side deliberately superseded
    appended = (ours - base) | (theirs - base)      # genuine new appends, from either side
    kept     = base & ours & theirs                 # untouched history
    required = appended + kept

    merged must contain every record in `required`                 -> nothing LOST
    merged must contain no record in `removed`                     -> nothing RESURRECTED

Note that ``appended`` and ``removed`` use multiset **union** (``|``, i.e. per-record max),
not addition. Addition was the first version and it was **wrong**: when both sides append the
same record independently -- which is the normal case for a branch that carries another
open PR's commits -- summing counts it twice, so the check demands two copies and reports a
spurious ``LOST`` for a merge that is perfectly correct. It did exactly that on 30 records,
and the only reason it was caught is that the records turned out to be byte-identical on both
sides. A check that cries wolf on a correct merge is worse than no check, because the next
real finding gets waved through with it.

Records are identified by the canonical JSON of their full content, so an *edited* record
reads as one removal plus one append rather than as a silent mutation -- which is what it is,
and which the human wants to see rather than have smoothed over.

Usage::

    tools/check_append_only_merge.py --base <rev> --ours <rev> --theirs <rev> [--merged PATH]

Exit code 0 when the merge is clean, 1 when it is not, with every offending record's
``iteration_id`` named. A non-zero exit means **stop and ask**, not "fix it up".
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

LOG_PATH = "research_log/iterations.jsonl"


def _canonical(line: str) -> str:
    """A record's identity: its full content, canonicalized so formatting cannot hide a diff."""
    return json.dumps(json.loads(line), sort_keys=True, separators=(",", ":"))


def _records(text: str) -> collections.Counter[str]:
    return collections.Counter(_canonical(line) for line in text.splitlines() if line.strip())


def _iteration_id(record: str) -> str:
    try:
        return str(json.loads(record).get("iteration_id", "<unparseable>"))
    except json.JSONDecodeError:  # pragma: no cover - _records already parsed it
        return "<unparseable>"


def _from_git(rev: str, path: str = LOG_PATH) -> str:
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", "show", f"{rev}:{path}"],
        capture_output=True,
        text=True,
        check=False,
    )
    # A revision in which the file does not exist is an empty log, not an error: an absent
    # log and an empty one mean the same thing to a reader.
    return result.stdout if result.returncode == 0 else ""


def check(
    base: collections.Counter[str],
    ours: collections.Counter[str],
    theirs: collections.Counter[str],
    merged: collections.Counter[str],
) -> list[str]:
    """Return every problem with ``merged``. Empty means the merge is clean."""
    # Multiset union, not addition -- see this module's docstring. A record both sides
    # appended independently must be required ONCE.
    removed = (base - ours) | (base - theirs)
    required = ((ours - base) | (theirs - base)) + (base & ours & theirs)

    problems: list[str] = []
    for record, count in (required - merged).items():
        problems.append(
            f"LOST: {_iteration_id(record)!r} appears {count} time(s) fewer in the merge than "
            f"required. It is either a genuine new append from one side or untouched history "
            f"both sides kept, and either way dropping it edits an append-only log"
        )
    for record, count in (merged & removed).items():
        problems.append(
            f"RESURRECTED: {_iteration_id(record)!r} appears {count} time(s) in the merge but "
            f"was deliberately superseded on one side. A union merge cannot tell 'the other "
            f"side added this' from 'my history replaced this', and this is the second case"
        )
    surplus = merged - required
    for record, count in surplus.items():
        if record in removed:
            continue  # already reported, with the better message
        problems.append(
            f"UNEXPLAINED: {_iteration_id(record)!r} appears {count} time(s) in the merge but "
            f"is in neither side's final content nor in the common history. Nothing in a "
            f"merge should invent a record"
        )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="merge-base revision")
    parser.add_argument("--ours", required=True, help="our side's revision")
    parser.add_argument("--theirs", required=True, help="their side's revision")
    parser.add_argument(
        "--merged",
        default=LOG_PATH,
        help=f"the resolved file on disk (default: {LOG_PATH})",
    )
    args = parser.parse_args(argv)

    merged_text = Path(args.merged).read_text(encoding="utf-8")
    problems = check(
        _records(_from_git(args.base)),
        _records(_from_git(args.ours)),
        _records(_from_git(args.theirs)),
        _records(merged_text),
    )

    base_n = sum(_records(_from_git(args.base)).values())
    ours_n = sum(_records(_from_git(args.ours)).values())
    theirs_n = sum(_records(_from_git(args.theirs)).values())
    merged_n = sum(_records(merged_text).values())
    print(
        f"base={base_n} ours={ours_n} theirs={theirs_n} merged={merged_n} records",
        file=sys.stderr,
    )

    if problems:
        print(f"{len(problems)} problem(s) with the append-only merge:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        print(
            "\nDo NOT resolve this by hand-picking lines. Take each side's FINAL content, "
            "then re-run this check. If it still fails, stop and ask the human: nobody is "
            "penalised for stopping on this file.",
            file=sys.stderr,
        )
        return 1
    print("append-only merge is clean: nothing lost, nothing resurrected.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
