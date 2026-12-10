"""Append-only writer for ``research_log/iterations.jsonl`` (SPEC.md §7 rule 3).

Every autonomous session must log what improved **and** at least one concrete case where the
method failed. :class:`nl2vf.contracts.IterationRecord` is the schema; this module is the
only thing that should write it, so the file's one hard property is never violated:

**The log is strictly append-only.** :func:`append_iteration` opens the file in append mode
(``"a"``) and writes exactly one line. It never opens for writing or truncating, never seeks,
and never rewrites a prior byte. The human treats this file as an immutable record: a pull
request that edits or deletes an existing line needs their explicit approval, and no code
path here can produce one.

That matters more than it looks. A research log you can rewrite is a log you can quietly
launder — the counterevidence requirement in §7 rule 3 only means something if yesterday's
inconvenient entry is still there today. The guarantee is enforced by construction (append
mode only) and pinned by a test that asserts earlier bytes survive an append.

**Scope of the guarantee: it attaches to the log on ``main``.** Re-authoring entries that
only exist on an unmerged branch is **not** a history edit — nothing has been recorded yet,
and an agent fixing its own not-yet-merged entries (to migrate them onto this schema, say) is
editing a draft, not rewriting the record. Once entries land on ``main`` nobody rewrites them,
and a pull request that changes or deletes an existing line there needs the human's explicit
approval. Stating the distinction so it is explicit rather than assumed, in both directions.

The one write that is not a new record: if the file already exists, is non-empty, and does
not end in a newline (a hand edit, or an interrupted write), :func:`append_iteration`
appends a single ``"\\n"`` first so the new record does not get glued onto the previous
line. That completes a truncated line without altering any byte already in it.

Owner: Agent 0 (foundation). Written by every agent, per §7.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from nl2vf.contracts import IterationRecord

DEFAULT_ITERATIONS_LOG_PATH = Path("research_log/iterations.jsonl")
"""Repo-root-relative default location of the append-only research log."""

__all__ = [
    "DEFAULT_ITERATIONS_LOG_PATH",
    "append_iteration",
    "iter_iterations",
    "read_iterations",
]


def append_iteration(
    record: IterationRecord, path: Path | str = DEFAULT_ITERATIONS_LOG_PATH
) -> Path:
    """Append one :class:`IterationRecord` to the log and return the path written.

    Opens in append mode only. Existing content is never read, rewritten, reordered or
    truncated, so concurrent appenders cannot lose each other's records and a bad record
    cannot corrupt a good one.

    Args:
        record: the iteration to log. Already validated by Pydantic, including the required
            substantive ``counterevidence``.
        path: log location; parent directories are created if missing.

    Returns:
        The path written.

    Raises:
        ValueError: if the serialized record somehow contains a newline, which would split
            one record across two JSONL lines. (``model_dump_json`` escapes newlines inside
            strings, so this is a guard against a future change, not a reachable state.)
    """
    target = Path(path)
    line = record.model_dump_json()
    if "\n" in line or "\r" in line:
        raise ValueError(
            f"refusing to append a record whose JSON contains a newline; it would split "
            f"across two JSONL lines: {line!r}"
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    needs_terminator = (
        target.is_file() and target.stat().st_size > 0 and not target.read_bytes().endswith(b"\n")
    )
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        if needs_terminator:
            # Completes a truncated final line; alters no byte already written.
            handle.write("\n")
        handle.write(line + "\n")
    return target


def iter_iterations(path: Path | str = DEFAULT_ITERATIONS_LOG_PATH) -> Iterator[IterationRecord]:
    """Yield every record in the log, in file order. Blank lines are skipped.

    A missing log yields nothing: an empty research log and an absent one mean the same
    thing to a reader, and reading must never create the file.

    Raises:
        pydantic.ValidationError: if a line is not a valid :class:`IterationRecord`.
        json.JSONDecodeError: if a line is not valid JSON, with the line number in context.
    """
    target = Path(path)
    if not target.is_file():
        return
    with target.open("r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"{target}:{lineno}: {exc.msg}", exc.doc, exc.pos
                ) from exc
            yield IterationRecord.model_validate(payload)


def read_iterations(path: Path | str = DEFAULT_ITERATIONS_LOG_PATH) -> list[IterationRecord]:
    """Return every record in the log as a list, in file order."""
    return list(iter_iterations(path))
