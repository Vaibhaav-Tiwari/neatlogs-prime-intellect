"""The withheld-assertion evaluator: reward Layer 2's grading script (SPEC.md §5.D Layer 2).

This module is deliberately **standard library only** -- no pydantic, no ``verifiers``, no
``nl2vf`` imports -- for one reason: the emitted taskset packages ship it verbatim as
``private_tests.py`` and stage it into a grading sandbox with ``Task.stage_verifier``. A
fresh grading container holds the agent's image, not this repository's virtualenv, so an
assertion script that imported anything would not run there.

That constraint buys a property worth more than the convenience it costs: there is exactly
**one** implementation of the predicate language. The in-process reward path imports
:func:`run_assertions` directly and the staged path executes the same bytes as a script, so
the offline tests in ``tests/`` cover the code that actually grades a rollout. Generated
assertion code that nobody imports is untested code.

Three things this module must never do, and does not:

* **Never be declared as an artifact.** ``best-of-n-judge`` mounts every attempt's collected
  artifacts into the judge container (SPEC.md §9.3, invariant 3a), so a withheld assertion
  in ``TaskData.artifacts`` would be handed straight to Variant B4. It is staged, not
  collected.
* **Never read the network or the wall clock.** It opens one SQLite file read-only and reads
  JSON from disk.
* **Never fail open.** An unknown predicate operator raises. A predicate that silently
  evaluated to ``False`` would make a withheld assertion pass vacuously, which is the exact
  shape of a task that looks graded and is not.

Run as a script::

    python private_tests.py --verifier verifier.json --world <world-root> --calls calls.json

and it prints a JSON verdict to stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

__all__ = [
    "WORLD_OPERATORS",
    "PredicateError",
    "build_world_view",
    "evaluate",
    "explain",
    "run_assertions",
]

WORLD_OPERATORS: frozenset[str] = frozenset(
    {"world_row_exists", "world_row_count_equals", "world_column_equals"}
)
"""Operators that read post-episode world state.

Named as a set because reward Layer 1 must **not** use any of them: Layer 1 is the
production-observable signal that Variant B4 is allowed to rerank on, and a Layer 1
predicate that read the graded world would be a silent invariant-3 violation. The compiler
rejects a Layer 1 signature that references one of these (see
:class:`nl2vf.compiler.plan.Layer1Signature`).
"""

_DB_FILENAME = "world.sqlite"
_WORKSPACE_DIRNAME = "workspace"


class PredicateError(ValueError):
    """An unevaluatable predicate: unknown operator, missing field, or absent world.

    Always raised, never swallowed. A predicate the evaluator cannot decide is not
    ``False``; treating it as ``False`` would turn a broken Layer 1 signature into apparent
    perfect Detection parity and a broken Layer 2 assertion into a free pass.
    """


# --------------------------------------------------------------------------------------
# The view: a plain dict of everything a predicate may read
# --------------------------------------------------------------------------------------


def build_world_view(world_root: str | Path) -> dict[str, Any]:
    """Read a hermetic world off disk into the ``tables`` / ``files`` halves of a view.

    Opens the SQLite database read-only (``mode=ro``) so grading can never mutate the
    evidence it is reading.

    Raises:
        PredicateError: if there is no world at ``world_root``.
    """
    root = Path(world_root)
    database = root / _DB_FILENAME
    if not database.is_file():
        raise PredicateError(
            f"no world database at {database}: Layer 2 cannot assert on post-episode state "
            f"that was never materialized. This is a compiler or setup failure, not a "
            f"failing assertion -- scoring 0.0 here would blame the agent for it."
        )
    tables: dict[str, list[dict[str, Any]]] = {}
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        names = [
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
            ).fetchall()
        ]
        for name in names:
            rows = connection.execute(f'SELECT * FROM "{name}" ORDER BY rowid').fetchall()
            tables[name] = [{str(key): row[key] for key in row.keys()} for row in rows]
    finally:
        connection.close()

    files: dict[str, str] = {}
    workspace = root / _WORKSPACE_DIRNAME
    if workspace.is_dir():
        for path in sorted(workspace.rglob("*")):
            if path.is_file():
                files[str(path.relative_to(workspace))] = path.read_text(encoding="utf-8")
    return {"tables": tables, "files": files}


def make_view(
    *,
    calls: list[dict[str, Any]] | None = None,
    assistant_texts: list[str] | None = None,
    final_text: str = "",
    errors: list[dict[str, Any]] | None = None,
    tables: dict[str, list[dict[str, Any]]] | None = None,
    files: dict[str, str] | None = None,
    unrecognized: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Assemble a view dict. ``tables``/``files`` are ``None`` when no world is available.

    A view without a world is exactly what reward Layer 1 gets during Gate 2A's offline
    rescore of a production trace: there is no post-episode database to read, which is why
    Layer 1 may only use production-observable operators.
    """
    return {
        "calls": list(calls or []),
        "assistant_texts": list(assistant_texts or []),
        "final_text": final_text,
        "errors": list(errors or []),
        "tables": tables,
        "files": files,
        # Spans whose kind the normalizer did not recognize. Non-empty means this view may
        # be MISSING calls, so Layer 1 must not report parity from it -- see
        # nl2vf.rewards.span_roles.UNRECOGNIZED_KINDS.
        "unrecognized": list(unrecognized or []),
    }


# --------------------------------------------------------------------------------------
# The predicate evaluator
# --------------------------------------------------------------------------------------


def evaluate(predicate: dict[str, Any], view: dict[str, Any]) -> bool:
    """Evaluate one predicate against a view.

    Regular expressions are searched (not fully matched) case-insensitively, because the
    patterns come from Detection rules written against prose.

    Raises:
        PredicateError: on an unknown operator, a missing required field, or a world
            operator evaluated against a view that carries no world.
    """
    op = predicate.get("op")
    if not isinstance(op, str):
        raise PredicateError(f"predicate has no string 'op': {predicate!r}")

    if op == "always_true":
        return True
    if op == "and":
        return all(evaluate(child, view) for child in _operands(predicate))
    if op == "or":
        return any(evaluate(child, view) for child in _operands(predicate))
    if op == "not":
        operands = _operands(predicate)
        if len(operands) != 1:
            raise PredicateError(f"'not' takes exactly one operand, got {len(operands)}")
        return not evaluate(operands[0], view)

    if op in WORLD_OPERATORS:
        return _evaluate_world(op, predicate, view)
    if op.startswith("tool_"):
        return _evaluate_tool(op, predicate, view)
    if op == "final_text_matches":
        return _search(_require(predicate, "pattern"), view.get("final_text") or "")
    if op == "any_assistant_text_matches":
        pattern = _require(predicate, "pattern")
        return any(_search(pattern, text) for text in view.get("assistant_texts") or [])
    if op == "error_recorded":
        wanted = predicate.get("error_type")
        errors = view.get("errors") or []
        if wanted is None:
            return bool(errors)
        return any(str(error.get("type")) == wanted for error in errors)

    raise PredicateError(
        f"unknown predicate operator {op!r}. The operator vocabulary is closed on purpose: "
        f"an unrecognized operator raises rather than evaluating to False, because a "
        f"predicate that silently never fires reads as a passing assertion."
    )


def _evaluate_tool(op: str, predicate: dict[str, Any], view: dict[str, Any]) -> bool:
    calls: list[dict[str, Any]] = view.get("calls") or []

    if op == "tool_called_before":
        first = _first_index(calls, _require(predicate, "tool"), succeeded_only=True)
        second = _first_index(calls, _require(predicate, "other_tool"), succeeded_only=False)
        return first is not None and second is not None and first < second

    tool = _require(predicate, "tool")
    matching = [call for call in calls if call.get("tool") == tool]

    if op == "tool_succeeded_with_args":
        # Every pattern must match on ONE successful call. And-ing several
        # `tool_arg_matches` would let two different calls satisfy the clauses between them,
        # which is how "the agent read the applicable policy" degrades into "the agent read
        # some policy and also mentioned the right region somewhere".
        patterns = predicate.get("arg_patterns") or {}
        if not patterns:
            raise PredicateError(
                "predicate op='tool_succeeded_with_args' requires a non-empty 'arg_patterns'"
            )
        return any(
            all(
                _search(pattern, _stringify((call.get("arguments") or {}).get(argument)))
                for argument, pattern in patterns.items()
            )
            for call in matching
            if call.get("ok")
        )

    if op == "tool_called":
        return bool(matching)
    if op == "tool_succeeded":
        return any(bool(call.get("ok")) for call in matching)
    if op == "tool_call_count_at_least":
        return len(matching) >= int(_require(predicate, "count"))
    if op == "tool_call_count_at_most":
        return len(matching) <= int(_require(predicate, "count"))
    if op == "tool_arg_matches":
        argument = _require(predicate, "argument")
        pattern = _require(predicate, "pattern")
        return any(
            _search(pattern, _stringify((call.get("arguments") or {}).get(argument)))
            for call in matching
        )
    if op == "tool_result_matches":
        pattern = _require(predicate, "pattern")
        return any(_search(pattern, _stringify(call.get("result"))) for call in matching)

    raise PredicateError(f"unknown tool predicate operator {op!r}")


def _evaluate_world(op: str, predicate: dict[str, Any], view: dict[str, Any]) -> bool:
    tables = view.get("tables")
    if tables is None:
        raise PredicateError(
            f"predicate {op!r} reads post-episode world state, but this view carries no "
            f"world. Reward Layer 1 must stay production-observable (invariant 3), so it "
            f"may not use {sorted(WORLD_OPERATORS)}; only Layer 2 may."
        )
    table = _require(predicate, "table")
    if table not in tables:
        raise PredicateError(
            f"world has no table {table!r} (tables: {sorted(tables)}); an assertion against "
            f"a missing table cannot be decided"
        )
    where = predicate.get("where") or {}
    rows = [row for row in tables[table] if _row_matches(row, where)]

    if op == "world_row_exists":
        return bool(rows)
    if op == "world_row_count_equals":
        return len(rows) == int(_require(predicate, "count"))
    if op == "world_column_equals":
        column = _require(predicate, "column")
        expected = predicate.get("value")
        if not rows:
            return False
        return all(_values_equal(row.get(column), expected) for row in rows)
    raise PredicateError(f"unknown world predicate operator {op!r}")  # pragma: no cover


def explain(predicate: dict[str, Any], view: dict[str, Any]) -> str:
    """A one-line, human-readable account of why a predicate decided as it did.

    Used in Layer 2 failure detail so a 0.0 says *what the agent did not do to the world*
    rather than merely that it failed.
    """
    op = predicate.get("op")
    try:
        value = evaluate(predicate, view)
    except PredicateError as exc:
        return f"{op}: undecidable ({exc})"
    if op in {"and", "or"}:
        parts = ", ".join(explain(child, view) for child in _operands(predicate))
        return f"{op}({parts}) = {value}"
    if op == "not":
        return f"not({explain(_operands(predicate)[0], view)}) = {value}"
    reported = (
        "tool",
        "other_tool",
        "argument",
        "pattern",
        "count",
        "table",
        "column",
        "value",
        "where",
        "error_type",
    )
    detail = {
        key: predicate[key]
        for key in reported
        if predicate.get(key) is not None and predicate.get(key) != {}
    }
    return f"{op}({json.dumps(detail, sort_keys=True, default=str)}) = {value}"


# --------------------------------------------------------------------------------------
# Running a verifier plan's Layer 2 assertions
# --------------------------------------------------------------------------------------


def run_assertions(
    verifier: dict[str, Any],
    view: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate every Layer 2 assertion in ``verifier`` against ``view``.

    Returns a verdict dict::

        {"score": 0.0 | 1.0,
         "passed": ["name", ...],
         "failed": [{"name": ..., "description": ..., "required": ..., "why": ...}, ...],
         "errored": [{"name": ..., "error": ...}, ...]}

    The score is ``1.0`` only when **every required** assertion holds. An assertion that
    could not be evaluated counts as a failure, not a pass: an undecidable withheld
    assertion is a broken verifier, and scoring it as success is how a task silently stops
    checking anything.

    A verifier plan with no Layer 2 assertions at all returns ``score = 1.0`` with
    ``"no_assertions": true`` set, so a caller can refuse to treat that as a graded pass --
    :func:`nl2vf.rewards.scoring.compose` does exactly that.
    """
    assertions = list(verifier.get("layer2_assertions") or [])
    passed: list[str] = []
    failed: list[dict[str, Any]] = []
    errored: list[dict[str, Any]] = []
    by_kind: dict[str, dict[str, int]] = {}

    for assertion in assertions:
        name = str(assertion.get("name") or "<unnamed>")
        predicate = assertion.get("holds_when") or {}
        required = bool(assertion.get("required", True))
        kind = str(assertion.get("kind") or "world_state")
        try:
            holds = evaluate(predicate, view)
        except PredicateError as exc:
            errored.append(
                {"name": name, "required": required, "kind": kind, "error": str(exc)}
            )
            by_kind.setdefault(kind, {"total": 0, "held": 0})["total"] += 1
            continue
        tally = by_kind.setdefault(kind, {"total": 0, "held": 0})
        tally["total"] += 1
        if holds:
            tally["held"] += 1
            passed.append(name)
        else:
            failed.append(
                {
                    "name": name,
                    "description": assertion.get("description"),
                    "required": required,
                    "kind": assertion.get("kind"),
                    "why": explain(predicate, view),
                }
            )

    blocking = [item for item in failed if item["required"]] + [
        item for item in errored if item["required"]
    ]
    verdict: dict[str, Any] = {
        "score": 0.0 if blocking else 1.0,
        "passed": passed,
        "failed": failed,
        "errored": errored,
        "assertion_count": len(assertions),
        # Per-kind scores exist because the two kinds have different threat models. A
        # `tool_execution` assertion reads the host-side record of what actually ran; a
        # `world_state` assertion reads a database on a filesystem that, under shared
        # grading in a network-only sandbox, a shell-capable solver can write to directly.
        # Reporting one conflated number would hide that asymmetry.
        "by_kind": {
            kind: {
                "total": tally["total"],
                "held": tally["held"],
                "score": 1.0 if tally["held"] == tally["total"] else 0.0,
            }
            for kind, tally in sorted(by_kind.items())
        },
    }
    if not assertions:
        verdict["no_assertions"] = True
    return verdict


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _operands(predicate: dict[str, Any]) -> list[dict[str, Any]]:
    operands = predicate.get("operands")
    if not isinstance(operands, list) or not operands:
        raise PredicateError(
            f"predicate op={predicate.get('op')!r} requires a non-empty 'operands' list"
        )
    return operands


def _require(predicate: dict[str, Any], field: str) -> Any:
    value = predicate.get(field)
    if value is None:
        raise PredicateError(
            f"predicate op={predicate.get('op')!r} requires field {field!r}, which is absent"
        )
    return value


def _search(pattern: str, text: str) -> bool:
    try:
        return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None
    except re.error as exc:
        raise PredicateError(f"invalid regular expression {pattern!r}: {exc}") from exc


def _first_index(
    calls: list[dict[str, Any]], tool: str, *, succeeded_only: bool
) -> int | None:
    for index, call in enumerate(calls):
        if call.get("tool") != tool:
            continue
        if succeeded_only and not call.get("ok"):
            continue
        return index
    return None


def _row_matches(row: dict[str, Any], where: dict[str, Any]) -> bool:
    return all(_values_equal(row.get(column), expected) for column, expected in where.items())


def _values_equal(actual: Any, expected: Any) -> bool:
    """Compare a stored SQLite value with an expected JSON value.

    SQLite has no boolean type, so ``True`` round-trips as ``1``; comparing them with
    ``==`` alone would make an obviously-correct assertion fail. Numeric strings are *not*
    coerced: ``"1"`` and ``1`` stay distinct, because a text column holding ``"1"`` is
    genuinely different data from an integer column holding ``1``.
    """
    if isinstance(expected, bool) and isinstance(actual, int) and not isinstance(actual, bool):
        return actual == int(expected)
    if isinstance(actual, bool) and isinstance(expected, int) and not isinstance(expected, bool):
        return int(actual) == expected
    return bool(actual == expected)


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)


def main(argv: list[str] | None = None) -> int:
    """Script entrypoint used when this file is staged as ``private_tests.py``."""
    parser = argparse.ArgumentParser(
        description="Evaluate withheld Layer 2 assertions against a post-episode world."
    )
    parser.add_argument("--verifier", required=True, help="Path to verifier.json.")
    parser.add_argument("--world", required=True, help="Path to the world root directory.")
    parser.add_argument(
        "--calls", required=True, help="Path to the rollout's JSON tool-call log."
    )
    arguments = parser.parse_args(argv)

    verifier = json.loads(Path(arguments.verifier).read_text(encoding="utf-8"))
    payload = json.loads(Path(arguments.calls).read_text(encoding="utf-8"))
    world = build_world_view(arguments.world)
    view = make_view(
        calls=payload.get("calls") or [],
        assistant_texts=payload.get("assistant_texts") or [],
        final_text=payload.get("final_text") or "",
        errors=payload.get("errors") or [],
        tables=world["tables"],
        files=world["files"],
    )
    verdict = run_assertions(verifier, view)
    # The caller parses stdout, so nothing else may be printed here.
    sys.stdout.write(json.dumps(verdict, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - script entrypoint
    raise SystemExit(main())
