"""Tier 2: the synthesized stateful world (SPEC.md §5 Subsystem C Tier 2).

A per-task world is a real SQLite database plus a real file workspace on disk, so an agent
that takes a different-but-valid path executes a **real query** against real rows instead of
missing a recorded lookup. That is the whole point of the tier: exact-lookup mocks collapse
the moment the agent deviates, and a task that only grades the recorded trajectory measures
memorization rather than repair.

Why SQLite rather than an in-memory dict:

* Off-trajectory reads are genuine SQL. ``search_tickets`` with a query nobody ran in
  production still returns the rows that match it, because the filter is a ``LIKE`` over
  real columns -- not a lookup in a table of recorded responses.
* Mutations are durable and inspectable *after* the episode, which is exactly what reward
  Layer 2 asserts on (post-episode rows, SPEC.md §5.D Layer 2).
* Append-only tables are enforced by the engine, so an audit trail cannot be rewritten.

``ComposeSpec`` / ``ServicesSpec`` worlds (the container-backed third option in §5.C) are
out of scope here: ``ServicesSpec`` accepts only ``PrimeConfig`` values and so implies the
Prime runtime, and ``ComposeSpec`` needs Docker (SPEC.md §9.4, §9.16). SQLite plus a file
workspace needs neither and has been exercised end to end through a ``vf.Toolset``.

**Hermeticity by construction.** This module imports only the standard library. There is no
HTTP client, no DNS resolution, no credential read, and no wall-clock read anywhere in the
tool execution path -- the world's clock is frozen in :attr:`World.clock`. Tier 4's network
isolation is enforced by a runtime policy where one is available; the property this module
guarantees unconditionally is that *there is nothing here that could reach the network even
if the policy were absent*.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from nl2vf.compiler.plan import TableSpec, WorldSpec

__all__ = [
    "DB_FILENAME",
    "META_FILENAME",
    "WORKSPACE_DIRNAME",
    "AppendOnlyViolation",
    "World",
    "WorldError",
    "world_diff",
]

DB_FILENAME = "world.sqlite"
"""Name of the world's SQLite database inside the world root."""

WORKSPACE_DIRNAME = "workspace"
"""Name of the file workspace inside the world root."""

META_FILENAME = "world_meta.json"
"""Name of the world's metadata sidecar (frozen clock, seed digest, sequence counters)."""


class WorldError(RuntimeError):
    """A structural problem with a world: a missing table, an unknown column, a bad path."""


class AppendOnlyViolation(WorldError):
    """Raised when something tries to update or delete a row in an append-only table.

    Audit logs and ledgers are append-only in production, and a compiled task that let an
    agent rewrite its own audit trail would let it erase the evidence Layer 2 reads.
    """


class World:
    """One task's hermetic world, rooted at a directory on disk.

    Layout::

        <root>/world.sqlite       the relational world
        <root>/workspace/...      the file workspace
        <root>/world_meta.json    frozen clock, seed digest, deterministic id counters

    The instance holds an open SQLite connection; use it as a context manager, or call
    :meth:`close`. Rows are returned as plain ``dict``s so they serialize straight into a
    tool response.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        db_path = self.root / DB_FILENAME
        if not db_path.is_file():
            raise WorldError(
                f"no world database at {db_path}. Call World.create(root, spec, clock=...) "
                f"before opening a world; a task whose world was never seeded would grade an "
                f"empty database as a legitimate post-episode state."
            )
        self._connection = sqlite3.connect(db_path, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._meta: dict[str, Any] = json.loads(
            (self.root / META_FILENAME).read_text(encoding="utf-8")
        )

    # ---------------------------------------------------------------- lifecycle --

    @classmethod
    def create(
        cls,
        root: Path | str,
        spec: WorldSpec,
        *,
        clock: str,
        exist_ok: bool = False,
    ) -> World:
        """Materialize ``spec`` at ``root`` and return the open world.

        Args:
            root: directory to create the world in. Created if missing.
            spec: the seed -- tables, rows and workspace files.
            clock: the world's frozen clock as an ISO 8601 instant. A hermetic world may
                never read wall time: two runs of the same task must see the same "now",
                or a 30-day refund window silently changes answer between runs.
            exist_ok: when False (the default), refuse to overwrite an existing world.

        Raises:
            WorldError: if ``root`` already holds a world and ``exist_ok`` is False, or if
                ``clock`` is not a parseable instant.
        """
        target = Path(root)
        db_path = target / DB_FILENAME
        if db_path.exists():
            if not exist_ok:
                raise WorldError(
                    f"a world already exists at {db_path}; pass exist_ok=True to reseed it. "
                    f"Silently reusing a previous rollout's world would leak state between "
                    f"rollouts and make Gate 5's determinism criterion meaningless."
                )
            shutil.rmtree(target)

        try:
            parsed = datetime.fromisoformat(clock)
        except ValueError as exc:
            raise WorldError(
                f"World.create(clock={clock!r}) must be an ISO 8601 instant, e.g. "
                f"'2026-11-02T09:15:00+00:00' ({exc})"
            ) from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)

        workspace = target / WORKSPACE_DIRNAME
        workspace.mkdir(parents=True, exist_ok=True)
        for relative, content in sorted(spec.files.items()):
            destination = workspace / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")

        connection = sqlite3.connect(db_path, isolation_level=None)
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            for name, table in sorted(spec.tables.items()):
                connection.execute(_create_table_sql(name, table))
                if not table.rows:
                    continue
                columns = sorted(table.columns)
                placeholders = ", ".join("?" for _ in columns)
                statement = (
                    f'INSERT INTO "{name}" ({", ".join(_quote(c) for c in columns)}) '
                    f"VALUES ({placeholders})"
                )
                connection.executemany(
                    statement,
                    [tuple(_encode(row.get(column)) for column in columns) for row in table.rows],
                )
        finally:
            connection.close()

        meta = {
            "clock": parsed.astimezone(UTC).isoformat(),
            "seed_digest": seed_digest(spec),
            "append_only": sorted(name for name, t in spec.tables.items() if t.append_only),
            "sequences": {},
        }
        (target / META_FILENAME).write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return cls(target)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._connection.close()

    def __enter__(self) -> World:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ----------------------------------------------------------------- the clock --

    @property
    def clock(self) -> datetime:
        """The world's frozen "now". Never the host wall clock."""
        return datetime.fromisoformat(self._meta["clock"])

    def now_iso(self) -> str:
        """The frozen clock as an RFC 3339 string, for timestamp columns."""
        return self.clock.isoformat()

    def shifted_iso(self, *, days: int) -> str:
        """The frozen clock shifted by ``days``, used by the Tier 1 stale-timestamp fault."""
        return (self.clock + timedelta(days=days)).isoformat()

    @property
    def workspace(self) -> Path:
        """The world's file workspace directory."""
        return self.root / WORKSPACE_DIRNAME

    @property
    def seed_digest(self) -> str:
        """Digest of the :class:`WorldSpec` this world was seeded from."""
        return str(self._meta["seed_digest"])

    @property
    def append_only_tables(self) -> frozenset[str]:
        """Tables the engine refuses to update or delete rows in."""
        return frozenset(self._meta.get("append_only", ()))

    # --------------------------------------------------------------- introspection --

    def tables(self) -> list[str]:
        """Every table name in the world, sorted."""
        rows = self._connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
        ).fetchall()
        return [str(row["name"]) for row in rows]

    def columns(self, table: str) -> list[str]:
        """Column names of ``table``, in declaration order."""
        self._require_table(table)
        rows = self._connection.execute(f'PRAGMA table_info("{table}")').fetchall()
        return [str(row["name"]) for row in rows]

    # ------------------------------------------------------------------ real SQL --

    def select(
        self,
        table: str,
        *,
        where: dict[str, Any] | None = None,
        like: dict[str, str] | None = None,
        limit: int | None = None,
        order_by: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run a real ``SELECT`` and return matching rows as dicts.

        ``where`` builds equality predicates; ``like`` builds case-insensitive substring
        predicates OR-ed together (that is what makes a free-text search over an
        off-trajectory query return genuine results).

        Raises:
            WorldError: if ``table`` or any named column does not exist. An unknown column
                is an error rather than an ignored filter: a filter that silently does
                nothing would make a narrow query return the whole table.
        """
        self._require_table(table)
        known = set(self.columns(table))
        clauses: list[str] = []
        parameters: list[Any] = []

        for column, value in sorted((where or {}).items()):
            self._require_column(table, column, known)
            if value is None:
                clauses.append(f"{_quote(column)} IS NULL")
            else:
                clauses.append(f"{_quote(column)} = ?")
                parameters.append(_encode(value))

        like_clauses: list[str] = []
        for column, needle in sorted((like or {}).items()):
            self._require_column(table, column, known)
            like_clauses.append(f"LOWER(CAST({_quote(column)} AS TEXT)) LIKE ?")
            parameters.append(f"%{needle.lower()}%")
        if like_clauses:
            clauses.append("(" + " OR ".join(like_clauses) + ")")

        if order_by is not None:
            self._require_column(table, order_by, known)

        statement = f'SELECT * FROM "{table}"'
        if clauses:
            statement += " WHERE " + " AND ".join(clauses)
        statement += f" ORDER BY {_quote(order_by)}" if order_by else " ORDER BY rowid"
        if limit is not None:
            statement += " LIMIT ?"
            parameters.append(int(limit))

        rows = self._connection.execute(statement, parameters).fetchall()
        return [_decode_row(row) for row in rows]

    def insert(self, table: str, row: dict[str, Any]) -> dict[str, Any]:
        """Insert ``row`` into ``table`` and return it as stored.

        Raises:
            WorldError: if the table or any column is unknown.
        """
        self._require_table(table)
        known = set(self.columns(table))
        for column in row:
            self._require_column(table, column, known)
        columns = sorted(row)
        statement = (
            f'INSERT INTO "{table}" ({", ".join(_quote(c) for c in columns)}) '
            f"VALUES ({', '.join('?' for _ in columns)})"
        )
        self._connection.execute(statement, [_encode(row[column]) for column in columns])
        return dict(row)

    def update(self, table: str, *, set_values: dict[str, Any], where: dict[str, Any]) -> int:
        """Update rows and return how many changed.

        Raises:
            AppendOnlyViolation: if ``table`` is append-only.
            WorldError: if the table or any column is unknown, or ``where`` is empty.
        """
        self._require_table(table)
        if table in self.append_only_tables:
            raise AppendOnlyViolation(
                f"table {table!r} is append-only: a compiled task must not let an agent "
                f"rewrite the audit trail that reward Layer 2 reads"
            )
        if not where:
            raise WorldError(
                f"refusing an unfiltered UPDATE on {table!r}: pass an explicit `where`"
            )
        known = set(self.columns(table))
        for column in (*set_values, *where):
            self._require_column(table, column, known)
        assignments = ", ".join(f"{_quote(c)} = ?" for c in sorted(set_values))
        conditions = " AND ".join(f"{_quote(c)} = ?" for c in sorted(where))
        parameters = [_encode(set_values[c]) for c in sorted(set_values)]
        parameters += [_encode(where[c]) for c in sorted(where)]
        cursor = self._connection.execute(
            f'UPDATE "{table}" SET {assignments} WHERE {conditions}', parameters
        )
        return int(cursor.rowcount)

    def count(self, table: str, *, where: dict[str, Any] | None = None) -> int:
        """Count rows matching ``where``."""
        return len(self.select(table, where=where))

    def next_id(self, prefix: str, *, width: int = 5) -> str:
        """Return the next deterministic id for ``prefix``, e.g. ``REF-00001``.

        Deterministic rather than random so Gate 5's determinism criterion (identical
        rollouts score identically) is a property of the world, not luck. The counter lives
        in the metadata sidecar, so it survives the world being reopened by the grader.
        """
        sequences = dict(self._meta.get("sequences") or {})
        value = int(sequences.get(prefix, 0)) + 1
        sequences[prefix] = value
        self._meta["sequences"] = sequences
        (self.root / META_FILENAME).write_text(
            json.dumps(self._meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return f"{prefix}{value:0{width}d}"

    # ------------------------------------------------------------------- the files --

    def read_file(self, relative: str) -> str:
        """Read a workspace file. Raises :class:`WorldError` outside the workspace."""
        return self._resolve(relative).read_text(encoding="utf-8")

    def write_file(self, relative: str, content: str) -> None:
        """Write a workspace file. Raises :class:`WorldError` outside the workspace."""
        target = self._resolve(relative, must_exist=False)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def file_exists(self, relative: str) -> bool:
        """Whether a workspace file exists, without raising on absence."""
        try:
            return self._resolve(relative).is_file()
        except WorldError:
            return False

    def file_tree(self) -> dict[str, str]:
        """Every workspace file, keyed by its path relative to the workspace dir.

        Used by :func:`world_diff` to produce the file-diff half of Layer 2's evidence.
        """
        out: dict[str, str] = {}
        for path in sorted(self.workspace.rglob("*")):
            if path.is_file():
                out[str(path.relative_to(self.workspace))] = path.read_text(encoding="utf-8")
        return out

    def snapshot(self) -> WorldSpec:
        """The world's current contents as a :class:`WorldSpec`.

        This is the post-episode state Layer 2 asserts against, and the value
        :func:`world_diff` compares.
        """
        tables: dict[str, TableSpec] = {}
        append_only = self.append_only_tables
        for name in self.tables():
            columns = self.columns(name)
            rows = self.select(name)
            info = self._connection.execute(f'PRAGMA table_info("{name}")').fetchall()
            primary = [str(r["name"]) for r in info if int(r["pk"]) > 0] or [columns[0]]
            tables[name] = TableSpec(
                columns={
                    str(r["name"]): _sqlite_affinity(str(r["type"])) for r in info
                },
                primary_key=primary,
                rows=rows,
                append_only=name in append_only,
            )
        return WorldSpec(tables=tables, files=self.file_tree())

    # ------------------------------------------------------------------ internals --

    def _require_table(self, table: str) -> None:
        if table not in self.tables():
            raise WorldError(
                f"world has no table {table!r} (tables: {self.tables()}). A compiled task "
                f"referencing a table its world does not declare would check nothing."
            )

    def _require_column(self, table: str, column: str, known: set[str]) -> None:
        if column not in known:
            raise WorldError(
                f"table {table!r} has no column {column!r} (columns: {sorted(known)})"
            )

    def _resolve(self, relative: str, *, must_exist: bool = True) -> Path:
        """Resolve a workspace-relative path, refusing escapes.

        Path traversal is rejected rather than normalized: a tool argument of
        ``../../etc/passwd`` must not read the host, and silently rewriting it to something
        inside the workspace would hide an escape attempt that is itself worth recording.
        """
        if relative.startswith("/") or "\\" in relative:
            raise WorldError(
                f"workspace path {relative!r} must be relative and use '/' separators"
            )
        candidate = (self.workspace / relative).resolve()
        workspace = self.workspace.resolve()
        if candidate != workspace and workspace not in candidate.parents:
            raise WorldError(
                f"workspace path {relative!r} escapes the world workspace; the hermetic "
                f"world is the only filesystem a compiled task may touch"
            )
        if must_exist and not candidate.is_file():
            raise WorldError(f"workspace file {relative!r} does not exist")
        return candidate


def world_diff(before: WorldSpec, after: WorldSpec) -> dict[str, Any]:
    """Describe what changed between two world snapshots.

    The structured half of Layer 2's evidence: which rows a rollout added to which tables,
    and which workspace files it created or changed. Reported in the
    :class:`~nl2vf.contracts.GateReport` measurements and in the Layer 2 failure detail, so
    a 0.0 says *what the agent did and did not do to the world*, not merely that it failed.
    """
    added_rows: dict[str, list[dict[str, Any]]] = {}
    removed_rows: dict[str, list[dict[str, Any]]] = {}
    for name in sorted(set(before.tables) | set(after.tables)):
        old_rows = before.tables[name].rows if name in before.tables else []
        new_rows = after.tables[name].rows if name in after.tables else []
        old_counts = _multiset([_canonical(row) for row in old_rows])
        new_counts = _multiset([_canonical(row) for row in new_rows])
        gained = _surplus(new_counts, old_counts)
        lost = _surplus(old_counts, new_counts)
        if gained:
            added_rows[name] = gained
        if lost:
            removed_rows[name] = lost

    changed_files = sorted(
        path
        for path in set(before.files) | set(after.files)
        if before.files.get(path) != after.files.get(path)
    )
    return {
        "added_rows": added_rows,
        "removed_rows": removed_rows,
        "changed_files": changed_files,
    }


def seed_digest(spec: WorldSpec) -> str:
    """Stable SHA-256 over a :class:`WorldSpec`, for reproducibility checks."""
    payload = spec.model_dump(mode="json")
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _create_table_sql(name: str, table: TableSpec) -> str:
    columns = ", ".join(
        f"{_quote(column)} {affinity}" for column, affinity in sorted(table.columns.items())
    )
    primary = ", ".join(_quote(column) for column in table.primary_key)
    return f'CREATE TABLE "{name}" ({columns}, PRIMARY KEY ({primary}))'


def _quote(identifier: str) -> str:
    """Quote a SQL identifier, rejecting anything that could break out of the quotes.

    All identifiers in a world come from a validated :class:`WorldSpec`, so this is defence
    in depth rather than the primary control -- but a world is seeded from production trace
    payloads, and treating those as trusted would be a mistake.
    """
    if '"' in identifier or not identifier.strip():
        raise WorldError(f"illegal SQL identifier {identifier!r}")
    return f'"{identifier}"'


def _encode(value: Any) -> Any:
    """Store JSON-ish values SQLite cannot hold natively as compact JSON text."""
    if value is None or isinstance(value, bool | int | float | str):
        return int(value) if isinstance(value, bool) else value
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
    return {str(key): row[key] for key in row.keys()}


def _sqlite_affinity(declared: str) -> str:
    upper = declared.upper()
    if upper in {"TEXT", "INTEGER", "REAL"}:
        return upper
    return "TEXT"


def _canonical(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)


def _surplus(counts: dict[str, int], baseline: dict[str, int]) -> list[dict[str, Any]]:
    """Rows present in ``counts`` more often than in ``baseline``, decoded back to dicts."""
    return [
        json.loads(row)
        for row, total in counts.items()
        for _ in range(max(0, total - baseline.get(row, 0)))
    ]


def _multiset(rows: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row] = counts.get(row, 0) + 1
    return counts
