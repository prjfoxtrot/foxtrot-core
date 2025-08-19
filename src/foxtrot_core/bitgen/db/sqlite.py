"""
foxtrot_core.bitgen.db.sqlite
=============================

Minimal convenience wrapper around :pymod:`sqlite3`. Keeps exactly one
connection open via the object itself or through the context‑manager
protocol.

Public API
----------
DBBase
    * create_table(name, columns) – idempotent table creation
    * insert(table, row)          – single‑row insert

Notes
-----
* The helper intentionally avoids heavy ORMs to keep dependencies to a
  minimum.
* Write operations **auto‑commit** unless the caller explicitly manages
  the transaction by opening the connection via the context‑manager.

Examples
--------
>>> from foxtrot_core.bitgen.db import DBBase
>>> with DBBase("results.sqlite") as db:
...     db.create_table("runs", {"id": "TEXT PRIMARY KEY", "ok": "INTEGER"})
...     db.insert("runs", {"id": "abc", "ok": 1})
"""
from __future__ import annotations

# std‑lib
import sqlite3
from pathlib import Path
from typing import Any, Mapping

# local
from ..logging import get_logger

__all__ = ["DBBase"]

log = get_logger(__name__)


class DBBase:
    """Light‑weight SQLite wrapper.

    Parameters
    ----------
    db_path
        Location of the SQLite database (file is created on first write).

    Notes
    -----
    The object is *thread‑unsafe* by design – provide a dedicated instance
    to every worker / process instead.
    """

    # ------------------------------------------------------------------ #
    # construction
    # ------------------------------------------------------------------ #
    def __init__(self, db_path: str | Path):
        self.path: Path = Path(db_path).expanduser()
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------ #
    # context‑manager helpers
    # ------------------------------------------------------------------ #
    def __enter__(self) -> "DBBase":  # noqa: D401 – imperative naming
        self._conn = sqlite3.connect(self.path)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: D401 – imperative naming
        # Always close – even when exceptions propagate.
        self.close()

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def create_table(self, name: str, columns: Mapping[str, str]) -> None:
        """Create *name* with *columns* if it does not yet exist."""
        cols = ", ".join(f'"{k}" {t}' for k, t in columns.items())
        query = f'CREATE TABLE IF NOT EXISTS "{name}" ({cols})'
        self._execute(query)

    def insert(self, table: str, row: Mapping[str, Any]) -> None:  # noqa: D401
        """Insert *row* into *table*."""
        if not row:
            raise ValueError("row must contain ≥1 column/value pair")

        cols = ", ".join(f'"{col}"' for col in row)
        placeholders = ", ".join("?" for _ in row)
        query = f'INSERT INTO "{table}" ({cols}) VALUES ({placeholders})'
        self._execute(query, tuple(row.values()))

    # ------------------------------------------------------------------ #
    # explicit close
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Close the underlying connection when still open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------ #
    # private helpers
    # ------------------------------------------------------------------ #
    def _get_conn(self) -> sqlite3.Connection:
        """Return a live connection – creates one lazily if needed."""
        if self._conn is None:
            self._conn = sqlite3.connect(self.path)
        return self._conn

    def _execute(self, query: str, params: tuple[Any, ...] | None = None) -> None:
        """Execute *query* inside an implicit transaction."""
        if params is None:
            params = ()
        conn = self._get_conn()
        with conn:  # context‑manager commits/rolls back automatically
            conn.execute(query, params)
