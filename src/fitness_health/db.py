"""Shared SQLite database access helpers for fitness_health."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from fitness_health.config import get_settings


@contextmanager
def connect_db(db_path: str | Path | None = None, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection to health.db with safe timeout and cleanup."""
    resolved = Path(db_path) if db_path is not None else get_settings().db_path
    if readonly:
        uri = f"file:{resolved}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30)
    else:
        conn = sqlite3.connect(str(resolved), timeout=30)
    try:
        yield conn
    finally:
        conn.close()


def get_database_overview(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return table row counts, date spans, and latest sync metadata from health.db."""
    resolved = Path(db_path) if db_path is not None else get_settings().db_path
    if not resolved.exists():
        return {"exists": False, "path": str(resolved), "tables": {}, "sync_state": []}

    with connect_db(resolved, readonly=True) as conn:
        cur = conn.cursor()
        tables_raw = [
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]
        tables: dict[str, dict[str, Any]] = {}
        for t in tables_raw:
            count = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            cols = [r[1] for r in cur.execute(f'PRAGMA table_info("{t}")').fetchall()]
            date_col = next((c for c in ("date", "date_est", "last_sync_at") if c in cols), None)
            min_d = max_d = None
            if date_col and count > 0:
                min_d, max_d = cur.execute(
                    f'SELECT MIN("{date_col}"), MAX("{date_col}") FROM "{t}"'
                ).fetchone()
            tables[t] = {
                "rows": int(count),
                "min_date": min_d,
                "max_date": max_d,
                "columns": cols,
            }

        sync_state = []
        if "sync_state" in tables:
            conn.row_factory = sqlite3.Row
            sync_state = [
                dict(r)
                for r in conn.execute("SELECT source, last_sync_at, status, notes FROM sync_state ORDER BY source")
            ]

    return {
        "exists": True,
        "path": str(resolved),
        "size_mb": round(resolved.stat().st_size / (1024 * 1024), 2),
        "total_rows": sum(v["rows"] for v in tables.values()),
        "tables": tables,
        "sync_state": sync_state,
    }
