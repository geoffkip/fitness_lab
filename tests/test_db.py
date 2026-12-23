"""Tests for SQLite schema overview helper and database connectivity."""

import sqlite3

from fitness_health.db import connect_db, get_database_overview


def test_database_overview_missing_file(tmp_path):
    ov = get_database_overview(tmp_path / "nonexistent.db")
    assert ov["exists"] is False


def test_database_overview_reads_tables(tmp_path):
    db = tmp_path / "test.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE daily_whoop (date TEXT PRIMARY KEY, recovery_score REAL)")
        conn.execute("INSERT INTO daily_whoop VALUES ('2026-12-20', 78.0), ('2026-12-21', 82.0)")
        conn.execute("CREATE TABLE sync_state (source TEXT PRIMARY KEY, last_sync_at TEXT, status TEXT, notes TEXT)")
        conn.execute("INSERT INTO sync_state VALUES ('whoop', '2026-12-21T12:00:00Z', 'ok', 'synced')")

    ov = get_database_overview(db)
    assert ov["exists"] is True
    assert ov["total_rows"] == 3
    assert ov["tables"]["daily_whoop"]["rows"] == 2
    assert ov["tables"]["daily_whoop"]["min_date"] == "2026-12-20"
    assert ov["tables"]["daily_whoop"]["max_date"] == "2026-12-21"
    assert len(ov["sync_state"]) == 1

    with connect_db(db, readonly=True) as conn:
        assert conn.execute("SELECT COUNT(*) FROM daily_whoop").fetchone()[0] == 2
