#!/usr/bin/env python3
"""Initialize the SQLite health.db schema."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sqlite3

DB_PATH = get_db_path()
SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS activities (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    date TEXT NOT NULL,
    start_time TEXT,
    end_time TEXT,
    activity_type TEXT,
    name TEXT,
    distance_km REAL,
    duration_min REAL,
    moving_duration_min REAL,
    avg_pace_min_per_mi REAL,
    avg_hr REAL,
    max_hr REAL,
    avg_power_w REAL,
    avg_cadence_spm REAL,
    elevation_gain_m REAL,
    elevation_loss_m REAL,
    calories REAL,
    whoop_strain REAL,
    weather_temp_c REAL,
    weather_humidity_pct REAL,
    aerobic_decoupling_pct REAL,
    hr_zones_json TEXT,
    splits_json TEXT,
    raw_json TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_activities_date ON activities(date);
CREATE INDEX IF NOT EXISTS idx_activities_source_type ON activities(source, activity_type);

CREATE TABLE IF NOT EXISTS daily_whoop (
    date TEXT PRIMARY KEY,
    recovery_score REAL,
    recovery_zone TEXT,
    rhr_bpm REAL,
    hrv_rmssd_ms REAL,
    spo2_pct REAL,
    skin_temp_c REAL,
    respiratory_rate REAL,
    day_strain REAL,
    energy_burned_kj REAL,
    sleep_duration_min REAL,
    sleep_efficiency_pct REAL,
    sleep_performance_pct REAL,
    rem_min REAL,
    deep_min REAL,
    light_min REAL,
    awake_min REAL,
    restorative_sleep_pct REAL,
    raw_json TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS daily_garmin (
    date TEXT PRIMARY KEY,
    steps INTEGER,
    rhr_bpm REAL,
    vo2_max REAL,
    lactate_threshold_hr REAL,
    lactate_threshold_pace_min_per_mi REAL,
    running_ftp_w REAL,
    weight_lbs REAL,
    body_battery_high INTEGER,
    body_battery_low INTEGER,
    stress_avg REAL,
    hrv_status TEXT,
    raw_json TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS daily_google (
    date TEXT PRIMARY KEY,
    steps INTEGER,
    pixel_rhr REAL,
    pixel_hrv_ms REAL,
    pixel_resp_rate REAL,
    vo2_max REAL,
    calories_burned REAL,
    raw_json TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS nutrition_logs (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    date TEXT NOT NULL,
    logged_at TEXT,
    meal_name TEXT,
    calories REAL,
    protein_g REAL,
    carbs_g REAL,
    fat_g REAL,
    fiber_g REAL,
    sugar_g REAL,
    sodium_mg REAL,
    is_after_8pm INTEGER DEFAULT 0,
    raw_json TEXT,
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_nutrition_date ON nutrition_logs(date);

CREATE TABLE IF NOT EXISTS life_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    category TEXT,
    title TEXT NOT NULL,
    notes TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS sync_state (
    source TEXT PRIMARY KEY,
    last_sync_at TEXT,
    last_cursor TEXT,
    status TEXT,
    notes TEXT
);

CREATE VIEW IF NOT EXISTS daily_summary AS
SELECT
    COALESCE(w.date, g.date, ga.date) AS date,
    w.recovery_score,
    w.recovery_zone,
    w.rhr_bpm AS whoop_rhr,
    w.hrv_rmssd_ms AS whoop_hrv_ms,
    w.day_strain,
    w.energy_burned_kj,
    w.sleep_duration_min,
    w.restorative_sleep_pct,
    ga.weight_lbs,
    ga.vo2_max AS garmin_vo2_max,
    g.steps AS pixel_steps,
    g.pixel_rhr,
    g.pixel_hrv_ms,
    g.pixel_resp_rate,
    g.vo2_max AS pixel_vo2_max
FROM daily_whoop w
FULL OUTER JOIN daily_google g ON w.date = g.date
FULL OUTER JOIN daily_garmin ga ON COALESCE(w.date, g.date) = ga.date;
"""


def init_db(db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
        cur = conn.execute(
            "SELECT name, type FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        )
        items = cur.fetchall()
        print(f"Initialized {db_path} with {len(items)} objects:")
        for name, kind in items:
            print(f"  [{kind}] {name}")
    finally:
        conn.close()


if __name__ == "__main__":
    init_db()
