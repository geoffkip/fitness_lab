#!/usr/bin/env python3
"""Generate a realistic, privacy-free synthetic demo SQLite database matching health.db's schema.

Allows anyone cloning fitness_lab to run analyses, generate reports, and verify
the full pipeline without access to personal wearable data.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from fitness_health.ingestion.init_db import SCHEMA_SQL


def create_demo_database(output_path: str | Path, days: int = 180, seed: int = 42) -> Path:
    """Create a synthetic multi-wearable SQLite database at output_path."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(str(out))
    try:
        conn.executescript(SCHEMA_SQL)
        # Add extended columns present in production health.db
        extra_cols = [
            ("daily_whoop", "sleep_onset TEXT"),
            ("daily_whoop", "wake_onset TEXT"),
            ("daily_whoop", "sleep_need_min REAL"),
            ("daily_whoop", "sleep_debt_min REAL"),
            ("daily_whoop", "sleep_consistency_pct REAL"),
            ("daily_whoop", "avg_hr_bpm REAL"),
            ("daily_whoop", "max_hr_bpm REAL"),
            ("daily_garmin", "hrv_ms REAL"),
            ("daily_google", "pixel_skin_temp_c REAL"),
            ("daily_google", "pixel_temp_dev_c REAL"),
        ]
        for tbl, coldef in extra_cols:
            try:
                conn.execute(f"ALTER TABLE {tbl} ADD COLUMN {coldef}")
            except sqlite3.OperationalError:
                pass

        conn.execute("""
            CREATE TABLE IF NOT EXISTS pixel_hr_2s (
                ts_utc TEXT PRIMARY KEY,
                date_est TEXT NOT NULL,
                ts_est TEXT NOT NULL,
                bpm REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS whoop_journal (
                date TEXT NOT NULL,
                question TEXT NOT NULL,
                answered_yes INTEGER,
                notes TEXT,
                cycle_start_time TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS life_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                event_type TEXT,
                notes TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS google_data_points (
                id TEXT PRIMARY KEY,
                data_type TEXT NOT NULL,
                date TEXT NOT NULL,
                platform TEXT,
                device TEXT,
                value_num REAL,
                raw_json TEXT
            )
        """)

        start_dt = datetime(2026, 6, 1)
        vo2 = 48.0
        rhr = 45.0
        hrv = 95.0

        questions = [
            "Feeling sick or ill?",
            "Hydrated sufficiently?",
            "Connected with family and/or friends?",
            "Worked from home?",
            "Spent time on work video calls?",
            "Ate food close to bedtime?",
        ]
        sample_meals = [
            ("[breakfast] Greek yogurt with berries & oats", 460, 32, 54, 11, 8, 16, 220),
            ("[lunch] Grilled chicken bowl with quinoa & veggies", 640, 48, 58, 19, 11, 6, 620),
            ("[dinner] Salmon, roasted broccoli & sweet potato", 720, 46, 52, 28, 9, 8, 540),
            ("[dinner] Pasta with marinara & garlic bread", 880, 24, 128, 22, 6, 14, 1380),
            ("[snack] Roasted almonds & dark chocolate", 260, 8, 16, 19, 4, 6, 95),
        ]

        for i in range(days):
            d = start_dt + timedelta(days=i)
            ds = d.strftime("%Y-%m-%d")
            sick = 1 if (i in (45, 46, 130, 131)) else 0
            ran = int(rng.random() < 0.45 and not sick)
            lifted = int(rng.random() < 0.30 and not sick)
            cycled = int(rng.random() < 0.18 and not sick)

            strain = round(float(np.clip(7.0 + 6.5 * ran + 3.2 * lifted + 4.0 * cycled + rng.normal(0, 1.5), 4.0, 20.2)), 2)
            rhr = float(np.clip(45.0 + 1.4 * ran + 4.5 * sick + rng.normal(0, 1.2), 36, 62))
            hrv = float(np.clip(95.0 - 2.0 * ran - 18.0 * sick + rng.normal(0, 9.0), 35, 165))
            rec = float(np.clip(72.0 - 4.0 * ran + 1.6 * lifted - 28.0 * sick + rng.normal(0, 10.0), 12, 98))
            zone = "green" if rec >= 67 else ("yellow" if rec >= 34 else "red")
            sleep_min = float(np.clip(430 + rng.normal(0, 35), 300, 560))
            deep_min = float(np.clip(sleep_min * 0.21 + rng.normal(0, 12), 40, 140))
            rem_min = float(np.clip(sleep_min * 0.23 + rng.normal(0, 14), 45, 150))
            vo2 = float(np.clip(vo2 + 0.015 * ran - 0.006 + rng.normal(0, 0.08), 44.0, 54.0))

            conn.execute(
                """
                INSERT INTO daily_whoop
                    (date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, spo2_pct,
                     skin_temp_c, respiratory_rate, day_strain, energy_burned_kj,
                     sleep_duration_min, sleep_efficiency_pct, sleep_performance_pct,
                     rem_min, deep_min, light_min, awake_min, restorative_sleep_pct, sleep_consistency_pct)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ds, round(rec, 1), zone, round(rhr, 1), round(hrv, 1), round(97.5 + rng.normal(0, 0.6), 1),
                    round(33.4 + 0.6 * sick + rng.normal(0, 0.2), 2), round(14.6 + 1.2 * sick + rng.normal(0, 0.4), 1),
                    strain, round(9200 + strain * 210, 0),
                    round(sleep_min, 1), round(float(np.clip(91 + rng.normal(0, 3), 75, 99)), 1),
                    round(float(np.clip(86 + rng.normal(0, 7), 55, 100)), 1),
                    round(rem_min, 1), round(deep_min, 1), round(max(100, sleep_min - rem_min - deep_min), 1),
                    round(float(np.clip(28 + rng.normal(0, 10), 5, 80)), 1),
                    round((rem_min + deep_min) / sleep_min * 100.0, 1),
                    round(float(np.clip(80 + rng.normal(0, 9), 45, 98)), 1),
                ),
            )
            conn.execute(
                "INSERT INTO daily_garmin (date, steps, rhr_bpm, vo2_max, weight_lbs, stress_avg) VALUES (?, ?, ?, ?, ?, ?)",
                (ds, int(6500 + 5000 * ran + rng.integers(0, 2500)), round(rhr + 0.6, 1), round(vo2, 1), round(176 + rng.normal(0, 1.2), 1), round(28 + 12 * sick + rng.normal(0, 5), 1)),
            )
            conn.execute(
                """
                INSERT INTO daily_google (date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, vo2_max, pixel_skin_temp_c, pixel_temp_dev_c)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ds, int(6200 + 4800 * ran + rng.integers(0, 2400)),
                    round(rhr + 1.1 + rng.normal(0, 0.8), 1),
                    round(hrv * 0.62 + rng.normal(0, 6), 1),
                    round(14.5 + rng.normal(0, 0.4), 1),
                    round(vo2 + 1.2, 2) if i % 4 == 0 else None,
                    round(33.5 + 0.5 * sick + rng.normal(0, 0.2), 2),
                    round(0.5 * sick + rng.normal(0, 0.25), 2),
                ),
            )

            if ran:
                dist_km = round(float(rng.uniform(5.0, 13.0)), 2)
                pace = round(float(np.clip(9.2 - (vo2 - 48) * 0.25 + rng.normal(0, 0.35), 7.2, 11.2)), 2)
                dur = round(dist_km * 0.621371 * pace, 2)
                conn.execute(
                    """
                    INSERT INTO activities
                        (id, source, source_id, date, start_time, activity_type, name, distance_km,
                         duration_min, avg_pace_min_per_mi, avg_hr, max_hr, avg_cadence_spm, calories)
                    VALUES (?, 'garmin', ?, ?, ?, 'running', 'Demo Aerobic Run', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"garmin:run_{i}", f"run_{i}", ds, f"{ds}T07:30:00", dist_km, dur, pace, round(152 + rng.normal(0, 6), 1), 174, round(166 + 1.5 * cycled + rng.normal(0, 2), 1), round(dur * 11, 0)),
                )
            if lifted:
                conn.execute(
                    "INSERT INTO activities (id, source, source_id, date, start_time, activity_type, name, duration_min, avg_hr, calories) VALUES (?, 'whoop', ?, ?, ?, 'strength_training', 'Demo Strength', 45, 118, 320)",
                    (f"whoop:lift_{i}", f"lift_{i}", ds, f"{ds}T17:30:00"),
                )
            if cycled:
                conn.execute(
                    "INSERT INTO activities (id, source, source_id, date, start_time, activity_type, name, distance_km, duration_min, avg_hr, calories) VALUES (?, 'garmin', ?, ?, ?, 'indoor_cycling', 'Demo Cycling', 22.0, 45.0, 142, 480)",
                    (f"garmin:cyc_{i}", f"cyc_{i}", ds, f"{ds}T18:00:00"),
                )

            # Journal rows
            for q in questions:
                ans = sick if q == "Feeling sick or ill?" else int(rng.random() < 0.45)
                conn.execute("INSERT INTO whoop_journal (date, question, answered_yes) VALUES (?, ?, ?)", (ds, q, ans))

            # Nutrition logs (3 meals/day)
            for idx_m, hour in [(0, 8), (1, 13), (2 if i % 3 else 3, 19), (4, 16)]:
                mname, kcal, prot, carb, fat, fib, sug, sod = sample_meals[idx_m]
                conn.execute(
                    """
                    INSERT INTO nutrition_logs
                        (id, source, date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm)
                    VALUES (?, 'macroscope', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"macroscope:{ds}_{hour}", ds, f"{ds}T{hour:02d}:15:00", mname, kcal, prot, carb, fat, fib, sug, sod, int(hour >= 20)),
                )

            # 14 days of synthetic 5-min CGM readings
            if i >= days - 14:
                for step5 in range(0, 288, 2):
                    hr_day = (step5 * 5) // 60
                    mn_day = (step5 * 5) % 60
                    meal_bump = 24.0 * np.exp(-0.5 * ((hr_day - 13.7) / 0.8) ** 2) + 28.0 * np.exp(-0.5 * ((hr_day - 19.7) / 0.9) ** 2)
                    val = round(float(np.clip(98.0 + meal_bump - 12.0 * ran * (hr_day == 8) + rng.normal(0, 5.5), 68, 195)), 1)
                    ts_iso = f"{ds}T{hr_day:02d}:{mn_day:02d}:00Z"
                    raw = json.dumps({"bloodGlucose": {"sampleTime": {"physicalTime": ts_iso}, "milligramsPerDeciliter": val}})
                    conn.execute(
                        "INSERT INTO google_data_points (id, data_type, date, platform, device, value_num, raw_json) VALUES (?, 'blood-glucose', ?, 'android', 'Demo CGM', ?, ?)",
                        (f"bg_{ds}_{step5}", ds, val, raw),
                    )

        conn.execute(
            "INSERT INTO sync_state (source, last_sync_at, status, notes) VALUES ('demo_generator', datetime('now'), 'ok', 'Synthetic demo database')"
        )
        conn.commit()
    finally:
        conn.close()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a privacy-free synthetic demo SQLite database")
    parser.add_argument("--out", default="demo_health.db", help="Output SQLite file path")
    parser.add_argument("--days", type=int, default=180, help="Number of synthetic days to generate")
    args = parser.parse_args()
    p = create_demo_database(args.out, days=args.days)
    print(f"Created synthetic demo database: {p} ({args.days} days)")


if __name__ == "__main__":
    main()
