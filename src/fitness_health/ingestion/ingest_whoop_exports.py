#!/usr/bin/env python3
"""Ingest manual WHOOP export CSVs (physiological_cycles.csv, sleeps.csv, workouts.csv)
into health.db without overwriting higher-precision API columns or duplicating workouts."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import sqlite3
import pandas as pd

DB_PATH = get_db_path()
EXPORT_DIR = os.environ.get("WHOOP_EXPORT_DIR", "data/whoop_export")


def ensure_columns(conn: sqlite3.Connection):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(daily_whoop)").fetchall()}
    new_cols = {
        "sleep_onset": "TEXT",
        "wake_onset": "TEXT",
        "sleep_need_min": "REAL",
        "sleep_debt_min": "REAL",
        "sleep_consistency_pct": "REAL",
        "avg_hr_bpm": "REAL",
        "max_hr_bpm": "REAL",
    }
    for c, ctype in new_cols.items():
        if c not in cols:
            conn.execute(f"ALTER TABLE daily_whoop ADD COLUMN {c} {ctype}")
    conn.commit()


def main():
    conn = sqlite3.connect(DB_PATH)
    ensure_columns(conn)

    cyc = pd.read_csv(os.path.join(EXPORT_DIR, "physiological_cycles.csv"))
    slp = pd.read_csv(os.path.join(EXPORT_DIR, "sleeps.csv"))
    wrk = pd.read_csv(os.path.join(EXPORT_DIR, "workouts.csv"))

    before_w = conn.execute("SELECT COUNT(*) FROM daily_whoop").fetchone()[0]
    before_a = conn.execute("SELECT COUNT(*) FROM activities WHERE source='whoop'").fetchone()[0]

    # 1. Upsert physiological_cycles.csv (keyed by Wake onset date YYYY-MM-DD, fallback Cycle start time)
    cyc_count = 0
    for _, r in cyc.iterrows():
        won = str(r.get("Wake onset", ""))
        cst = str(r.get("Cycle start time", ""))
        ds = won[:10] if (pd.notna(r.get("Wake onset")) and len(won) >= 10) else (cst[:10] if len(cst) >= 10 else "")
        if len(ds) < 10:
            continue
        rec = float(r["Recovery score %"]) if pd.notna(r.get("Recovery score %")) else None
        rzone = ("green" if rec >= 67 else ("yellow" if rec >= 34 else "red")) if rec is not None else None
        rhr = float(r["Resting heart rate (bpm)"]) if pd.notna(r.get("Resting heart rate (bpm)")) else None
        hrv = float(r["Heart rate variability (ms)"]) if pd.notna(r.get("Heart rate variability (ms)")) else None
        temp = float(r["Skin temp (celsius)"]) if pd.notna(r.get("Skin temp (celsius)")) else None
        spo2 = float(r["Blood oxygen %"]) if pd.notna(r.get("Blood oxygen %")) else None
        strain = float(r["Day Strain"]) if pd.notna(r.get("Day Strain")) else None
        ekj = float(r["Energy burned (cal)"]) * 4.184 if pd.notna(r.get("Energy burned (cal)")) else None
        avg_hr = float(r["Average HR (bpm)"]) if pd.notna(r.get("Average HR (bpm)")) else None
        max_hr = float(r["Max HR (bpm)"]) if pd.notna(r.get("Max HR (bpm)")) else None
        s_on = str(r["Sleep onset"]) if pd.notna(r.get("Sleep onset")) else None
        w_on = str(r["Wake onset"]) if pd.notna(r.get("Wake onset")) else None
        s_perf = float(r["Sleep performance %"]) if pd.notna(r.get("Sleep performance %")) else None
        resp = float(r["Respiratory rate (rpm)"]) if pd.notna(r.get("Respiratory rate (rpm)")) else None
        asleep = float(r["Asleep duration (min)"]) if pd.notna(r.get("Asleep duration (min)")) else None
        light = float(r["Light sleep duration (min)"]) if pd.notna(r.get("Light sleep duration (min)")) else None
        deep = float(r["Deep (SWS) duration (min)"]) if pd.notna(r.get("Deep (SWS) duration (min)")) else None
        rem = float(r["REM duration (min)"]) if pd.notna(r.get("REM duration (min)")) else None
        awake = float(r["Awake duration (min)"]) if pd.notna(r.get("Awake duration (min)")) else None
        s_need = float(r["Sleep need (min)"]) if pd.notna(r.get("Sleep need (min)")) else None
        s_debt = float(r["Sleep debt (min)"]) if pd.notna(r.get("Sleep debt (min)")) else None
        s_eff = float(r["Sleep efficiency %"]) if pd.notna(r.get("Sleep efficiency %")) else None
        s_cons = float(r["Sleep consistency %"]) if pd.notna(r.get("Sleep consistency %")) else None
        rest_pct = round(((deep + rem) / asleep) * 100.0, 2) if (asleep and asleep > 0 and deep is not None and rem is not None) else None

        conn.execute("""
            INSERT INTO daily_whoop (
                date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, spo2_pct, skin_temp_c,
                respiratory_rate, day_strain, energy_burned_kj, sleep_duration_min, sleep_efficiency_pct,
                sleep_performance_pct, rem_min, deep_min, light_min, awake_min, restorative_sleep_pct,
                sleep_onset, wake_onset, sleep_need_min, sleep_debt_min, sleep_consistency_pct,
                avg_hr_bpm, max_hr_bpm, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(date) DO UPDATE SET
                recovery_score = COALESCE(daily_whoop.recovery_score, excluded.recovery_score),
                recovery_zone = COALESCE(daily_whoop.recovery_zone, excluded.recovery_zone),
                rhr_bpm = COALESCE(daily_whoop.rhr_bpm, excluded.rhr_bpm),
                hrv_rmssd_ms = COALESCE(daily_whoop.hrv_rmssd_ms, excluded.hrv_rmssd_ms),
                spo2_pct = COALESCE(daily_whoop.spo2_pct, excluded.spo2_pct),
                skin_temp_c = COALESCE(daily_whoop.skin_temp_c, excluded.skin_temp_c),
                respiratory_rate = COALESCE(daily_whoop.respiratory_rate, excluded.respiratory_rate),
                day_strain = COALESCE(daily_whoop.day_strain, excluded.day_strain),
                energy_burned_kj = COALESCE(daily_whoop.energy_burned_kj, excluded.energy_burned_kj),
                sleep_duration_min = COALESCE(daily_whoop.sleep_duration_min, excluded.sleep_duration_min),
                sleep_efficiency_pct = COALESCE(daily_whoop.sleep_efficiency_pct, excluded.sleep_efficiency_pct),
                sleep_performance_pct = COALESCE(daily_whoop.sleep_performance_pct, excluded.sleep_performance_pct),
                rem_min = COALESCE(daily_whoop.rem_min, excluded.rem_min),
                deep_min = COALESCE(daily_whoop.deep_min, excluded.deep_min),
                light_min = COALESCE(daily_whoop.light_min, excluded.light_min),
                awake_min = COALESCE(daily_whoop.awake_min, excluded.awake_min),
                restorative_sleep_pct = COALESCE(daily_whoop.restorative_sleep_pct, excluded.restorative_sleep_pct),
                sleep_onset = COALESCE(excluded.sleep_onset, daily_whoop.sleep_onset),
                wake_onset = COALESCE(excluded.wake_onset, daily_whoop.wake_onset),
                sleep_need_min = COALESCE(excluded.sleep_need_min, daily_whoop.sleep_need_min),
                sleep_debt_min = COALESCE(excluded.sleep_debt_min, daily_whoop.sleep_debt_min),
                sleep_consistency_pct = COALESCE(excluded.sleep_consistency_pct, daily_whoop.sleep_consistency_pct),
                avg_hr_bpm = COALESCE(excluded.avg_hr_bpm, daily_whoop.avg_hr_bpm),
                max_hr_bpm = COALESCE(excluded.max_hr_bpm, daily_whoop.max_hr_bpm),
                updated_at = datetime('now')
        """, (ds, rec, rzone, rhr, hrv, spo2, temp, resp, strain, ekj, asleep, s_eff, s_perf,
              rem, deep, light, awake, rest_pct, s_on, w_on, s_need, s_debt, s_cons, avg_hr, max_hr))
        cyc_count += 1

    # 2. Fill any primary sleeps from sleeps.csv not in physiological_cycles
    slp_primary = slp[slp["Nap"] == False]
    slp_added = 0
    for _, r in slp_primary.iterrows():
        won = str(r.get("Wake onset", ""))
        cst = str(r.get("Cycle start time", ""))
        ds = won[:10] if (pd.notna(r.get("Wake onset")) and len(won) >= 10) else (cst[:10] if len(cst) >= 10 else "")
        if len(ds) < 10:
            continue
        s_on = str(r["Sleep onset"]) if pd.notna(r.get("Sleep onset")) else None
        w_on = str(r["Wake onset"]) if pd.notna(r.get("Wake onset")) else None
        s_cons = float(r["Sleep consistency %"]) if pd.notna(r.get("Sleep consistency %")) else None
        s_need = float(r["Sleep need (min)"]) if pd.notna(r.get("Sleep need (min)")) else None
        s_debt = float(r["Sleep debt (min)"]) if pd.notna(r.get("Sleep debt (min)")) else None
        conn.execute("""
            UPDATE daily_whoop SET
                sleep_onset = COALESCE(sleep_onset, ?),
                wake_onset = COALESCE(wake_onset, ?),
                sleep_consistency_pct = COALESCE(sleep_consistency_pct, ?),
                sleep_need_min = COALESCE(sleep_need_min, ?),
                sleep_debt_min = COALESCE(sleep_debt_min, ?)
            WHERE date = ?
        """, (s_on, w_on, s_cons, s_need, s_debt, ds))
        slp_added += 1

    # 3. Insert any missing WHOOP workouts from workouts.csv (dedup by date + approx duration + avg_hr)
    existing = conn.execute("SELECT date, ROUND(duration_min,0), ROUND(avg_hr,0) FROM activities WHERE source='whoop'").fetchall()
    ex_set = {(d, dur, hr) for d, dur, hr in existing}
    wrk_added = 0
    for idx, r in wrk.iterrows():
        wst = str(r.get("Workout start time", ""))
        if len(wst) < 10:
            continue
        ds = wst[:10]
        dur = float(r["Duration (min)"]) if pd.notna(r.get("Duration (min)")) else None
        avg_hr = float(r["Average HR (bpm)"]) if pd.notna(r.get("Average HR (bpm)")) else None
        if (ds, round(dur or 0, 0), round(avg_hr or 0, 0)) in ex_set or (ds, round((dur or 0) + 1, 0), round(avg_hr or 0, 0)) in ex_set:
            continue
        atype = str(r.get("Activity name", "workout")).lower().replace(" ", "_")
        strain = float(r["Activity Strain"]) if pd.notna(r.get("Activity Strain")) else None
        cal = float(r["Energy burned (cal)"]) if pd.notna(r.get("Energy burned (cal)")) else None
        max_hr = float(r["Max HR (bpm)"]) if pd.notna(r.get("Max HR (bpm)")) else None
        zones = {f"z{i}_pct": float(r[f"HR Zone {i} %"]) for i in range(1, 6) if pd.notna(r.get(f"HR Zone {i} %"))}
        wid = f"whoop_csv:{ds}:{wst[11:19]}:{idx}"
        conn.execute("""
            INSERT OR IGNORE INTO activities
                (id, source, source_id, date, start_time, end_time, activity_type, duration_min, avg_hr, max_hr, calories, whoop_strain, hr_zones_json, updated_at)
            VALUES (?, 'whoop', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
        """, (wid, wid, ds, wst, str(r.get("Workout end time", "")), atype, dur, avg_hr, max_hr, cal, strain, json.dumps(zones)))
        ex_set.add((ds, round(dur or 0, 0), round(avg_hr or 0, 0)))
        wrk_added += 1

    conn.commit()
    after_w = conn.execute("SELECT COUNT(*) FROM daily_whoop").fetchone()[0]
    after_a = conn.execute("SELECT COUNT(*) FROM activities WHERE source='whoop'").fetchone()[0]
    n_cons = conn.execute("SELECT COUNT(*) FROM daily_whoop WHERE sleep_consistency_pct IS NOT NULL").fetchone()[0]
    n_debt = conn.execute("SELECT COUNT(*) FROM daily_whoop WHERE sleep_debt_min IS NOT NULL").fetchone()[0]
    conn.close()

    print(json.dumps({
        "cycles_processed": cyc_count,
        "sleeps_processed": slp_added,
        "daily_whoop_before": before_w,
        "daily_whoop_after": after_w,
        "new_daily_whoop_days": after_w - before_w,
        "sleep_consistency_rows": n_cons,
        "sleep_debt_rows": n_debt,
        "whoop_workouts_before": before_a,
        "whoop_workouts_after": after_a,
        "new_whoop_workouts_added": after_a - before_a,
    }, indent=2))


if __name__ == "__main__":
    main()
