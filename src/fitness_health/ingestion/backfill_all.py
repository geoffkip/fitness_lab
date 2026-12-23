#!/usr/bin/env python3
"""Full-history backfill of all available data types across Google Health, Garmin, and Whoop into health.db."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from fitness_health.ingestion.sync_health import (
    _get_google_token,
    _get_whoop_token,
    _google_date_str,
    get_garmin_personal_token,
    http_get_json,
    sync_garmin,
    sync_whoop,
    update_sync_state,
)

DB_PATH = get_db_path()
TZ = ZoneInfo("America/New_York")


def ensure_extra_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS google_data_points (
            id TEXT PRIMARY KEY,
            data_type TEXT NOT NULL,
            date TEXT,
            platform TEXT,
            device TEXT,
            value_num REAL,
            raw_json TEXT,
            updated_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_gdp_type_date ON google_data_points(data_type, date);
        """
    )
    conn.commit()


def google_paginate(dt: str, headers: dict, page_size: int = 100, max_pages: int = 500) -> list:
    pts = []
    page_token = None
    for _ in range(max_pages):
        url = f"https://health.googleapis.com/v4/users/me/dataTypes/{dt}/dataPoints?pageSize={page_size}"
        if page_token:
            url += f"&pageToken={urllib.parse.quote(page_token)}"
        resp = http_get_json(url, headers)
        batch = resp.get("dataPoints", [])
        pts.extend(batch)
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return pts


def backfill_google_all(conn: sqlite3.Connection) -> None:
    token = _get_google_token()
    headers = {
        "Authorization": f"Bearer {token}",
        "User-Agent": "health-sync/1.0",
        "Content-Type": "application/json",
    }

    # 1. Paginate exercise -> activities (source='google_health')
    exercises = google_paginate("exercise", headers)
    ex_count = 0
    for dp in exercises:
        name_id = dp.get("name") or f"ex_{ex_count}"
        ex = dp.get("exercise") or {}
        iv = ex.get("interval") or {}
        st = iv.get("startTime", "")
        et = iv.get("endTime", "")
        date_str = None
        if st:
            try:
                date_str = datetime.fromisoformat(st.replace("Z", "+00:00")).astimezone(TZ).strftime("%Y-%m-%d")
            except Exception:
                date_str = st[:10]
        if not date_str:
            continue
        dur_min = None
        if st and et:
            try:
                t0 = datetime.fromisoformat(st.replace("Z", "+00:00"))
                t1 = datetime.fromisoformat(et.replace("Z", "+00:00"))
                dur_min = round((t1 - t0).total_seconds() / 60.0, 2)
            except Exception:
                pass
        metrics = ex.get("metricsSummary") or {}
        dist_m = metrics.get("distanceMillimeters")
        dist_km = round(dist_m / 1_000_000.0, 3) if dist_m else None
        cal = metrics.get("caloriesKcal")
        etype = (ex.get("exerciseType") or "exercise").lower()
        src_app = ((dp.get("dataSource") or {}).get("application") or {}).get("packageName") or (dp.get("dataSource") or {}).get("platform")
        conn.execute(
            """
            INSERT INTO activities (id, source, source_id, date, start_time, end_time, activity_type, name, distance_km, duration_min, calories, raw_json, updated_at)
            VALUES (?, 'google_health', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))
            ON CONFLICT(id) DO UPDATE SET
                activity_type = excluded.activity_type,
                distance_km = excluded.distance_km,
                duration_min = excluded.duration_min,
                calories = excluded.calories,
                raw_json = excluded.raw_json,
                updated_at = datetime('now')
            """,
            (f"google:{name_id}", name_id, date_str, st, et, etype, src_app, dist_km, dur_min, cal, json.dumps(dp)),
        )
        ex_count += 1
    conn.commit()
    print(f"[google_health] Synced {ex_count} exercise records into activities")

    # 2. Extra dataTypes into google_data_points (full pagination)
    for dt in ["weight", "body-fat", "oxygen-saturation", "sleep", "active-zone-minutes", "vo2-max"]:
        try:
            pts = google_paginate(dt, headers, page_size=100, max_pages=300)
        except urllib.error.HTTPError as e:
            print(f"[google_health] {dt}: HTTP {e.code}")
            continue
        cnt = 0
        for idx, dp in enumerate(pts):
            ds_meta = dp.get("dataSource") or {}
            plat = ds_meta.get("platform")
            dev = (ds_meta.get("device") or {}).get("displayName")
            date_str = None
            val = None
            if dt == "weight":
                obj = dp.get("weight") or {}
                st = (obj.get("sampleTime") or {}).get("civilTime") or {}
                date_str = _google_date_str(st.get("date"))
                if obj.get("weightGrams") is not None:
                    val = round(float(obj["weightGrams"]) / 453.59237, 2)
            elif dt == "body-fat":
                obj = dp.get("bodyFat") or {}
                st = (obj.get("sampleTime") or {}).get("civilTime") or {}
                date_str = _google_date_str(st.get("date"))
                val = obj.get("percentage")
            elif dt == "oxygen-saturation":
                obj = dp.get("oxygenSaturation") or {}
                st = (obj.get("sampleTime") or {}).get("civilTime") or {}
                date_str = _google_date_str(st.get("date"))
                val = obj.get("percentage")
            elif dt == "vo2-max":
                obj = dp.get("vo2Max") or {}
                st = (obj.get("sampleTime") or {}).get("civilTime") or {}
                date_str = _google_date_str(st.get("date"))
                val = obj.get("vo2Max")
            elif dt == "sleep":
                obj = dp.get("sleep") or {}
                iv = obj.get("interval") or {}
                date_str = (iv.get("endTime") or iv.get("startTime") or "")[:10]
            elif dt == "active-zone-minutes":
                obj = dp.get("activeZoneMinutes") or {}
                iv = obj.get("interval") or {}
                date_str = (iv.get("startTime") or "")[:10]
                val = obj.get("activeZoneMinutes")

            rec_id = dp.get("name") or f"{dt}:{date_str}:{idx}"
            conn.execute(
                """
                INSERT INTO google_data_points (id, data_type, date, platform, device, value_num, raw_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(id) DO UPDATE SET
                    value_num = excluded.value_num,
                    raw_json = excluded.raw_json,
                    updated_at = datetime('now')
                """,
                (rec_id, dt, date_str, plat, dev, val, json.dumps(dp)),
            )
            cnt += 1
        conn.commit()
        print(f"[google_health] Synced {cnt} {dt} points")


def backfill_garmin_wellness(conn: sqlite3.Connection) -> None:
    token = get_garmin_personal_token()
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "health-sync/1.0"}

    # 1. VO2 Max history across 2020-2026 in 1-year chunks
    vo2_count = 0
    for yr in range(2020, 2027):
        s_d = f"{yr}-01-01"
        e_d = f"{yr}-12-31" if yr < 2026 else "2026-12-06"
        url = f"https://personal.connectapi.garmin.com/metrics-service/metrics/maxmet/daily/{s_d}/{e_d}"
        try:
            items = http_get_json(url, headers) or []
            for item in items:
                gen = item.get("generic") or {}
                ds = gen.get("calendarDate")
                vo2 = gen.get("vo2MaxPreciseValue") or gen.get("vo2MaxValue")
                if ds and vo2 is not None:
                    conn.execute(
                        """
                        INSERT INTO daily_garmin (date, vo2_max, raw_json, updated_at)
                        VALUES (?, ?, ?, datetime('now'))
                        ON CONFLICT(date) DO UPDATE SET
                            vo2_max = COALESCE(excluded.vo2_max, daily_garmin.vo2_max),
                            updated_at = datetime('now')
                        """,
                        (ds, float(vo2), json.dumps(item)),
                    )
                    vo2_count += 1
        except Exception as e:
            print(f"[garmin] maxmet {yr}: {e}")
    conn.commit()
    print(f"[garmin] Synced {vo2_count} VO2 max records")

    # 2. Daily user summary for last 90 days (steps, RHR, body battery, stress)
    sum_count = 0
    today = datetime.now(TZ).date()
    for offset in range(90):
        d_str = (today - timedelta(days=offset)).strftime("%Y-%m-%d")
        url = f"https://personal.connectapi.garmin.com/usersummary-service/usersummary/daily?calendarDate={d_str}"
        try:
            s = http_get_json(url, headers) or {}
            if not s or s.get("totalSteps") is None:
                continue
            conn.execute(
                """
                INSERT INTO daily_garmin (date, steps, rhr_bpm, body_battery_high, body_battery_low, stress_avg, raw_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                ON CONFLICT(date) DO UPDATE SET
                    steps = COALESCE(excluded.steps, daily_garmin.steps),
                    rhr_bpm = COALESCE(excluded.rhr_bpm, daily_garmin.rhr_bpm),
                    body_battery_high = COALESCE(excluded.body_battery_high, daily_garmin.body_battery_high),
                    body_battery_low = COALESCE(excluded.body_battery_low, daily_garmin.body_battery_low),
                    stress_avg = COALESCE(excluded.stress_avg, daily_garmin.stress_avg),
                    raw_json = excluded.raw_json,
                    updated_at = datetime('now')
                """,
                (
                    d_str,
                    s.get("totalSteps"),
                    s.get("restingHeartRate"),
                    s.get("bodyBatteryHighestValue"),
                    s.get("bodyBatteryLowestValue"),
                    s.get("averageStressLevel"),
                    json.dumps(s),
                ),
            )
            sum_count += 1
        except Exception:
            pass
    conn.commit()
    print(f"[garmin] Synced {sum_count} daily wellness summaries (last 90 days)")


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        ensure_extra_tables(conn)
        backfill_google_all(conn)
        backfill_garmin_wellness(conn)
    finally:
        conn.close()
    print("Full backfill complete!")


if __name__ == "__main__":
    main()
