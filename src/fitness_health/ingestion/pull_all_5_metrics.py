#!/usr/bin/env python3
"""Pull Temperature, Stress, Body Battery, Respiratory Rate, and Pulse Ox (SpO2)
across Pixel Watch (Google Health API v4), WHOOP, and Garmin, store in health.db, and compare."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import sqlite3
import sys
import urllib.parse
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json

DB_PATH = get_db_path()
def pull_pixel_temp_and_spo2(conn: sqlite3.Connection):
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}

    # 1. daily-sleep-temperature-derivations
    cols = [r[1] for r in conn.execute("PRAGMA table_info(daily_google)").fetchall()]
    if "pixel_skin_temp_c" not in cols:
        conn.execute("ALTER TABLE daily_google ADD COLUMN pixel_skin_temp_c REAL")
    if "pixel_temp_dev_c" not in cols:
        conn.execute("ALTER TABLE daily_google ADD COLUMN pixel_temp_dev_c REAL")

    pt = None
    temp_rows = []
    for _ in range(10):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/daily-sleep-temperature-derivations/dataPoints?pageSize=100"
        if pt:
            url += f"&pageToken={urllib.parse.quote(pt)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        for p in pts:
            td = p.get("dailySleepTemperatureDerivations") or {}
            d_obj = td.get("date") or {}
            if not d_obj.get("year"):
                continue
            ds = f"{int(d_obj['year']):04d}-{int(d_obj['month']):02d}-{int(d_obj['day']):02d}"
            nt = td.get("nightlyTemperatureCelsius")
            bt = td.get("baselineTemperatureCelsius")
            dev = (float(nt) - float(bt)) if (nt is not None and bt is not None) else None
            if nt is not None:
                temp_rows.append((ds, float(nt), dev))
        pt = resp.get("nextPageToken")
        if not pt:
            break

    for ds, nt, dev in temp_rows:
        conn.execute("""
            INSERT INTO daily_google (date, pixel_skin_temp_c, pixel_temp_dev_c, updated_at)
            VALUES (?, ?, ?, datetime('now'))
            ON CONFLICT(date) DO UPDATE SET
                pixel_skin_temp_c=excluded.pixel_skin_temp_c,
                pixel_temp_dev_c=excluded.pixel_temp_dev_c,
                updated_at=datetime('now')
        """, (ds, nt, dev))

    # 2. Recent oxygen-saturation (Dec 6 - Dec 12)
    pt2 = None
    spo2_rows = []
    for _ in range(10):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/oxygen-saturation/dataPoints?pageSize=1000"
        if pt2:
            url += f"&pageToken={urllib.parse.quote(pt2)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        oldest = None
        for p in pts:
            ox = p.get("oxygenSaturation") or {}
            st = ox.get("sampleTime") or {}
            phys = st.get("physicalTime")
            pct = ox.get("percentage")
            if phys and pct is not None:
                ds = phys[:10]
                oldest = ds
                if ds >= "2026-12-06":
                    spo2_rows.append((ds, float(pct)))
        pt2 = resp.get("nextPageToken")
        if not pt2 or (oldest and oldest < "2026-12-06"):
            break

    conn.commit()
    return len(temp_rows), pd.DataFrame(spo2_rows, columns=["date", "pct"])


def main():
    conn = sqlite3.connect(DB_PATH)
    n_temp, recent_spo2_df = pull_pixel_temp_and_spo2(conn)

    # Load WHOOP & Pixel daily
    w = pd.read_sql_query("""
        SELECT date, skin_temp_c AS w_temp, respiratory_rate AS w_resp, spo2_pct AS w_spo2,
               recovery_score AS w_rec, day_strain AS w_strain
        FROM daily_whoop ORDER BY date
    """, conn)
    px = pd.read_sql_query("""
        SELECT date, pixel_skin_temp_c AS px_temp, pixel_temp_dev_c AS px_temp_dev,
               pixel_resp_rate AS px_resp
        FROM daily_google ORDER BY date
    """, conn)
    # Pixel SpO2 nightly avg from google_data_points + recent pull
    sp_db = pd.read_sql_query("""
        SELECT date, AVG(value_num) AS px_spo2_mean, MIN(value_num) AS px_spo2_min, COUNT(*) AS n_pts
        FROM google_data_points WHERE data_type='oxygen-saturation' AND value_num IS NOT NULL
        GROUP BY date HAVING n_pts >= 30
    """, conn)
    if not recent_spo2_df.empty:
        sp_rec = recent_spo2_df.groupby("date")["pct"].agg(px_spo2_mean="mean", px_spo2_min="min", n_pts="count").reset_index()
        sp_all = pd.concat([sp_db[~sp_db["date"].isin(sp_rec["date"])], sp_rec], ignore_index=True)
    else:
        sp_all = sp_db

    # Garmin wellness from daily_garmin + raw_json
    gar = pd.read_sql_query("""
        SELECT date, stress_avg AS gar_stress, body_battery_high AS gar_bb_hi,
               body_battery_low AS gar_bb_lo, raw_json
        FROM daily_garmin WHERE stress_avg IS NOT NULL ORDER BY date
    """, conn)
    conn.close()

    gar["gar_resp_wake"] = gar["raw_json"].apply(lambda s: json.loads(s).get("avgWakingRespirationValue") if s else None)
    gar["gar_spo2"] = gar["raw_json"].apply(lambda s: json.loads(s).get("averageSpo2") if s else None)

    m = w.merge(px, on="date", how="outer").merge(sp_all[["date", "px_spo2_mean", "px_spo2_min"]], on="date", how="left").merge(
        gar[["date", "gar_stress", "gar_bb_hi", "gar_bb_lo", "gar_resp_wake", "gar_spo2"]], on="date", how="left"
    ).sort_values("date").reset_index(drop=True)

    print(f"Pulled {n_temp} Pixel Watch nightly temperature records.")
    print("\n=== RECENT 10 DAYS (DEC 3 - DEC 12, 2026) ===")
    cols_show = ["date", "w_temp", "px_temp", "px_temp_dev", "w_resp", "px_resp", "w_spo2", "px_spo2_mean", "gar_stress", "gar_bb_hi", "w_rec"]
    print(m[m["date"] >= "2026-12-03"][cols_show].sort_values("date", ascending=False).round(2).to_string(index=False))

    print("\n=== ALL-TIME CROSS-DEVICE COMPARISONS ===")
    for lbl, c1, c2 in [
        ("Skin Temp (C) [WHOOP vs Pixel]", "w_temp", "px_temp"),
        ("Resp Rate (rpm) [WHOOP vs Pixel]", "w_resp", "px_resp"),
        ("Pulse Ox SpO2 (%) [WHOOP vs Pixel]", "w_spo2", "px_spo2_mean"),
        ("Garmin Stress vs WHOOP Recovery", "gar_stress", "w_rec"),
        ("Garmin BB High vs WHOOP Recovery", "gar_bb_hi", "w_rec"),
    ]:
        sub = m[[c1, c2]].dropna()
        if len(sub) >= 5:
            r, p = pearsonr(sub[c1], sub[c2])
            print(f"  {lbl:36s} (n={len(sub):3d}): {c1}={sub[c1].mean():.2f}, {c2}={sub[c2].mean():.2f}, r={r:+.3f} (p={p:.3g})")
        else:
            print(f"  {lbl:36s}: insufficient overlap (n={len(sub)})")


if __name__ == "__main__":
    main()
