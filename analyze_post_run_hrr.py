#!/usr/bin/env python3
"""Pull targeted Pixel Watch ~2s HR windows around all recent 2025-2026 runs
via Google Health API v4 time-range filter and track post-run HRR-60/120/180/300 trends."""

import json
import os
import sqlite3
import sys
import urllib.parse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/antigravity")
from sync_health import _get_google_token, http_get_json

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def fetch_hr_window(headers, start_utc: datetime, end_utc: datetime) -> pd.DataFrame:
    s_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    e_iso = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    flt = f'heart_rate.sample_time.physical_time >= "{s_iso}" AND heart_rate.sample_time.physical_time < "{e_iso}"'
    url = f"https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=5000&filter={urllib.parse.quote(flt)}"
    resp = http_get_json(url, headers)
    rows = []
    for p in resp.get("dataPoints", []):
        hr = p.get("heartRate", {})
        phys = (hr.get("sampleTime") or {}).get("physicalTime")
        bpm = hr.get("beatsPerMinute")
        if phys and bpm is not None:
            dt = datetime.fromisoformat(phys.replace("Z", "+00:00"))
            rows.append((dt, float(bpm)))
    return pd.DataFrame(rows, columns=["ts_utc", "bpm"]).sort_values("ts_utc").reset_index(drop=True)


def main():
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}

    conn = sqlite3.connect(DB_PATH)
    # Use Garmin runs (which have exact local start_time) + WHOOP runs (UTC start_time/end_time)
    # Match Garmin runs with WHOOP running workouts on same date to get exact UTC start_time & end_time!
    gar = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS dist_mi, avg_pace_min_per_mi AS pace, duration_min, avg_hr
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND date >= '2025-10-01'
          AND distance_km >= 1.5 AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0
        ORDER BY date
    """, conn).drop_duplicates("date")

    who = pd.read_sql_query("""
        SELECT date, start_time, end_time, whoop_strain
        FROM activities
        WHERE source='whoop' AND activity_type='running' AND date >= '2025-10-01'
          AND start_time IS NOT NULL AND end_time IS NOT NULL
        ORDER BY date
    """, conn).drop_duplicates("date")
    conn.close()

    runs = gar.merge(who, on="date", how="inner")
    results = []
    traces = {}

    for _, r in runs.iterrows():
        s_utc = datetime.fromisoformat(str(r["start_time"]).replace("Z", "+00:00"))
        e_utc = datetime.fromisoformat(str(r["end_time"]).replace("Z", "+00:00"))
        df = fetch_hr_window(headers, s_utc, e_utc + timedelta(minutes=10))
        if len(df) < 30:
            continue

        in_run = df[(df["ts_utc"] >= s_utc) & (df["ts_utc"] <= e_utc)]
        post = df[(df["ts_utc"] > e_utc) & (df["ts_utc"] <= e_utc + timedelta(minutes=10))]
        if len(in_run) < 30 or len(post) < 1:
            continue

        # End HR = last 30s of run
        end_hr = float(in_run[in_run["ts_utc"] >= e_utc - timedelta(seconds=30)]["bpm"].mean())
        if np.isnan(end_hr):
            end_hr = float(in_run.tail(10)["bpm"].mean())

        mid = s_utc + (e_utc - s_utc) / 2
        h1 = float(in_run[in_run["ts_utc"] <= mid]["bpm"].mean())
        h2 = float(in_run[in_run["ts_utc"] > mid]["bpm"].mean())
        drift_pct = ((h2 - h1) / h1) * 100.0

        def get_hrr(sec):
            w = post[(post["ts_utc"] >= e_utc + timedelta(seconds=sec - 30)) & (post["ts_utc"] <= e_utc + timedelta(seconds=sec + 30))]
            return round(end_hr - float(w["bpm"].mean()), 1) if len(w) > 0 else None

        h60, h120, h180, h300 = get_hrr(60), get_hrr(120), get_hrr(180), get_hrr(300)
        results.append({
            "date": r["date"],
            "dist_mi": round(float(r["dist_mi"]), 2),
            "pace": round(float(r["pace"]), 2),
            "garmin_avg_hr": int(round(r["avg_hr"])) if pd.notna(r["avg_hr"]) else None,
            "end_hr": round(end_hr, 1),
            "drift_pct": round(drift_pct, 2),
            "hrr_60s": h60,
            "hrr_120s": h120,
            "hrr_180s": h180,
            "hrr_300s": h300,
        })

        # Relative drop curve for plotting (-0.5m to +5m from run end)
        tr = df[df["ts_utc"] >= e_utc - timedelta(seconds=30)].copy()
        tr["sec_post"] = ((tr["ts_utc"] - e_utc).dt.total_seconds() / 15.0).round() * 15.0
        tr["drop_bpm"] = tr["bpm"] - end_hr
        traces[r["date"]] = tr.groupby("sec_post")["drop_bpm"].mean()

    res_df = pd.DataFrame(results)
    print(json.dumps({"n_runs_with_pixel_post_hr": len(res_df), "runs": results}, indent=2))

    if len(res_df) >= 2:
        plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))

        d_lbls = [d[2:] for d in res_df["date"]]
        x = np.arange(len(d_lbls))
        if res_df["hrr_60s"].notna().any():
            ax1.plot(x, res_df["hrr_60s"], "-o", color="#3b82f6", linewidth=1.8, label="HRR-60s (1 min)")
        if res_df["hrr_120s"].notna().any():
            ax1.plot(x, res_df["hrr_120s"], "-s", color="#10b981", linewidth=2.0, label="HRR-120s (2 min)")
        if res_df["hrr_300s"].notna().any():
            ax1.plot(x, res_df["hrr_300s"], "-^", color="#8b5cf6", linewidth=1.6, label="HRR-300s (5 min)")
        ax1.set_xticks(x); ax1.set_xticklabels(d_lbls, rotation=40, fontsize=7.5)
        ax1.set_title("Post-Run Heart Rate Recovery Over Time (Pixel 2s HR)", fontweight="bold", fontsize=9.5)
        ax1.set_ylabel("HR Drop From End-of-Run (bpm)"); ax1.legend(fontsize=8)

        # Plot cooldown curves (Dec vs earlier)
        for d, tr in list(traces.items())[-5:]:
            sub_tr = tr[(tr.index >= 0) & (tr.index <= 300)]
            ax2.plot(sub_tr.index / 60.0, sub_tr.values, linewidth=1.8, label=d)
        ax2.axhline(0, color="#475569", linestyle=":", linewidth=1)
        ax2.set_title("Recent 5 Runs: 5-Minute Cooldown Curves", fontweight="bold", fontsize=9.5)
        ax2.set_xlabel("Minutes After Stopping Run"); ax2.set_ylabel("HR Change From Finish (bpm)")
        ax2.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(ART_DIR, "pixel_post_run_hrr.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
