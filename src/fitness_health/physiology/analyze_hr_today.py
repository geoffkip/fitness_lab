#!/usr/bin/env python3
"""Pull today's (2026-12-07 EST) high-res heart-rate data from Google Health API,
aggregate to 1-min and 1-hour intervals, detect peak stress windows, and chart."""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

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
import matplotlib.dates as mdates

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "analyze_hr_today")
os.makedirs(ART_DIR, exist_ok=True)


def fetch_today_hr(target_date: str = "2026-12-07"):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cached = pd.read_sql_query(
            "SELECT ts_est AS ts, bpm FROM pixel_hr_2s WHERE date_est=? ORDER BY ts_est",
            conn,
            params=(target_date,),
        )
        if cached.empty:
            row = conn.execute(
                "SELECT date_est FROM pixel_hr_2s GROUP BY date_est HAVING COUNT(*) >= 10000 ORDER BY date_est DESC LIMIT 1"
            ).fetchone()
            if row:
                target_date = row[0]
                cached = pd.read_sql_query(
                    "SELECT ts_est AS ts, bpm FROM pixel_hr_2s WHERE date_est=? ORDER BY ts_est",
                    conn,
                    params=(target_date,),
                )
    finally:
        conn.close()
    if len(cached) > 0:
        cached["ts"] = pd.to_datetime(cached["ts"], format="ISO8601")
        return cached.sort_values("ts").reset_index(drop=True), target_date

    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))

    rows = []
    page_token = None
    for page in range(40):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=1000"
        if page_token:
            url += f"&pageToken={urllib.parse.quote(page_token)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break

        oldest_est_date = None
        for p in pts:
            hr = p.get("heartRate", {})
            st = hr.get("sampleTime", {})
            phys = st.get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if not phys or bpm is None:
                continue
            dt_utc = datetime.fromisoformat(phys.replace("Z", "+00:00"))
            dt_est = dt_utc.astimezone(est)
            ds = dt_est.strftime("%Y-%m-%d")
            oldest_est_date = ds
            if ds == target_date:
                rows.append((dt_est.replace(tzinfo=None), float(bpm)))

        page_token = resp.get("nextPageToken")
        if not page_token or (oldest_est_date is not None and oldest_est_date < target_date):
            break

    df = pd.DataFrame(rows, columns=["ts", "bpm"]).sort_values("ts").reset_index(drop=True)
    return df, target_date


def main():
    df, target_date = fetch_today_hr()
    if df.empty:
        print(json.dumps({"error": f"No HR points found for {target_date}"}))
        return

    # Check if any workout logged on target_date in health.db
    conn = sqlite3.connect(DB_PATH)
    acts = pd.read_sql_query("SELECT source, activity_type, duration_min, avg_hr, max_hr FROM activities WHERE date=?", conn, params=(target_date,))
    conn.close()

    # 1-minute aggregation
    df["minute"] = df["ts"].dt.floor("1min")
    m_df = df.groupby("minute")["bpm"].agg(
        hr_mean="mean", hr_min="min", hr_max="max", n="count"
    ).reset_index()

    # Full 1-min grid for rolling 5-min & 15-min stress detection
    full_idx = pd.date_range(m_df["minute"].min(), m_df["minute"].max(), freq="1min")
    m_grid = m_df.set_index("minute").reindex(full_idx)
    m_grid["roll5"] = m_grid["hr_mean"].rolling(5, min_periods=3).mean()
    m_grid["roll15"] = m_grid["hr_mean"].rolling(15, min_periods=8).mean()

    # Baseline RHR (sleep 01:00-07:00 or 10th percentile of day)
    sleep_sub = m_df[(m_df["minute"].dt.hour >= 1) & (m_df["minute"].dt.hour < 7)]
    base_rhr = float(sleep_sub["hr_mean"].median()) if len(sleep_sub) > 10 else float(m_df["hr_mean"].quantile(0.10))

    # Hourly breakdown
    m_df["hour"] = m_df["minute"].dt.hour
    h_df = m_df.groupby("hour").agg(
        n_mins=("hr_mean", "count"),
        mean_hr=("hr_mean", "mean"),
        p10_hr=("hr_mean", lambda s: np.percentile(s, 10)),
        p90_hr=("hr_mean", lambda s: np.percentile(s, 90)),
        min_hr=("hr_min", "min"),
        max_hr=("hr_max", "max"),
        std_hr=("hr_mean", "std"),
    ).reset_index()

    # Top non-overlapping 15-min stress peaks (greedy separation >= 30 mins)
    cand15 = m_grid["roll15"].dropna().sort_values(ascending=False)
    peaks_15 = []
    for ts, val in cand15.items():
        if all(abs((ts - p["end_ts"]).total_seconds()) >= 1800 for p in peaks_15):
            start_ts = ts - timedelta(minutes=14)
            win = m_df[(m_df["minute"] >= start_ts) & (m_df["minute"] <= ts)]
            peaks_15.append({
                "start": start_ts.strftime("%H:%M"),
                "end": ts.strftime("%H:%M"),
                "end_ts": ts,
                "mean_15m_bpm": round(float(val), 1),
                "peak_1m_bpm": round(float(win["hr_mean"].max()), 1),
                "peak_raw_bpm": int(win["hr_max"].max()),
                "above_sleep_base_bpm": round(float(val - base_rhr), 1),
            })
        if len(peaks_15) >= 5:
            break

    # Highest single 1-min and 5-min peaks
    peak1_row = m_df.loc[m_df["hr_mean"].idxmax()]
    peak5_ts = m_grid["roll5"].idxmax()
    peak5_val = float(m_grid.loc[peak5_ts, "roll5"])

    # Chart
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), gridspec_kw={"height_ratios": [1.3, 1]})

    ax1.plot(m_grid.index, m_grid["hr_mean"], color="#94a3b8", linewidth=0.7, alpha=0.75, label="1-Min Mean HR")
    ax1.plot(m_grid.index, m_grid["roll5"], color="#ef4444", linewidth=1.6, label="5-Min Rolling HR")
    ax1.axhline(base_rhr, color="#10b981", linestyle="--", linewidth=1.3, label=f"Sleep Baseline ({base_rhr:.1f} bpm)")
    for i, pk in enumerate(peaks_15[:3]):
        s_dt = datetime.strptime(f"2026-12-07 {pk['start']}", "%Y-%m-%d %H:%M")
        e_dt = datetime.strptime(f"2026-12-07 {pk['end']}", "%Y-%m-%d %H:%M")
        ax1.axvspan(s_dt, e_dt, color="#f59e0b", alpha=0.22, label="Top Stress Windows (15m)" if i == 0 else None)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_title("2026-12-07 Minute-by-Minute Heart Rate (Pixel Watch 4, EST)", fontweight="bold")
    ax1.set_ylabel("Heart Rate (bpm)")
    ax1.legend(fontsize=8, loc="upper left")

    hrs = h_df["hour"].values
    means = h_df["mean_hr"].values
    p10 = h_df["p10_hr"].values
    p90 = h_df["p90_hr"].values
    bar_cols = ["#dc2626" if m >= means.max() - 3 else ("#f59e0b" if m >= 70 else "#3b82f6") for m in means]
    ax2.bar(hrs, means, width=0.68, color=bar_cols, alpha=0.85, label="Hourly Mean HR")
    ax2.errorbar(hrs, means, yerr=[means - p10, p90 - means], fmt="none", ecolor="#0f172a", elinewidth=1.2, capsize=3, label="P10–P90 Range")
    ax2.axhline(base_rhr, color="#10b981", linestyle="--", linewidth=1.2)
    ax2.set_xticks(hrs); ax2.set_xticklabels([f"{h:02d}:00" for h in hrs], rotation=45, fontsize=8)
    ax2.set_title("Hourly Heart Rate Breakdown (Mean & P10–P90, EST)", fontweight="bold")
    ax2.set_ylabel("Heart Rate (bpm)")
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "hr_stress_dec7.png"), dpi=150)
    plt.close(fig)

    out = {
        "date_est": "2026-12-07",
        "n_raw_samples": int(len(df)),
        "n_minutes_covered": int(len(m_df)),
        "time_range_est": f"{m_df['minute'].min().strftime('%H:%M')} - {m_df['minute'].max().strftime('%H:%M')}",
        "sleep_baseline_median_bpm": round(base_rhr, 1),
        "workouts_logged_today": acts.to_dict("records"),
        "peak_1min": {"time": peak1_row["minute"].strftime("%H:%M"), "mean_bpm": round(float(peak1_row["hr_mean"]), 1), "max_raw_bpm": int(peak1_row["hr_max"])},
        "peak_5min": {"end_time": peak5_ts.strftime("%H:%M"), "mean_bpm": round(peak5_val, 1)},
        "top_5_15min_stress_windows": [{k: v for k, v in p.items() if k != "end_ts"} for p in peaks_15],
        "hourly_breakdown": [
            {
                "hour_est": f"{int(r['hour']):02d}:00",
                "n_mins": int(r["n_mins"]),
                "mean_bpm": round(float(r["mean_hr"]), 1),
                "min_bpm": int(round(r["min_hr"])),
                "max_bpm": int(round(r["max_hr"])),
                "p90_bpm": round(float(r["p90_hr"]), 1),
            }
            for _, r in h_df.iterrows()
        ],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
