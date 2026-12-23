#!/usr/bin/env python3
"""Pull 2026-12-09 (EST) high-res heart-rate data from Google Health API,
separate workout HR from non-workout stress HR, compute hourly breakdown & chart."""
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
ART_DIR = get_artifact_dir("physiology", "analyze_hr_dec9")
os.makedirs(ART_DIR, exist_ok=True)


def fetch_hr_for_date(target_date: str):
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cached = pd.read_sql_query(
            "SELECT ts_est AS ts, bpm FROM pixel_hr_2s WHERE date_est=? ORDER BY ts_est",
            conn,
            params=(target_date,),
        )
    finally:
        conn.close()
    if len(cached) > 0:
        cached["ts"] = pd.to_datetime(cached["ts"], format="ISO8601")
        return cached.sort_values("ts").reset_index(drop=True)

    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))

    rows = []
    page_token = None
    for _ in range(50):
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

    return pd.DataFrame(rows, columns=["ts", "bpm"]).sort_values("ts").reset_index(drop=True)


def main():
    target_date = "2026-12-09"
    est = timezone(timedelta(hours=-5))
    df = fetch_hr_for_date(target_date)
    if df.empty:
        print(json.dumps({"error": f"No HR points found for {target_date}"}))
        return

    conn = sqlite3.connect(DB_PATH)
    acts = pd.read_sql_query(
        "SELECT source, activity_type, start_time, end_time, duration_min, avg_hr, max_hr FROM activities WHERE date=?",
        conn, params=(target_date,)
    )
    conn.close()

    # Parse workout intervals in EST (naive) with +-5 min buffer
    workout_windows = []
    for _, a in acts.iterrows():
        if pd.notna(a["start_time"]) and pd.notna(a["end_time"]):
            s = datetime.fromisoformat(str(a["start_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
            e = datetime.fromisoformat(str(a["end_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
            workout_windows.append((s - timedelta(minutes=5), e + timedelta(minutes=5), str(a["activity_type"]), s.strftime("%H:%M"), e.strftime("%H:%M")))

    df["minute"] = df["ts"].dt.floor("1min")
    m_df = df.groupby("minute")["bpm"].agg(
        hr_mean="mean", hr_min="min", hr_max="max", n="count"
    ).reset_index()

    def is_workout(ts):
        return any(s <= ts <= e for (s, e, _, _, _) in workout_windows)

    m_df["is_workout"] = m_df["minute"].apply(is_workout)

    full_idx = pd.date_range(m_df["minute"].min(), m_df["minute"].max(), freq="1min")
    m_grid = m_df.set_index("minute").reindex(full_idx)
    m_grid["roll5"] = m_grid["hr_mean"].rolling(5, min_periods=3).mean()
    m_grid["roll15"] = m_grid["hr_mean"].rolling(15, min_periods=8).mean()
    m_grid["is_workout"] = m_grid.index.map(is_workout)

    sleep_sub = m_df[(m_df["minute"].dt.hour >= 1) & (m_df["minute"].dt.hour < 7)]
    base_rhr = float(sleep_sub["hr_mean"].median()) if len(sleep_sub) > 10 else float(m_df["hr_mean"].quantile(0.10))

    m_df["hour"] = m_df["minute"].dt.hour
    h_df = m_df.groupby("hour").agg(
        n_mins=("hr_mean", "count"),
        mean_hr=("hr_mean", "mean"),
        p10_hr=("hr_mean", lambda s: np.percentile(s, 10)),
        p90_hr=("hr_mean", lambda s: np.percentile(s, 90)),
        min_hr=("hr_min", "min"),
        max_hr=("hr_max", "max"),
        has_workout=("is_workout", "any"),
    ).reset_index()

    # Top non-workout 15-min stress windows
    non_w = m_grid[~m_grid["is_workout"]]["roll15"].dropna().sort_values(ascending=False)
    peaks_15 = []
    for ts, val in non_w.items():
        start_ts = ts - timedelta(minutes=14)
        # Ensure window doesn't overlap workout
        if any(not (e < start_ts or s > ts) for (s, e, _, _, _) in workout_windows):
            continue
        if all(abs((ts - p["end_ts"]).total_seconds()) >= 1800 for p in peaks_15):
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

    non_w_mins = m_df[~m_df["is_workout"]]
    peak1_nonw = non_w_mins.loc[non_w_mins["hr_mean"].idxmax()]

    # Plot
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 6.8), gridspec_kw={"height_ratios": [1.3, 1]})

    ax1.plot(m_grid.index, m_grid["hr_mean"], color="#94a3b8", linewidth=0.7, alpha=0.75, label="1-Min Mean HR")
    ax1.plot(m_grid.index, m_grid["roll5"], color="#ef4444", linewidth=1.6, label="5-Min Rolling HR")
    ax1.axhline(base_rhr, color="#10b981", linestyle="--", linewidth=1.3, label=f"Sleep Baseline ({base_rhr:.1f} bpm)")
    for i, (s, e, atype, _, _) in enumerate(workout_windows):
        ax1.axvspan(s, e, color="#3b82f6", alpha=0.18, label=f"Workout ({atype})" if i == 0 else None)
    for i, pk in enumerate(peaks_15[:3]):
        s_dt = datetime.strptime(f"{target_date} {pk['start']}", "%Y-%m-%d %H:%M")
        e_dt = datetime.strptime(f"{target_date} {pk['end']}", "%Y-%m-%d %H:%M")
        ax1.axvspan(s_dt, e_dt, color="#f59e0b", alpha=0.25, label="Top Non-Workout Stress (15m)" if i == 0 else None)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_title(f"{target_date} Minute-by-Minute Heart Rate (Pixel Watch 4, EST)", fontweight="bold")
    ax1.set_ylabel("Heart Rate (bpm)")
    ax1.legend(fontsize=8, loc="upper left")

    hrs = h_df["hour"].values
    means = h_df["mean_hr"].values
    p10 = h_df["p10_hr"].values
    p90 = h_df["p90_hr"].values
    bar_cols = ["#3b82f6" if hw else ("#dc2626" if m >= 78 else ("#f59e0b" if m >= 70 else "#64748b")) for m, hw in zip(means, h_df["has_workout"])]
    ax2.bar(hrs, means, width=0.68, color=bar_cols, alpha=0.85, label="Hourly Mean HR (Blue = Workout Hour)")
    ax2.errorbar(hrs, means, yerr=[means - p10, p90 - means], fmt="none", ecolor="#0f172a", elinewidth=1.2, capsize=3, label="P10–P90 Range")
    ax2.axhline(base_rhr, color="#10b981", linestyle="--", linewidth=1.2)
    ax2.set_xticks(hrs); ax2.set_xticklabels([f"{h:02d}:00" for h in hrs], rotation=45, fontsize=8)
    ax2.set_title("Hourly Heart Rate Breakdown (Mean & P10–P90, EST)", fontweight="bold")
    ax2.set_ylabel("Heart Rate (bpm)")
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "hr_stress_dec9.png"), dpi=150)
    plt.close(fig)

    out = {
        "date_est": target_date,
        "n_raw_samples": int(len(df)),
        "n_minutes_covered": int(len(m_df)),
        "time_range_est": f"{m_df['minute'].min().strftime('%H:%M')} - {m_df['minute'].max().strftime('%H:%M')}",
        "sleep_baseline_median_bpm": round(base_rhr, 1),
        "workouts_est": [{"type": w[2], "start_est": w[3], "end_est": w[4]} for w in workout_windows],
        "peak_non_workout_1min": {
            "time": peak1_nonw["minute"].strftime("%H:%M"),
            "mean_bpm": round(float(peak1_nonw["hr_mean"]), 1),
            "max_raw_bpm": int(peak1_nonw["hr_max"]),
        },
        "top_5_non_workout_15min_stress_windows": [{k: v for k, v in p.items() if k != "end_ts"} for p in peaks_15],
        "hourly_breakdown": [
            {
                "hour_est": f"{int(r['hour']):02d}:00",
                "n_mins": int(r["n_mins"]),
                "mean_bpm": round(float(r["mean_hr"]), 1),
                "min_bpm": int(round(r["min_hr"])),
                "max_bpm": int(round(r["max_hr"])),
                "p90_bpm": round(float(r["p90_hr"]), 1),
                "has_workout": bool(r["has_workout"]),
            }
            for _, r in h_df.iterrows()
        ],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
