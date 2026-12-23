#!/usr/bin/env python3
"""
Correlate Pixel Watch Heart Rate with CGM Glucose:
  1. Historical Daily Level (all overlapping CGM + Pixel Watch days in health.db)
  2. Today (2026-12-13) Intraday 5-min Level (live 2s Pixel HR aligned to 38 Stelo readings)
"""

import os
import sys
import json
import sqlite3
import urllib.parse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json
from fitness_health.glucose.run_multimodal_glucose_dl import build_multimodal_data, DB_PATH, ART_DIR

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 10,
})


def fetch_today_2s_hr():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        cached = pd.read_sql_query(
            "SELECT ts_utc, bpm FROM pixel_hr_2s WHERE date_est='2026-12-13' ORDER BY ts_utc",
            conn,
        )
    finally:
        conn.close()
    if len(cached) > 0:
        cached["ts_est"] = pd.to_datetime(cached["ts_utc"], format="ISO8601", utc=True).dt.tz_convert("America/New_York")
        return cached[["ts_est", "bpm"]].drop_duplicates("ts_est").sort_values("ts_est").reset_index(drop=True)

    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))
    pts = []
    pt = None
    for _ in range(15):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=10000"
        if pt:
            url += f"&pageToken={urllib.parse.quote(pt)}"
        res = http_get_json(url, headers=headers)
        dps = res.get("dataPoints", [])
        if not dps:
            break
        oldest_ds = None
        for dp in dps:
            hr = dp.get("heartRate", {})
            phys = (hr.get("sampleTime") or {}).get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if phys and bpm is not None:
                dt_est = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est)
                oldest_ds = dt_est.strftime("%Y-%m-%d")
                if oldest_ds == "2026-12-13":
                    pts.append((dt_est, float(bpm)))
        pt = res.get("nextPageToken")
        if not pt or (oldest_ds is not None and oldest_ds < "2026-12-13"):
            break
    df = pd.DataFrame(pts, columns=["ts_est", "bpm"]).drop_duplicates("ts_est")
    return df.sort_values("ts_est").reset_index(drop=True)


def main():
    # 1. Historical daily correlation
    df_hist, hdf_hist = build_multimodal_data()
    sub = df_hist.dropna(subset=["pixel_rhr", "mean_glu"]).copy()

    print("=" * 80)
    print(f"1. HISTORICAL DAILY PIXEL WATCH vs. CGM GLUCOSE (n={len(sub)} overlapping days)")
    print("=" * 80)
    for col_x, label_x in [("pixel_rhr", "Pixel RHR (bpm)"), ("pixel_hrv_ms", "Pixel HRV (ms)"), ("pixel_resp_rate", "Pixel Resp Rate")]:
        for col_y, label_y in [("mean_glu", "24h Mean Glucose"), ("on_mean", "Overnight Fasting Glucose")]:
            v = sub[[col_x, col_y]].dropna()
            if len(v) >= 5:
                r, p = stats.pearsonr(v[col_x], v[col_y])
                rho, sp = stats.spearmanr(v[col_x], v[col_y])
                print(f"{label_x:18s} vs {label_y:26s} (n={len(v):2d}): r={r:+.3f} (p={p:.3g}) | rho={rho:+.3f} (p={sp:.3g})")

    # Within-era check (Jan 2026 only vs earlier)
    sub["dt"] = pd.to_datetime(sub["date"])
    jan26 = sub[sub["dt"] >= "2026-01-01"]
    early = sub[sub["dt"] < "2026-01-01"]
    print("\nWithin-Era Pixel RHR vs 24h Mean Glucose:")
    for name, s in [("2025 Era", early), ("Jan-Feb 2026 Era", jan26)]:
        if len(s) >= 5:
            r, p = stats.pearsonr(s["pixel_rhr"], s["mean_glu"])
            print(f"  {name:18s} (n={len(s):2d}): r={r:+.3f} (p={p:.3g}) | RHR range={s['pixel_rhr'].min():.0f}-{s['pixel_rhr'].max():.0f} bpm, Glu range={s['mean_glu'].min():.1f}-{s['mean_glu'].max():.1f}")

    # 2. Today (2026-12-13) intraday 5-min Pixel 2s HR vs Stelo
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND date='2026-12-13'"
    ).fetchall()
    conn.close()
    bg_pts = []
    for val, rj in rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        bg_pts.append((ts, float(val)))
    df_bg = pd.DataFrame(bg_pts, columns=["ts_utc", "bg"])
    df_bg["ts_est"] = pd.to_datetime(df_bg["ts_utc"], utc=True).dt.tz_convert("America/New_York")
    df_bg = df_bg.sort_values("ts_est").reset_index(drop=True)

    df_hr = fetch_today_2s_hr()
    print("\n" + "=" * 80)
    print(f"2. TODAY (2026-12-13) INTRADAY 2-SEC PIXEL HR vs. 5-MIN STELO (12:00-17:00 EST)")
    print("=" * 80)
    print(f"Fetched {len(df_hr)} 2s Pixel HR samples.")

    # Align each Stelo timestamp to +/-2.5 min window of Pixel HR (and also -15 min lag)
    hr_means, hr_lag15 = [], []
    for t in df_bg["ts_est"]:
        w0 = df_hr[(df_hr["ts_est"] >= t - pd.Timedelta(minutes=2.5)) & (df_hr["ts_est"] <= t + pd.Timedelta(minutes=2.5))]
        w15 = df_hr[(df_hr["ts_est"] >= t - pd.Timedelta(minutes=17.5)) & (df_hr["ts_est"] <= t - pd.Timedelta(minutes=12.5))]
        hr_means.append(w0["bpm"].mean() if len(w0) > 0 else np.nan)
        hr_lag15.append(w15["bpm"].mean() if len(w15) > 0 else np.nan)
    df_bg["hr_now"] = hr_means
    df_bg["hr_lag15"] = hr_lag15

    v0 = df_bg[["hr_now", "bg"]].dropna()
    v15 = df_bg[["hr_lag15", "bg"]].dropna()
    r0, p0 = stats.pearsonr(v0["hr_now"], v0["bg"])
    rho0, sp0 = stats.spearmanr(v0["hr_now"], v0["bg"])
    r15, p15 = stats.pearsonr(v15["hr_lag15"], v15["bg"])
    print(f"Same-time 5-min HR vs Stelo BG (n={len(v0)}): r={r0:+.3f} (p={p0:.3g}) | rho={rho0:+.3f} (p={sp0:.3g})")
    print(f"15-min lagged HR vs Stelo BG  (n={len(v15)}): r={r15:+.3f} (p={p15:.3g})")
    print(f"Lunch window HR (13:00-14:00): {df_bg[df_bg['ts_est'].dt.hour == 13]['hr_now'].mean():.1f} bpm | "
          f"Post-lunch steady HR (15:00-16:07): {df_bg[df_bg['ts_est'].dt.hour >= 15]['hr_now'].mean():.1f} bpm")

    # Plot 2 panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel 1: Daily Pixel RHR vs Mean Glucose
    if len(early) > 0:
        ax1.scatter(early["pixel_rhr"], early["mean_glu"], color="#38bdf8", s=65, alpha=0.85, label=f"2025 Era (n={len(early)})")
    if len(jan26) > 0:
        ax1.scatter(jan26["pixel_rhr"], jan26["mean_glu"], color="#f472b6", s=65, alpha=0.85, label=f"Jan–Feb 2026 Era (n={len(jan26)})")
    slope, intercept, r_all, p_all, _ = stats.linregress(sub["pixel_rhr"], sub["mean_glu"])
    xs = np.linspace(sub["pixel_rhr"].min() - 1, sub["pixel_rhr"].max() + 1, 50)
    ax1.plot(xs, slope * xs + intercept, color="#fbbf24", linestyle="--", linewidth=2,
             label=f"Linear Fit (r={r_all:+.2f}, +{slope:.1f} mg/dL per bpm)")
    ax1.set_xlabel("Pixel Watch Resting Heart Rate (bpm)")
    ax1.set_ylabel("24h Mean CGM Glucose (mg/dL)")
    ax1.set_title("Daily Pixel RHR vs. Mean Glucose", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    # Panel 2: Today's Intraday 5-min HR vs Stelo
    ax2_t = ax2.twinx()
    l1 = ax2.plot(df_bg["ts_est"], df_bg["bg"], color="#38bdf8", linewidth=2.4, marker="o", markersize=4, label="Stelo Glucose (mg/dL)")
    l2 = ax2_t.plot(df_bg["ts_est"], df_bg["hr_now"], color="#fb7185", linewidth=1.8, alpha=0.85, linestyle="-", label="Pixel Watch HR (5-min avg, bpm)")
    ax2.set_ylabel("Glucose (mg/dL)", color="#38bdf8")
    ax2_t.set_ylabel("Pixel Heart Rate (bpm)", color="#fb7185")
    ax2.set_title(f"Today (Dec 13): Intraday Pixel HR vs. Stelo (r={r0:+.2f})", fontweight="bold")
    import matplotlib.dates as mdates
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=df_bg["ts_est"].dt.tz))
    ax2.grid(alpha=0.3)
    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "pixel_hr_vs_glucose.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
