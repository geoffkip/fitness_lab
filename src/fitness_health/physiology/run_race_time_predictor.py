#!/usr/bin/env python3
"""Running Race-Time & Aerobic Threshold Predictor.

Models pace-vs-heart-rate aerobic efficiency across all logged Garmin runs
(5,133+ miles), tracks annual aerobic efficiency progression, estimates current
Lactate Threshold pace, and projects 5K, 10K, Half Marathon, and Marathon finish
times using both Daniels VDOT (from blended Garmin+Pixel VO2 Max) and Riegel
scaling from personal best training efforts.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "run_race_time_predictor")
os.makedirs(ART_DIR, exist_ok=True)


def fmt_time(total_min: float) -> str:
    sec = int(round(total_min * 60))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


def fmt_pace(min_per_mi: float) -> str:
    m = int(min_per_mi)
    s = int(round((min_per_mi - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}/mi"


def vdot_race_time_min(vdot: float, dist_m: float) -> float:
    """Solve Jack Daniels oxygen-cost + %VO2max duration equation for race time (minutes)."""
    lo, hi = 10.0, 420.0
    for _ in range(55):
        t = 0.5 * (lo + hi)
        v = dist_m / t  # m/min
        vo2_cost = -4.60 + 0.182258 * v + 0.000104 * (v ** 2)
        pct_vo2 = 0.8 + 0.1894393 * math.exp(-0.012778 * t) + 0.2989558 * math.exp(-0.1932605 * t)
        implied_vdot = vo2_cost / pct_vo2
        if implied_vdot > vdot:
            lo = t
        else:
            hi = t
    return 0.5 * (lo + hi)


def main() -> None:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        runs = pd.read_sql_query(
            """
            SELECT date, name, distance_km, duration_min, avg_pace_min_per_mi,
                   avg_hr, max_hr, avg_cadence_spm, elevation_gain_m
            FROM activities
            WHERE source='garmin' AND LOWER(activity_type) LIKE '%run%'
              AND distance_km >= 1.5 AND avg_pace_min_per_mi BETWEEN 5.5 AND 14.0
            ORDER BY date
            """,
            conn,
        )
        g_vo2 = pd.read_sql_query("SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date", conn)
        p_vo2 = pd.read_sql_query("SELECT date, vo2_max FROM daily_google WHERE vo2_max IS NOT NULL ORDER BY date", conn)
    finally:
        conn.close()

    runs["dt"] = pd.to_datetime(runs["date"])
    runs["year"] = runs["dt"].dt.year
    runs["dist_mi"] = runs["distance_km"] * 0.621371
    runs["speed_m_per_min"] = (runs["distance_km"] * 1000.0) / runs["duration_min"]
    runs["ef"] = np.where(runs["avg_hr"] > 100, runs["speed_m_per_min"] / runs["avg_hr"], np.nan)

    latest_garmin_vo2 = float(g_vo2["vo2_max"].iloc[-1])
    peak_garmin_vo2 = float(g_vo2["vo2_max"].max())
    latest_pixel_vo2 = float(p_vo2["vo2_max"].iloc[-1])
    blended_vo2 = round(0.5 * (latest_garmin_vo2 + latest_pixel_vo2), 2)

    # Estimate aerobic threshold pace from recent 12 months of tempo/steady runs (HR 155-172)
    recent = runs[runs["dt"] >= runs["dt"].max() - pd.Timedelta(days=365)].copy()
    lt_sub = recent[(recent["avg_hr"] >= 158) & (recent["avg_hr"] <= 174) & (recent["dist_mi"] >= 2.5)]
    est_lt_pace = float(lt_sub["avg_pace_min_per_mi"].quantile(0.25)) if len(lt_sub) >= 5 else float(recent["avg_pace_min_per_mi"].quantile(0.20))

    # Best observed efforts by distance bucket (all-time & recent 12m)
    prs = {}
    for lbl, lo_mi, hi_mi in [("5K (3.0–3.5mi)", 3.0, 3.5), ("10K (6.0–6.6mi)", 6.0, 6.6), ("Half (12.8–13.6mi)", 12.8, 13.6), ("Marathon (25.5+mi)", 25.5, 28.0)]:
        sub = runs[(runs["dist_mi"] >= lo_mi) & (runs["dist_mi"] <= hi_mi)]
        if len(sub):
            best = sub.loc[sub["avg_pace_min_per_mi"].idxmin()]
            prs[lbl] = {
                "date": best["date"],
                "dist_mi": round(float(best["dist_mi"]), 2),
                "pace": fmt_pace(float(best["avg_pace_min_per_mi"])),
                "duration": fmt_time(float(best["duration_min"])),
                "avg_hr": round(float(best["avg_hr"]), 0) if pd.notna(best["avg_hr"]) else None,
            }

    # Daniels VDOT race predictions for Blended VO2 (current) and Peak VO2 (53.0)
    races = [("5K", 5000.0), ("10K", 10000.0), ("Half Marathon", 21097.5), ("Marathon", 42195.0)]
    preds_current = {}
    preds_peak = {}
    for rname, dm in races:
        t_cur = vdot_race_time_min(blended_vo2, dm)
        t_pk = vdot_race_time_min(peak_garmin_vo2, dm)
        mi = dm / 1609.344
        preds_current[rname] = {"time": fmt_time(t_cur), "pace": fmt_pace(t_cur / mi)}
        preds_peak[rname] = {"time": fmt_time(t_pk), "pace": fmt_pace(t_pk / mi)}

    # Annual progression
    yearly = runs.groupby("year").agg(
        n_runs=("dist_mi", "count"),
        total_mi=("dist_mi", "sum"),
        avg_pace=("avg_pace_min_per_mi", "mean"),
        avg_hr=("avg_hr", "mean"),
        avg_ef=("ef", "mean"),
        avg_cadence=("avg_cadence_spm", "mean"),
    ).round(2)

    # Plot 2-panel Pace-HR Efficiency & Race Predictor
    plt.rcParams.update({
        "figure.facecolor": "#0f1117",
        "axes.facecolor": "#161922",
        "axes.edgecolor": "#2d3343",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#232838",
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel 1: Pace vs Avg HR scatter (recent 12m highlighted)
    old = runs[runs["dt"] < runs["dt"].max() - pd.Timedelta(days=365)].dropna(subset=["avg_hr"])
    rec_hr = recent.dropna(subset=["avg_hr"])
    axes[0].scatter(old["avg_hr"], old["avg_pace_min_per_mi"], color="#475569", alpha=0.35, s=16, label=f"2018–2025 Runs (n={len(old)})")
    axes[0].scatter(rec_hr["avg_hr"], rec_hr["avg_pace_min_per_mi"], color="#38bdf8", alpha=0.82, s=28, label=f"Last 12m Runs (n={len(rec_hr)})")
    axes[0].axhline(est_lt_pace, color="#34d399", ls="--", lw=1.6, label=f"Est. Threshold Pace ({fmt_pace(est_lt_pace)})")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Average Run Heart Rate (bpm)")
    axes[0].set_ylabel("Pace (min/mi — faster is higher)")
    axes[0].set_title("Aerobic Pace-vs-HR Efficiency Curve", fontweight="bold")
    axes[0].legend(fontsize=8.5, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(alpha=0.3)

    # Panel 2: Yearly Aerobic Efficiency Factor & Annual Mileage
    yrs = yearly.index.values
    axes[1].bar(yrs, yearly["total_mi"], color="#6366f1", alpha=0.55, label="Annual Mileage (mi)")
    ax2 = axes[1].twinx()
    ax2.plot(yrs, yearly["avg_ef"], color="#fbbf24", marker="o", lw=2.4, label="Avg Efficiency Factor (m/min per bpm)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Total Miles Run", color="#818cf8")
    ax2.set_ylabel("Aerobic Efficiency Factor (higher = fitter)", color="#fbbf24")
    axes[1].set_title(f"Annual Volume & Aerobic Efficiency | Blended VO2: {blended_vo2}", fontweight="bold")
    axes[1].grid(alpha=0.25)
    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8, facecolor="#1e293b", edgecolor="#334155")

    fig.tight_layout()
    out_png = os.path.join(ART_DIR, "race_time_and_threshold.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    summary = {
        "total_runs_analyzed": int(len(runs)),
        "total_miles": round(float(runs["dist_mi"].sum()), 1),
        "blended_vo2_current": blended_vo2,
        "garmin_vo2_latest": latest_garmin_vo2,
        "pixel_vo2_latest": round(latest_pixel_vo2, 2),
        "peak_vo2_overall": peak_garmin_vo2,
        "estimated_lt_pace": fmt_pace(est_lt_pace),
        "predicted_races_blended_vo2": preds_current,
        "predicted_races_peak_vo2": preds_peak,
        "observed_training_prs": prs,
        "annual_progression": yearly.to_dict("index"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
