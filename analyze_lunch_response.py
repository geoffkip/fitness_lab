#!/usr/bin/env python3
"""
Analyze today's (2026-12-13) 5-minute Stelo CGM response to 13:06 EST lunch
and compare against historical 60-90g carb meals in health.db.
"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"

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


def main():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND date='2026-12-13'"
    ).fetchall()
    conn.close()

    pts = []
    for val, rj in rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        pts.append((ts, float(val)))

    df = pd.DataFrame(pts, columns=["ts_utc", "bg"])
    df["ts_est"] = pd.to_datetime(df["ts_utc"], utc=True).dt.tz_convert("America/New_York")
    df = df.sort_values("ts_est").reset_index(drop=True)

    lunch_ts = pd.Timestamp("2026-12-13 13:06:00-05:00")
    df["min_post"] = (df["ts_est"] - lunch_ts).dt.total_seconds() / 60.0

    post = df[df["min_post"] >= 0].copy()
    peak_idx = post["bg"].idxmax()
    nadir_idx = post["bg"].idxmin()

    bg_at_lunch = df.loc[(df["min_post"] - 1.3).abs().idxmin(), "bg"]  # 13:07
    bg_trough_pre = post[post["min_post"] <= 15]["bg"].min()
    peak_bg = post.loc[peak_idx, "bg"]
    peak_min = post.loc[peak_idx, "min_post"]
    nadir_bg = post.loc[nadir_idx, "bg"]
    nadir_min = post.loc[nadir_idx, "min_post"]

    # Clearance rate from peak (13:42, 162) to 14:27 (106)
    bg_1427 = post.loc[(post["ts_est"].dt.hour == 14) & (post["ts_est"].dt.minute.between(25, 29)), "bg"].values[0]
    clear_rate = (peak_bg - bg_1427) / 45.0  # mg/dL per min

    bg_1h = post.loc[(post["min_post"] - 60).abs().idxmin(), "bg"]
    bg_2h = post.loc[(post["min_post"] - 120).abs().idxmin(), "bg"]
    bg_3h = post.loc[(post["min_post"] - 180).abs().idxmin(), "bg"]

    mean_3h = post["bg"].mean()
    sd_3h = post["bg"].std()
    cv_3h = 100.0 * sd_3h / mean_3h
    pct_above_140 = 100.0 * (post["bg"] > 140).mean()
    n_above_140 = int((post["bg"] > 140).sum())

    # iAUC above 105 mg/dL steady baseline (trapezoidal)
    excess = np.maximum(0.0, post["bg"].values - 105.0)
    iauc_105 = float(np.trapezoid(excess, post["min_post"].values))

    print("=" * 78)
    print("2026-12-13 POST-LUNCH STELO CGM RESPONSE (13:06 EST | 75g Carbs, 36.7g P, 23.7g F)")
    print("=" * 78)
    print(f"Pre-lunch (13:02 -> 13:07 -> 13:17) : 143.0 -> {bg_at_lunch:.1f} -> {bg_trough_pre:.1f} mg/dL")
    print(f"Peak                                : {peak_bg:.1f} mg/dL at {post.loc[peak_idx, 'ts_est'].strftime('%H:%M')} (+{peak_min:.0f} min)")
    print(f"Excursion from 13:07 / 13:17 trough : +{peak_bg - bg_at_lunch:.1f} / +{peak_bg - bg_trough_pre:.1f} mg/dL")
    print(f"Clearance (13:42 -> 14:27, 45 min)  : {peak_bg:.0f} -> {bg_1427:.0f} mg/dL ({clear_rate:.2f} mg/dL/min)")
    print(f"1h / 2h / 3h Post-Lunch             : {bg_1h:.1f} / {bg_2h:.1f} / {bg_3h:.1f} mg/dL")
    print(f"Post-Lunch Nadir                    : {nadir_bg:.1f} mg/dL at {post.loc[nadir_idx, 'ts_est'].strftime('%H:%M')} (+{nadir_min:.0f} min)")
    print(f"3h Post-Lunch Mean / SD / CV        : {mean_3h:.1f} mg/dL | SD={sd_3h:.1f} | CV={cv_3h:.1f}%")
    print(f"Readings > 140 mg/dL post-lunch     : {n_above_140}/{len(post)} ({pct_above_140:.1f}%, ~{n_above_140*5} min)")
    print(f"iAUC above 105 mg/dL baseline       : {iauc_105:.0f} mg*min/dL")

    # Plot
    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.axhspan(70, 140, color="#34d399", alpha=0.08, label="Tight Target Range (70–140 mg/dL)")
    ax.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axhline(105, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.7, label="Steady Post-Meal Baseline (105 mg/dL)")

    ax.plot(df["ts_est"], df["bg"], color="#38bdf8", linewidth=2.6, marker="o", markersize=4.8, label="Stelo 5-min CGM")

    # Key annotations
    ax.axvline(lunch_ts, color="#f472b6", linestyle="--", linewidth=1.4, alpha=0.85)
    ax.text(lunch_ts + pd.Timedelta(minutes=2), 165, "13:06 Lunch\n(75g C / 37g P / 24g F)", color="#f472b6", fontsize=8.5, va="top")

    ax.scatter([post.loc[peak_idx, "ts_est"]], [peak_bg], color="#fbbf24", s=85, zorder=6)
    ax.annotate(f"Peak: {peak_bg:.0f} mg/dL\n(13:42, +36m)",
                xy=(post.loc[peak_idx, "ts_est"], peak_bg),
                xytext=(post.loc[peak_idx, "ts_est"] + pd.Timedelta(minutes=12), peak_bg + 4),
                color="#fbbf24", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.0))

    ax.scatter([post.loc[nadir_idx, "ts_est"]], [nadir_bg], color="#34d399", s=85, zorder=6)
    ax.annotate(f"Reactive Nadir: {nadir_bg:.0f} mg/dL\n(15:17, +2h11m)",
                xy=(post.loc[nadir_idx, "ts_est"], nadir_bg),
                xytext=(post.loc[nadir_idx, "ts_est"] + pd.Timedelta(minutes=10), nadir_bg - 11),
                color="#34d399", fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#34d399", lw=1.0))

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=df["ts_est"].dt.tz))
    ax.set_ylim(75, 174)
    ax.set_xlabel("Time (EST, Sunday 2026-12-13)")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title("Post-Lunch Stelo CGM Response (13:06 Lunch — 2h After 5.2-Mile Run)", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "lunch_response_2026_12_13.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {out_path}")


if __name__ == "__main__":
    main()
