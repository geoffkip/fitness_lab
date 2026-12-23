#!/usr/bin/env python3
"""3-Wearable Sensor Calibration & Cross-Device Agreement Audit.

Quantifies exact bias (Bland-Altman mean offset), MAE, Pearson r, and linear
calibration formulas across WHOOP, Garmin, and Google Health / Pixel Watch for:
  1. Resting Heart Rate (WHOOP vs. Pixel vs. Garmin)
  2. HRV (WHOOP RMSSD vs. Pixel HRV)
  3. VO2 Max (Garmin vs. Pixel Watch + Blended Consensus Index)
  4. Daily Steps (Garmin vs. Pixel Watch)
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import pandas as pd
from scipy import stats

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "run_sensor_calibration_audit")
os.makedirs(ART_DIR, exist_ok=True)


def pair_stats(df: pd.DataFrame, a: str, b: str) -> dict[str, float | int]:
    sub = df[[a, b]].dropna()
    if len(sub) < 5:
        return {"n": int(len(sub))}
    diff = sub[a] - sub[b]
    r, p = stats.pearsonr(sub[a], sub[b])
    slope, intercept, _, _, _ = stats.linregress(sub[b], sub[a])
    return {
        "n": int(len(sub)),
        "mean_a": round(float(sub[a].mean()), 2),
        "mean_b": round(float(sub[b].mean()), 2),
        "bias_a_minus_b": round(float(diff.mean()), 2),
        "sd_diff": round(float(diff.std()), 2),
        "mae": round(float(diff.abs().mean()), 2),
        "pearson_r": round(float(r), 3),
        "p_value": float(f"{p:.2e}"),
        "cal_slope": round(float(slope), 3),
        "cal_intercept": round(float(intercept), 2),
    }


def main() -> None:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        w = pd.read_sql_query("SELECT date, rhr_bpm AS whoop_rhr, hrv_rmssd_ms AS whoop_hrv, recovery_score FROM daily_whoop", conn)
        g = pd.read_sql_query("SELECT date, rhr_bpm AS garmin_rhr, vo2_max AS garmin_vo2, steps AS garmin_steps FROM daily_garmin", conn)
        p = pd.read_sql_query("SELECT date, pixel_rhr, pixel_hrv_ms AS pixel_hrv, vo2_max AS pixel_vo2, steps AS pixel_steps FROM daily_google", conn)
    finally:
        conn.close()

    df = w.merge(g, on="date", how="outer").merge(p, on="date", how="outer").sort_values("date")
    df["dt"] = pd.to_datetime(df["date"])

    comparisons = {
        "RHR_WHOOP_vs_Pixel": pair_stats(df, "whoop_rhr", "pixel_rhr"),
        "RHR_WHOOP_vs_Garmin": pair_stats(df, "whoop_rhr", "garmin_rhr"),
        "RHR_Pixel_vs_Garmin": pair_stats(df, "pixel_rhr", "garmin_rhr"),
        "HRV_WHOOP_vs_Pixel": pair_stats(df, "whoop_hrv", "pixel_hrv"),
        "VO2_Garmin_vs_Pixel_ExactDay": pair_stats(df, "garmin_vo2", "pixel_vo2"),
        "Steps_Garmin_vs_Pixel": pair_stats(df, "garmin_steps", "pixel_steps"),
    }

    # Build unified Blended VO2 Max (Garmin + Pixel forward-filled 14d consensus)
    df["garmin_vo2_ff"] = df["garmin_vo2"].ffill(limit=21)
    df["pixel_vo2_ff"] = df["pixel_vo2"].ffill(limit=21)
    df["blended_vo2"] = df[["garmin_vo2_ff", "pixel_vo2_ff"]].mean(axis=1)

    vo2_summary = {
        "garmin_latest": round(float(df["garmin_vo2"].dropna().iloc[-1]), 2),
        "garmin_peak": round(float(df["garmin_vo2"].max()), 2),
        "garmin_avg": round(float(df["garmin_vo2"].mean()), 2),
        "pixel_latest": round(float(df["pixel_vo2"].dropna().iloc[-1]), 2),
        "pixel_peak": round(float(df["pixel_vo2"].max()), 2),
        "pixel_avg": round(float(df["pixel_vo2"].mean()), 2),
        "blended_latest_avg": round(0.5 * (float(df["garmin_vo2"].dropna().iloc[-1]) + float(df["pixel_vo2"].dropna().iloc[-1])), 2),
        "blended_alltime_avg": round(0.5 * (float(df["garmin_vo2"].mean()) + float(df["pixel_vo2"].mean())), 2),
    }

    # Plot 2x2 Bland-Altman & Cross-Device Agreement Dashboard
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
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))

    # 1. WHOOP vs Pixel RHR scatter
    s1 = df[["whoop_rhr", "pixel_rhr"]].dropna()
    axes[0, 0].scatter(s1["pixel_rhr"], s1["whoop_rhr"], color="#38bdf8", alpha=0.6, s=22)
    lo, hi = min(s1.min()) - 1, max(s1.max()) + 1
    axes[0, 0].plot([lo, hi], [lo, hi], ls="--", color="#94a3b8", lw=1.2, label="1:1 Identity")
    st1 = comparisons["RHR_WHOOP_vs_Pixel"]
    axes[0, 0].set_title(f"RHR: WHOOP vs. Pixel (n={st1['n']}, r={st1['pearson_r']}, bias={st1['bias_a_minus_b']:+.2f} bpm)", fontweight="bold")
    axes[0, 0].set_xlabel("Pixel Watch RHR (bpm)")
    axes[0, 0].set_ylabel("WHOOP RHR (bpm)")
    axes[0, 0].legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155")
    axes[0, 0].grid(alpha=0.3)

    # 2. WHOOP vs Pixel HRV scatter
    s2 = df[["whoop_hrv", "pixel_hrv"]].dropna()
    axes[0, 1].scatter(s2["pixel_hrv"], s2["whoop_hrv"], color="#a78bfa", alpha=0.6, s=22)
    st2 = comparisons["HRV_WHOOP_vs_Pixel"]
    axes[0, 1].set_title(f"HRV: WHOOP vs. Pixel (n={st2['n']}, r={st2['pearson_r']}, bias={st2['bias_a_minus_b']:+.1f} ms)", fontweight="bold")
    axes[0, 1].set_xlabel("Pixel Watch HRV (ms)")
    axes[0, 1].set_ylabel("WHOOP HRV RMSSD (ms)")
    axes[0, 1].grid(alpha=0.3)

    # 3. Garmin vs Pixel VO2 Max longitudinal overlay + Blended Consensus
    g_s = df.dropna(subset=["garmin_vo2"])
    p_s = df.dropna(subset=["pixel_vo2"])
    b_s = df.dropna(subset=["blended_vo2"])
    axes[1, 0].plot(g_s["dt"], g_s["garmin_vo2"], color="#38bdf8", lw=1.6, alpha=0.85, label=f"Garmin (Peak {vo2_summary['garmin_peak']})")
    axes[1, 0].plot(p_s["dt"], p_s["pixel_vo2"], color="#34d399", lw=1.8, alpha=0.9, label=f"Pixel Watch (Peak {vo2_summary['pixel_peak']})")
    axes[1, 0].plot(b_s["dt"], b_s["blended_vo2"].rolling(14, min_periods=3).mean(), color="#fbbf24", ls="--", lw=2.0, label="Blended Consensus")
    axes[1, 0].set_title(f"VO2 Max Cross-Device Trajectory (Blended Latest: {vo2_summary['blended_latest_avg']})", fontweight="bold")
    axes[1, 0].set_ylabel("VO2 Max (mL/kg/min)")
    axes[1, 0].legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155")
    axes[1, 0].grid(alpha=0.3)

    # 4. Bland-Altman RHR (WHOOP - Pixel)
    mean_rhr = 0.5 * (s1["whoop_rhr"] + s1["pixel_rhr"])
    diff_rhr = s1["whoop_rhr"] - s1["pixel_rhr"]
    bias = diff_rhr.mean()
    sd = diff_rhr.std()
    axes[1, 1].scatter(mean_rhr, diff_rhr, color="#fb7185", alpha=0.55, s=20)
    axes[1, 1].axhline(bias, color="#fbbf24", lw=1.8, label=f"Mean Bias: {bias:+.2f} bpm")
    axes[1, 1].axhline(bias + 1.96 * sd, color="#94a3b8", ls="--", lw=1.1, label=f"±1.96 SD ({bias - 1.96*sd:+.1f} to {bias + 1.96*sd:+.1f})")
    axes[1, 1].axhline(bias - 1.96 * sd, color="#94a3b8", ls="--", lw=1.1)
    axes[1, 1].set_title("Bland-Altman Agreement: WHOOP − Pixel RHR", fontweight="bold")
    axes[1, 1].set_xlabel("Mean RHR Across Both Devices (bpm)")
    axes[1, 1].set_ylabel("WHOOP − Pixel RHR (bpm)")
    axes[1, 1].legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155")
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    out_png = os.path.join(ART_DIR, "sensor_calibration_audit.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(json.dumps({"vo2_consensus": vo2_summary, "device_agreement": comparisons}, indent=2))


if __name__ == "__main__":
    main()
