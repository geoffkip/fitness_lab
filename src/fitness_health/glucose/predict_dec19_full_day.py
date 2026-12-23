#!/usr/bin/env python3
"""
Full-Day (Saturday, Dec 19, 2026) Glucose Estimation — All Meals + 2s Pixel HR + Daily Baseline
Uses the winning retrained model (`2s HR + Nut + Baseline ExtraTrees`, LODO MAE=11.81 mg/dL).
Also checks sensitivity if the 18:19 Roasted Red Potatoes / Chicken Breast were a duplicate log.
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from fitness_health.glucose.train_latest_glucose_models import load_paired_dec13_16, add_daily_baseline
from fitness_health.glucose.run_2s_hr_glucose_model import extract_features_at_timestamps

ART_DIR = get_artifact_dir("glucose", "predict_dec19_full_day")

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
    hr_df, bg_df, meals, daily_meta = load_paired_dec13_16()
    feat_tr = add_daily_baseline(
        extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0),
        daily_meta,
    )
    y_tr = bg_df["bg"].values

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]
    nut_cols = ["meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal"]
    base_cols = ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "pixel_rhr", "pixel_hrv_ms"]
    cols = hr_cols + nut_cols + base_cols

    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(feat_tr[cols].values))
    model = ExtraTreesRegressor(n_estimators=300, max_depth=6, random_state=42, n_jobs=2)
    model.fit(X_tr, y_tr)

    # Full-day 5-min grid for Sat Dec 19 (00:00 - 23:20 EST)
    grid_ts = pd.date_range("2026-12-19 00:00:00", "2026-12-19 23:20:00", freq="5min")
    fg_all = add_daily_baseline(extract_features_at_timestamps(grid_ts, hr_df, meals, rhr_base=44.0), daily_meta)
    valid = fg_all["hr_5m_mean"].notna()
    pred_all = model.predict(sc.transform(imp.transform(fg_all.loc[valid, cols].values)))

    # Also compute deduplicated-dinner sensitivity (drop 18:19 entries)
    meals_dedup = meals[~(meals["ts"].dt.strftime("%Y-%m-%d %H:%M") == "2026-12-19 18:19")].copy()
    fg_dedup = add_daily_baseline(extract_features_at_timestamps(grid_ts, hr_df, meals_dedup, rhr_base=44.0), daily_meta)
    pred_dedup = model.predict(sc.transform(imp.transform(fg_dedup.loc[valid, cols].values)))

    df19 = pd.DataFrame({
        "ts": fg_all.loc[valid, "ts"].values,
        "hour": fg_all.loc[valid, "ts"].dt.hour.values,
        "hr_bpm": fg_all.loc[valid, "hr_5m_mean"].values,
        "est_bg": pred_all,
        "est_dedup": pred_dedup,
    })

    h19 = df19.groupby("hour").agg(
        n=("est_bg", "count"),
        hr_bpm=("hr_bpm", "mean"),
        est_bg=("est_bg", "mean"),
        min_bg=("est_bg", "min"),
        max_bg=("est_bg", "max"),
        est_dedup=("est_dedup", "mean"),
    ).round(1)

    tir_est = 100.0 * ((df19["est_bg"] >= 70) & (df19["est_bg"] <= 140)).mean()
    print("=" * 84)
    print(f"FULL-DAY ESTIMATE: SATURDAY, DEC 19, 2026 (00:00–23:20 EST | n={len(df19)} 5-min pts)")
    print("=" * 84)
    print(f"Full Logged Meals (19 items, 231g C): Mean={df19['est_bg'].mean():.1f} mg/dL | "
          f"Overnight(00-06h)={df19[df19['hour']<6]['est_bg'].mean():.1f} | "
          f"Awake(07-22h)={df19[df19['hour'].between(7,22)]['est_bg'].mean():.1f} | "
          f"Peak={df19['est_bg'].max():.1f} | Min={df19['est_bg'].min():.1f} | Est TIR(70-140)={tir_est:.1f}%")
    print(f"If 18:19 Dinner Was Dup (190g C)    : Mean={df19['est_dedup'].mean():.1f} mg/dL | Peak={df19['est_dedup'].max():.1f}")
    print("\nHour-by-Hour Table (EST):")
    print(h19.to_string())

    # Plot 2 panels: 5-min full-day curve + hourly bars
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1.3, 1.0]})

    ax1.plot(df19["ts"], df19["est_bg"], color="#34d399", linewidth=2.2, label=f"Est. Glucose — All Logged Meals (Mean={df19['est_bg'].mean():.1f} mg/dL)")
    ax1.fill_between(df19["ts"], df19["est_bg"] - 11.8, df19["est_bg"] + 11.8, color="#34d399", alpha=0.14, label="±11.8 mg/dL LODO Uncertainty Band")
    ax1.axhline(140, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.7)
    ax1.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.55)

    for t_str, lbl, y_pos in [
        ("2026-12-19 08:00:00", "08:00 Breakfast\n(62g C)", 150),
        ("2026-12-19 13:13:00", "13:13 Run\n(5.27 mi)", 150),
        ("2026-12-19 16:46:00", "16:46 Fruit+PB\n(32g C)", 150),
        ("2026-12-19 18:12:00", "18:12 Dinner\n+Brownie", 150),
        ("2026-12-19 21:46:00", "21:46 Shake\n(20g C)", 150),
    ]:
        tx = pd.Timestamp(t_str)
        ax1.axvline(tx, color="#fbbf24" if "Run" in lbl else "#94a3b8", linestyle=":", alpha=0.65)
        ax1.text(tx + pd.Timedelta(minutes=6), y_pos, lbl, color="#cbd5e1", fontsize=7.8, va="top")

    ax1.set_ylim(75, 155)
    ax1.set_ylabel("Estimated Glucose (mg/dL)")
    ax1.set_title("Saturday, Dec 19, 2026 — Full-Day Estimated Glucose (2s Pixel HR + All Meals + Baseline)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    hrs = h19.index.values
    cols_bar = ["#38bdf8" if h < 6 else ("#fbbf24" if h == 13 else "#34d399") for h in hrs]
    ax2.bar(hrs, h19["est_bg"], color=cols_bar, width=0.68)
    for h, v in zip(hrs, h19["est_bg"]):
        ax2.text(h, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, color="#e2e8f0")
    ax2.axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    ax2.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.55)
    ax2.set_xticks(hrs)
    ax2.set_xticklabels([f"{h:02d}:00" for h in hrs], rotation=35, ha="right", fontsize=8.3)
    ax2.set_ylim(70, 145)
    ax2.set_ylabel("Hourly Mean Est. Glucose (mg/dL)")
    ax2.set_title("Hour-by-Hour Estimated Glucose Breakdown (Blue = Overnight, Amber = Run Hour)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "dec19_full_day_glucose_est.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
