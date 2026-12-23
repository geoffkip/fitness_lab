#!/usr/bin/env python3
"""
Today (2026-12-14) Non-Invasive 5-Minute & Hour-by-Hour Evaluation:
  - Explains & evaluates `2s Pixel HR Only` (zero food logs, zero CGM input at test time)
  - Computes BOTH:
      1) Strict Out-of-Day Test: Train on Dec 13 (n=123) -> Predict Today Dec 14 (n=235)
      2) Blocked 5-Fold CV on Dec 13-14 (n=358)
  - Prints Hour-by-Hour table (00:00-20:00 EST) & Feature Importances
  - Saves 2-panel Actual vs. Predicted chart for Today (2026-12-14)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

from fitness_health.glucose.run_2s_hr_glucose_model import load_cached_data, extract_features_at_timestamps, eval_blocked_cv

ART_DIR = get_artifact_dir("glucose", "plot_today_2s_hr_actual_vs_pred")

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
    _, hr_df, bg_df, meals = load_cached_data()
    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y = bg_df["bg"].values
    dates = bg_df["ts"].dt.strftime("%Y-%m-%d").values

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]

    # 1. Blocked CV across Dec 13-14 (extract Dec 14 predictions)
    _, _, pred_bcv_all = eval_blocked_cv(feat_bg, y, hr_cols)
    m14 = dates == "2026-12-14"
    y14 = y[m14]
    ts14 = bg_df.loc[m14, "ts"].reset_index(drop=True)
    pred14_bcv = pred_bcv_all[m14]

    # 2. Strict Out-of-Day Test: Train ONLY on Dec 13 -> Predict Dec 14
    m13 = dates == "2026-12-13"
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X13 = sc.fit_transform(imp.fit_transform(feat_bg.loc[m13, hr_cols].values))
    X14 = sc.transform(imp.transform(feat_bg.loc[m14, hr_cols].values))
    ridge_ood = Ridge(alpha=10.0).fit(X13, y[m13])
    pred14_ood = ridge_ood.predict(X14)

    # Also fit ExtraTrees on Dec 13 -> Predict Dec 14 for comparison
    et_ood = ExtraTreesRegressor(n_estimators=200, max_depth=4, random_state=42).fit(X13, y[m13])
    pred14_et_ood = et_ood.predict(X14)

    mae_bcv14 = mean_absolute_error(y14, pred14_bcv)
    mae_ood = mean_absolute_error(y14, pred14_ood)
    mae_et_ood = mean_absolute_error(y14, pred14_et_ood)

    print("=" * 84)
    print(f"TODAY (2026-12-14, n={len(y14)}) NON-INVASIVE 2s PIXEL HR ONLY EVALUATION")
    print("=" * 84)
    print(f"5-Min Blocked CV (on Dec 14 pts)                 : MAE = {mae_bcv14:.2f} mg/dL")
    print(f"Strict Out-of-Day (Train Dec 13 -> Test Dec 14)  : Ridge MAE = {mae_ood:.2f} | ET MAE = {mae_et_ood:.2f} mg/dL")

    # Feature importance (standardized Ridge weights)
    coef_df = pd.DataFrame({"feature": hr_cols, "ridge_coef": ridge_ood.coef_}).sort_values("ridge_coef", key=abs, ascending=False)
    print("\nTop 2s-HR Feature Drivers (Standardized Ridge Weights):")
    print(coef_df.head(7).round(2).to_string(index=False))

    # Hour-by-Hour Table for Today (Dec 14)
    df14 = pd.DataFrame({
        "ts": ts14,
        "hour": ts14.dt.hour,
        "actual_bg": y14,
        "pred_bcv": pred14_bcv,
        "pred_ood": pred14_ood,
        "hr_5m": feat_bg.loc[m14, "hr_5m_mean"].values,
    })
    hr_tbl = df14.groupby("hour").agg(
        n=("actual_bg", "count"),
        hr_bpm=("hr_5m", "mean"),
        actual_bg=("actual_bg", "mean"),
        pred_bcv=("pred_bcv", "mean"),
        pred_ood=("pred_ood", "mean"),
    ).reset_index()
    hr_tbl["err_bcv"] = hr_tbl["pred_bcv"] - hr_tbl["actual_bg"]
    hr_tbl["err_ood"] = hr_tbl["pred_ood"] - hr_tbl["actual_bg"]

    print(f"\nHour-by-Hour MAE (Dec 14): Blocked CV = {np.abs(hr_tbl['err_bcv']).mean():.2f} mg/dL | Out-of-Day = {np.abs(hr_tbl['err_ood']).mean():.2f} mg/dL")
    print("\nHour-by-Hour Actual vs. Pixel 2s-HR Predicted (2026-12-14 EST):")
    print(hr_tbl.round(1).to_string(index=False))

    # Plot 2 panels: Top = 5-minute trace, Bottom = Hour-by-Hour mean comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1.3, 1.0]})

    # Top: 5-min trace
    ax1.plot(df14["ts"], df14["actual_bg"], color="#38bdf8", linewidth=2.2, label=f"Actual Stelo CGM (Mean={y14.mean():.1f})")
    ax1.plot(df14["ts"], df14["pred_bcv"], color="#34d399", linewidth=1.8, linestyle="--", label=f"2s Pixel HR Only — Blocked CV (MAE={mae_bcv14:.1f})")
    ax1.plot(df14["ts"], df14["pred_ood"], color="#fbbf24", linewidth=1.7, linestyle="-.", alpha=0.9, label=f"2s Pixel HR Only — Strict Out-of-Day from Dec 13 (MAE={mae_ood:.1f})")
    ax1.axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    ax1.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.55)

    for t_str, lbl in [
        ("2026-12-14 08:21:00", "08:21 Breakfast"),
        ("2026-12-14 12:30:00", "12:30 Lunch"),
        ("2026-12-14 17:11:00", "17:11 Walk"),
        ("2026-12-14 18:00:00", "18:00 Dinner"),
    ]:
        tx = pd.Timestamp(t_str)
        ax1.axvline(tx, color="#94a3b8", linestyle=":", alpha=0.55)
        ax1.text(tx + pd.Timedelta(minutes=6), 163, lbl, color="#cbd5e1", fontsize=8.2, va="top")

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_ylim(50, 174)
    ax1.set_ylabel("Glucose (mg/dL)")
    ax1.set_title("Today (Mon Dec 14): Actual Stelo vs. Non-Invasive 2s Pixel HR Model (5-Minute Resolution)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    # Bottom: Hour-by-Hour comparison
    hrs = hr_tbl["hour"].values
    w = 0.27
    ax2.bar(hrs - w, hr_tbl["actual_bg"], width=w, color="#38bdf8", label="Actual Stelo Hourly Mean")
    ax2.bar(hrs, hr_tbl["pred_bcv"], width=w, color="#34d399", label=f"2s HR Blocked CV (Hr MAE={np.abs(hr_tbl['err_bcv']).mean():.1f})")
    ax2.bar(hrs + w, hr_tbl["pred_ood"], width=w, color="#fbbf24", label=f"2s HR Out-of-Day (Hr MAE={np.abs(hr_tbl['err_ood']).mean():.1f})")
    ax2.axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    ax2.set_xticks(hrs)
    ax2.set_xticklabels([f"{h:02d}:00" for h in hrs], rotation=35, ha="right", fontsize=8.5)
    ax2.set_ylim(70, 160)
    ax2.set_ylabel("Hourly Mean Glucose (mg/dL)")
    ax2.set_title("Hour-by-Hour Actual vs. Pixel 2s-HR Predicted (00:00 – 20:00 EST)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "today_dec14_2s_hr_actual_vs_pred.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
