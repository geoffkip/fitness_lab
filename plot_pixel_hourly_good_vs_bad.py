#!/usr/bin/env python3
"""
Hour-by-Hour Out-of-Fold Pixel Watch Only Glucose Prediction:
  - 5-Fold Date-Grouped CV (ExtraTrees, 17 Pixel Watch + Circadian features, zero diet/journal)
  - Automatically selects a "Good Day" (lowest MAE) and "Bad Day" (highest MAE)
  - Plots Actual Stelo vs. Pixel-Only Predicted hourly curves side-by-side
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from run_multimodal_glucose_dl import build_multimodal_data, ART_DIR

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
    _, hdf = build_multimodal_data()
    drop_cols = {"date", "block", "n_pts", "mean_glu", "on_mean", "hour", "ts_hr", "hr_mean_glu"}
    all_feats = [c for c in hdf.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(hdf[c]) and hdf[c].notna().sum() >= 50]
    circadian = ["sin_hr", "cos_hr", "sin_hr2", "cos_hr2", "dow_sin", "dow_cos", "is_weekend"]
    pixel_feats = [
        c for c in all_feats
        if c in circadian
        or c in ("steps", "pixel_rhr", "pixel_hrv_ms", "pixel_resp_rate", "pix_vo2", "calories_burned", "pixel_skin_temp_c", "pixel_temp_dev_c")
        or c.startswith("gdp_")
    ]

    X = hdf[pixel_feats].values
    y = hdf["hr_mean_glu"].values
    groups = hdf["date"].values

    gkf = GroupKFold(n_splits=5)
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    preds = np.zeros_like(y, dtype=float)
    for tr, te in gkf.split(X, y, groups):
        Xtr = sc.fit_transform(imp.fit_transform(X[tr]))
        Xte = sc.transform(imp.transform(X[te]))
        m = ExtraTreesRegressor(n_estimators=250, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(Xtr, y[tr])
        preds[te] = m.predict(Xte)

    hdf["pred_pix"] = preds
    hdf["abs_err"] = (hdf["hr_mean_glu"] - hdf["pred_pix"]).abs()
    hdf["err"] = hdf["hr_mean_glu"] - hdf["pred_pix"]

    day_mae = hdf.groupby("date").agg(
        n_hrs=("hour", "count"),
        mae=("abs_err", "mean"),
        max_err=("abs_err", "max"),
        mean_glu=("hr_mean_glu", "mean"),
        pixel_rhr=("pixel_rhr", "first"),
        steps=("steps", "first"),
    ).reset_index()
    day_mae = day_mae[day_mae["n_hrs"] >= 22].sort_values("mae")

    print("Top 5 Best Days (Lowest Hourly MAE):")
    print(day_mae.head(5).round(2).to_string(index=False))
    print("\nTop 5 Worst Days (Highest Hourly MAE):")
    print(day_mae.tail(5).round(2).to_string(index=False))

    good_date = day_mae.iloc[0]["date"]
    bad_date = day_mae.iloc[-1]["date"]

    good_df = hdf[hdf["date"] == good_date].sort_values("hour")
    bad_df = hdf[hdf["date"] == bad_date].sort_values("hour")

    print(f"\n=== GOOD DAY: {good_date} (MAE = {good_df['abs_err'].mean():.2f} mg/dL) ===")
    print(good_df[["hour", "hr_mean_glu", "pred_pix", "err"]].round(1).to_string(index=False))

    print(f"\n=== BAD DAY: {bad_date} (MAE = {bad_df['abs_err'].mean():.2f} mg/dL) ===")
    print(bad_df[["hour", "hr_mean_glu", "pred_pix", "err"]].round(1).to_string(index=False))

    # Plot side-by-side
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)

    for ax, d_df, d_str, title_tag, col_err in [
        (axes[0], good_df, good_date, "Good Day (Lowest MAE)", "#34d399"),
        (axes[1], bad_df, bad_date, "Bad Day (Highest MAE)", "#f87171"),
    ]:
        hrs = d_df["hour"].values
        mae_d = d_df["abs_err"].mean()
        rhr_d = d_df["pixel_rhr"].iloc[0]
        steps_d = d_df["steps"].iloc[0]
        ax.plot(hrs, d_df["hr_mean_glu"], color="#34d399", linewidth=2.5, marker="o", markersize=5, label="Actual Stelo CGM")
        ax.plot(hrs, d_df["pred_pix"], color="#f472b6", linewidth=2.2, linestyle="--", marker="s", markersize=4.5, label="Pixel-Only OOF Pred")
        ax.fill_between(hrs, d_df["hr_mean_glu"], d_df["pred_pix"], color=col_err, alpha=0.16)
        ax.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.1, alpha=0.8, label="140 mg/dL Threshold")
        ax.set_xticks(range(0, 24, 2))
        ax.set_xlabel("Hour of Day (EST)")
        ax.set_title(f"{title_tag}: {d_str}\n(MAE = {mae_d:.1f} mg/dL | Pixel RHR={rhr_d:.0f} bpm, Steps={steps_d:.0f})", fontweight="bold")
        ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel("Hourly Glucose (mg/dL)")
    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "pixel_hourly_good_vs_bad.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
