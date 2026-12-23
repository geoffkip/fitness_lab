#!/usr/bin/env python3
"""
Compare Today's (2026-12-13) Pixel Watch + Nutrition Hourly Glucose Predictions
against the Observed Stelo Screenshot (13:00 - 15:50 EST).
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
from sklearn.preprocessing import StandardScaler

from fitness_health.glucose.run_multimodal_glucose_dl import build_multimodal_data, ART_DIR
from fitness_health.glucose.predict_today_glucose import build_today_features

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
    df_hist, hdf_hist = build_multimodal_data()
    drop_cols = {"date", "block", "n_pts", "mean_glu", "on_mean", "hour", "ts_hr", "hr_mean_glu"}
    all_h = [c for c in hdf_hist.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(hdf_hist[c]) and hdf_hist[c].notna().sum() >= 50]

    circ_h = ["sin_hr", "cos_hr", "sin_hr2", "cos_hr2", "dow_sin", "dow_cos", "is_weekend"]
    nut_h = [c for c in all_h if c.startswith(("nut_", "meal_", "hrs_since_meal"))]
    pix_cols = {"steps", "pixel_rhr", "pixel_hrv_ms", "pixel_resp_rate", "pix_vo2", "calories_burned", "pixel_skin_temp_c", "pixel_temp_dev_c"}
    pix_h = [c for c in all_h if c in pix_cols or c.startswith("gdp_")]
    feats_h = pix_h + nut_h + circ_h

    imp_h, sc_h = SimpleImputer(strategy="median"), StandardScaler()
    X_tr_h = sc_h.fit_transform(imp_h.fit_transform(hdf_hist[feats_h].values))
    m_h = ExtraTreesRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=2)
    m_h.fit(X_tr_h, hdf_hist["hr_mean_glu"].values)

    today_raw, _ = build_today_features("2026-12-13", rhr_override=None)
    today_healthy, _ = build_today_features("2026-12-13", rhr_override=38.0)
    for c in feats_h:
        if c not in today_raw.columns:
            today_raw[c] = np.nan
            today_healthy[c] = np.nan

    pred_direct = m_h.predict(sc_h.transform(imp_h.transform(today_raw[feats_h].values)))
    pred_healthy = m_h.predict(sc_h.transform(imp_h.transform(today_healthy[feats_h].values)))

    # Observed Stelo hourly averages read from Screenshot_20261213-155002.png:
    # 13:00-13:59: starts ~140, dips ~135, peaks 162, ends ~145 -> ~148 mg/dL
    # 14:00-14:59: drops ~140 -> 112 -> 122 -> 115 -> ~123 mg/dL
    # 15:00-15:50: ~115 -> 100 -> 112 -> 105 steady -> ~108 mg/dL
    obs_hrs = np.array([13, 14, 15])
    obs_vals = np.array([148.0, 123.0, 108.0])

    print("=" * 82)
    print("2026-12-13 PIXEL + NUTRITION PREDICTION vs. STELO SCREENSHOT (13:00-15:50 EST)")
    print("=" * 82)
    for h, ov in zip(obs_hrs, obs_vals):
        pd_v = pred_direct[h]
        ph_v = pred_healthy[h]
        print(f"Hour {h:02d}:00 | Stelo (from graph) ≈ {ov:5.1f} | Direct Pred (RHR=45) = {pd_v:5.1f} (err {ov-pd_v:+5.1f}) | Healthy-Ref = {ph_v:5.1f} (err {ov-ph_v:+5.1f})")

    mae_dir = np.mean(np.abs(obs_vals - pred_direct[obs_hrs]))
    mae_hlth = np.mean(np.abs(obs_vals - pred_healthy[obs_hrs]))
    print(f"\n3-Hour Window MAE: Direct (RHR=45) = {mae_dir:.1f} mg/dL | Healthy-Ref = {mae_hlth:.1f} mg/dL")

    # Plot comparison
    fig, ax = plt.subplots(figsize=(13, 6.0))
    hrs = np.arange(24)
    ax.plot(hrs, pred_direct, color="#f472b6", linewidth=2.2, linestyle="--", marker="s", markersize=4,
            label=f"Direct Pixel + Nutrition Pred (pixel_rhr=45 | 3h MAE={mae_dir:.1f})")
    ax.plot(hrs, pred_healthy, color="#34d399", linewidth=2.3, linestyle="--", marker="^", markersize=4.5,
            label=f"Healthy-Baseline Pixel + Nutrition (3h MAE={mae_hlth:.1f})")
    ax.plot(obs_hrs, obs_vals, color="#38bdf8", linewidth=3.2, marker="o", markersize=8.5,
            label="Actual Stelo Screenshot (13:00–15:50 EST)", zorder=5)
    # Also mark exact 162 peak & 105 steady readout
    ax.scatter([13.72, 15.8], [162, 105], color="#fbbf24", s=90, zorder=6, edgecolors="#0f1117", linewidths=1.2,
               label="Exact Stelo Markers (162 Peak @ 13:43, 105 Steady @ 15:48)")

    ax.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.1, alpha=0.7)
    ax.axvline(8.0, color="#64748b", linestyle=":", alpha=0.6)
    ax.text(8.15, 158, "08:00 Breakfast\n(76g C / 33g S)", fontsize=8, color="#94a3b8")
    ax.axvline(13.1, color="#64748b", linestyle=":", alpha=0.6)
    ax.text(13.15, 165, "13:06 Lunch\n(75g C / 11g S)", fontsize=8, color="#38bdf8")

    ax.set_xticks(range(0, 24, 1))
    ax.set_ylim(85, 172)
    ax.set_xlabel("Hour of Day (EST, 2026-12-13)")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title("Today (2026-12-13): Pixel + Nutrition Prediction vs. Live Stelo Screenshot", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "today_pred_vs_stelo_screenshot.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
