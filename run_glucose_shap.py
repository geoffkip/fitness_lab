#!/usr/bin/env python3
"""
SHAP Beeswarm, Dependence Scatter Plots, and Exact SHAP Feature Interactions
for Both:
  1. Pixel Watch-Only Hourly Glucose Model (17 features)
  2. Full All-Feature Hourly Glucose Model (90 features)
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")
np.random.seed(42)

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


def compute_top_interactions(inter_vals, feat_names, top_k=12):
    # inter_vals: (N, F, F)
    mean_abs = np.abs(inter_vals).mean(axis=0)
    np.fill_diagonal(mean_abs, 0.0)
    # Sum upper+lower triangle since symmetric
    pairs = []
    F = len(feat_names)
    for i in range(F):
        for j in range(i + 1, F):
            val = float(mean_abs[i, j] + mean_abs[j, i])
            if val > 0:
                pairs.append((feat_names[i], feat_names[j], val))
    return pd.DataFrame(pairs, columns=["feature_1", "feature_2", "mean_abs_interaction_mgdl"]).sort_values("mean_abs_interaction_mgdl", ascending=False).head(top_k)


def style_shap_axes():
    ax = plt.gca()
    ax.set_facecolor("#161922")
    ax.tick_params(colors="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_color("#334155")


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

    y = hdf["hr_mean_glu"].values
    imp = SimpleImputer(strategy="median")

    # 1. Pixel-Only Model (ExtraTrees for beeswarm/scatter + XGBoost for fast exact interactions)
    X_pix = pd.DataFrame(imp.fit_transform(hdf[pixel_feats]), columns=pixel_feats)
    et_pix = ExtraTreesRegressor(n_estimators=250, max_depth=8, random_state=42, n_jobs=-1)
    et_pix.fit(X_pix, y)
    exp_pix = shap.TreeExplainer(et_pix)
    sv_pix = exp_pix(X_pix)

    xgb_pix = xgb.XGBRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    xgb_pix.fit(X_pix, y)
    inter_pix = shap.TreeExplainer(xgb_pix).shap_interaction_values(X_pix)
    top_inter_pix = compute_top_interactions(inter_pix, pixel_feats, top_k=12)

    # 2. Full All-Feature Model (90 features)
    X_all = pd.DataFrame(imp.fit_transform(hdf[all_feats]), columns=all_feats)
    et_all = ExtraTreesRegressor(n_estimators=250, max_depth=8, random_state=42, n_jobs=-1)
    et_all.fit(X_all, y)
    exp_all = shap.TreeExplainer(et_all)
    sv_all = exp_all(X_all)

    xgb_all = xgb.XGBRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=-1)
    xgb_all.fit(X_all, y)
    inter_all = shap.TreeExplainer(xgb_all).shap_interaction_values(X_all)
    top_inter_all = compute_top_interactions(inter_all, all_feats, top_k=15)

    print("=" * 80)
    print("TOP SHAP INTERACTIONS — PIXEL WATCH ONLY (17 features)")
    print("=" * 80)
    print(top_inter_pix.round(3).to_string(index=False))

    print("\n" + "=" * 80)
    print("TOP SHAP INTERACTIONS — FULL ALL-FEATURE MODEL (90 features)")
    print("=" * 80)
    print(top_inter_all.round(3).to_string(index=False))

    # Plot 1: Pixel-Only SHAP Beeswarm
    plt.figure(figsize=(10, 6.2))
    shap.plots.beeswarm(sv_pix, max_display=15, show=False)
    style_shap_axes()
    plt.title("Pixel Watch-Only Hourly Glucose: SHAP Beeswarm (17 Features)", fontweight="bold", color="#f8fafc", pad=12)
    plt.xlabel("SHAP Value (Impact on Predicted Glucose in mg/dL)", color="#e2e8f0")
    p_pix = os.path.join(ART_DIR, "shap_glucose_pixel_beeswarm.png")
    plt.savefig(p_pix, dpi=160, bbox_inches="tight", facecolor="#0f1117")
    plt.close()

    # Plot 2: Full-Feature SHAP Beeswarm
    plt.figure(figsize=(10.5, 7.2))
    shap.plots.beeswarm(sv_all, max_display=18, show=False)
    style_shap_axes()
    plt.title("Full All-Feature Hourly Glucose: SHAP Beeswarm (Top 18 of 90 Features)", fontweight="bold", color="#f8fafc", pad=12)
    plt.xlabel("SHAP Value (Impact on Predicted Glucose in mg/dL)", color="#e2e8f0")
    p_all = os.path.join(ART_DIR, "shap_glucose_full_beeswarm.png")
    plt.savefig(p_all, dpi=160, bbox_inches="tight", facecolor="#0f1117")
    plt.close()

    # Plot 3: 6-Panel SHAP Dependence Scatter Plots (with interacting feature color!)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    scatter_specs = [
        (axes[0, 0], sv_pix, X_pix, "pixel_rhr", "cos_hr", "Pixel Model: pixel_rhr (colored by cos_hr)"),
        (axes[0, 1], sv_pix, X_pix, "cos_hr", "pixel_rhr", "Pixel Model: cos_hr [Circadian] (colored by pixel_rhr)"),
        (axes[0, 2], sv_pix, X_pix, "steps", "pixel_rhr", "Pixel Model: steps (colored by pixel_rhr)"),
        (axes[1, 0], sv_all, X_all, "hrs_since_meal", "pixel_rhr", "Full Model: hrs_since_meal (colored by pixel_rhr)"),
        (axes[1, 1], sv_all, X_all, "meal_carb_45", "hrs_since_meal", "Full Model: meal_carb_45 (colored by hrs_since_meal)"),
        (axes[1, 2], sv_all, X_all, "rhr_bpm_roll3", "hrs_since_meal", "Full Model: rhr_bpm_roll3 (colored by hrs_since_meal)"),
    ]
    for ax, sv, X_df, fx, fy, title in scatter_specs:
        idx_x = list(X_df.columns).index(fx)
        sc = ax.scatter(X_df[fx].values, sv.values[:, idx_x], c=X_df[fy].values,
                        cmap="cool", s=18, alpha=0.75, edgecolors="none")
        ax.axhline(0, color="#64748b", linestyle="--", linewidth=1)
        ax.set_xlabel(fx)
        ax.set_ylabel("SHAP Value (mg/dL)")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        cb = plt.colorbar(sc, ax=ax)
        cb.set_label(fy, fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    p_sc = os.path.join(ART_DIR, "shap_glucose_scatter_interactions.png")
    plt.savefig(p_sc, dpi=160, bbox_inches="tight")
    plt.close()

    print(f"\nSaved plots:\n  {p_pix}\n  {p_all}\n  {p_sc}")


if __name__ == "__main__":
    main()
