#!/usr/bin/env python3
"""
Day-by-Day Out-of-Fold (LOOCV) Pixel Watch Only Glucose Prediction vs. Actual Stelo CGM
(Zero nutrition, zero journal, zero prior glucose — purely Pixel Watch / Google Health metrics).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import LeaveOneOut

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
    df, _ = build_multimodal_data()

    pixel_daily_feats = [
        c for c in [
            "steps", "pixel_rhr", "pixel_hrv_ms", "pixel_resp_rate",
            "pix_vo2", "calories_burned", "pixel_skin_temp_c", "pixel_temp_dev_c",
            "gdp_active_zone_minutes", "gdp_body_fat", "gdp_oxygen_saturation", "gdp_weight",
            "dow_sin", "dow_cos", "is_weekend"
        ]
        if c in df.columns and df[c].notna().sum() >= 5
    ]

    X = df[pixel_daily_feats].values
    y = df["mean_glu"].values
    loo = LeaveOneOut()
    imp = SimpleImputer(strategy="median")

    preds = np.zeros_like(y, dtype=float)
    for tr, te in loo.split(X):
        Xtr = imp.fit_transform(X[tr])
        Xte = imp.transform(X[te])
        m = RandomForestRegressor(n_estimators=250, max_depth=4, random_state=42)
        m.fit(Xtr, y[tr])
        preds[te] = m.predict(Xte)

    out = df[["date", "block", "mean_glu", "pixel_rhr", "steps", "pixel_hrv_ms", "pixel_temp_dev_c"]].copy()
    out["pred_glu"] = preds
    out["err"] = out["mean_glu"] - out["pred_glu"]
    out["abs_err"] = out["err"].abs()

    r2 = r2_score(y, preds)
    mae = mean_absolute_error(y, preds)
    rmse = root_mean_squared_error(y, preds)
    r_c = np.corrcoef(y, preds)[0, 1]

    # Within-era correlation
    y_dm = out["mean_glu"] - out.groupby("block")["mean_glu"].transform("mean")
    p_dm = out["pred_glu"] - out.groupby("block")["pred_glu"].transform("mean")
    r_w = np.corrcoef(y_dm, p_dm)[0, 1]

    print("=" * 88)
    print(f"PIXEL WATCH ONLY (LOOCV, {len(pixel_daily_feats)} features, n={len(out)} days)")
    print(f"R² = {r2:+.3f} | r = {r_c:+.3f} | Within-Era r = {r_w:+.3f} | MAE = {mae:.2f} mg/dL | RMSE = {rmse:.2f} mg/dL")
    print("=" * 88)
    print(out[["date", "mean_glu", "pred_glu", "err", "pixel_rhr", "steps"]].round(1).to_string(index=False))

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.0), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)

    x = np.arange(len(out))
    ax1.plot(x, out["mean_glu"], color="#34d399", linewidth=2.3, marker="o", markersize=5, label="Actual Stelo Daily Mean (mg/dL)")
    ax1.plot(x, out["pred_glu"], color="#f472b6", linewidth=2.1, linestyle="--", marker="s", markersize=4.5, label="Pixel-Only Out-of-Fold Prediction (mg/dL)")
    ax1.fill_between(x, out["mean_glu"], out["pred_glu"], color="#94a3b8", alpha=0.14)

    # Vertical dividers between wear blocks
    block_changes = np.where(out["block"].diff().fillna(0) != 0)[0]
    for bc in block_changes:
        ax1.axvline(bc - 0.5, color="#fbbf24", linestyle=":", linewidth=1.4, alpha=0.8)
        ax2.axvline(bc - 0.5, color="#fbbf24", linestyle=":", linewidth=1.4, alpha=0.8)

    ax1.text(7, 138, "May 21 – Jun 5, 2025\n(Healthy Block 1)", ha="center", color="#94a3b8", fontsize=9)
    ax1.text(22, 138, "Jun 15 – 30, 2025\n(Healthy Block 2)", ha="center", color="#94a3b8", fontsize=9)
    ax1.text(37, 102, "Jan 11 – 25, 2026\n(Post-Trip / Illness Block 3)", ha="center", color="#94a3b8", fontsize=9)

    ax1.set_ylabel("Daily Mean Glucose (mg/dL)")
    ax1.set_title(f"Day-by-Day Actual Stelo vs. Pixel-Only Prediction (LOOCV R² = {r2:.3f}, MAE = {mae:.2f} mg/dL)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax1.grid(alpha=0.3)

    cols = ["#f472b6" if e > 0 else "#38bdf8" for e in out["err"]]
    ax2.bar(x, out["err"], color=cols, width=0.68, alpha=0.9)
    ax2.axhline(0, color="#e2e8f0", linewidth=1)
    ax2.set_xticks(x)
    ax2.set_xticklabels([d[5:] for d in out["date"]], rotation=55, ha="right", fontsize=8)
    ax2.set_ylabel("Actual − Pred (mg/dL)")
    ax2.set_xlabel("Date (MM-DD)")
    ax2.set_title("Daily Prediction Error (Pink = Actual Higher | Blue = Actual Lower)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "pixel_only_daily_glucose.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
