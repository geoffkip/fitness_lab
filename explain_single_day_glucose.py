#!/usr/bin/env python3
"""
Single-Day Out-of-Fold Predicted vs. Actual Glucose Deep-Dive:
  - Picks a full day with Macroscope meals + Stelo CGM (2026-01-21)
  - Trains ExtraTrees strictly on all OTHER days (no data leakage)
  - Prints exact hourly Actual, Predicted, Divergence, and Meals/Events
  - Explains what features drove the prediction & what caused each divergence
  - Saves a 2-panel visualization: glucose_day_deepdive.png
"""

import os
import sys
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from run_multimodal_glucose_dl import build_multimodal_data, DB_PATH, ART_DIR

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


def main(target_date="2026-01-21"):
    df, hdf = build_multimodal_data()

    drop_cols = {"date", "block", "n_pts", "mean_glu", "on_mean", "hour", "ts_hr", "hr_mean_glu"}
    hourly_feats = [c for c in hdf.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(hdf[c]) and hdf[c].notna().sum() >= 50]

    tr_mask = hdf["date"] != target_date
    te_mask = hdf["date"] == target_date

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(hdf.loc[tr_mask, hourly_feats].values))
    y_tr = hdf.loc[tr_mask, "hr_mean_glu"].values
    X_te = sc.transform(imp.transform(hdf.loc[te_mask, hourly_feats].values))

    model = ExtraTreesRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)

    day_df = hdf.loc[te_mask, ["hour", "hr_mean_glu", "meal_carb_45", "meal_carb_120", "meal_sugar_45", "hrs_since_meal", "is_run_hr"]].copy()
    day_df["pred"] = preds
    day_df["diff"] = day_df["hr_mean_glu"] - day_df["pred"]
    day_df["abs_diff"] = day_df["diff"].abs()

    # Load actual timestamped meals on target_date
    conn = sqlite3.connect(DB_PATH)
    meals = pd.read_sql(f"""
        SELECT logged_at, meal_name, calories, carbs_g, sugar_g, fiber_g, protein_g, fat_g
        FROM nutrition_logs
        WHERE source='macroscope' AND date='{target_date}'
        ORDER BY logged_at
    """, conn)
    conn.close()

    # Top global feature importances in this fold
    imp_df = pd.DataFrame({"feature": hourly_feats, "importance": model.feature_importances_}).sort_values("importance", ascending=False)

    # Context values for target_date
    d_row = df[df["date"] == target_date].iloc[0]

    print("=" * 88)
    print(f"OUT-OF-FOLD SINGLE-DAY GLUCOSE DEEP-DIVE: {target_date}")
    print("=" * 88)
    print("Day Context Inputs Fed Into Model:")
    for col in ["pixel_rhr", "rhr_bpm", "hrv_rmssd_ms", "skin_temp_c", "recovery_score",
                "sleep_duration_min", "deep_min", "rem_min", "sleep_efficiency_pct",
                "day_strain", "steps", "nut_calories", "nut_carbs_g", "nut_sugar_g",
                "nut_fiber_g", "j_sick", "j_stress", "j_wfh", "j_video_calls"]:
        if col in d_row.index:
            print(f"  {col:22s}: {d_row[col]}")

    print("\nTop 12 Features Driving the ExtraTrees Model:")
    print(imp_df.head(12).round(4).to_string(index=False))

    print(f"\nMeals Logged on {target_date} (Macroscope):")
    print(meals.to_string(index=False))

    print(f"\nHour-by-Hour Actual vs. Predicted ({target_date}) | MAE = {day_df['abs_diff'].mean():.2f} mg/dL:")
    print(day_df[["hour", "hr_mean_glu", "pred", "diff", "meal_carb_45", "meal_carb_120", "hrs_since_meal"]].round(1).to_string(index=False))

    # Plot 2-panel figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw={"height_ratios": [2.1, 1]}, sharex=True)

    hrs = day_df["hour"].values
    ax1.plot(hrs, day_df["hr_mean_glu"], color="#34d399", linewidth=2.6, marker="o", markersize=5.5, label="Actual Stelo CGM (mg/dL)")
    ax1.plot(hrs, day_df["pred"], color="#f472b6", linewidth=2.3, linestyle="--", marker="s", markersize=4.5, label="Out-of-Fold ExtraTrees Prediction")
    ax1.fill_between(hrs, day_df["hr_mean_glu"], day_df["pred"], color="#94a3b8", alpha=0.14, label="Divergence Gap")
    ax1.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.2, alpha=0.8, label="140 mg/dL Tight Threshold")

    # Annotate meals
    meals["ts"] = pd.to_datetime(meals["logged_at"])
    meals["hr_frac"] = meals["ts"].dt.hour + meals["ts"].dt.minute / 60.0
    for idx, mr in meals.iterrows():
        h_f = mr["hr_frac"]
        ax1.axvline(h_f, color="#38bdf8", linestyle=":", alpha=0.55, linewidth=1.1)
        y_top = day_df["hr_mean_glu"].max() + 8 - (idx % 3) * 10
        ax1.text(h_f + 0.12, y_top, f"{mr['ts'].strftime('%H:%M')}\n{int(mr['carbs_g'])}g C / {int(mr['sugar_g'])}g S",
                 fontsize=7.5, color="#38bdf8", va="top")

    ax1.set_ylabel("Glucose (mg/dL)")
    ax1.set_title(f"{target_date}: Out-of-Fold Predicted vs. Actual Hourly Glucose (MAE = {day_df['abs_diff'].mean():.1f} mg/dL)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    ax1.grid(alpha=0.3)

    # Bottom panel: Divergence bars (Actual - Predicted)
    diffs = day_df["diff"].values
    bar_cols = ["#f472b6" if d > 0 else "#38bdf8" for d in diffs]
    ax2.bar(hrs, diffs, color=bar_cols, width=0.65, alpha=0.9)
    ax2.axhline(0, color="#e2e8f0", linewidth=1)
    ax2.set_xticks(range(0, 24, 1))
    ax2.set_xlabel("Hour of Day (EST)")
    ax2.set_ylabel("Actual − Pred (mg/dL)")
    ax2.set_title("Hourly Divergence (Pink = Actual Higher Than Predicted | Blue = Actual Lower Than Predicted)", fontsize=10, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "glucose_day_deepdive.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main("2026-01-21")
