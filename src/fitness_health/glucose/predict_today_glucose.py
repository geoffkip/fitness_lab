#!/usr/bin/env python3
"""
Predict Today's (2026-12-13) Hour-by-Hour & Overall Glucose
Using Pixel Watch + Today's Google Health Nutrition Logs (ExtraTrees).
Shows both the direct model prediction (at current pixel_rhr=45.0)
and a Healthy-Baseline-Normalized reference (assuming non-illness baseline).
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

from fitness_health.glucose.run_multimodal_glucose_dl import build_multimodal_data, DB_PATH, ART_DIR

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


def build_today_features(target_date="2026-12-13", rhr_override=None):
    conn = sqlite3.connect(DB_PATH)
    dg = pd.read_sql(f"SELECT * FROM daily_google WHERE date='{target_date}'", conn).iloc[0]
    gdp = pd.read_sql(f"""
        SELECT data_type, AVG(value_num) AS val
        FROM google_data_points
        WHERE date='{target_date}' AND data_type IN ('weight','body-fat','active-zone-minutes','oxygen-saturation')
        GROUP BY data_type
    """, conn)
    meals = pd.read_sql(f"""
        SELECT logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs
        WHERE date='{target_date}'
        ORDER BY logged_at
    """, conn)
    conn.close()

    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meals_v = meals.dropna(subset=["ts"]).copy()

    gdp_map = {f"gdp_{r['data_type'].replace('-', '_')}": r["val"] for _, r in gdp.iterrows()}

    # Daily nutrition totals
    nut_daily = {
        "nut_calories": float(meals["calories"].sum()),
        "nut_carbs_g": float(meals["carbs_g"].sum()),
        "nut_sugar_g": float(meals["sugar_g"].sum()),
        "nut_fiber_g": float(meals["fiber_g"].sum()),
        "nut_protein_g": float(meals["protein_g"].sum()),
        "nut_fat_g": float(meals["fat_g"].sum()),
        "nut_sodium_mg": float(meals["sodium_mg"].sum()),
        "nut_late_meals": float(meals["is_after_8pm"].fillna(0).sum()),
    }

    dt_d = pd.to_datetime(target_date)
    dow_sin = np.sin(2 * np.pi * dt_d.dayofweek / 7.0)
    dow_cos = np.cos(2 * np.pi * dt_d.dayofweek / 7.0)
    is_wknd = float(dt_d.dayofweek >= 5)

    rows = []
    for hr in range(24):
        t_hr = dt_d + pd.Timedelta(hours=hr, minutes=30)
        m_win = meals_v[(meals_v["ts"] <= t_hr) & (meals_v["ts"] >= t_hr - pd.Timedelta(hours=8))]
        if len(m_win) > 0:
            dt_m = (t_hr - m_win["ts"]).dt.total_seconds().values / 60.0
            mc45 = float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 45.0)))
            mc120 = float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 120.0)))
            ms45 = float(np.sum(m_win["sugar_g"].values * np.exp(-dt_m / 45.0)))
            mp180 = float(np.sum(m_win["protein_g"].values * np.exp(-dt_m / 180.0)))
            hsm = float(np.min(dt_m) / 60.0)
        else:
            mc45 = mc120 = ms45 = mp180 = 0.0
            hsm = 8.0

        row = {
            "hour": hr,
            "steps": dg["steps"],
            "pixel_rhr": rhr_override if rhr_override is not None else dg["pixel_rhr"],
            "pixel_hrv_ms": dg["pixel_hrv_ms"],
            "pixel_resp_rate": dg["pixel_resp_rate"],
            "pix_vo2": dg["vo2_max"],
            "calories_burned": dg["calories_burned"],
            "pixel_skin_temp_c": dg["pixel_skin_temp_c"],
            "pixel_temp_dev_c": dg["pixel_temp_dev_c"],
            "meal_carb_45": mc45,
            "meal_carb_120": mc120,
            "meal_sugar_45": ms45,
            "meal_prot_180": mp180,
            "hrs_since_meal": hsm,
            "sin_hr": np.sin(2 * np.pi * hr / 24.0),
            "cos_hr": np.cos(2 * np.pi * hr / 24.0),
            "sin_hr2": np.sin(4 * np.pi * hr / 24.0),
            "cos_hr2": np.cos(4 * np.pi * hr / 24.0),
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "is_weekend": is_wknd,
        }
        row.update(gdp_map)
        row.update(nut_daily)
        rows.append(row)

    return pd.DataFrame(rows), meals


def main():
    df_hist, hdf_hist = build_multimodal_data()
    drop_cols = {"date", "block", "n_pts", "mean_glu", "on_mean", "hour", "ts_hr", "hr_mean_glu"}
    all_h = [c for c in hdf_hist.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(hdf_hist[c]) and hdf_hist[c].notna().sum() >= 50]
    all_d = [c for c in df_hist.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df_hist[c]) and df_hist[c].notna().sum() >= 5]

    circ_h = ["sin_hr", "cos_hr", "sin_hr2", "cos_hr2", "dow_sin", "dow_cos", "is_weekend"]
    circ_d = ["dow_sin", "dow_cos", "is_weekend"]
    nut_h = [c for c in all_h if c.startswith(("nut_", "meal_", "hrs_since_meal"))]
    nut_d = [c for c in all_d if c.startswith("nut_")]
    pix_cols = {"steps", "pixel_rhr", "pixel_hrv_ms", "pixel_resp_rate", "pix_vo2", "calories_burned", "pixel_skin_temp_c", "pixel_temp_dev_c"}
    pix_h = [c for c in all_h if c in pix_cols or c.startswith("gdp_")]
    pix_d = [c for c in all_d if c in pix_cols or c.startswith("gdp_")]

    feats_h = pix_h + nut_h + circ_h
    feats_d = pix_d + nut_d + circ_d

    # Train Hourly ExtraTrees
    imp_h, sc_h = SimpleImputer(strategy="median"), StandardScaler()
    X_tr_h = sc_h.fit_transform(imp_h.fit_transform(hdf_hist[feats_h].values))
    m_h = ExtraTreesRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=2)
    m_h.fit(X_tr_h, hdf_hist["hr_mean_glu"].values)

    # Train Daily & Overnight ExtraTrees
    imp_d, sc_d = SimpleImputer(strategy="median"), StandardScaler()
    X_tr_d = sc_d.fit_transform(imp_d.fit_transform(df_hist[feats_d].values))
    _valid_day = df_hist["mean_glu"].notna().values
    _valid_on = df_hist["on_mean"].notna().values
    m_day = ExtraTreesRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=2).fit(X_tr_d[_valid_day], df_hist["mean_glu"].values[_valid_day])
    m_on = ExtraTreesRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=2).fit(X_tr_d[_valid_on], df_hist["on_mean"].values[_valid_on])

    # Build Today (2026-12-13) direct + healthy-RHR sensitivity
    today_h_raw, meals = build_today_features("2026-12-13", rhr_override=None)
    today_h_healthy, _ = build_today_features("2026-12-13", rhr_override=38.0)

    for c in feats_h:
        if c not in today_h_raw.columns:
            today_h_raw[c] = np.nan
            today_h_healthy[c] = np.nan

    pred_h_direct = m_h.predict(sc_h.transform(imp_h.transform(today_h_raw[feats_h].values)))
    pred_h_healthy = m_h.predict(sc_h.transform(imp_h.transform(today_h_healthy[feats_h].values)))

    # Daily predictions
    row_d_direct = today_h_raw.iloc[[0]].copy()
    row_d_healthy = today_h_healthy.iloc[[0]].copy()
    for c in feats_d:
        if c not in row_d_direct.columns:
            row_d_direct[c] = np.nan
            row_d_healthy[c] = np.nan

    pred_day_direct = m_day.predict(sc_d.transform(imp_d.transform(row_d_direct[feats_d].values)))[0]
    pred_on_direct = m_on.predict(sc_d.transform(imp_d.transform(row_d_direct[feats_d].values)))[0]
    pred_day_healthy = m_day.predict(sc_d.transform(imp_d.transform(row_d_healthy[feats_d].values)))[0]
    pred_on_healthy = m_on.predict(sc_d.transform(imp_d.transform(row_d_healthy[feats_d].values)))[0]

    out = pd.DataFrame({
        "hour": today_h_raw["hour"],
        "pred_direct_rhr45": pred_h_direct,
        "pred_healthy_ref": pred_h_healthy,
        "meal_carb_45": today_h_raw["meal_carb_45"],
        "hrs_since_meal": today_h_raw["hrs_since_meal"],
    })

    print("=" * 84)
    print("TODAY (2026-12-13) GLUCOSE PREDICTION — PIXEL WATCH + NUTRITION")
    print("=" * 84)
    print(f"Direct Model (actual pixel_rhr=45.0 bpm): Daily Mean = {pred_day_direct:.1f} mg/dL | Overnight Fasting = {pred_on_direct:.1f} mg/dL")
    print(f"Healthy-Baseline Ref (if RHR=38.0 bpm) : Daily Mean = {pred_day_healthy:.1f} mg/dL | Overnight Fasting = {pred_on_healthy:.1f} mg/dL")
    print(f"Hourly Mean: Direct = {pred_h_direct.mean():.1f} mg/dL (peak {pred_h_direct.max():.1f}) | Healthy-Ref = {pred_h_healthy.mean():.1f} mg/dL (peak {pred_h_healthy.max():.1f})")
    print("\nHour-by-Hour Forecast (EST):")
    print(out.round(1).to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(13, 5.8))
    hrs = out["hour"].values
    ax.plot(hrs, out["pred_direct_rhr45"], color="#f472b6", linewidth=2.5, marker="o", markersize=5,
            label=f"Direct Pixel + Nutrition Pred (pixel_rhr=45 bpm | Mean={pred_h_direct.mean():.1f})")
    ax.plot(hrs, out["pred_healthy_ref"], color="#34d399", linewidth=2.3, linestyle="--", marker="s", markersize=4.5,
            label=f"Healthy-Baseline Reference (if non-illness baseline | Mean={pred_h_healthy.mean():.1f})")
    ax.fill_between(hrs, out["pred_healthy_ref"], out["pred_direct_rhr45"], color="#94a3b8", alpha=0.14, label="RHR Regime Uncertainty Band")
    ax.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.2, label="140 mg/dL Tight Threshold")
    ax.axvline(8.0, color="#38bdf8", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.text(8.15, max(pred_h_direct) + 3, "08:00 Breakfast\n(76g C / 33g S)", color="#38bdf8", fontsize=8.5, va="top")
    ax.axvline(10.33, color="#a78bfa", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.text(10.45, max(pred_h_direct) - 6, "10:20 Run\n(5.2 mi)", color="#a78bfa", fontsize=8.5, va="top")
    ax.axvline(13.1, color="#38bdf8", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.text(13.25, max(pred_h_direct) + 3, "13:06 Lunch\n(75g C / 11g S)", color="#38bdf8", fontsize=8.5, va="top")

    ax.set_xticks(range(0, 24, 1))
    ax.set_ylim(80, max(pred_h_direct) + 10)
    ax.set_xlabel("Hour of Day (EST, 2026-12-13)")
    ax.set_ylabel("Predicted Glucose (mg/dL)")
    ax.set_title("Today (2026-12-13): Predicted Hour-by-Hour Glucose (Pixel Watch + Nutrition)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "today_2026_12_13_glucose_pred.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
