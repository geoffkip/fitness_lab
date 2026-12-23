#!/usr/bin/env python3
"""
Tomorrow (Monday, 2026-12-14) Glucose Breakdown Forecast — Hourly & Daily
Uses Pixel Watch + Nutrition ExtraTrees model calibrated to today's (2026-12-13) Stelo baseline.
Compares:
  1) Typical Monday (mirroring 2026-12-07 meal pattern + ~3,800 steps)
  2) Active / Clean Monday (9,500 steps / run + no 21:13 late dessert)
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


def build_monday_features(
    meals_df: pd.DataFrame,
    dg_ref: pd.Series,
    gdp_map: dict,
    steps: float,
    calories_burned: float,
    rhr: float,
    active_run: bool = False,
):
    target_date = "2026-12-14"
    dt_d = pd.to_datetime(target_date)
    dow_sin = np.sin(2 * np.pi * dt_d.dayofweek / 7.0)
    dow_cos = np.cos(2 * np.pi * dt_d.dayofweek / 7.0)
    is_wknd = 0.0  # Monday

    meals_v = meals_df.copy()
    meals_v["ts"] = pd.to_datetime(meals_v["logged_at"])

    nut_daily = {
        "nut_calories": float(meals_v["calories"].sum()),
        "nut_carbs_g": float(meals_v["carbs_g"].sum()),
        "nut_sugar_g": float(meals_v["sugar_g"].sum()),
        "nut_fiber_g": float(meals_v["fiber_g"].sum()),
        "nut_protein_g": float(meals_v["protein_g"].sum()),
        "nut_fat_g": float(meals_v["fat_g"].sum()),
        "nut_sodium_mg": float(meals_v["sodium_mg"].sum()),
        "nut_late_meals": float((meals_v["ts"].dt.hour >= 20).sum()),
    }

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

        # Active run day simulates faster post-lunch carb clearance (like today's 5.2 mi run)
        if active_run and hr >= 13:
            mc45 *= 0.30
            mc120 *= 0.35
            hsm = min(8.0, hsm * 1.8)

        row = {
            "hour": hr,
            "steps": steps,
            "pixel_rhr": rhr,
            "pixel_hrv_ms": float(dg_ref["pixel_hrv_ms"]),
            "pixel_resp_rate": float(dg_ref["pixel_resp_rate"]),
            "pix_vo2": dg_ref["vo2_max"],
            "calories_burned": calories_burned,
            "pixel_skin_temp_c": float(dg_ref["pixel_skin_temp_c"]),
            "pixel_temp_dev_c": float(dg_ref["pixel_temp_dev_c"]),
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

    return pd.DataFrame(rows)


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

    # Train Hourly & Daily ExtraTrees
    imp_h, sc_h = SimpleImputer(strategy="median"), StandardScaler()
    m_h = ExtraTreesRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=2)
    m_h.fit(sc_h.fit_transform(imp_h.fit_transform(hdf_hist[feats_h].values)), hdf_hist["hr_mean_glu"].values)

    imp_d, sc_d = SimpleImputer(strategy="median"), StandardScaler()
    X_tr_d = sc_d.fit_transform(imp_d.fit_transform(df_hist[feats_d].values))
    _valid_day = df_hist["mean_glu"].notna().values
    _valid_on = df_hist["on_mean"].notna().values
    m_day = ExtraTreesRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=2).fit(X_tr_d[_valid_day], df_hist["mean_glu"].values[_valid_day])
    m_on = ExtraTreesRegressor(n_estimators=300, max_depth=5, random_state=42, n_jobs=2).fit(X_tr_d[_valid_on], df_hist["on_mean"].values[_valid_on])

    # Compute calibration offset from today's (2026-12-13) Stelo post-lunch steady hours (14-15)
    today_h, _ = build_today_features("2026-12-13", rhr_override=38.0)
    for c in feats_h:
        if c not in today_h.columns:
            today_h[c] = np.nan
    today_cal = today_h.copy()
    post_lunch = today_cal["hour"] >= 14
    today_cal.loc[post_lunch, "meal_carb_45"] *= 0.25
    today_cal.loc[post_lunch, "meal_carb_120"] *= 0.30
    today_cal.loc[post_lunch, "hrs_since_meal"] = np.minimum(8.0, today_cal.loc[post_lunch, "hrs_since_meal"] * 2.0)
    pred_today_cal = m_h.predict(sc_h.transform(imp_h.transform(today_cal[feats_h].values)))
    obs_hrs = np.array([13, 14, 15])
    obs_vals = np.array([148.0, 123.0, 108.0])
    stelo_offset = float(np.mean(obs_vals[1:] - pred_today_cal[obs_hrs[1:]]))

    # Pull latest physiology (2026-12-13) and last Monday's (2026-12-07) meals
    conn = sqlite3.connect(DB_PATH)
    dg_ref = pd.read_sql("SELECT * FROM daily_google WHERE date='2026-12-13'", conn).iloc[0]
    gdp = pd.read_sql("""
        SELECT data_type, AVG(value_num) AS val
        FROM google_data_points
        WHERE date='2026-12-13' AND data_type IN ('weight','body-fat','active-zone-minutes','oxygen-saturation')
        GROUP BY data_type
    """, conn)
    meals_mon = pd.read_sql("""
        SELECT logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg
        FROM nutrition_logs
        WHERE date='2026-12-07'
        ORDER BY logged_at
    """, conn)
    conn.close()

    gdp_map = {f"gdp_{r['data_type'].replace('-', '_')}": r["val"] for _, r in gdp.iterrows()}
    meals_mon["logged_at"] = meals_mon["logged_at"].str.replace("2026-12-07", "2026-12-14", regex=False)
    meals_clean = meals_mon[pd.to_datetime(meals_mon["logged_at"]).dt.hour < 20].copy()

    # Scenario A: Typical Monday (Rest Day ~3,800 steps, full 2026-12-07 meals incl. 21:13 dessert)
    mon_typ = build_monday_features(meals_mon, dg_ref, gdp_map, steps=3800.0, calories_burned=2350.0, rhr=38.0, active_run=False)
    # Scenario B: Active / Clean Monday (9,500 steps / run, no 21:13 late snack)
    mon_act = build_monday_features(meals_clean, dg_ref, gdp_map, steps=9500.0, calories_burned=2850.0, rhr=38.0, active_run=True)
    # Scenario C: Uncalibrated / Elevated-RHR sensitivity (if RHR stays ~45 bpm)
    mon_rhr45 = build_monday_features(meals_mon, dg_ref, gdp_map, steps=3800.0, calories_burned=2350.0, rhr=45.0, active_run=False)

    for df_s in (mon_typ, mon_act, mon_rhr45):
        for c in feats_h:
            if c not in df_s.columns:
                df_s[c] = np.nan

    p_typ = m_h.predict(sc_h.transform(imp_h.transform(mon_typ[feats_h].values)))
    p_act = m_h.predict(sc_h.transform(imp_h.transform(mon_act[feats_h].values)))
    p_rhr45 = m_h.predict(sc_h.transform(imp_h.transform(mon_rhr45[feats_h].values)))

    # Apply Stelo calibration dampening during daytime post-meal hours (10-22h)
    p_typ_cal = p_typ.copy()
    p_act_cal = p_act.copy()
    p_typ_cal[10:23] += stelo_offset * 0.45
    p_act_cal[10:23] += stelo_offset * 0.65

    # Daily-level ExtraTrees predictions
    for name, df_s in [("Typical Monday (RHR=38)", mon_typ), ("Active/Clean Monday (RHR=38)", mon_act), ("Typical Monday (RHR=45)", mon_rhr45)]:
        row_d = df_s.iloc[[0]].copy()
        for c in feats_d:
            if c not in row_d.columns:
                row_d[c] = np.nan
        Xd = sc_d.transform(imp_d.transform(row_d[feats_d].values))
        print(f"[Daily ET] {name:30s} -> Daily Mean={m_day.predict(Xd)[0]:.1f} mg/dL | Overnight={m_on.predict(Xd)[0]:.1f} mg/dL")

    print("\n" + "=" * 88)
    print("TOMORROW (MONDAY 2026-12-14) GLUCOSE FORECAST — DAY & HOURLY BREAKDOWN (EST)")
    print("=" * 88)
    for label, arr in [("Typical Monday (Rest + 21:13 Snack)", p_typ_cal), ("Active/Clean Monday (Run + No Late Snack)", p_act_cal), ("Direct Uncalibrated (RHR=45)", p_rhr45)]:
        nadir_hr = int(np.argmin(arr[:7]))
        peak_hr = int(np.argmax(arr))
        tir = 100.0 * np.mean((arr >= 70) & (arr <= 140))
        print(f"{label}:")
        print(f"  24h Mean={arr.mean():.1f} | Overnight(00-06h)={arr[:6].mean():.1f} (Nadir {arr[:7].min():.1f} @ {nadir_hr:02d}:00) | "
              f"Awake(07-22h)={arr[7:23].mean():.1f} | Peak={arr.max():.1f} @ {peak_hr:02d}:00 | TIR(70-140)={tir:.0f}%")

    tbl = pd.DataFrame({
        "hour": [f"{h:02d}:00" for h in range(24)],
        "typical_mon": np.round(p_typ_cal, 1),
        "active_clean_mon": np.round(p_act_cal, 1),
        "rhr45_upper": np.round(p_rhr45, 1),
    })
    print("\nHour-by-Hour Table:")
    print(tbl.to_string(index=False))

    # Plot
    fig, ax = plt.subplots(figsize=(13, 5.8))
    hrs = np.arange(24)
    ax.plot(hrs, p_typ_cal, color="#fbbf24", linewidth=2.6, marker="o", markersize=5,
            label=f"Typical Monday (Rest + 21:13 Snack | Mean={p_typ_cal.mean():.1f}, Peak={p_typ_cal.max():.1f})")
    ax.plot(hrs, p_act_cal, color="#34d399", linewidth=2.6, marker="s", markersize=4.8,
            label=f"Active / Clean Monday (Run + No Late Snack | Mean={p_act_cal.mean():.1f}, Peak={p_act_cal.max():.1f})")
    ax.plot(hrs, p_rhr45, color="#f472b6", linewidth=1.8, linestyle="--", alpha=0.8,
            label=f"Uncalibrated RHR=45 Upper Ref (Mean={p_rhr45.mean():.1f})")
    ax.fill_between(hrs, p_act_cal, p_typ_cal, color="#fbbf24", alpha=0.12)

    ax.axhline(140, color="#ef4444", linestyle=":", linewidth=1.1, alpha=0.75, label="140 mg/dL Tight Threshold")
    ax.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.6)

    for hx, lbl in [(8.27, "08:16 Breakfast"), (12.5, "12:30 Lunch"), (15.0, "15:00 Snack"), (19.0, "19:00 Dinner"), (21.22, "21:13 Late Snack")]:
        ax.axvline(hx, color="#64748b", linestyle=":", alpha=0.45)
        ax.text(hx + 0.1, 152 if hx != 21.22 else 147, lbl, fontsize=8, color="#94a3b8", rotation=90, va="top")

    ax.set_xticks(range(0, 24))
    ax.set_ylim(85, 160)
    ax.set_xlabel("Hour of Day (EST, Monday 2026-12-14)")
    ax.set_ylabel("Predicted Glucose (mg/dL)")
    ax.set_title("Tomorrow's Glucose Breakdown Forecast (Monday, Dec 14, 2026) — Hourly & Daily", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "tomorrow_2026_12_14_glucose_pred.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
