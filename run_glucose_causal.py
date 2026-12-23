#!/usr/bin/env python3
"""
Causal Inference Suite for Blood Glucose (Dexcom Stelo CGM, n=45 clean days / 1,074 hours):
  1. Era-Fixed-Effect & Covariate-Adjusted ATEs (HC3 OLS controlling for Block/Era, Strain, Sleep)
  2. Standardized Dose-Response Effects (+1 SD) of Physiology, Sleep, Activity & Diet
  3. Postprandial Causal Event Study (t-2h to t+4h around High-Carb vs Low-Carb Meals)
  4. Bidirectional Granger / Lagged Temporal Precedence (Physiology -> Glucose vs Glucose -> Physiology)
"""

import json
import os
import sqlite3
import sys
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

warnings.filterwarnings("ignore")
np.random.seed(42)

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


def run_ate_suite(df):
    print("=" * 84)
    print("1. CAUSAL ATEs ON DAILY MEAN & OVERNIGHT GLUCOSE (Era + Strain + Sleep Controlled)")
    print("=" * 84)

    # Create clean binary treatments
    df = df.copy()
    df["high_steps_8k"] = (df["steps"] >= 8000).astype(float)
    df["ran_today"] = (df["run_min"] > 0).astype(float)
    df["high_sleep_debt"] = (df["sleep_debt_min"] >= 60).astype(float)
    df["good_sleep_cons"] = (df["sleep_consistency_pct"] >= 80).astype(float)
    df["high_strain_12"] = (df["day_strain"] >= 12).astype(float)

    # Era dummies (block 1, 2, 3)
    df["is_jan26"] = (df["block"] == 3).astype(float)
    df["is_jun25"] = (df["block"] == 2).astype(float)

    # Next-day mean glucose & next-night overnight glucose
    df["next_mean_glu"] = df["mean_glu"].shift(-1)
    df["next_on_mean"] = df["on_mean"].shift(-1)
    # Only valid if consecutive calendar day
    d_diff = (pd.to_datetime(df["date"].shift(-1)) - pd.to_datetime(df["date"])).dt.days
    df.loc[d_diff != 1, ["next_mean_glu", "next_on_mean"]] = np.nan

    treatments = [
        ("j_sick", "Feeling sick or ill?"),
        ("j_alcohol", "Have any alcoholic drinks?"),
        ("j_zone2", "Did Zone 2 cardio?"),
        ("ran_today", "Ran Today (Garmin Run > 0)"),
        ("high_steps_8k", "High Steps (>= 8,000/day)"),
        ("high_strain_12", "High WHOOP Strain (>= 12)"),
        ("j_stress", "Experienced stress?"),
        ("j_wfh", "Worked from home?"),
        ("j_added_sugar", "Consumed added sugar?"),
        ("high_sleep_debt", "High Sleep Debt (>= 60m)"),
        ("good_sleep_cons", "Good Sleep Consistency (>= 80%)"),
    ]

    results = []
    for col, label in treatments:
        if col not in df.columns:
            continue
        for outcome, out_lbl in [("mean_glu", "Same-Day Mean"), ("next_on_mean", "Next-Night Fasting")]:
            controls = ["is_jan26", "is_jun25", "day_strain", "sleep_duration_min"]
            if col == "high_strain_12":
                controls = ["is_jan26", "is_jun25", "sleep_duration_min"]
            sub = df[[col, outcome] + controls].dropna()
            if len(sub) < 18 or sub[col].sum() < 4 or (len(sub) - sub[col].sum()) < 4:
                continue
            X = sm.add_constant(sub[[col] + controls])
            mod = sm.OLS(sub[outcome], X).fit(cov_type="HC3")
            results.append({
                "treatment": label,
                "outcome": out_lbl,
                "n": len(sub),
                "n_treated": int(sub[col].sum()),
                "ate_mgdl": mod.params[col],
                "se": mod.bse[col],
                "p": mod.pvalues[col],
            })

    res_df = pd.DataFrame(results).sort_values("p")
    print(res_df.round(3).to_string(index=False))
    return res_df, df


def run_dose_response(df):
    print("\n" + "=" * 84)
    print("2. STANDARDIZED DOSE-RESPONSE (+1 SD, Era-Controlled)")
    print("=" * 84)
    cont_vars = [
        ("steps", "Daily Steps"),
        ("day_strain", "WHOOP Day Strain"),
        ("rhr_bpm", "WHOOP RHR (bpm)"),
        ("hrv_rmssd_ms", "WHOOP HRV (ms)"),
        ("skin_temp_c", "WHOOP Skin Temp (°C)"),
        ("sleep_duration_min", "Sleep Duration (min)"),
        ("deep_min", "Deep Sleep (min)"),
        ("rem_min", "REM Sleep (min)"),
        ("nut_carbs_g", "Daily Carbs (g, Jan 26)"),
        ("nut_sugar_g", "Daily Sugar (g, Jan 26)"),
        ("nut_fiber_g", "Daily Fiber (g, Jan 26)"),
        ("nut_protein_g", "Daily Protein (g, Jan 26)"),
    ]
    rows = []
    for col, lbl in cont_vars:
        if col not in df.columns:
            continue
        sub = df[[col, "mean_glu", "is_jan26", "is_jun25"]].dropna()
        if len(sub) < 12 or sub[col].std() == 0:
            continue
        sub["z"] = (sub[col] - sub[col].mean()) / sub[col].std()
        X = sm.add_constant(sub[["z", "is_jan26", "is_jun25"]])
        mod = sm.OLS(sub["mean_glu"], X).fit(cov_type="HC3")
        rows.append({
            "predictor": lbl,
            "n": len(sub),
            "beta_per_1sd": mod.params["z"],
            "se": mod.bse["z"],
            "p": mod.pvalues["z"],
        })
    dr_df = pd.DataFrame(rows).sort_values("p")
    print(dr_df.round(3).to_string(index=False))
    return dr_df


def run_meal_event_study():
    print("\n" + "=" * 84)
    print("3. POSTPRANDIAL CAUSAL EVENT STUDY (t-2h to t+4h around Meals)")
    print("=" * 84)
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql("SELECT value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose'", conn)
    est = timezone(timedelta(hours=-5))
    ts_list = [
        datetime.fromisoformat(json.loads(s)["bloodGlucose"]["sampleTime"]["physicalTime"].replace("Z", "+00:00"))
        .astimezone(est).replace(tzinfo=None)
        for s in raw["raw_json"]
    ]
    raw["ts"] = pd.to_datetime(ts_list)
    cgm = raw.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    meals = pd.read_sql("""
        SELECT logged_at, carbs_g, sugar_g, protein_g
        FROM nutrition_logs
        WHERE source='macroscope'
          AND date IN (SELECT DISTINCT date FROM google_data_points WHERE data_type='blood-glucose')
    """, conn)
    conn.close()
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meals = meals.dropna(subset=["ts"])

    # Event-study offsets in 30-min bins from -120 to +240 min
    bins = np.arange(-120, 241, 30)
    hi_curves, lo_curves = [], []
    for _, mr in meals.iterrows():
        t0 = mr["ts"]
        base = cgm[(cgm["ts"] >= t0 - pd.Timedelta(minutes=30)) & (cgm["ts"] <= t0)]["mgdl"]
        if len(base) < 2:
            continue
        b0 = base.mean()
        curve = []
        ok = True
        for b in bins:
            w = cgm[(cgm["ts"] >= t0 + pd.Timedelta(minutes=int(b) - 15)) & (cgm["ts"] < t0 + pd.Timedelta(minutes=int(b) + 15))]["mgdl"]
            if len(w) == 0:
                curve.append(np.nan)
            else:
                curve.append(w.mean() - b0)
        if np.sum(~np.isnan(curve)) >= 8:
            if mr["carbs_g"] >= 45:
                hi_curves.append(curve)
            elif mr["carbs_g"] < 25:
                lo_curves.append(curve)

    hi_arr = np.array(hi_curves)
    lo_arr = np.array(lo_curves)
    hi_mean = np.nanmean(hi_arr, axis=0)
    hi_se = np.nanstd(hi_arr, axis=0) / np.sqrt(np.sum(~np.isnan(hi_arr), axis=0))
    lo_mean = np.nanmean(lo_arr, axis=0)
    lo_se = np.nanstd(lo_arr, axis=0) / np.sqrt(np.sum(~np.isnan(lo_arr), axis=0))

    print(f"Event Study Meals: High-Carb (>=45g, n={len(hi_arr)}) vs Low-Carb (<25g, n={len(lo_arr)})")
    for b, hm, lm in zip(bins, hi_mean, lo_mean):
        print(f"  t={b:+4d}m: High-Carb Δ={hm:+5.1f} mg/dL | Low-Carb Δ={lm:+5.1f} mg/dL | DiD={hm-lm:+5.1f} mg/dL")

    return bins, hi_mean, hi_se, lo_mean, lo_se, len(hi_arr), len(lo_arr)


def run_granger_precedence(df):
    print("\n" + "=" * 84)
    print("4. BIDIRECTIONAL TEMPORAL PRECEDENCE (Day t -> Day t+1, Era-Controlled)")
    print("=" * 84)
    d = df.copy().sort_values("date").reset_index(drop=True)
    d["d_diff"] = (pd.to_datetime(d["date"].shift(-1)) - pd.to_datetime(d["date"])).dt.days
    d = d[d["d_diff"] == 1].copy()

    # Re-align t+1 from original df
    df_idx = df.set_index("date")
    next_dates = (pd.to_datetime(d["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    pairs = [
        ("mean_glu", "rhr_bpm", "Glucose(t) -> RHR(t+1)"),
        ("rhr_bpm", "mean_glu", "RHR(t) -> Glucose(t+1)"),
        ("mean_glu", "hrv_rmssd_ms", "Glucose(t) -> HRV(t+1)"),
        ("hrv_rmssd_ms", "mean_glu", "HRV(t) -> Glucose(t+1)"),
        ("sleep_duration_min", "on_mean", "SleepDur(t) -> OvernightGlu(t+1)"),
        ("steps", "on_mean", "Steps(t) -> OvernightGlu(t+1)"),
        ("day_strain", "on_mean", "Strain(t) -> OvernightGlu(t+1)"),
    ]
    for x_col, y_col, lbl in pairs:
        y_next = [df_idx.loc[nd, y_col] if nd in df_idx.index else np.nan for nd in next_dates]
        sub = pd.DataFrame({
            "x_t": d[x_col].values,
            "y_t": d[y_col].values,
            "y_next": y_next,
            "is_jan26": d["is_jan26"].values,
            "is_jun25": d["is_jun25"].values,
        }).dropna()
        if len(sub) < 15:
            continue
        X = sm.add_constant(sub[["x_t", "y_t", "is_jan26", "is_jun25"]])
        mod = sm.OLS(sub["y_next"], X).fit(cov_type="HC3")
        print(f"  {lbl:36s}: beta={mod.params['x_t']:+.4f} (SE={mod.bse['x_t']:.4f}, p={mod.pvalues['x_t']:.4f}, n={len(sub)})")


def main():
    df, _ = build_multimodal_data()
    res_df, df_aug = run_ate_suite(df)
    run_dose_response(df_aug)
    bins, hi_m, hi_se, lo_m, lo_se, n_hi, n_lo = run_meal_event_study()
    run_granger_precedence(df_aug)

    # Plot 2-panel Causal Summary
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Forest plot of Same-Day Causal ATEs (Era + Strain + Sleep Controlled)
    same_day = res_df[res_df["outcome"] == "Same-Day Mean"].sort_values("ate_mgdl")
    y_pos = np.arange(len(same_day))
    cols = ["#34d399" if v < 0 else "#f472b6" for v in same_day["ate_mgdl"]]
    axes[0].errorbar(same_day["ate_mgdl"], y_pos, xerr=1.96 * same_day["se"], fmt="o",
                     color="#f8fafc", ecolor="#94a3b8", elinewidth=1.6, capsize=3.5, markersize=6, zorder=3)
    axes[0].barh(y_pos, same_day["ate_mgdl"], color=cols, alpha=0.35, height=0.55, zorder=2)
    axes[0].axvline(0, color="#64748b", linestyle="--", linewidth=1.2)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{t} (n={n})" for t, n in zip(same_day["treatment"], same_day["n_treated"])], fontsize=8.8)
    axes[0].set_xlabel("Causal ATE on Daily Mean Glucose (mg/dL, ±95% CI)")
    axes[0].set_title("Era-Controlled Causal Effects on Mean Glucose", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Postprandial Causal Event Study (High-Carb vs Low-Carb)
    axes[1].fill_between(bins, hi_m - hi_se, hi_m + hi_se, color="#f472b6", alpha=0.22)
    axes[1].plot(bins, hi_m, color="#f472b6", linewidth=2.5, marker="o", markersize=4.5, label=f"High-Carb Meals (≥45g, n={n_hi})")
    axes[1].fill_between(bins, lo_m - lo_se, lo_m + lo_se, color="#38bdf8", alpha=0.22)
    axes[1].plot(bins, lo_m, color="#38bdf8", linewidth=2.5, marker="s", markersize=4.5, label=f"Low-Carb Meals (<25g, n={n_lo})")
    axes[1].axvline(0, color="#fbbf24", linestyle="--", linewidth=1.4, label="Meal Logged (t = 0)")
    axes[1].axhline(0, color="#64748b", linestyle=":", linewidth=1)
    axes[1].set_xticks(range(-120, 241, 60))
    axes[1].set_xlabel("Minutes Relative to Meal (t = 0)")
    axes[1].set_ylabel("Glucose Change vs. Pre-Meal Baseline (mg/dL)")
    axes[1].set_title("Causal Postprandial Impulse: High-Carb vs. Low-Carb Meals", fontweight="bold")
    axes[1].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "glucose_causal_suite.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
