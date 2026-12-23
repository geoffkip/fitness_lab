#!/usr/bin/env python3
"""
Learning Curve Experiment (Dec 13 -> Dec 16, n=893 paired 5-min points):
  Tests blind on Today (Dec 16, n=204) as training data grows from:
    - 1 Day  (Dec 13, n=123)
    - 2 Days (Dec 13-14, n=403)
    - 3 Days (Dec 13-15, n=689)
  Also evaluates 5-Fold Blocked CV across all 893 points and plots the learning curve.
"""

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, "/home/antigravity")
from run_2s_hr_glucose_model import extract_features_at_timestamps

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"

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


def load_dec13_to_16():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    hr_df = pd.read_sql(
        "SELECT ts_est, date_est, bpm FROM pixel_hr_2s WHERE date_est >= '2026-12-12' ORDER BY ts_est",
        conn,
    )
    bg_rows = conn.execute(
        "SELECT value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND date >= '2026-12-13'"
    ).fetchall()
    meals = pd.read_sql(
        "SELECT logged_at, carbs_g, sugar_g, protein_g, fat_g FROM nutrition_logs WHERE date >= '2026-12-13' ORDER BY logged_at",
        conn,
    )
    conn.close()

    hr_df["ts"] = pd.to_datetime(hr_df["ts_est"], format="ISO8601")
    pts = []
    for val, rj in bg_rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        ts_est = pd.to_datetime(ts, format="ISO8601", utc=True).tz_convert("America/New_York").tz_localize(None)
        pts.append((ts_est, float(val)))
    bg_df = pd.DataFrame(pts, columns=["ts", "bg"]).sort_values("ts").reset_index(drop=True)
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meals = meals.dropna(subset=["ts"]).copy()
    return hr_df, bg_df, meals


def main():
    hr_df, bg_df, meals = load_dec13_to_16()
    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y = bg_df["bg"].values
    dates = bg_df["ts"].dt.strftime("%Y-%m-%d").values

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]
    nut_cols = ["meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal"]
    both_cols = hr_cols + nut_cols

    m16 = dates == "2026-12-16"
    y16 = y[m16]
    train_splits = [
        ("1 Day (Dec 13)", dates == "2026-12-13"),
        ("2 Days (Dec 13-14)", (dates >= "2026-12-13") & (dates <= "2026-12-14")),
        ("3 Days (Dec 13-15)", (dates >= "2026-12-13") & (dates <= "2026-12-15")),
    ]

    print("=" * 86)
    print(f"LEARNING CURVE ON BLIND TEST DAY: TODAY (DEC 16, n={m16.sum()} | Total Dataset n={len(y)})")
    print("=" * 86)

    results = []
    for t_name, m_tr in train_splits:
        row_res = {"split": t_name, "n_tr": int(m_tr.sum())}
        print(f"\nTrain = {t_name} (n={m_tr.sum()}) -> Test Blind on Dec 16 (n={m16.sum()}):")
        for m_name, cols, mod in [
            ("HR Only (Ridge)", hr_cols, Ridge(alpha=15.0)),
            ("HR + Nut (Ridge)", both_cols, Ridge(alpha=20.0)),
            ("HR + Nut (ExtraTrees)", both_cols, ExtraTreesRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)),
        ]:
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(feat_bg.loc[m_tr, cols].values))
            X_te = sc.transform(imp.transform(feat_bg.loc[m16, cols].values))
            p = mod.fit(X_tr, y[m_tr]).predict(X_te)
            mae = float(mean_absolute_error(y16, p))
            r2 = float(r2_score(y16, p))
            r_val = float(stats.pearsonr(y16, p)[0])
            row_res[m_name] = mae
            row_res[m_name + "_r2"] = r2
            print(f"  {m_name:24s}: MAE = {mae:.2f} mg/dL | R2 = {r2:+.3f} | r = {r_val:+.3f}")
        results.append(row_res)

    # Hourly MAE for 3-Day Train -> Dec 16
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    m_tr3 = (dates >= "2026-12-13") & (dates <= "2026-12-15")
    X_tr3 = sc.fit_transform(imp.fit_transform(feat_bg.loc[m_tr3, both_cols].values))
    X_te16 = sc.transform(imp.transform(feat_bg.loc[m16, both_cols].values))
    p_et3 = ExtraTreesRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1).fit(X_tr3, y[m_tr3]).predict(X_te16)
    p_ri3 = Ridge(alpha=20.0).fit(X_tr3, y[m_tr3]).predict(X_te16)

    dfh = pd.DataFrame({
        "hour": bg_df.loc[m16, "ts"].dt.hour.values,
        "actual": y16,
        "et": p_et3,
        "ridge": p_ri3,
    }).groupby("hour").mean()
    print(f"\nDec 16 Hourly MAE (3-Day Train, n={len(dfh)} hrs): Ridge = {mean_absolute_error(dfh['actual'], dfh['ridge']):.2f} | ExtraTrees = {mean_absolute_error(dfh['actual'], dfh['et']):.2f} mg/dL")

    # 5-Fold Blocked CV across all 893 points (Dec 13-16)
    print("\n" + "=" * 86)
    print(f"5-FOLD CONTIGUOUS BLOCKED CV ACROSS ALL 4 DAYS (n={len(y)} pts)")
    print("=" * 86)
    kf = KFold(n_splits=5, shuffle=False)
    for m_name, cols, mod_fn in [
        ("HR Only (Ridge)", hr_cols, lambda: Ridge(alpha=15.0)),
        ("HR + Nut (Ridge)", both_cols, lambda: Ridge(alpha=20.0)),
        ("HR + Nut (ExtraTrees)", both_cols, lambda: ExtraTreesRegressor(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)),
    ]:
        preds = np.zeros(len(y))
        for tr, te in kf.split(feat_bg):
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(feat_bg.iloc[tr][cols].values))
            X_te = sc.transform(imp.transform(feat_bg.iloc[te][cols].values))
            preds[te] = mod_fn().fit(X_tr, y[tr]).predict(X_te)
        print(f"  {m_name:24s}: MAE = {mean_absolute_error(y, preds):.2f} mg/dL | R2 = {r2_score(y, preds):+.3f}")

    # Plot 2 panels: Learning Curve + Dec 16 Hourly Actual vs Pred
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    rdf = pd.DataFrame(results)
    xs = [1, 2, 3]
    ax1.plot(xs, rdf["HR Only (Ridge)"], marker="o", linewidth=2.3, color="#fbbf24", label="2s HR Only (Ridge)")
    ax1.plot(xs, rdf["HR + Nut (Ridge)"], marker="s", linewidth=2.3, color="#38bdf8", label="2s HR + Nutrition (Ridge)")
    ax1.plot(xs, rdf["HR + Nut (ExtraTrees)"], marker="^", linewidth=2.5, color="#34d399", label="2s HR + Nutrition (ExtraTrees)")
    for x, yv in zip(xs, rdf["HR + Nut (ExtraTrees)"]):
        ax1.text(x, yv - 0.6, f"{yv:.2f}", ha="center", va="top", color="#34d399", fontweight="bold", fontsize=9)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(["1 Day\n(n=123)", "2 Days\n(n=403)", "3 Days\n(n=689)"])
    ax1.set_ylabel("Blind Test MAE on Dec 16 (mg/dL, lower is better)")
    ax1.set_title("Learning Curve: More Training Days -> Lower Error", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    hrs = dfh.index.values
    ax2.plot(hrs, dfh["actual"], marker="o", linewidth=2.4, color="#38bdf8", label="Actual Stelo Hourly Mean")
    ax2.plot(hrs, dfh["et"], marker="^", linewidth=2.1, linestyle="--", color="#34d399",
             label=f"3-Day ExtraTrees Pred (Hr MAE={mean_absolute_error(dfh['actual'], dfh['et']):.1f})")
    ax2.plot(hrs, dfh["ridge"], marker="s", linewidth=1.8, linestyle="-.", color="#fbbf24",
             label=f"3-Day Ridge Pred (Hr MAE={mean_absolute_error(dfh['actual'], dfh['ridge']):.1f})")
    ax2.set_xticks(hrs)
    ax2.set_xticklabels([f"{h:02d}" for h in hrs], fontsize=8.5)
    ax2.set_xlabel("Hour of Day (EST, Dec 16)")
    ax2.set_ylabel("Glucose (mg/dL)")
    ax2.set_title("3-Day Trained Model Tested Blind on Dec 16", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "learning_curve_dec16.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
