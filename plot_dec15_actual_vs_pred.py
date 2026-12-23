#!/usr/bin/env python3
"""
Today (Tue Dec 15, 2026) Zero-Leakage Actual vs. Predicted Evaluation:
  - Train strictly on Dec 13 + Dec 14 (zero Dec 15 data seen!)
  - Test blind on Today (Dec 15, 00:00-16:05 EST, n=192 points / 17 hours):
      1) 2s Pixel HR Only (zero food logs, zero clock)
      2) 2s Pixel HR + Nutrition
  - Prints full 5-min & Hour-by-Hour metrics + table, and saves 2-panel chart.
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
import matplotlib.dates as mdates
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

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


def load_dec13_to_15():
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
    hr_df, bg_df, meals = load_dec13_to_15()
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

    m_tr = dates < "2026-12-15"
    m_te = dates == "2026-12-15"

    def fit_predict(cols, alpha=15.0):
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(feat_bg.loc[m_tr, cols].values))
        X_te = sc.transform(imp.transform(feat_bg.loc[m_te, cols].values))
        m = Ridge(alpha=alpha).fit(X_tr, y[m_tr])
        return m.predict(X_te)

    pred_hr = fit_predict(hr_cols, alpha=15.0)
    pred_both = fit_predict(both_cols, alpha=20.0)
    y15 = y[m_te]
    ts15 = bg_df.loc[m_te, "ts"].reset_index(drop=True)

    print("=" * 86)
    print(f"TODAY (TUE DEC 15, n={len(y15)} | Train: Dec 13-14 n={m_tr.sum()}) ZERO-LEAKAGE EVALUATION")
    print("=" * 86)
    for name, p in [("2s Pixel HR Only", pred_hr), ("2s Pixel HR + Nutrition", pred_both)]:
        err = np.abs(y15 - p)
        r, pv = stats.pearsonr(y15, p)
        print(f"  [5-Min] {name:24s}: MAE={mean_absolute_error(y15,p):.2f} | RMSE={root_mean_squared_error(y15,p):.2f} | "
              f"MAPE={100*np.mean(err/y15):.1f}% | R2={r2_score(y15,p):+.3f} | r={r:+.3f} | +/-15: {100*np.mean(err<=15):.1f}% | +/-20: {100*np.mean(err<=20):.1f}%")

    df15 = pd.DataFrame({
        "ts": ts15,
        "hour": ts15.dt.hour,
        "hr_bpm": feat_bg.loc[m_te, "hr_5m_mean"].values,
        "actual_bg": y15,
        "pred_hr": pred_hr,
        "pred_both": pred_both,
    })
    hr_tbl = df15.groupby("hour").agg(
        n=("actual_bg", "count"),
        hr_bpm=("hr_bpm", "mean"),
        actual_bg=("actual_bg", "mean"),
        pred_hr=("pred_hr", "mean"),
        pred_both=("pred_both", "mean"),
    ).reset_index()
    hr_tbl["err_hr"] = hr_tbl["pred_hr"] - hr_tbl["actual_bg"]
    hr_tbl["err_both"] = hr_tbl["pred_both"] - hr_tbl["actual_bg"]

    print()
    for name, col in [("2s Pixel HR Only", "pred_hr"), ("2s Pixel HR + Nutrition", "pred_both")]:
        eh = np.abs(hr_tbl["actual_bg"] - hr_tbl[col])
        rh, _ = stats.pearsonr(hr_tbl["actual_bg"], hr_tbl[col])
        print(f"  [Hourly n={len(hr_tbl)}] {name:22s}: MAE={mean_absolute_error(hr_tbl['actual_bg'], hr_tbl[col]):.2f} | "
              f"RMSE={root_mean_squared_error(hr_tbl['actual_bg'], hr_tbl[col]):.2f} | "
              f"MAPE={100*np.mean(eh/hr_tbl['actual_bg']):.1f}% | R2={r2_score(hr_tbl['actual_bg'], hr_tbl[col]):+.3f} | r={rh:+.3f}")

    print("\nHour-by-Hour Actual vs. Predicted Table (Dec 15 EST):")
    print(hr_tbl.round(1).to_string(index=False))

    # Plot 2 panels: Top = 5-min curve, Bottom = Hour-by-Hour bars
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1.25, 1.0]})

    ax1.plot(df15["ts"], df15["actual_bg"], color="#38bdf8", linewidth=2.3, label=f"Actual Stelo CGM (Mean={y15.mean():.1f})")
    ax1.plot(df15["ts"], df15["pred_hr"], color="#fbbf24", linewidth=1.8, linestyle="--", label=f"2s Pixel HR Only (MAE={mean_absolute_error(y15, pred_hr):.1f})")
    ax1.plot(df15["ts"], df15["pred_both"], color="#34d399", linewidth=1.9, linestyle="-.", label=f"2s Pixel HR + Nutrition (MAE={mean_absolute_error(y15, pred_both):.1f})")
    ax1.axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    ax1.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.55)

    for t_str, lbl in [("2026-12-15 08:16:00", "08:16 Breakfast (61g C)"), ("2026-12-15 12:30:00", "12:30 Lunch (73g C)")]:
        tx = pd.Timestamp(t_str)
        ax1.axvline(tx, color="#94a3b8", linestyle=":", alpha=0.6)
        ax1.text(tx + pd.Timedelta(minutes=6), 172, lbl, color="#cbd5e1", fontsize=8.5, va="top")

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_ylim(50, 178)
    ax1.set_ylabel("Glucose (mg/dL)")
    ax1.set_title("Today (Tue Dec 15): Actual Stelo vs. Zero-Leakage Models (5-Minute Resolution)", fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    hrs = hr_tbl["hour"].values
    w = 0.27
    mae_h_hr = mean_absolute_error(hr_tbl["actual_bg"], hr_tbl["pred_hr"])
    mae_h_both = mean_absolute_error(hr_tbl["actual_bg"], hr_tbl["pred_both"])
    ax2.bar(hrs - w, hr_tbl["actual_bg"], width=w, color="#38bdf8", label="Actual Stelo Hourly Mean")
    ax2.bar(hrs, hr_tbl["pred_hr"], width=w, color="#fbbf24", label=f"2s Pixel HR Only (Hourly MAE={mae_h_hr:.1f})")
    ax2.bar(hrs + w, hr_tbl["pred_both"], width=w, color="#34d399", label=f"2s HR + Nutrition (Hourly MAE={mae_h_both:.1f})")
    ax2.axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    ax2.set_xticks(hrs)
    ax2.set_xticklabels([f"{h:02d}:00" for h in hrs], rotation=30, ha="right", fontsize=8.5)
    ax2.set_ylim(60, 165)
    ax2.set_ylabel("Hourly Mean Glucose (mg/dL)")
    ax2.set_title("Hour-by-Hour Actual vs. Predicted (00:00 – 16:05 EST)", fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "today_dec15_actual_vs_pred.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
