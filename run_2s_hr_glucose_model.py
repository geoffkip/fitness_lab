#!/usr/bin/env python3
"""
5-Minute Non-Invasive Glucose Predictor Using Cached 2-Second Pixel Watch HR
=============================================================================
1. Reads cached `pixel_hr_2s` + Stelo 5-min `blood-glucose` + `nutrition_logs` from health.db.
2. Extracts rich 2s HR micro-kinetic features (5m/15m/30m/60m means, deltas, 30m slope,
   2s RMSSD-proxy jitter, elevation above overnight nadir).
3. Evaluates blocked/time-ordered CV across 3 feature sets:
   - 2s Pixel HR Only (zero food logs, zero clock)
   - 2s Pixel HR + Circadian
   - 2s Pixel HR + Nutrition + Circadian
4. Plots full-day 5-min inference on 2026-12-13 vs. actual Stelo readings.
"""

import os
import json
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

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


def load_cached_data():
    conn = sqlite3.connect(DB_PATH)
    hr_summary = pd.read_sql(
        "SELECT date_est, COUNT(*) AS n_pts, ROUND(MIN(bpm),1) AS min_bpm, ROUND(AVG(bpm),1) AS avg_bpm "
        "FROM pixel_hr_2s GROUP BY date_est ORDER BY date_est",
        conn,
    )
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
    bg_pts = []
    for val, rj in bg_rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        ts_est = pd.to_datetime(ts, utc=True).tz_convert("America/New_York").tz_localize(None)
        bg_pts.append((ts_est, float(val)))
    bg_df = pd.DataFrame(bg_pts, columns=["ts", "bg"]).sort_values("ts").reset_index(drop=True)
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meals = meals.dropna(subset=["ts"]).copy()
    return hr_summary, hr_df, bg_df, meals


def extract_features_at_timestamps(timestamps, hr_df, meals_df, rhr_base=45.0):
    hr_ts = hr_df["ts"].values
    hr_bpm = hr_df["bpm"].values
    rows = []
    for t in timestamps:
        t_np = np.datetime64(t)
        # Slices using searchsorted for fast extraction
        i_end = np.searchsorted(hr_ts, t_np + np.timedelta64(150, "s"), side="right")
        i_5m = np.searchsorted(hr_ts, t_np - np.timedelta64(150, "s"), side="left")
        i_15m = np.searchsorted(hr_ts, t_np - np.timedelta64(900, "s"), side="left")
        i_30m = np.searchsorted(hr_ts, t_np - np.timedelta64(1800, "s"), side="left")
        i_60m = np.searchsorted(hr_ts, t_np - np.timedelta64(3600, "s"), side="left")

        w5 = hr_bpm[i_5m:i_end]
        w15 = hr_bpm[i_15m:i_end]
        w30 = hr_bpm[i_30m:i_end]
        w60 = hr_bpm[i_60m:i_end]

        hr5_m = float(np.mean(w5)) if len(w5) > 0 else np.nan
        hr5_sd = float(np.std(w5)) if len(w5) > 1 else np.nan
        hr5_min = float(np.min(w5)) if len(w5) > 0 else np.nan
        hr5_max = float(np.max(w5)) if len(w5) > 0 else np.nan
        rmssd5 = float(np.sqrt(np.mean(np.diff(w5) ** 2))) if len(w5) > 2 else np.nan

        hr15_m = float(np.mean(w15)) if len(w15) > 0 else np.nan
        jit15 = float(np.sqrt(np.mean(np.diff(w15) ** 2))) if len(w15) > 2 else np.nan
        hr30_m = float(np.mean(w30)) if len(w30) > 0 else np.nan
        hr60_m = float(np.mean(w60)) if len(w60) > 0 else np.nan

        if len(w30) >= 10:
            x = np.linspace(-30.0, 0.0, len(w30))
            slope30 = float(np.polyfit(x, w30, 1)[0])
        else:
            slope30 = np.nan

        # Nutrition exponential decay features
        m_win = meals_df[(meals_df["ts"] <= t) & (meals_df["ts"] >= t - pd.Timedelta(hours=8))]
        if len(m_win) > 0:
            dt_m = (t - m_win["ts"]).dt.total_seconds().values / 60.0
            mc45 = float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 45.0)))
            mc120 = float(np.sum(m_win["carbs_g"].values * np.exp(-dt_m / 120.0)))
            ms45 = float(np.sum(m_win["sugar_g"].values * np.exp(-dt_m / 45.0)))
            mp180 = float(np.sum(m_win["protein_g"].values * np.exp(-dt_m / 180.0)))
            hsm = float(np.min(dt_m) / 60.0)
        else:
            mc45 = mc120 = ms45 = mp180 = 0.0
            hsm = 8.0

        hr_frac = t.hour + t.minute / 60.0
        rows.append({
            "ts": t,
            "hr_5m_mean": hr5_m,
            "hr_5m_std": hr5_sd,
            "hr_5m_min": hr5_min,
            "hr_5m_max": hr5_max,
            "hr_rmssd_5m": rmssd5,
            "hr_15m_mean": hr15_m,
            "hr_jitter_15m": jit15,
            "hr_30m_mean": hr30_m,
            "hr_60m_mean": hr60_m,
            "hr_delta_15m": hr5_m - hr15_m if np.isfinite(hr5_m) and np.isfinite(hr15_m) else np.nan,
            "hr_delta_30m": hr5_m - hr30_m if np.isfinite(hr5_m) and np.isfinite(hr30_m) else np.nan,
            "hr_slope_30m": slope30,
            "hr_above_rhr": hr5_m - rhr_base if np.isfinite(hr5_m) else np.nan,
            "meal_carb_45": mc45,
            "meal_carb_120": mc120,
            "meal_sugar_45": ms45,
            "meal_prot_180": mp180,
            "hrs_since_meal": hsm,
            "sin_hr": np.sin(2 * np.pi * hr_frac / 24.0),
            "cos_hr": np.cos(2 * np.pi * hr_frac / 24.0),
        })
    return pd.DataFrame(rows)


def eval_blocked_cv(X_df, y, feat_cols):
    """5-fold contiguous block CV (no shuffling, prevents adjacent 5-min leakage)."""
    n = len(X_df)
    kf = KFold(n_splits=5, shuffle=False)
    preds = np.zeros(n)
    for tr, te in kf.split(X_df):
        imp = SimpleImputer(strategy="median")
        sc = StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(X_df.iloc[tr][feat_cols].values))
        X_te = sc.transform(imp.transform(X_df.iloc[te][feat_cols].values))
        m = Ridge(alpha=5.0)
        m.fit(X_tr, y[tr])
        preds[te] = m.predict(X_te)
    return float(mean_absolute_error(y, preds)), float(r2_score(y, preds)), preds


def main():
    hr_summary, hr_df, bg_df, meals = load_cached_data()
    print("=" * 80)
    print("CACHED 2-SECOND PIXEL WATCH HR IN health.db (pixel_hr_2s)")
    print("=" * 80)
    print(hr_summary.to_string(index=False))

    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y = bg_df["bg"].values

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]
    circ_cols = ["sin_hr", "cos_hr"]
    nut_cols = ["meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal"]

    mae_hr, r2_hr, p_hr = eval_blocked_cv(feat_bg, y, hr_cols)
    mae_hc, r2_hc, p_hc = eval_blocked_cv(feat_bg, y, hr_cols + circ_cols)
    mae_full, r2_full, p_full = eval_blocked_cv(feat_bg, y, hr_cols + nut_cols + circ_cols)

    print("\n" + "=" * 80)
    print(f"5-MINUTE GLUCOSE MODEL BENCHMARK (Contiguous 5-Fold Blocked CV, n={len(y)} Stelo pts)")
    print("=" * 80)
    print(f"1. 2s Pixel HR Only (no food, no clock) : MAE = {mae_hr:.2f} mg/dL | R2 = {r2_hr:+.3f}")
    print(f"2. 2s Pixel HR + Circadian              : MAE = {mae_hc:.2f} mg/dL | R2 = {r2_hc:+.3f}")
    print(f"3. 2s Pixel HR + Nutrition + Circadian  : MAE = {mae_full:.2f} mg/dL | R2 = {r2_full:+.3f}")

    # Fit full-window inference across all paired Stelo days
    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_all = sc.fit_transform(imp.fit_transform(feat_bg[hr_cols].values))
    m_hr_only = ExtraTreesRegressor(n_estimators=200, max_depth=5, random_state=42).fit(X_all, y)

    grid_ts = pd.date_range(bg_df["ts"].min().floor("5min"), bg_df["ts"].max().ceil("5min"), freq="5min")
    feat_grid = extract_features_at_timestamps(grid_ts, hr_df, meals, rhr_base=45.0)
    valid_grid = feat_grid["hr_5m_mean"].notna()
    pred_grid = m_hr_only.predict(sc.transform(imp.transform(feat_grid.loc[valid_grid, hr_cols].values)))
    ts_grid = feat_grid.loc[valid_grid, "ts"]

    # Plot 2 panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Blocked CV comparison in Stelo window
    ax1.plot(bg_df["ts"], y, color="#38bdf8", linewidth=1.8, alpha=0.85, label=f"Actual Stelo (n={len(y)})")
    ax1.plot(bg_df["ts"], p_hr, color="#fbbf24", linewidth=1.6, linestyle="--", label=f"2s HR Only (Blocked CV MAE={mae_hr:.1f})")
    ax1.plot(bg_df["ts"], p_full, color="#34d399", linewidth=1.8, linestyle="-.", label=f"2s HR + Nutrition (Blocked CV MAE={mae_full:.1f})")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax1.tick_params(axis="x", rotation=20)
    ax1.set_title("5-Min Blocked CV: 2s Pixel HR → Stelo", fontweight="bold")
    ax1.set_xlabel("Time (EST, Dec 13–14)")
    ax1.set_ylabel("Glucose (mg/dL)")
    ax1.legend(loc="lower left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax1.grid(alpha=0.3)

    # Right: Full-window 5-min 2s-HR inference vs actual Stelo
    ax2.plot(ts_grid, pred_grid, color="#a78bfa", linewidth=1.5, alpha=0.85, label="2s HR Model (Full Window)")
    ax2.scatter(bg_df["ts"], y, color="#38bdf8", s=14, alpha=0.8, zorder=5, label=f"Actual Stelo (n={len(y)})")
    ax2.axhline(140, color="#fbbf24", linestyle=":", linewidth=1.1, alpha=0.7)
    ax2.axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.6)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax2.tick_params(axis="x", rotation=20)
    ax2.set_title("Dec 13–14: 2s Pixel HR 5-Min Curve vs. Stelo", fontweight="bold")
    ax2.set_xlabel("Time (EST, Dec 13–14)")
    ax2.set_ylabel("Glucose (mg/dL)")
    ax2.legend(loc="lower left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "model_2s_hr_glucose.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
    main()
