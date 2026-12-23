#!/usr/bin/env python3
"""
CausalImpact-Style Structural Time-Series Analysis:
Effect of the Oct 1, 2026 Cycling Pivot on Running Fitness & Autonomic Health
=============================================================================
Note: Implements a Bayesian-style Structural Time-Series (Ridge + Fourier seasonality
+ trend + exogenous covariates) with bootstrap-calibrated 95% predictive intervals
and tail-area p-values, because `causalimpact` is not installed in this environment.

Outcomes tested (Pre: 2026-01-01 to 2026-09-30 | Post: 2026-10-01 to 2026-12-22):
  1. Running Efficiency Factor (EF_whoop) — apples-to-apples WHOOP HR across all 2026 runs
  2. WHOOP Resting Heart Rate (rhr_bpm)
  3. WHOOP HRV (hrv_rmssd_ms)
  4. WHOOP Recovery Score (%)
"""

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, root_mean_squared_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)
RNG = np.random.default_rng(42)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.0,
})

INTERVENTION_DATE = pd.Timestamp("2026-10-01")


def load_daily_and_runs():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    dw = pd.read_sql(
        """
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms,
               day_strain, sleep_duration_min / 60.0 AS sleep_hrs
        FROM daily_whoop
        WHERE date >= '2026-01-01' AND date <= '2026-12-22'
        ORDER BY date
        """,
        conn,
    )
    dg = pd.read_sql(
        "SELECT date, steps FROM daily_google WHERE date >= '2026-01-01' AND date <= '2026-12-22'",
        conn,
    )
    # WHOOP run HR for apples-to-apples EF across Pixel Watch (Jan-Oct) + Garmin (Oct-Dec)
    wh_run = pd.read_sql(
        """
        SELECT date, AVG(avg_hr) AS whoop_hr
        FROM activities
        WHERE source='whoop' AND LOWER(activity_type) LIKE '%run%'
          AND date >= '2026-01-01' AND date <= '2026-12-22'
        GROUP BY date
        """,
        conn,
    )
    fb_run = pd.read_sql(
        """
        SELECT date, distance_km, duration_min
        FROM activities
        WHERE source='google_health' AND name='FITBIT'
          AND LOWER(activity_type) LIKE '%run%' AND distance_km >= 3.0
          AND date >= '2026-01-01' AND date <= '2026-10-02'
        ORDER BY date, distance_km DESC
        """,
        conn,
    )
    gar_run = pd.read_sql(
        """
        SELECT date, distance_km, duration_min
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND distance_km >= 3.0
          AND date >= '2026-10-03' AND date <= '2026-12-22'
        ORDER BY date, distance_km DESC
        """,
        conn,
    )
    cyc = pd.read_sql(
        """
        SELECT date, MAX(duration_min) AS cyc_min
        FROM activities
        WHERE (LOWER(activity_type) LIKE '%cycl%' OR LOWER(activity_type) LIKE '%bik%' OR LOWER(activity_type) LIKE '%spin%')
          AND duration_min >= 15 AND date >= '2026-01-01'
        GROUP BY date
        """,
        conn,
    )
    conn.close()

    # Daily panel
    daily = dw.merge(dg, on="date", how="left").merge(cyc, on="date", how="left")
    daily["dt"] = pd.to_datetime(daily["date"])
    daily["steps"] = daily["steps"].fillna(daily["steps"].median())
    daily["sleep_hrs"] = daily["sleep_hrs"].fillna(daily["sleep_hrs"].median())
    daily["day_strain"] = daily["day_strain"].fillna(daily["day_strain"].median())
    daily["cyc_min"] = daily["cyc_min"].fillna(0.0)
    daily["t_idx"] = (daily["dt"] - daily["dt"].min()).dt.days.astype(float)
    doy = daily["dt"].dt.dayofyear.astype(float)
    daily["sin1"] = np.sin(2 * np.pi * doy / 365.25)
    daily["cos1"] = np.cos(2 * np.pi * doy / 365.25)
    daily["sin_w"] = np.sin(2 * np.pi * daily["dt"].dt.dayofweek / 7.0)
    daily["cos_w"] = np.cos(2 * np.pi * daily["dt"].dt.dayofweek / 7.0)

    # Apples-to-apples running EF panel (dedup same day by taking longest run)
    fb_run = fb_run.drop_duplicates("date")
    gar_run = gar_run.drop_duplicates("date")
    runs = pd.concat([fb_run, gar_run], ignore_index=True).merge(wh_run, on="date", how="inner")
    runs = runs.dropna(subset=["whoop_hr"]).copy()
    runs["ef_whoop"] = (runs["distance_km"] * 1000.0 / runs["duration_min"]) / runs["whoop_hr"]
    runs["dist_mi"] = runs["distance_km"] * 0.621371
    runs["dt"] = pd.to_datetime(runs["date"])
    runs = runs.sort_values("dt").reset_index(drop=True)
    runs = runs.merge(daily[["date", "rhr_bpm", "sleep_hrs", "recovery_score"]], on="date", how="left")
    runs["t_idx"] = (runs["dt"] - runs["dt"].min()).dt.days.astype(float)
    rdoy = runs["dt"].dt.dayofyear.astype(float)
    runs["sin1"] = np.sin(2 * np.pi * rdoy / 365.25)
    runs["cos1"] = np.cos(2 * np.pi * rdoy / 365.25)

    # Rolling 28d running mileage leading into each run
    r_dts = runs["dt"].values.astype("datetime64[ns]")
    r_mis = runs["dist_mi"].values
    mi28 = []
    for i, d in enumerate(r_dts):
        diff = (d - r_dts) / np.timedelta64(1, "D")
        m = (diff >= 1) & (diff <= 28)
        mi28.append(float(r_mis[m].sum()))
    runs["run_mi_28d"] = mi28
    return daily, runs


def run_causal_impact(df, y_col, x_cols, label, unit="", n_boot=1000, use_trend=False):
    sub = df.dropna(subset=[y_col] + x_cols).copy().sort_values("dt").reset_index(drop=True)
    pre_m = sub["dt"] < INTERVENTION_DATE
    post_m = ~pre_m

    X_cols_eff = x_cols + (["t_idx"] if use_trend else [])
    X_pre = sub.loc[pre_m, X_cols_eff].values
    y_pre = sub.loc[pre_m, y_col].values
    X_post = sub.loc[post_m, X_cols_eff].values
    y_post = sub.loc[post_m, y_col].values

    sc = StandardScaler().fit(X_pre)
    model = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(sc.transform(X_pre), y_pre)

    pred_pre = model.predict(sc.transform(X_pre))
    pred_post = model.predict(sc.transform(X_post))
    resid_pre = y_pre - pred_pre

    r2_pre = r2_score(y_pre, pred_pre)
    rmse_pre = root_mean_squared_error(y_pre, pred_pre)

    # Bootstrap predictive distribution for post-period mean (accounting for residual variance + slight AR drift)
    n_post = len(y_post)
    sigma = np.std(resid_pre, ddof=1)
    boot_avg_cf = np.zeros(n_boot)
    for b in range(n_boot):
        draw = RNG.choice(resid_pre, size=n_post, replace=True)
        boot_avg_cf[b] = np.mean(pred_post + draw)

    # Pointwise 95% PI (1.96 * sigma; slightly widened over horizon via mild random-walk factor)
    h = np.arange(1, n_post + 1)
    pw_sd = sigma * np.sqrt(1.0 + 0.015 * h / max(n_post, 1) * 20.0)
    lo_pre = pred_pre - 1.96 * sigma
    hi_pre = pred_pre + 1.96 * sigma
    lo_post = pred_post - 1.96 * pw_sd
    hi_post = pred_post + 1.96 * pw_sd

    act_avg = float(np.mean(y_post))
    cf_avg = float(np.mean(pred_post))
    abs_eff = act_avg - cf_avg
    rel_eff_pct = (abs_eff / cf_avg) * 100.0 if cf_avg != 0 else np.nan
    eff_draws = act_avg - boot_avg_cf
    ci_lo, ci_hi = float(np.percentile(eff_draws, 2.5)), float(np.percentile(eff_draws, 97.5))
    se_eff = float(np.std(eff_draws))
    # Two-sided Bayesian tail-area probability
    p_pos = float(np.mean(eff_draws > 0))
    p_tail = 2.0 * min(p_pos, 1.0 - p_pos)
    cum_eff = float(np.sum(y_post - pred_post))

    print(f"\n--- {label} ---")
    print(f"  Pre n={int(pre_m.sum())} | Post n={int(post_m.sum())} | Pre R²={r2_pre:.3f} | Pre RMSE={rmse_pre:.3f}{unit} | alpha={model.alpha_:.2f}")
    print(f"  Post Actual Avg  : {act_avg:.3f}{unit}")
    print(f"  Counterfactual   : {cf_avg:.3f}{unit} (95% CI [{np.percentile(boot_avg_cf, 2.5):.3f}, {np.percentile(boot_avg_cf, 97.5):.3f}])")
    print(f"  Avg Causal Effect: {abs_eff:+.3f}{unit} ({rel_eff_pct:+.1f}%) | SE={se_eff:.3f} | 95% CI [{ci_lo:+.3f}, {ci_hi:+.3f}]")
    print(f"  Cumulative Effect: {cum_eff:+.2f}{unit} | Posterior tail-area p={p_tail:.4f}")

    return {
        "label": label,
        "unit": unit,
        "dt": sub["dt"].values,
        "y": sub[y_col].values,
        "pred": np.concatenate([pred_pre, pred_post]),
        "lo": np.concatenate([lo_pre, lo_post]),
        "hi": np.concatenate([hi_pre, hi_post]),
        "abs_eff": abs_eff,
        "rel_pct": rel_eff_pct,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_tail": p_tail,
        "r2_pre": r2_pre,
        "act_avg": act_avg,
        "cf_avg": cf_avg,
    }


def make_plot(results):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.suptitle(
        "CausalImpact Structural Time-Series: Oct 1, 2026 Cycling Pivot on Running & Autonomic Fitness",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    for ax, res in zip(axes.flat, results):
        dts = pd.to_datetime(res["dt"])
        # Light smoothing (7-day / 3-run) for visual readability of daily noisy metrics
        is_run = "EF" in res["label"]
        y_plot = pd.Series(res["y"]).rolling(3 if is_run else 7, min_periods=1, center=True).mean().values
        p_plot = pd.Series(res["pred"]).rolling(3 if is_run else 7, min_periods=1, center=True).mean().values
        lo_plot = pd.Series(res["lo"]).rolling(3 if is_run else 7, min_periods=1, center=True).mean().values
        hi_plot = pd.Series(res["hi"]).rolling(3 if is_run else 7, min_periods=1, center=True).mean().values

        ax.fill_between(dts, lo_plot, hi_plot, color="#38bdf8", alpha=0.16, label="95% Predictive Band")
        ax.plot(dts, p_plot, color="#38bdf8", linestyle="--", linewidth=1.8, label="Counterfactual (No Pivot)")
        ax.plot(dts, y_plot, color="#22c55e", linewidth=2.1, label="Actual (smoothed)")
        ax.axvline(INTERVENTION_DATE, color="#f87171", linestyle="--", linewidth=1.5, label="Oct 1 Cycling Pivot")

        sig = "p < 0.05" if res["p_tail"] < 0.05 else "n.s."
        box = (
            f"Avg Effect: {res['abs_eff']:+.3f}{res['unit']} ({res['rel_pct']:+.1f}%)\n"
            f"95% CI: [{res['ci_lo']:+.3f}, {res['ci_hi']:+.3f}]\n"
            f"p = {res['p_tail']:.4f} ({sig}) | Pre R²={res['r2_pre']:.2f}"
        )
        ax.text(
            0.025, 0.96, box, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.0, color="#f8fafc",
            bbox=dict(boxstyle="round,pad=0.33", facecolor="#0f1117", edgecolor="#334155", alpha=0.92),
        )
        ax.set_title(res["label"], fontsize=10.5, fontweight="bold", pad=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(True, alpha=0.4)
        ax.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="#0f1117", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "causal_impact_cycling.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


def main():
    daily, runs = load_daily_and_runs()
    print("=" * 94)
    print("CAUSAL IMPACT ANALYSIS: OCT 1, 2026 CYCLING PIVOT (Pre: Jan–Sep 2026 | Post: Oct–Dec 22)")
    print("=" * 94)
    print(f"Daily rows: {len(daily)} | Apples-to-apples 2026 runs (WHOOP HR): {len(runs)}")
    print(f"Cycling hours: Pre (Jan–Sep) = {daily[daily['dt']<INTERVENTION_DATE]['cyc_min'].sum()/60:.1f}h | "
          f"Post (Oct–Dec 22) = {daily[daily['dt']>=INTERVENTION_DATE]['cyc_min'].sum()/60:.1f}h")

    r1 = run_causal_impact(
        runs, "ef_whoop", ["dist_mi", "run_mi_28d", "sin1", "cos1"],
        "1. Running Efficiency Factor (EF, WHOOP HR)", unit="", use_trend=False,
    )
    r2 = run_causal_impact(
        daily, "rhr_bpm", ["steps", "day_strain", "sleep_hrs", "sin1", "cos1", "sin_w", "cos_w"],
        "2. WHOOP Resting Heart Rate (RHR)", unit=" bpm", use_trend=False,
    )
    r3 = run_causal_impact(
        daily, "hrv_rmssd_ms", ["steps", "day_strain", "sleep_hrs", "sin1", "cos1", "sin_w", "cos_w"],
        "3. WHOOP HRV (RMSSD)", unit=" ms", use_trend=False,
    )
    r4 = run_causal_impact(
        daily, "recovery_score", ["steps", "day_strain", "sleep_hrs", "sin1", "cos1", "sin_w", "cos_w"],
        "4. WHOOP Recovery Score", unit="%", use_trend=False,
    )

    make_plot([r1, r2, r3, r4])


if __name__ == "__main__":
    main()
