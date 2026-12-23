#!/usr/bin/env python3
"""
Health Marketing Mix Modeling (MMM): Adstock + Saturation + Budget Optimizer
=============================================================================
Applies classic MMM math (Geometric Adstock carryover + Hill/Michaelis-Menten
diminishing-returns saturation + Ridge regression + SLSQP budget optimizer)
directly to personal training & recovery data in health.db:

  1. Weekly Fitness MMM (2020-2026): KPI = Garmin VO2 Max
     Channels: Running, Cycling, Strength, Walking (hours/week) + Seasonality
  2. Daily Recovery MMM (2022-2026): KPI = WHOOP Recovery Score (%)
     Channels: Running, Cycling, Strength, Walking (hrs/day) + Sleep (>6h) + Seasonality
  3. Training Budget Optimizer: Optimal split of a 6.0 hr/wk training budget
     to maximize predicted VO2 Max under diminishing returns, vs. actual 2026 mix.
"""

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)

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


def geometric_adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    """Geometric carryover: a_t = x_t + alpha * a_{t-1} (normalized by 1-alpha to preserve scale)."""
    out = np.zeros_like(x, dtype=np.float64)
    if len(x) == 0:
        return out
    out[0] = x[0]
    for t in range(1, len(x)):
        out[t] = x[t] + alpha * out[t - 1]
    return out * (1.0 - alpha)


def hill_saturation(x: np.ndarray, k: float, s: float = 1.0) -> np.ndarray:
    """Hill diminishing-returns curve in [0, 1): x^s / (k^s + x^s)."""
    x_pos = np.maximum(x, 0.0)
    xs = x_pos ** s
    ks = max(k, 1e-6) ** s
    return xs / (ks + xs)


def load_panels():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    acts = pd.read_sql(
        """
        SELECT date, source, activity_type, duration_min
        FROM activities
        WHERE duration_min IS NOT NULL AND duration_min >= 5
          AND date >= '2020-01-01' AND date <= '2026-12-22'
        ORDER BY date
        """,
        conn,
    )
    dg = pd.read_sql(
        "SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL AND date >= '2020-01-01' ORDER BY date",
        conn,
    )
    dw = pd.read_sql(
        """
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, sleep_duration_min / 60.0 AS sleep_hrs
        FROM daily_whoop WHERE date >= '2022-10-17' AND date <= '2026-12-22' ORDER BY date
        """,
        conn,
    )
    conn.close()

    # Classify modality cleanly
    def map_mod(at):
        s = str(at).lower()
        if "run" in s:
            return "running"
        if "cycl" in s or "bik" in s or "spin" in s:
            return "cycling"
        if "weight" in s or "strength" in s or "functional" in s:
            return "strength"
        if "walk" in s or "hik" in s or "ruck" in s:
            return "walking"
        return None

    acts["mod"] = acts["activity_type"].apply(map_mod)
    acts = acts.dropna(subset=["mod"]).copy()
    # Deduplicate overlapping Garmin/WHOOP/Google entries by taking max duration per (date, mod)
    ad = acts.groupby(["date", "mod"], as_index=False)["duration_min"].max()
    piv = ad.pivot(index="date", columns="mod", values="duration_min").fillna(0.0) / 60.0  # hours
    for c in ["running", "cycling", "strength", "walking"]:
        if c not in piv.columns:
            piv[c] = 0.0

    # Daily panel aligned to WHOOP dates
    full_idx = pd.date_range("2020-01-01", "2026-12-22", freq="D").strftime("%Y-%m-%d")
    daily_full = pd.DataFrame(index=full_idx).join(piv[["running", "cycling", "strength", "walking"]]).fillna(0.0)
    daily_full = daily_full.join(dg.set_index("date")).join(dw.set_index("date"))
    daily_full.index.name = "date"
    daily_full = daily_full.reset_index()
    daily_full["dt"] = pd.to_datetime(daily_full["date"])
    doy = daily_full["dt"].dt.dayofyear.astype(float)
    daily_full["sin1"] = np.sin(2 * np.pi * doy / 365.25)
    daily_full["cos1"] = np.cos(2 * np.pi * doy / 365.25)

    # Weekly panel (Monday-anchored)
    daily_full["wk"] = daily_full["dt"].dt.to_period("W").astype(str)
    weekly = daily_full.groupby("wk", as_index=False).agg(
        dt=("dt", "min"),
        running=("running", "sum"),
        cycling=("cycling", "sum"),
        strength=("strength", "sum"),
        walking=("walking", "sum"),
        vo2_max=("vo2_max", "mean"),
        rhr_bpm=("rhr_bpm", "mean"),
    ).sort_values("dt").reset_index(drop=True)
    wdoy = weekly["dt"].dt.dayofyear.astype(float)
    weekly["sin1"] = np.sin(2 * np.pi * wdoy / 365.25)
    weekly["cos1"] = np.cos(2 * np.pi * wdoy / 365.25)
    return daily_full, weekly


def fit_mmm(df, y_col, channels, alpha_bounds, k_mults=(0.4, 0.8, 1.5, 2.5), ridge_alpha=1.0, hill_s=1.2, positive_coefs=None):
    """
    Fits geometric adstock (alpha) + Hill saturation (k) per channel using
    coordinate search + Ridge regression on observed y rows (adstock runs on full
    uninterrupted time series so carryover is exact!).
    """
    y = df[y_col].values.astype(np.float64)
    obs = np.isfinite(y)
    # Initialize alphas at midpoint of each channel's bound
    alphas = {c: 0.5 * (alpha_bounds[c][0] + alpha_bounds[c][1]) for c in channels}
    ks = {}
    for c in channels:
        nz = df[c].values[df[c].values > 0]
        med = float(np.median(nz)) if len(nz) else 1.0
        ks[c] = med * 1.0

    def build_X(cur_alphas, cur_ks):
        cols = []
        for c in channels:
            ad = geometric_adstock(df[c].values.astype(np.float64), cur_alphas[c])
            sat = hill_saturation(ad, cur_ks[c], s=hill_s)
            cols.append(sat)
        cols.append(df["sin1"].values.astype(np.float64))
        cols.append(df["cos1"].values.astype(np.float64))
        return np.column_stack(cols)

    def score_params(cur_alphas, cur_ks):
        X = build_X(cur_alphas, cur_ks)
        # Positive constraint check if requested
        m = Ridge(alpha=ridge_alpha).fit(X[obs], y[obs])
        pred = m.predict(X[obs])
        pen = 0.0
        if positive_coefs:
            for i, c in enumerate(channels):
                if c in positive_coefs and m.coef_[i] < 0:
                    pen += 100.0 * (m.coef_[i] ** 2)
        return float(np.mean((y[obs] - pred) ** 2)) + pen, m, X

    # 2 passes of coordinate search over (alpha, k) per channel
    for _ in range(2):
        for c in channels:
            a_lo, a_hi = alpha_bounds[c]
            a_grid = np.linspace(a_lo, a_hi, 7)
            nz = df[c].values[df[c].values > 0]
            med = float(np.median(nz)) if len(nz) else 1.0
            best_loss = 1e18
            best_pair = (alphas[c], ks[c])
            for a_cand in a_grid:
                for km in k_mults:
                    k_cand = max(med * km, 0.05)
                    ta = dict(alphas); ta[c] = float(a_cand)
                    tk = dict(ks); tk[c] = float(k_cand)
                    loss, _, _ = score_params(ta, tk)
                    if loss < best_loss:
                        best_loss = loss
                        best_pair = (float(a_cand), float(k_cand))
            alphas[c], ks[c] = best_pair

    _, model, X = score_params(alphas, ks)
    pred_obs = model.predict(X[obs])
    r2 = r2_score(y[obs], pred_obs)
    mae = mean_absolute_error(y[obs], pred_obs)

    # Contributions on observed period
    contribs = {}
    for i, c in enumerate(channels):
        contribs[c] = model.coef_[i] * X[obs, i]
    contribs["seasonality"] = model.coef_[-2] * X[obs, -2] + model.coef_[-1] * X[obs, -1]
    contribs["baseline"] = np.full(int(obs.sum()), model.intercept_)

    return {
        "model": model,
        "alphas": alphas,
        "ks": ks,
        "hill_s": hill_s,
        "r2": r2,
        "mae": mae,
        "n_obs": int(obs.sum()),
        "obs_mask": obs,
        "y_obs": y[obs],
        "pred_obs": pred_obs,
        "contribs": contribs,
        "coefs": {c: float(model.coef_[i]) for i, c in enumerate(channels)},
        "intercept": float(model.intercept_),
        "channels": channels,
    }


def optimize_budget(fit, budget_hrs=6.0):
    """SLSQP optimizer maximizing predicted VO2 Max under fixed weekly training hours."""
    ch = fit["channels"]
    # Steady-state adstock for constant weekly input x is x itself (since normalized by 1-alpha)
    def neg_gain(x):
        val = 0.0
        for i, c in enumerate(ch):
            val += fit["coefs"][c] * float(hill_saturation(np.array([x[i]]), fit["ks"][c], fit["hill_s"])[0])
        return -val

    bounds = [(0.0, budget_hrs)] * len(ch)
    cons = [{"type": "eq", "fun": lambda x: np.sum(x) - budget_hrs}]
    x0 = np.full(len(ch), budget_hrs / len(ch))
    res = minimize(neg_gain, x0, method="SLSQP", bounds=bounds, constraints=cons)
    return dict(zip(ch, res.x)), -float(res.fun)


def print_mmm_summary(title, fit, unit, period_unit):
    print("=" * 94)
    print(title)
    print("=" * 94)
    print(f"  Observed {period_unit}s: {fit['n_obs']} | R² = {fit['r2']:.3f} | MAE = {fit['mae']:.3f}{unit} | Baseline = {fit['intercept']:.2f}{unit}")
    print(f"\n  {'Channel':10s} | {'Adstock α':>9s} | {'Half-Life':>11s} | {'Sat k':>7s} | {'Beta':>8s} | {'Avg Contrib':>12s}")
    for c in fit["channels"]:
        a = fit["alphas"][c]
        hl = -np.log(2) / np.log(max(a, 1e-6)) if a > 0.01 else 0.0
        avg_c = float(np.mean(fit["contribs"][c]))
        print(f"  {c:10s} | {a:9.2f} | {hl:6.1f} {period_unit[:2]}s | {fit['ks'][c]:6.2f}h | {fit['coefs'][c]:+8.3f} | {avg_c:+9.3f}{unit}")
    avg_s = float(np.mean(fit["contribs"]["seasonality"]))
    print(f"  {'season':10s} | {'—':>9s} | {'—':>11s} | {'—':>7s} | {'—':>8s} | {avg_s:+9.3f}{unit}")


def make_plot(daily, weekly, w_fit, d_fit, opt_mix, actual_2026_mix):
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))
    fig.suptitle(
        "Health Marketing Mix Model (MMM): Adstock, Saturation, Contribution & Optimal Weekly Split",
        fontsize=12.6, fontweight="bold", y=0.98,
    )

    ch_colors = {
        "running": "#22c55e",
        "cycling": "#38bdf8",
        "strength": "#a78bfa",
        "walking": "#f59e0b",
        "sleep_ex": "#14b8a6",
    }

    # Panel 1: Weekly VO2 Max Actual vs MMM Fit
    ax = axes[0, 0]
    w_dts = weekly.loc[w_fit["obs_mask"], "dt"]
    ax.plot(w_dts, w_fit["y_obs"], "o", color="#94a3b8", markersize=3.2, alpha=0.55, label="Actual Garmin VO2 Max")
    ax.plot(w_dts, w_fit["pred_obs"], "-", color="#22c55e", linewidth=2.0, label=f"MMM Fit (R²={w_fit['r2']:.2f}, MAE={w_fit['mae']:.2f})")
    ax.set_ylabel("Garmin VO2 Max")
    ax.set_title("1. Weekly VO2 Max MMM: Actual vs. Predicted (2020–2026)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 2: Hill Saturation Curves (Weekly VO2 Max contribution vs hrs/week)
    ax = axes[0, 1]
    xg = np.linspace(0, 6.0, 120)
    for c in w_fit["channels"]:
        yg = w_fit["coefs"][c] * hill_saturation(xg, w_fit["ks"][c], w_fit["hill_s"])
        ax.plot(xg, yg, linewidth=2.2, color=ch_colors[c],
                label=f"{c.title()} (α={w_fit['alphas'][c]:.2f}, k={w_fit['ks'][c]:.2f}h)")
    ax.axhline(0, color="#e2e8f0", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.set_xlabel("Steady Weekly Input (hours / week)")
    ax.set_ylabel("Marginal VO2 Max Lift (points)")
    ax.set_title("2. Hill Diminishing-Returns Saturation Curves (VO2 Max)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 3: Contribution Decomposition (Daily Recovery MMM vs Avg)
    ax = axes[1, 0]
    items = d_fit["channels"] + ["seasonality"]
    lbls = ["Run", "Cycle", "Strength", "Walk", "Sleep >6h", "Season"]
    vals = [float(np.mean(d_fit["contribs"][k])) for k in items]
    cols = ["#f87171" if v < 0 else "#22c55e" for v in vals]
    xp = np.arange(len(lbls))
    bars = ax.bar(xp, vals, color=cols, alpha=0.88, edgecolor="#0f1117")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.25 if v >= 0 else -0.65), f"{v:+.2f}%",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=7.8, color="#f8fafc")
    ax.axhline(0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xp)
    ax.set_xticklabels(lbls, fontsize=8.4)
    ax.set_ylabel("Avg Daily Recovery Contribution (%)")
    ax.set_title(f"3. Daily Recovery MMM Channel Attribution (n={d_fit['n_obs']}, R²={d_fit['r2']:.2f})", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.4)

    # Panel 4: Weekly Training Budget Optimizer (6.0 hrs/wk) vs Actual 2026 Avg Mix
    ax = axes[1, 1]
    ch = w_fit["channels"]
    xp = np.arange(len(ch))
    w_bar = 0.35
    act_vals = [actual_2026_mix[c] for c in ch]
    opt_vals = [opt_mix[c] for c in ch]
    b1 = ax.bar(xp - w_bar / 2, act_vals, width=w_bar, color="#38bdf8", label="Actual 2026 Avg (hrs/wk)")
    b2 = ax.bar(xp + w_bar / 2, opt_vals, width=w_bar, color="#22c55e", label="MMM Optimal 6h/wk Mix")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.8, color="#f8fafc")
    ax.set_xticks(xp)
    ax.set_xticklabels([c.title() for c in ch])
    ax.set_ylabel("Hours / Week")
    ax.set_ylim(0, max(max(act_vals), max(opt_vals)) + 0.65)
    ax.set_title("4. MMM Budget Optimizer (6.0 hrs/wk) vs. Actual 2026 Mix", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, axis="y", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "health_mmm_suite.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


def main():
    daily, weekly = load_panels()
    daily["sleep_ex"] = np.maximum(daily["sleep_hrs"].fillna(6.0) - 6.0, 0.0)

    # 1. Weekly Fitness MMM (Garmin VO2 Max, 2020-2026)
    w_channels = ["running", "cycling", "strength", "walking"]
    w_bounds = {
        "running": (0.45, 0.90),
        "cycling": (0.30, 0.85),
        "strength": (0.20, 0.80),
        "walking": (0.15, 0.75),
    }
    w_fit = fit_mmm(weekly, "vo2_max", w_channels, w_bounds, k_mults=(0.4, 0.8, 1.4, 2.2), ridge_alpha=1.5, hill_s=1.2)
    print_mmm_summary("1. WEEKLY FITNESS MMM — KPI: GARMIN VO2 MAX (2020–2026)", w_fit, " pts", "week")

    # 2. Daily Recovery MMM (WHOOP Recovery %, 2022-2026)
    d_channels = ["running", "cycling", "strength", "walking", "sleep_ex"]
    d_bounds = {
        "running": (0.10, 0.70),
        "cycling": (0.10, 0.65),
        "strength": (0.10, 0.65),
        "walking": (0.05, 0.55),
        "sleep_ex": (0.05, 0.60),
    }
    d_sub = daily[daily["date"] >= "2022-10-17"].reset_index(drop=True)
    d_fit = fit_mmm(d_sub, "recovery_score", d_channels, d_bounds, k_mults=(0.5, 1.0, 1.8), ridge_alpha=5.0, hill_s=1.2)
    print_mmm_summary("\n2. DAILY RECOVERY MMM — KPI: WHOOP RECOVERY SCORE % (2022–2026)", d_fit, "%", "day")

    # 3. Budget Optimizer (6.0 hrs/wk)
    print("\n" + "=" * 94)
    print("3. TRAINING BUDGET OPTIMIZER (6.0 hrs/week for VO2 Max vs. Actual 2026 Mix)")
    print("=" * 94)
    opt_mix, opt_lift = optimize_budget(w_fit, budget_hrs=6.0)
    w26 = weekly[weekly["dt"] >= "2026-01-01"]
    act_2026 = {c: float(w26[c].mean()) for c in w_channels}
    tot_26 = sum(act_2026.values())
    print(f"  Actual 2026 avg weekly total: {tot_26:.2f} hrs/wk")
    print(f"  {'Channel':10s} | {'Actual 2026 (h/wk)':>18s} | {'MMM Optimal 6h/wk':>17s} | {'Marginal ROI (+0.5h)':>20s}")
    for c in w_channels:
        cur = max(act_2026[c], 0.01)
        mroi = w_fit["coefs"][c] * (
            float(hill_saturation(np.array([cur + 0.5]), w_fit["ks"][c], w_fit["hill_s"])[0])
            - float(hill_saturation(np.array([cur]), w_fit["ks"][c], w_fit["hill_s"])[0])
        )
        print(f"  {c:10s} | {act_2026[c]:15.2f} h | {opt_mix[c]:14.2f} h | {mroi:+14.3f} VO2 pts")
    print(f"  Optimal 6.0h/wk predicted VO2 lift above baseline: {opt_lift:+.2f} pts")

    make_plot(daily, weekly, w_fit, d_fit, opt_mix, act_2026)


if __name__ == "__main__":
    main()
