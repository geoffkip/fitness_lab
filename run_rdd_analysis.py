#!/usr/bin/env python3
"""
Regression Discontinuity Design (RDD) Suite on Personal Health Data
===================================================================
Estimates local average treatment effects (LATE) at sharp behavioral/physiological
cutoffs using local linear regression with a triangular kernel and HC1 robust SEs.

Tests:
  1. WHOOP Green UI Flip (recovery_score >= 67) -> same-day day_strain & steps
  2. 7-Hour Sleep Cutoff (sleep_hrs >= 7.0)     -> same-morning recovery_score & hrv_rmssd_ms
  3. High Strain Cutoff  (day_strain >= 14.0)   -> next-day recovery_score & hrv_rmssd_ms
  4. 10k Steps Goal      (steps >= 10000)       -> next-day recovery_score & hrv_rmssd_ms

Also runs:
  - Bandwidth sensitivity (narrow / main / wide)
  - Density / bunching test around each cutoff (binomial test on narrow window)
  - Placebo cutoff check on the primary behavioral RDD (recovery_score = 55, 78)
"""

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.5,
})


def load_data():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    w = pd.read_sql(
        "SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, "
        "day_strain, sleep_duration_min FROM daily_whoop ORDER BY date",
        conn,
    )
    g = pd.read_sql("SELECT date, steps FROM daily_google", conn)
    conn.close()
    df = w.merge(g, on="date", how="left")
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt").reset_index(drop=True)
    df["sleep_hrs"] = df["sleep_duration_min"] / 60.0

    # Ensure "next day" is strictly consecutive calendar day
    next_df = df[["dt", "recovery_score", "hrv_rmssd_ms"]].copy()
    next_df["dt"] = next_df["dt"] - pd.Timedelta(days=1)
    next_df = next_df.rename(columns={
        "recovery_score": "next_rec",
        "hrv_rmssd_ms": "next_hrv",
    })
    df = df.merge(next_df, on="dt", how="left")
    return df


def local_linear_rdd(df, x_col, y_col, cutoff, bw):
    """Sharp RDD via WLS local linear regression with triangular kernel and HC1 SEs."""
    sub = df[[x_col, y_col]].dropna().copy()
    xc = sub[x_col].values - cutoff
    mask = np.abs(xc) <= bw
    xc = xc[mask]
    y = sub[y_col].values[mask]
    treat = (xc >= 0).astype(float)

    n_left = int((treat == 0).sum())
    n_right = int((treat == 1).sum())
    if n_left < 15 or n_right < 15:
        return None

    # Triangular kernel weights (strictly positive inside bw)
    w = np.maximum(1.0 - np.abs(xc) / (bw * 1.0001), 1e-6)

    # y = b0 + tau*D + b1*xc + b2*(D*xc) + e
    X = np.column_stack([np.ones_like(xc), treat, xc, treat * xc])
    model = sm.WLS(y, X, weights=w).fit(cov_type="HC1")

    tau = float(model.params[1])
    se = float(model.bse[1])
    pval = float(model.pvalues[1])
    ci_lo, ci_hi = float(model.conf_int()[1][0]), float(model.conf_int()[1][1])
    return {
        "cutoff": cutoff,
        "bw": bw,
        "n_left": n_left,
        "n_right": n_right,
        "tau": tau,
        "se": se,
        "p": pval,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "params": model.params,
        "sub_xc": xc,
        "sub_y": y,
        "sub_treat": treat,
    }


def bunching_test(df, x_col, cutoff, half_win):
    """Simple McCrary-style density check via exact binomial test around cutoff."""
    s = df[x_col].dropna().values
    n_below = int(((s >= cutoff - half_win) & (s < cutoff)).sum())
    n_above = int(((s >= cutoff) & (s < cutoff + half_win)).sum())
    tot = n_below + n_above
    if tot == 0:
        return n_below, n_above, 1.0
    p = float(stats.binomtest(n_above, tot, 0.5).pvalue)
    return n_below, n_above, p


def plot_rdd_panel(ax, res, title, x_label, y_label, unit="", accent="#38bdf8", bins_per_side=8):
    xc = res["sub_xc"] + res["cutoff"]
    y = res["sub_y"]
    bw = res["bw"]
    c = res["cutoff"]
    params = res["params"]

    # Raw points (subtle)
    ax.scatter(xc, y, s=10, alpha=0.18, color="#94a3b8", edgecolors="none", zorder=1)

    # Binned means on each side
    left_edges = np.linspace(c - bw, c, bins_per_side + 1)
    right_edges = np.linspace(c, c + bw, bins_per_side + 1)
    for edges, col in [(left_edges, "#f59e0b"), (right_edges, accent)]:
        bx, by, bse = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            if hi == c:
                m = (xc >= lo) & (xc < hi)
            elif lo == c:
                m = (xc >= lo) & (xc <= hi)
            else:
                m = (xc >= lo) & (xc < hi)
            if m.sum() >= 3:
                bx.append(xc[m].mean())
                by.append(y[m].mean())
                bse.append(y[m].std(ddof=1) / np.sqrt(m.sum()))
        if bx:
            ax.errorbar(
                bx, by, yerr=bse, fmt="o", color=col, markersize=5.5,
                elinewidth=1.2, capsize=2.5, zorder=3,
                label="Below cutoff" if col == "#f59e0b" else "At/above cutoff",
            )

    # Fitted local linear lines
    xl = np.linspace(-bw, 0, 50)
    xr = np.linspace(0, bw, 50)
    yl = params[0] + params[2] * xl
    yr = params[0] + params[1] + (params[2] + params[3]) * xr
    ax.plot(xl + c, yl, color="#f59e0b", linewidth=2.2, zorder=4)
    ax.plot(xr + c, yr, color=accent, linewidth=2.2, zorder=4)

    # Cutoff line
    ax.axvline(c, color="#f87171", linestyle="--", linewidth=1.4, alpha=0.9, zorder=2)

    # Annotation box
    sig = "p < 0.05" if res["p"] < 0.05 else "n.s."
    txt = (
        f"Jump τ = {res['tau']:+.2f}{unit} (SE {res['se']:.2f})\n"
        f"95% CI [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}]\n"
        f"p = {res['p']:.4f} ({sig}) | n={res['n_left']}/{res['n_right']}"
    )
    ax.text(
        0.03, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.2, color="#f8fafc",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f1117", edgecolor="#334155", alpha=0.92),
    )

    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")


def main():
    df = load_data()
    print("=" * 94)
    print("REGRESSION DISCONTINUITY DESIGN (RDD) — LOCAL LINEAR, TRIANGULAR KERNEL, HC1 ROBUST SE")
    print("=" * 94)
    print(f"Dataset: {len(df)} days ({df['date'].min()} to {df['date'].max()})")

    # (name, x_col, y_col, cutoff, bws [narrow, main, wide], unit, bunch_win)
    specs = [
        ("WHOOP Green Flip -> Same-Day Strain", "recovery_score", "day_strain", 67.0, [8, 15, 22], "", 3.0),
        ("WHOOP Green Flip -> Same-Day Steps",  "recovery_score", "steps",      67.0, [8, 15, 22], " steps", 3.0),
        ("Sleep >= 7.0h -> Same-Day Recovery",  "sleep_hrs",      "recovery_score", 7.0, [0.5, 1.0, 1.5], "%", 0.25),
        ("Sleep >= 7.0h -> Same-Day HRV",       "sleep_hrs",      "hrv_rmssd_ms",   7.0, [0.5, 1.0, 1.5], " ms", 0.25),
        ("Strain >= 14.0 -> Next-Day Recovery", "day_strain",     "next_rec",       14.0, [2.0, 3.5, 5.0], "%", 1.0),
        ("Strain >= 14.0 -> Next-Day HRV",      "day_strain",     "next_hrv",       14.0, [2.0, 3.5, 5.0], " ms", 1.0),
        ("Steps >= 10k -> Next-Day Recovery",   "steps",          "next_rec",       10000.0, [1500, 3000, 4500], "%", 1000.0),
        ("Steps >= 10k -> Next-Day HRV",        "steps",          "next_hrv",       10000.0, [1500, 3000, 4500], " ms", 1000.0),
    ]

    main_results = {}
    for name, xc, yc, cut, bws, unit, bwin in specs:
        print(f"\n--- {name} (cutoff = {cut:g}) ---")
        for i, bw in enumerate(bws):
            tag = ["narrow", "MAIN  ", "wide  "][i]
            res = local_linear_rdd(df, xc, yc, cut, bw)
            if res is None:
                print(f"  [{tag} bw=±{bw:g}] insufficient data near cutoff")
                continue
            print(
                f"  [{tag} bw=±{bw:g}] n={res['n_left']:3d}L/{res['n_right']:3d}R | "
                f"τ = {res['tau']:+8.2f}{unit} (SE {res['se']:.2f}) | "
                f"95% CI [{res['ci_lo']:+.2f}, {res['ci_hi']:+.2f}] | p = {res['p']:.4f}"
            )
            if i == 1:
                main_results[name] = res

    print("\n" + "=" * 94)
    print("DENSITY / BUNCHING CHECK AROUND CUTOFFS (Binomial Test, H0: 50/50 split)")
    print("=" * 94)
    seen = set()
    for name, xc, yc, cut, bws, unit, bwin in specs:
        key = (xc, cut)
        if key in seen:
            continue
        seen.add(key)
        nb, na, bp = bunching_test(df, xc, cut, bwin)
        flag = "BUNCHING/SKEW" if bp < 0.05 else "smooth"
        print(f"  {xc:15s} @ {cut:7g} (±{bwin:g}): {nb:3d} below / {na:3d} above | p={bp:.4f} [{flag}]")

    print("\n" + "=" * 94)
    print("PLACEBO CUTOFF CHECK — WHOOP Recovery Score -> Same-Day Strain (bw=±12)")
    print("=" * 94)
    for pc in [55.0, 67.0, 78.0]:
        res = local_linear_rdd(df, "recovery_score", "day_strain", pc, 12.0)
        label = "REAL CUTOFF" if pc == 67.0 else "placebo    "
        if res:
            print(
                f"  [{label}] cutoff={pc:4.0f}: n={res['n_left']:3d}L/{res['n_right']:3d}R | "
                f"τ = {res['tau']:+.2f} (SE {res['se']:.2f}) | p = {res['p']:.4f}"
            )

    # Save 2x2 plot for the 4 headline cutoffs
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    fig.suptitle(
        "Regression Discontinuity Design (RDD): Sharp Cutoff Effects in Your Health Data",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    plot_specs = [
        ("WHOOP Green Flip -> Same-Day Strain", "Recovery Score (%) — UI turns Green at 67", "Same-Day WHOOP Strain", "", "#22c55e"),
        ("Sleep >= 7.0h -> Same-Day Recovery",  "Sleep Duration (hours)", "Same-Morning Recovery (%)", "%", "#38bdf8"),
        ("Strain >= 14.0 -> Next-Day Recovery", "WHOOP Day Strain", "Next-Day Recovery (%)", "%", "#a78bfa"),
        ("Steps >= 10k -> Next-Day Recovery",   "Daily Steps", "Next-Day Recovery (%)", "%", "#34d399"),
    ]
    for ax, (key, xl, yl, unit, col) in zip(axes.flat, plot_specs):
        if key in main_results:
            plot_rdd_panel(ax, main_results[key], key, xl, yl, unit=unit, accent=col)
        else:
            ax.set_title(f"{key} (insufficient data)")

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "rdd_analysis.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
    main()
