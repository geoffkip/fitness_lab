#!/usr/bin/env python3
"""
Real Bayesian MCMC MMM using PyMC-Marketing (v1.6.1)
====================================================
Fits pymc_marketing.mmm.MMM with:
  - GeometricAdstock(l_max=8)  (up to 8-week carryover)
  - LogisticSaturation()       (smooth non-negative diminishing returns)
  - yearly_seasonality=2       (annual fitness/temperature Fourier modes)
  - Full MCMC posterior sampling via PyMC NUTS (2 chains x 400 draws)

KPI: Weekly Garmin VO2 Max (2020-03 to 2025-10 contiguous weekly block)
Channels: running, cycling, strength, walking (hours/week)
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import arviz as az
from sklearn.metrics import r2_score, mean_absolute_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

sys.path.insert(0, "/home/antigravity")
from run_health_mmm import load_panels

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
    "font.size": 9.0,
})


def main():
    _, weekly = load_panels()
    # Contiguous weekly block with active Garmin VO2 max readings (2020-03 to 2025-10)
    # Linearly interpolate occasional 1-2 week missing VO2 gaps so weekly date grid is strictly regular
    w = weekly[(weekly["dt"] >= "2020-03-02") & (weekly["dt"] <= "2025-10-13")].copy().reset_index(drop=True)
    obs_raw = w["vo2_max"].notna().values
    w["y"] = w["vo2_max"].interpolate(limit_direction="both")
    channels = ["running", "cycling", "strength", "walking"]

    print("=" * 92)
    print("REAL PYMC-MARKETING (v1.6.1) BAYESIAN MCMC MMM — WEEKLY GARMIN VO2 MAX")
    print("=" * 92)
    print(f"Weekly grid: {len(w)} weeks ({w['dt'].min().date()} to {w['dt'].max().date()}) | "
          f"raw observed VO2 weeks: {int(obs_raw.sum())}")

    X = w[["dt"] + channels].copy()
    y = w["y"].copy()

    mmm = MMM(
        date_column="dt",
        channel_columns=channels,
        target_column="y",
        adstock=GeometricAdstock(l_max=8),
        saturation=LogisticSaturation(),
        yearly_seasonality=2,
    )

    print("Fitting PyMC NUTS sampler (2 chains x 400 draws, tune=400, target_accept=0.90)...")
    mmm.fit(
        X=X,
        y=y,
        draws=400,
        tune=400,
        chains=2,
        target_accept=0.90,
        random_seed=42,
        progressbar=False,
    )

    # Convergence diagnostics
    idata = mmm.idata
    post = idata.posterior
    print("\n--- Posterior Parameter Summary (PyMC-Marketing MCMC) ---")
    var_names = [v for v in ["adstock_alpha", "saturation_beta", "saturation_lam", "intercept_contribution", "y_sigma"] if v in post.data_vars]
    summary = az.summary(idata, var_names=var_names)
    print(summary.round(3).to_string())

    # Extract posterior predictive mean on raw observed weeks
    pp = mmm.sample_posterior_predictive(X=X, extend_idata=False, progressbar=False, random_seed=42)
    y_pred_samples = pp["y"].values
    if y_pred_samples.ndim == 3:
        y_pred_samples = y_pred_samples.reshape(-1, y_pred_samples.shape[-1])
    elif y_pred_samples.ndim == 2 and y_pred_samples.shape[0] == len(y) and y_pred_samples.shape[1] != len(y):
        y_pred_samples = y_pred_samples.T
    if y_pred_samples.mean() < 2.0:
        y_pred_samples = y_pred_samples * float(y.max())
    y_pred_mean = y_pred_samples.mean(axis=0)
    y_lo = np.percentile(y_pred_samples, 5, axis=0)
    y_hi = np.percentile(y_pred_samples, 95, axis=0)

    r2_all = r2_score(y.values, y_pred_mean)
    mae_all = mean_absolute_error(y.values, y_pred_mean)
    r2_obs = r2_score(w.loc[obs_raw, "vo2_max"].values, y_pred_mean[obs_raw])
    mae_obs = mean_absolute_error(w.loc[obs_raw, "vo2_max"].values, y_pred_mean[obs_raw])
    print(f"\nFit Quality (All {len(w)} wks): R² = {r2_all:.3f} | MAE = {mae_all:.3f} pts")
    print(f"Fit Quality (Raw {int(obs_raw.sum())} wks): R² = {r2_obs:.3f} | MAE = {mae_obs:.3f} pts")

    # Channel contributions (in original VO2 scale)
    cc_mean = {}
    cc_hdi = {}
    if "channel_contribution" in post.data_vars:
        cc = post["channel_contribution"].values  # (chains, draws, date, channel)
        cc_flat = cc.reshape(-1, cc.shape[-2], cc.shape[-1])
        # Compute scale factor (in PyMC-Marketing channel_contribution may be scaled by y_max or already original)
        y_scale = float(y.max()) if cc_flat.mean(axis=(0, 1)).sum() < 1.5 else 1.0
        for i, c in enumerate(channels):
            draws_avg = cc_flat[:, :, i].mean(axis=1) * y_scale
            cc_mean[c] = float(draws_avg.mean())
            cc_hdi[c] = (float(np.percentile(draws_avg, 5)), float(np.percentile(draws_avg, 95)))
        print("\n--- Avg Weekly VO2 Max Channel Contribution (90% HDI, Original Scale) ---")
        for c in channels:
            lo, hi = cc_hdi[c]
            print(f"  {c:10s}: {cc_mean[c]:+6.3f} pts  (90% HDI [{lo:+.3f}, {hi:+.3f}])")

    # Adstock alpha & half-lives
    alpha_mean = {}
    if "adstock_alpha" in post.data_vars:
        aa = post["adstock_alpha"].values.reshape(-1, len(channels))
        print("\n--- Learned Adstock Decay α & Half-Life (Weeks) ---")
        for i, c in enumerate(channels):
            am = float(aa[:, i].mean())
            al, ah = float(np.percentile(aa[:, i], 5)), float(np.percentile(aa[:, i], 95))
            hl = -np.log(2) / np.log(max(am, 1e-6))
            alpha_mean[c] = am
            print(f"  {c:10s}: α = {am:.3f} (90% HDI [{al:.3f}, {ah:.3f}]) -> half-life = {hl:.1f} wks")

    # Save 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9))
    fig.suptitle(
        "Real PyMC-Marketing (v1.6.1) Bayesian MCMC MMM — Weekly Garmin VO2 Max (2020–2025)",
        fontsize=12.4, fontweight="bold", y=0.98,
    )

    # Panel 1: Posterior Predictive Fit
    ax = axes[0]
    dts = w["dt"]
    ax.fill_between(dts, y_lo, y_hi, color="#38bdf8", alpha=0.18, label="90% Posterior Pred.")
    ax.plot(dts[obs_raw], w.loc[obs_raw, "vo2_max"], "o", color="#94a3b8", markersize=2.8, alpha=0.65, label="Actual VO2 Max")
    ax.plot(dts, y_pred_mean, "-", color="#22c55e", linewidth=2.0, label=f"Posterior Mean (R²={r2_obs:.2f})")
    ax.set_ylabel("Garmin VO2 Max")
    ax.set_title("1. MCMC Posterior Predictive Fit", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 2: Channel Contributions (90% HDI)
    ax = axes[1]
    if cc_mean:
        xp = np.arange(len(channels))
        vals = [cc_mean[c] for c in channels]
        err_lo = [max(0.0, vals[i] - cc_hdi[c][0]) for i, c in enumerate(channels)]
        err_hi = [max(0.0, cc_hdi[c][1] - vals[i]) for i, c in enumerate(channels)]
        cols = ["#22c55e", "#38bdf8", "#a78bfa", "#f59e0b"]
        bars = ax.bar(xp, vals, yerr=[err_lo, err_hi], color=cols, alpha=0.88, capsize=4, edgecolor="#0f1117")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:+.2f}",
                    ha="center", va="bottom", fontsize=8.0, color="#f8fafc")
        ax.set_xticks(xp)
        ax.set_xticklabels([c.title() for c in channels])
        ax.set_ylabel("Avg VO2 Contribution (pts)")
        ax.set_title("2. Channel Attribution (90% HDI)", fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(True, axis="y", alpha=0.4)

    # Panel 3: Adstock Decay Alpha (90% HDI)
    ax = axes[2]
    if "adstock_alpha" in post.data_vars:
        aa = post["adstock_alpha"].values.reshape(-1, len(channels))
        xp = np.arange(len(channels))
        means = [float(aa[:, i].mean()) for i in range(len(channels))]
        e_lo = [means[i] - float(np.percentile(aa[:, i], 5)) for i in range(len(channels))]
        e_hi = [float(np.percentile(aa[:, i], 95)) - means[i] for i in range(len(channels))]
        cols = ["#22c55e", "#38bdf8", "#a78bfa", "#f59e0b"]
        ax.bar(xp, means, yerr=[e_lo, e_hi], color=cols, alpha=0.88, capsize=4, edgecolor="#0f1117")
        ax.set_xticks(xp)
        ax.set_xticklabels([c.title() for c in channels])
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Geometric Adstock α (Carryover)")
        ax.set_title("3. Posterior Adstock Decay α (90% HDI)", fontsize=10.5, fontweight="bold", pad=8)
        ax.grid(True, axis="y", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(ART_DIR, "pymc_marketing_mmm.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
    main()
