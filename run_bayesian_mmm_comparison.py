#!/usr/bin/env python3
"""
Bayesian Non-Negative MMM (Meridian / PyMC-Marketing Style) vs. Unconstrained Ridge MMM
=======================================================================================
Note: Neither `google-meridian` nor `pymc-marketing` is installed in this environment.
This script implements the exact core mathematical upgrade those libraries use:
  - HalfNormal(sigma) non-negative priors on channel contributions (beta_c >= 0)
  - Beta priors on geometric adstock decay (alpha_c in (0, 1))
  - LogNormal priors on Hill saturation half-saturation points (k_c > 0)
  - Normal prior on intercept + seasonality harmonics
  - MAP optimization (L-BFGS-B) + residual bootstrap posterior draws for 90% CIs
  - Constrained SLSQP 6.0 hr/wk training budget optimizer (no channel zero-out)

Compares directly against the unconstrained Ridge MMM on Weekly Garmin VO2 Max (2020-2026).
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import r2_score, mean_absolute_error

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/antigravity")
from run_health_mmm import load_panels, geometric_adstock, hill_saturation, fit_mmm, optimize_budget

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


def fit_bayesian_mmm_map(df, y_col, channels, beta_sigma=2.0, hill_s=1.2,
                         alpha_prior_mean=None, k_prior_med=None, n_boot=300):
    """
    Fits a Meridian / PyMC-Marketing-style Bayesian MMM with:
      - beta_c ~ HalfNormal(beta_sigma)  [enforces beta_c >= 0]
      - alpha_c ~ Beta(a, b)             [smooth carryover prior]
      - log(k_c) ~ Normal(log(k_0), 0.7) [weakly informative saturation prior]
      - seasonality ~ Normal(0, 1.5)
    """
    y = df[y_col].values.astype(np.float64)
    obs = np.isfinite(y)
    y_obs = y[obs]
    sin1 = df["sin1"].values.astype(np.float64)
    cos1 = df["cos1"].values.astype(np.float64)
    ch_vals = [df[c].values.astype(np.float64) for c in channels]
    C = len(channels)

    if alpha_prior_mean is None:
        alpha_prior_mean = {c: 0.6 for c in channels}
    if k_prior_med is None:
        k_prior_med = {}
        for i, c in enumerate(channels):
            nz = ch_vals[i][ch_vals[i] > 0]
            k_prior_med[c] = float(np.median(nz)) if len(nz) else 1.0

    # Prior Beta(a, b) parameters (strength = 6) centered at alpha_prior_mean
    conc = 6.0
    beta_ab = {
        c: (max(alpha_prior_mean[c] * conc, 1.1), max((1.0 - alpha_prior_mean[c]) * conc, 1.1))
        for c in channels
    }
    log_k0 = np.array([np.log(max(k_prior_med[c], 0.1)) for c in channels])

    def unpack(theta):
        intercept = theta[0]
        betas = theta[1:1 + C]                    # >= 0
        alphas = theta[1 + C:1 + 2 * C]           # in (0.05, 0.92)
        log_ks = theta[1 + 2 * C:1 + 3 * C]
        s_sin, s_cos = theta[1 + 3 * C], theta[2 + 3 * C]
        sigma = np.exp(theta[3 + 3 * C])
        return intercept, betas, alphas, np.exp(log_ks), s_sin, s_cos, sigma

    def predict(theta):
        intercept, betas, alphas, ks, s_sin, s_cos, _ = unpack(theta)
        pred = intercept + s_sin * sin1 + s_cos * cos1
        for i in range(C):
            ad = geometric_adstock(ch_vals[i], alphas[i])
            sat = hill_saturation(ad, ks[i], s=hill_s)
            pred = pred + betas[i] * sat
        return pred

    def neg_log_post(theta, y_target):
        intercept, betas, alphas, ks, s_sin, s_cos, sigma = unpack(theta)
        pred_obs = predict(theta)[obs]
        # Gaussian likelihood
        nll = 0.5 * np.sum(((y_target - pred_obs) / sigma) ** 2) + len(y_target) * np.log(sigma)
        # Priors (up to constant)
        nlp = 0.0
        # Intercept ~ Normal(mean(y_obs), 3.0)
        nlp += 0.5 * ((intercept - np.mean(y_target)) / 3.0) ** 2
        # beta_c ~ HalfNormal(beta_sigma)
        nlp += 0.5 * np.sum((betas / beta_sigma) ** 2)
        # alpha_c ~ Beta(a, b)
        for i, c in enumerate(channels):
            a, b = beta_ab[c]
            ac = np.clip(alphas[i], 1e-4, 1 - 1e-4)
            nlp -= (a - 1.0) * np.log(ac) + (b - 1.0) * np.log(1.0 - ac)
        # log(k_c) ~ Normal(log_k0, 0.7)
        nlp += 0.5 * np.sum(((np.log(ks) - log_k0) / 0.7) ** 2)
        # seasonality ~ Normal(0, 1.5)
        nlp += 0.5 * ((s_sin / 1.5) ** 2 + (s_cos / 1.5) ** 2)
        # log(sigma) ~ Normal(log(1.5), 0.6)
        nlp += 0.5 * ((np.log(sigma) - np.log(1.5)) / 0.6) ** 2
        return nll + nlp

    # Initial point
    theta0 = np.concatenate([
        [np.mean(y_obs)],
        np.full(C, 1.0),
        np.array([alpha_prior_mean[c] for c in channels]),
        log_k0,
        [0.0, 0.0, np.log(1.5)],
    ])
    bounds = (
        [(None, None)]
        + [(0.0, 12.0)] * C
        + [(0.05, 0.92)] * C
        + [(np.log(0.15), np.log(10.0))] * C
        + [(-5.0, 5.0), (-5.0, 5.0), (np.log(0.2), np.log(8.0))]
    )

    res = minimize(lambda th: neg_log_post(th, y_obs), theta0, method="L-BFGS-B", bounds=bounds)
    th_map = res.x
    intercept, betas, alphas, ks, s_sin, s_cos, sigma = unpack(th_map)
    pred_obs = predict(th_map)[obs]
    resid = y_obs - pred_obs
    r2 = r2_score(y_obs, pred_obs)
    mae = mean_absolute_error(y_obs, pred_obs)

    # Channel contributions (MAP)
    contribs = {}
    for i, c in enumerate(channels):
        ad = geometric_adstock(ch_vals[i], alphas[i])
        sat = hill_saturation(ad, ks[i], s=hill_s)
        contribs[c] = (betas[i] * sat)[obs]
    contribs["seasonality"] = (s_sin * sin1 + s_cos * cos1)[obs]
    contribs["baseline"] = np.full(int(obs.sum()), intercept)

    # Residual bootstrap posterior uncertainty over betas & avg contributions
    boot_betas = np.zeros((n_boot, C))
    boot_contribs = np.zeros((n_boot, C))
    # Fix (alpha, k) at MAP for fast stable conditional posterior bootstrap
    X_fix = np.column_stack([
        hill_saturation(geometric_adstock(ch_vals[i], alphas[i]), ks[i], s=hill_s)[obs]
        for i in range(C)
    ] + [sin1[obs], cos1[obs]])

    # Compute consistent conditional MAP on y_obs with fixed (alpha, k, sigma) so MAP sits inside its 90% CI
    def nn_obj_obs(p):
        intc, bb, ss, sc = p[0], p[1:1 + C], p[1 + C], p[2 + C]
        pr = intc + X_fix[:, :C] @ bb + ss * X_fix[:, C] + sc * X_fix[:, C + 1]
        pen = (
            0.5 * ((intc - np.mean(y_obs)) / 3.0) ** 2
            + 0.5 * np.sum((bb / beta_sigma) ** 2)
            + 0.5 * ((ss / 1.5) ** 2 + (sc / 1.5) ** 2)
        )
        return 0.5 * np.sum(((y_obs - pr) / sigma) ** 2) + pen

    p0_obs = np.concatenate([[intercept], np.clip(betas, 0.0, 12.0), [s_sin, s_cos]])
    pb_obs = [(None, None)] + [(0.0, 12.0)] * C + [(-5.0, 5.0), (-5.0, 5.0)]
    r_obs = minimize(nn_obj_obs, p0_obs, method="L-BFGS-B", bounds=pb_obs)
    intercept = float(r_obs.x[0])
    betas = r_obs.x[1:1 + C]
    s_sin, s_cos = float(r_obs.x[1 + C]), float(r_obs.x[2 + C])
    pred_obs = intercept + X_fix[:, :C] @ betas + s_sin * X_fix[:, C] + s_cos * X_fix[:, C + 1]
    resid = y_obs - pred_obs
    r2 = r2_score(y_obs, pred_obs)
    mae = mean_absolute_error(y_obs, pred_obs)
    for i, c in enumerate(channels):
        contribs[c] = betas[i] * X_fix[:, i]
    contribs["seasonality"] = s_sin * X_fix[:, C] + s_cos * X_fix[:, C + 1]
    contribs["baseline"] = np.full(int(obs.sum()), intercept)

    for b in range(n_boot):
        yb = pred_obs + RNG.choice(resid, size=len(y_obs), replace=True)
        def nn_obj(p):
            intc, bb, ss, sc = p[0], p[1:1 + C], p[1 + C], p[2 + C]
            pr = intc + X_fix[:, :C] @ bb + ss * X_fix[:, C] + sc * X_fix[:, C + 1]
            pen = (
                0.5 * ((intc - np.mean(yb)) / 3.0) ** 2
                + 0.5 * np.sum((bb / beta_sigma) ** 2)
                + 0.5 * ((ss / 1.5) ** 2 + (sc / 1.5) ** 2)
            )
            return 0.5 * np.sum(((yb - pr) / sigma) ** 2) + pen
        rb = minimize(nn_obj, r_obs.x, method="L-BFGS-B", bounds=pb_obs)
        bb = rb.x[1:1 + C]
        boot_betas[b] = bb
        boot_contribs[b] = bb * X_fix[:, :C].mean(axis=0)

    return {
        "intercept": float(intercept),
        "coefs": {c: float(betas[i]) for i, c in enumerate(channels)},
        "alphas": {c: float(alphas[i]) for i, c in enumerate(channels)},
        "ks": {c: float(ks[i]) for i, c in enumerate(channels)},
        "hill_s": hill_s,
        "r2": float(r2),
        "mae": float(mae),
        "sigma": float(sigma),
        "n_obs": int(obs.sum()),
        "obs_mask": obs,
        "y_obs": y_obs,
        "pred_obs": pred_obs,
        "contribs": contribs,
        "beta_ci": {
            c: (float(np.percentile(boot_betas[:, i], 5)), float(np.percentile(boot_betas[:, i], 95)))
            for i, c in enumerate(channels)
        },
        "contrib_ci": {
            c: (float(np.percentile(boot_contribs[:, i], 5)), float(np.percentile(boot_contribs[:, i], 95)))
            for i, c in enumerate(channels)
        },
        "channels": channels,
    }


def main():
    _, weekly = load_panels()
    w_channels = ["running", "cycling", "strength", "walking"]

    # 1. Original Unconstrained Ridge MMM (for side-by-side comparison)
    w_bounds = {
        "running": (0.45, 0.90),
        "cycling": (0.30, 0.85),
        "strength": (0.20, 0.80),
        "walking": (0.15, 0.75),
    }
    ridge_fit = fit_mmm(weekly, "vo2_max", w_channels, w_bounds, k_mults=(0.4, 0.8, 1.4, 2.2), ridge_alpha=1.5, hill_s=1.2)
    ridge_opt, _ = optimize_budget(ridge_fit, budget_hrs=6.0)

    # 2. Bayesian Non-Negative Prior MMM (Meridian / PyMC-Marketing style)
    alpha_prior = {"running": 0.78, "cycling": 0.65, "strength": 0.55, "walking": 0.50}
    k_prior = {"running": 2.0, "cycling": 1.0, "strength": 1.2, "walking": 1.5}
    bayes_fit = fit_bayesian_mmm_map(
        weekly, "vo2_max", w_channels,
        beta_sigma=2.2, hill_s=1.2,
        alpha_prior_mean=alpha_prior, k_prior_med=k_prior, n_boot=300,
    )
    bayes_opt, bayes_lift = optimize_budget(bayes_fit, budget_hrs=6.0)

    w26 = weekly[weekly["dt"] >= "2026-01-01"]
    act_2026 = {c: float(w26[c].mean()) for c in w_channels}

    print("=" * 98)
    print("WEEKLY VO2 MAX MMM COMPARISON: UNCONSTRAINED RIDGE vs. BAYESIAN NON-NEGATIVE (MERIDIAN/PYMC STYLE)")
    print("=" * 98)
    print(f"  Ridge MMM (unconstrained)   : n={ridge_fit['n_obs']} | R²={ridge_fit['r2']:.3f} | MAE={ridge_fit['mae']:.3f} pts | Baseline={ridge_fit['intercept']:.2f}")
    print(f"  Bayesian MMM (HalfNormal>=0): n={bayes_fit['n_obs']} | R²={bayes_fit['r2']:.3f} | MAE={bayes_fit['mae']:.3f} pts | Baseline={bayes_fit['intercept']:.2f} | σ={bayes_fit['sigma']:.2f}")

    print(f"\n  {'Channel':9s} | {'Ridge β':>8s} {'Ridge C':>9s} | {'Bayes β':>8s} {'90% CI':>16s} {'Bayes C':>9s} | {'α (HL wks)':>11s} {'Sat k':>6s}")
    for c in w_channels:
        rb = ridge_fit["coefs"][c]
        rc = float(np.mean(ridge_fit["contribs"][c]))
        bb = bayes_fit["coefs"][c]
        bc = float(np.mean(bayes_fit["contribs"][c]))
        blo, bhi = bayes_fit["beta_ci"][c]
        a = bayes_fit["alphas"][c]
        hl = -np.log(2) / np.log(max(a, 1e-6))
        print(
            f"  {c:9s} | {rb:+8.3f} {rc:+8.3f}  | {bb:+8.3f} [{blo:5.2f}, {bhi:5.2f}]  {bc:+8.3f}  | "
            f"{a:.2f} ({hl:4.1f}w) {bayes_fit['ks'][c]:5.2f}h"
        )

    print("\n" + "=" * 98)
    print("OPTIMAL 6.0 HR/WK TRAINING MIX: RIDGE vs. BAYESIAN NON-NEGATIVE vs. ACTUAL 2026")
    print("=" * 98)
    print(f"  {'Channel':9s} | {'Actual 2026':>12s} | {'Ridge Opt':>11s} | {'Bayes Opt':>11s} | {'Bayes +0.5h ROI':>16s}")
    for c in w_channels:
        cur = max(act_2026[c], 0.01)
        mroi = bayes_fit["coefs"][c] * (
            float(hill_saturation(np.array([cur + 0.5]), bayes_fit["ks"][c], bayes_fit["hill_s"])[0])
            - float(hill_saturation(np.array([cur]), bayes_fit["ks"][c], bayes_fit["hill_s"])[0])
        )
        print(f"  {c:9s} | {act_2026[c]:9.2f} h  | {ridge_opt[c]:8.2f} h  | {bayes_opt[c]:8.2f} h  | {mroi:+11.3f} pts")
    print(f"  Bayes optimal 6.0h/wk predicted VO2 lift above baseline: {bayes_lift:+.2f} pts")

    # Plot 2x2 comparison
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    fig.suptitle(
        "Unconstrained Ridge MMM vs. Bayesian Non-Negative MMM (Meridian / PyMC-Marketing Style)",
        fontsize=12.6, fontweight="bold", y=0.98,
    )
    ch_colors = {"running": "#22c55e", "cycling": "#38bdf8", "strength": "#a78bfa", "walking": "#f59e0b"}

    # Panel 1: Actual vs Bayesian MMM & Ridge MMM Fit
    ax = axes[0, 0]
    dts = weekly.loc[bayes_fit["obs_mask"], "dt"]
    ax.plot(dts, bayes_fit["y_obs"], "o", color="#94a3b8", markersize=3.0, alpha=0.5, label="Actual VO2 Max")
    ax.plot(dts, ridge_fit["pred_obs"], "--", color="#f59e0b", linewidth=1.5, alpha=0.85, label=f"Ridge MMM (R²={ridge_fit['r2']:.2f})")
    ax.plot(dts, bayes_fit["pred_obs"], "-", color="#22c55e", linewidth=2.1, label=f"Bayes Non-Neg (R²={bayes_fit['r2']:.2f})")
    ax.set_ylabel("Garmin VO2 Max")
    ax.set_title("1. Fit Comparison: Weekly VO2 Max (2020–2026)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 2: Channel Attribution Comparison (Ridge vs Bayesian + 90% CI)
    ax = axes[0, 1]
    xp = np.arange(len(w_channels))
    wb = 0.34
    rc_vals = [float(np.mean(ridge_fit["contribs"][c])) for c in w_channels]
    bc_vals = [float(np.mean(bayes_fit["contribs"][c])) for c in w_channels]
    bc_err_lo = [max(0.0, bc_vals[i] - bayes_fit["contrib_ci"][c][0]) for i, c in enumerate(w_channels)]
    bc_err_hi = [max(0.0, bayes_fit["contrib_ci"][c][1] - bc_vals[i]) for i, c in enumerate(w_channels)]
    ax.bar(xp - wb / 2, rc_vals, width=wb, color="#f59e0b", alpha=0.88, label="Ridge (Unconstrained)")
    ax.bar(xp + wb / 2, bc_vals, width=wb, color="#22c55e", alpha=0.88,
           yerr=[bc_err_lo, bc_err_hi], capsize=4, label="Bayes HalfNormal (>=0, 90% CI)")
    ax.axhline(0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xp)
    ax.set_xticklabels([c.title() for c in w_channels])
    ax.set_ylabel("Avg Weekly VO2 Contribution (pts)")
    ax.set_title("2. Channel Attribution: Sign Flip Eliminated", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, axis="y", alpha=0.4)

    # Panel 3: Bayesian Hill Saturation Curves
    ax = axes[1, 0]
    xg = np.linspace(0, 6.0, 120)
    for c in w_channels:
        yg = bayes_fit["coefs"][c] * hill_saturation(xg, bayes_fit["ks"][c], bayes_fit["hill_s"])
        ax.plot(xg, yg, linewidth=2.2, color=ch_colors[c],
                label=f"{c.title()} (α={bayes_fit['alphas'][c]:.2f}, k={bayes_fit['ks'][c]:.2f}h)")
    ax.set_xlabel("Steady Weekly Input (hours / week)")
    ax.set_ylabel("VO2 Max Lift (points)")
    ax.set_title("3. Bayesian Non-Negative Hill Saturation Curves", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 4: Optimal 6.0h/wk Split
    ax = axes[1, 1]
    wb3 = 0.26
    ax.bar(xp - wb3, [act_2026[c] for c in w_channels], width=wb3, color="#38bdf8", label="Actual 2026 (5.1h/wk)")
    ax.bar(xp, [ridge_opt[c] for c in w_channels], width=wb3, color="#f59e0b", label="Ridge Opt (6.0h/wk)")
    ax.bar(xp + wb3, [bayes_opt[c] for c in w_channels], width=wb3, color="#22c55e", label="Bayes Opt (6.0h/wk)")
    ax.set_xticks(xp)
    ax.set_xticklabels([c.title() for c in w_channels])
    ax.set_ylabel("Hours / Week")
    ax.set_title("4. Budget Optimizer (6.0 h/wk): Actual vs. Ridge vs. Bayes", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, axis="y", alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "bayesian_mmm_comparison.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
    main()
