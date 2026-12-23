#!/usr/bin/env python3
"""Run Gaussian Process (Weight & VO2 Max), 4-State Gaussian HMM, and Symbolic/PINN models on health.db."""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from hmmlearn.hmm import GaussianHMM
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def run_gaussian_processes(conn: sqlite3.Connection) -> dict:
    # 1. Weight GP (2024-2026)
    wt = pd.read_sql_query("SELECT date, AVG(value_num) AS wt FROM google_data_points WHERE data_type='weight' AND date >= '2024-01-01' GROUP BY date ORDER BY date", conn)
    wt["t"] = (pd.to_datetime(wt["date"]) - pd.to_datetime("2024-01-01")).dt.days.astype(float)
    X_w = wt[["t"]].values
    y_w = wt["wt"].values - wt["wt"].mean()

    kernel_w = ConstantKernel(10.0) * RBF(length_scale=45.0, length_scale_bounds=(10.0, 200.0)) + WhiteKernel(noise_level=1.5)
    gp_w = GaussianProcessRegressor(kernel=kernel_w, random_state=42).fit(X_w, y_w)
    t_grid_w = np.linspace(0, X_w.max() + 14, 300).reshape(-1, 1)
    mu_w, sd_w = gp_w.predict(t_grid_w, return_std=True)
    mu_w += wt["wt"].mean()

    # 2. Garmin VO2 Max GP (2025-2026)
    vo2 = pd.read_sql_query("SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL AND date >= '2025-01-01' ORDER BY date", conn)
    vo2["t"] = (pd.to_datetime(vo2["date"]) - pd.to_datetime("2025-01-01")).dt.days.astype(float)
    X_v = vo2[["t"]].values
    y_v = vo2["vo2_max"].values - vo2["vo2_max"].mean()

    kernel_v = ConstantKernel(2.0) * RBF(length_scale=30.0, length_scale_bounds=(7.0, 150.0)) + WhiteKernel(noise_level=0.3)
    gp_v = GaussianProcessRegressor(kernel=kernel_v, random_state=42).fit(X_v, y_v)
    t_grid_v = np.linspace(0, X_v.max() + 14, 300).reshape(-1, 1)
    mu_v, sd_v = gp_v.predict(t_grid_v, return_std=True)
    mu_v += vo2["vo2_max"].mean()

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    d_w_grid = pd.to_datetime("2024-01-01") + pd.to_timedelta(t_grid_w.ravel(), unit="D")
    ax1.scatter(pd.to_datetime(wt["date"]), wt["wt"], s=10, color="#64748b", alpha=0.5, label="Weigh-ins")
    ax1.plot(d_w_grid, mu_w, color="#2563eb", linewidth=2, label="GP Posterior Mean")
    ax1.fill_between(d_w_grid, mu_w - 1.96 * sd_w, mu_w + 1.96 * sd_w, color="#93c5fd", alpha=0.45, label="95% GP Band")
    ax1.set_title("Gaussian Process: Irregular Weight (2024–2026)", fontweight="bold")
    ax1.set_ylabel("Weight (lbs)")
    ax1.legend(fontsize=8)

    d_v_grid = pd.to_datetime("2025-01-01") + pd.to_timedelta(t_grid_v.ravel(), unit="D")
    ax2.scatter(pd.to_datetime(vo2["date"]), vo2["vo2_max"], s=14, color="#64748b", alpha=0.55, label="Garmin VO2 Max")
    ax2.plot(d_v_grid, mu_v, color="#16a34a", linewidth=2, label="GP Posterior Mean")
    ax2.fill_between(d_v_grid, mu_v - 1.96 * sd_v, mu_v + 1.96 * sd_v, color="#86efac", alpha=0.45, label="95% GP Band")
    ax2.set_title("Gaussian Process: Irregular VO2 Max (2025–2026)", fontweight="bold")
    ax2.set_ylabel("VO2 Max")
    ax2.legend(fontsize=8)
    fig.autofmt_xdate(rotation=25)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "final_gp_curves.png"), dpi=150)
    plt.close(fig)

    return {
        "weight_gp_n": int(len(wt)),
        "weight_kernel": str(gp_w.kernel_),
        "weight_14d_fwd_mean": round(float(mu_w[-1]), 2),
        "weight_14d_fwd_95ci": [round(float(mu_w[-1] - 1.96 * sd_w[-1]), 2), round(float(mu_w[-1] + 1.96 * sd_w[-1]), 2)],
        "vo2_gp_n": int(len(vo2)),
        "vo2_kernel": str(gp_v.kernel_),
        "vo2_14d_fwd_mean": round(float(mu_v[-1]), 2),
        "vo2_14d_fwd_95ci": [round(float(mu_v[-1] - 1.96 * sd_v[-1]), 2), round(float(mu_v[-1] + 1.96 * sd_v[-1]), 2)],
    }


def run_hmm(df: pd.DataFrame) -> dict:
    cols = ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "sleep_hrs", "day_strain"]
    sub = df[["date"] + cols].dropna().reset_index(drop=True)
    X_sc = StandardScaler().fit_transform(sub[cols].values)

    hmm = GaussianHMM(n_components=4, covariance_type="diag", n_iter=300, random_state=42)
    hmm.fit(X_sc)
    states = hmm.predict(X_sc)
    sub["state"] = states

    means = sub.groupby("state")[cols].mean().round(2)
    counts = sub["state"].value_counts().to_dict()
    trans = np.round(hmm.transmat_, 3)

    # Order states by RHR ascending (Peak -> Base -> Fatigued -> Shock)
    order = means["rhr_bpm"].sort_values().index.tolist()
    labels = ["0: Peak Fitness", "1: Solid Base", "2: High-Load / Yellow", "3: Strain / Immune Dip"]
    trans_reordered = trans[np.ix_(order, order)]
    state_summary = {labels[i]: {"n": int(counts[s]), **means.loc[s].to_dict()} for i, s in enumerate(order)}
    today_state_idx = order.index(int(states[-1]))

    # Chart: Transition Matrix Heatmap
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    im = ax.imshow(trans_reordered, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    for i in range(4):
        for j in range(4):
            val = trans_reordered[i, j]
            ax.text(j, i, f"{val*100:.1f}%", ha="center", va="center", fontweight="bold", color="#ffffff" if val > 0.5 else "#0f172a")
    plt.colorbar(im, ax=ax, label="Transition Probability P(z_t | z_{t-1})")
    ax.set_title("4-State Gaussian HMM: Regime Transition Matrix (2022–2026)", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "final_hmm_transitions.png"), dpi=150)
    plt.close(fig)

    return {
        "n_days": int(len(sub)),
        "state_profiles": state_summary,
        "transition_matrix_pct": np.round(trans_reordered * 100, 1).tolist(),
        "today_dec6_state": labels[today_state_idx],
    }


def run_symbolic_and_pinn(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    # 1. Sparse Symbolic Polynomial Equation for Running Pace (2025+)
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS dist, avg_pace_min_per_mi AS pace, avg_hr AS hr, avg_cadence_spm AS cad
        FROM activities WHERE source='garmin' AND activity_type='running' AND date >= '2025-01-01'
          AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185 AND avg_cadence_spm BETWEEN 140 AND 200
    """, conn).merge(df[["date", "weight_ffill"]], on="date", how="left").dropna()

    f_names = ["cad", "hr", "weight_ffill", "dist"]
    X_sc = StandardScaler()
    Xs = X_sc.fit_transform(runs[f_names].values)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xp = poly.fit_transform(Xs)
    p_names = poly.get_feature_names_out(f_names)

    lasso = LassoCV(cv=5, random_state=42, max_iter=5000).fit(Xp, runs["pace"].values)
    pred_p = lasso.predict(Xp)
    terms = [(p_names[i], round(float(lasso.coef_[i]), 4)) for i in np.argsort(-np.abs(lasso.coef_)) if abs(lasso.coef_[i]) > 0.01]

    # 2. PyTorch Banister PINN (learns tau1, tau2, k1, k2 directly via gradient descent)
    d = df[df["date"] >= "2023-01-01"].copy().reset_index(drop=True)
    strain = torch.tensor(d["day_strain"].fillna(d["day_strain"].median()).values, dtype=torch.float32)
    rhr_vals = d["rhr_bpm"].values
    mask = torch.tensor(~np.isnan(rhr_vals))
    rhr_t = torch.tensor(np.nan_to_num(rhr_vals, nan=40.0), dtype=torch.float32)

    class BanisterPINN(nn.Module):
        def __init__(self):
            super().__init__()
            self.raw_tau1 = nn.Parameter(torch.tensor(3.5))  # exp ~ 33d
            self.raw_tau2 = nn.Parameter(torch.tensor(1.8))  # exp ~ 6d
            self.k1 = nn.Parameter(torch.tensor(-0.02))
            self.k2 = nn.Parameter(torch.tensor(0.05))
            self.base = nn.Parameter(torch.tensor(40.0))

        def forward(self, s):
            tau1 = torch.exp(self.raw_tau1) + 5.0
            tau2 = torch.exp(self.raw_tau2) + 1.0
            d1 = torch.exp(-1.0 / tau1)
            d2 = torch.exp(-1.0 / tau2)
            fit_list, fat_list = [], []
            f1 = torch.tensor(0.0)
            f2 = torch.tensor(0.0)
            for t in range(len(s)):
                f1 = f1 * d1 + s[t]
                f2 = f2 * d2 + s[t]
                fit_list.append(f1)
                fat_list.append(f2)
            fit_s = torch.stack(fit_list)
            fat_s = torch.stack(fat_list)
            return self.base + self.k1 * fit_s + self.k2 * fat_s, tau1, tau2

    pinn = BanisterPINN()
    opt = torch.optim.Adam(pinn.parameters(), lr=0.03)
    for _ in range(80):
        opt.zero_grad()
        pred_r, _, _ = pinn(strain)
        loss = nn.MSELoss()(pred_r[mask], rhr_t[mask])
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_r, t1, t2 = pinn(strain)
        r2_pinn = r2_score(rhr_t[mask].numpy(), pred_r[mask].numpy())
        mae_pinn = mean_absolute_error(rhr_t[mask].numpy(), pred_r[mask].numpy())

    return {
        "symbolic_pace_n": int(len(runs)),
        "symbolic_pace_r2": round(float(r2_score(runs["pace"].values, pred_p)), 3),
        "symbolic_pace_mae": round(float(mean_absolute_error(runs["pace"].values, pred_p)), 3),
        "symbolic_intercept": round(float(lasso.intercept_), 3),
        "symbolic_active_terms_std": terms,
        "pinn_banister_r2": round(float(r2_pinn), 3),
        "pinn_banister_mae": round(float(mae_pinn), 3),
        "pinn_tau1_fitness_days": round(float(t1.item()), 1),
        "pinn_tau2_fatigue_days": round(float(t2.item()), 1),
        "pinn_k1_fitness": round(float(pinn.k1.item()), 4),
        "pinn_k2_fatigue": round(float(pinn.k2.item()), 4),
    }


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    out = {
        "1_Gaussian_Processes": run_gaussian_processes(conn),
        "2_Gaussian_HMM": run_hmm(df),
        "3_Symbolic_and_PINN": run_symbolic_and_pinn(df, conn),
    }
    conn.close()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
