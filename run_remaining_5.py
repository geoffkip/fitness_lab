#!/usr/bin/env python3
"""Run remaining 5 algorithms: VAR+IRF, 1D-CNN/TCN, 2D VAE Manifold, DTW Recovery Clustering, and XGBoost Quantile Regression."""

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
import xgboost as xgb
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


# 1. Vector Autoregression (VAR(2)) + Cholesky Orthogonalized Impulse Response Functions (IRF)
def run_var_irf(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm"]
    sub = df[cols].ffill(limit=2).dropna().reset_index(drop=True)
    X = StandardScaler().fit_transform(sub.values)
    K = len(cols)
    # VAR(2): X_t = A1 X_{t-1} + A2 X_{t-2} + c + e_t
    Y = X[2:]
    Z = np.column_stack([X[1:-1], X[:-2], np.ones(len(Y))])
    B = np.linalg.lstsq(Z, Y, rcond=None)[0]  # (2K+1, K)
    A1 = B[:K, :].T
    A2 = B[K : 2 * K, :].T
    E = Y - Z @ B
    Sigma = (E.T @ E) / (len(Y) - Z.shape[1])
    P = np.linalg.cholesky(Sigma)  # lower triangular shock matrix

    # Compute 7-day IRF to +1 SD day_strain shock (idx 0)
    H = 7
    Phi = [np.eye(K), A1]
    for h in range(2, H + 1):
        Phi.append(A1 @ Phi[h - 1] + A2 @ Phi[h - 2])
    irf_strain = np.array([(Phi[h] @ P)[:, 0] for h in range(H + 1)])  # (8, K)
    return {
        "n_days": int(len(Y)),
        "cols": cols,
        "irf_plus1sd_strain_days0_to_5": {
            cols[j]: [round(float(irf_strain[h, j]), 3) for h in range(6)]
            for j in range(K)
        },
        "irf_matrix": irf_strain,
    }


# 2. Temporal Convolutional Network (1D-CNN / TCN) on Stationary 14d Sequences
def run_tcn(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["hrv_30d_med"] = d["hrv_rmssd_ms"].rolling(30, min_periods=10).median().shift(1)
    d["hrv_vs_med"] = d["hrv_rmssd_ms"] - d["hrv_30d_med"]
    d["next_yr"] = (d["recovery_score"].shift(-1) < 67).astype(float)
    d["next_spike"] = (d["rhr_vs_med"].shift(-1) >= 2.0).astype(float)

    f_cols = ["rhr_vs_med", "hrv_vs_med", "day_strain", "sleep_hrs", "restorative_sleep_pct", "run_min", "strength_min"]
    sub = d[["date"] + f_cols + ["next_yr", "next_spike"]].ffill(limit=2).dropna().reset_index(drop=True)
    X_sc = StandardScaler().fit_transform(sub[f_cols].values)

    Xs, y_yr, y_spk = [], [], []
    for i in range(14, len(sub)):
        Xs.append(X_sc[i - 14 : i].T)  # (C, L) for Conv1d
        y_yr.append(sub["next_yr"].iloc[i - 1])
        y_spk.append(sub["next_spike"].iloc[i - 1])
    Xs = np.array(Xs, dtype=np.float32)
    y_yr = np.array(y_yr, dtype=np.float32)
    y_spk = np.array(y_spk, dtype=np.float32)

    class TCN(nn.Module):
        def __init__(self, c_in):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(c_in, 16, kernel_size=3, dilation=1, padding=1),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Conv1d(16, 16, kernel_size=3, dilation=2, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.fc = nn.Linear(16, 1)
        def forward(self, x):
            return self.fc(self.net(x).squeeze(-1)).squeeze(-1)

    split = int(0.8 * len(Xs))
    res = {}
    for label, y_arr in [("NextDay_YellowRed", y_yr), ("NextDay_RHR_Spike_2bpm", y_spk)]:
        m = TCN(len(f_cols))
        pos_w = torch.tensor([(len(y_arr[:split]) - y_arr[:split].sum()) / max(1.0, y_arr[:split].sum())], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=2e-3)
        Xtr, Ytr = torch.tensor(Xs[:split]), torch.tensor(y_arr[:split])
        Xte = torch.tensor(Xs[split:])
        for _ in range(90):
            m.train(); opt.zero_grad()
            loss = loss_fn(m(Xtr), Ytr); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            probs = torch.sigmoid(m(Xte)).numpy()
        res[label] = round(float(roc_auc_score(y_arr[split:], probs)), 3)
    return {"n_sequences": int(len(Xs)), "tcn_roc_auc": res}


# 3. 2D Variational Autoencoder (VAE) Physiological Manifold
def run_vae_manifold(df: pd.DataFrame) -> dict:
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "day_strain", "restorative_sleep_pct"]
    sub = df[["date"] + cols].dropna().reset_index(drop=True)
    X_sc = StandardScaler().fit_transform(sub[cols].values).astype(np.float32)
    X_t = torch.tensor(X_sc)

    class VAE(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, 16), nn.ReLU())
            self.mu = nn.Linear(16, 2)
            self.logvar = nn.Linear(16, 2)
            self.dec = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, d_in))
        def forward(self, x):
            h = self.enc(x)
            mu, lv = self.mu(h), self.logvar(h)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(lv)
            return self.dec(z), mu, lv

    vae = VAE(len(cols))
    opt = torch.optim.Adam(vae.parameters(), lr=0.015)
    for _ in range(200):
        opt.zero_grad()
        recon, mu, lv = vae(X_t)
        mse = nn.MSELoss()(recon, X_t)
        kld = -0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp())
        loss = mse + 0.02 * kld
        loss.backward()
        opt.step()

    vae.eval()
    with torch.no_grad():
        _, z_mu, _ = vae(X_t)
        z = z_mu.numpy()

    sub["z1"] = z[:, 0]; sub["z2"] = z[:, 1]
    dec6 = sub[sub["date"] == "2026-12-06"][["z1", "z2", "recovery_score", "rhr_bpm"]].round(2).to_dict(orient="records")
    return {"n_days": int(len(sub)), "dec6_latent_coords": dec6, "sub_df": sub}


# 4. Dynamic Time Warping (DTW) Clustering on 7-Day Post-Shock RHR Recovery Curves
def dtw_dist(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m])


def run_dtw_clustering(df: pd.DataFrame) -> dict:
    # Extract 6-day RHR delta trajectories starting at every RHR >= +3.5 bpm spike (spaced >= 7d)
    d = df.dropna(subset=["rhr_vs_med"]).reset_index(drop=True)
    curves, c_dates = [], []
    last_i = -10
    for i in range(len(d) - 6):
        if d["rhr_vs_med"].iloc[i] >= 3.5 and (i - last_i) >= 7:
            curves.append(d["rhr_vs_med"].iloc[i : i + 6].values)
            c_dates.append(d["date"].iloc[i])
            last_i = i
    curves = np.array(curves)
    M = len(curves)
    dist_mat = np.zeros((M, M))
    for i in range(M):
        for j in range(i + 1, M):
            dist_mat[i, j] = dist_mat[j, i] = dtw_dist(curves[i], curves[j])

    cl = AgglomerativeClustering(n_clusters=3, metric="precomputed", linkage="average").fit_predict(dist_mat)
    shapes = {}
    for k in range(3):
        sub_c = curves[cl == k]
        shapes[f"Shape_{k}"] = {
            "n": int(len(sub_c)),
            "mean_traj_rhr_delta": np.round(sub_c.mean(axis=0), 2).tolist(),
        }
    return {"n_shock_curves": int(M), "shapes": shapes, "curves": curves, "labels": cl}


# 5. XGBoost Quantile Regression (10th, 50th, 90th percentiles) for 2025+ Pre-Run Pace
def run_quantile_xgb(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS distance_mi, avg_pace_min_per_mi AS pace,
               avg_hr, avg_cadence_spm AS cadence_spm, elevation_gain_m AS elev_gain_m
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND date >= '2025-01-01'
          AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
        ORDER BY date
    """, conn).merge(df[["date", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "weight_ffill"]], on="date", how="left")
    f_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "weight_ffill", "distance_mi", "elev_gain_m", "cadence_spm"]
    sub = runs.dropna(subset=["pace"]).reset_index(drop=True)
    X, y = sub[f_cols], sub["pace"].values
    split = int(0.75 * len(X))

    preds = {}
    for q in (0.10, 0.50, 0.90):
        m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, n_estimators=120, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42)
        m.fit(X.iloc[:split], y[:split])
        preds[q] = m.predict(X.iloc[split:])

    y_te = y[split:]
    cov = float(np.mean((y_te >= preds[0.10]) & (y_te <= preds[0.90])))
    return {
        "n_runs": int(len(sub)),
        "test_runs": int(len(y_te)),
        "median_mae_min_per_mi": round(float(mean_absolute_error(y_te, preds[0.50])), 3),
        "p10_p90_coverage_pct": round(cov * 100, 1),
        "avg_band_width_min_per_mi": round(float(np.mean(preds[0.90] - preds[0.10])), 3),
        "y_te": y_te.tolist(),
        "q10": preds[0.10].tolist(),
        "q50": preds[0.50].tolist(),
        "q90": preds[0.90].tolist(),
    }


def make_charts(var_res, vae_res, dtw_res, q_res):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: VAR Orthogonalized IRF (+1 SD Strain Shock) + DTW Recovery Shapes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    irf = var_res["irf_matrix"]
    cols = var_res["cols"]
    for j, col in enumerate(cols):
        if col == "day_strain": continue
        ax1.plot(range(8), irf[:, j], "-o", markersize=4, linewidth=1.8, label=col)
    ax1.axhline(0, color="#475569", linestyle=":", linewidth=1)
    ax1.set_title("VAR(2) Impulse Response to +1 SD Strain Shock", fontweight="bold")
    ax1.set_xlabel("Days After Shock"); ax1.set_ylabel("Response (SD units)")
    ax1.legend(fontsize=8)

    for k, sh in dtw_res["shapes"].items():
        ax2.plot(range(6), sh["mean_traj_rhr_delta"], "-s", linewidth=2, label=f"{k} (n={sh['n']})")
    ax2.axhline(0, color="#475569", linestyle=":", linewidth=1)
    ax2.set_title("DTW Clustering: 6-Day Post-Shock RHR Shapes", fontweight="bold")
    ax2.set_xlabel("Days From RHR Spike"); ax2.set_ylabel("RHR vs 30d Median (bpm)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "rem5_var_dtw.png"), dpi=150)
    plt.close(fig)

    # Chart 2: 2D VAE Manifold + Quantile XGBoost Pace Bands
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sub = vae_res["sub_df"]
    sc = ax1.scatter(sub["z1"], sub["z2"], c=sub["recovery_score"], cmap="RdYlGn", s=16, alpha=0.75)
    d6 = sub[sub["date"] == "2026-12-06"]
    if len(d6):
        ax1.scatter(d6["z1"], d6["z2"], color="#0f172a", s=110, marker="*", zorder=6, label="Today (Dec 6)")
    plt.colorbar(sc, ax=ax1, label="Recovery %")
    ax1.set_title("2D VAE Latent Physiological Manifold", fontweight="bold")
    ax1.set_xlabel("Latent z1"); ax1.set_ylabel("Latent z2")
    ax1.legend(fontsize=8)

    t = np.arange(len(q_res["y_te"]))
    ax2.fill_between(t, q_res["q10"], q_res["q90"], color="#93c5fd", alpha=0.45, label=f"10th–90th Band (cov={q_res['p10_p90_coverage_pct']}%)")
    ax2.plot(t, q_res["y_te"], "o-", color="#0f172a", markersize=4, linewidth=1.4, label="Actual Pace")
    ax2.plot(t, q_res["q50"], "--", color="#1d4ed8", linewidth=1.8, label="Median Pred")
    ax2.invert_yaxis()
    ax2.set_title("XGBoost Quantile Regression: 2025+ Pace (min/mi)", fontweight="bold")
    ax2.set_xlabel("Test Run Index"); ax2.set_ylabel("Pace (min/mi)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "rem5_vae_quantile.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)

    var_res = run_var_irf(df)
    tcn_res = run_tcn(df)
    vae_res = run_vae_manifold(df)
    dtw_res = run_dtw_clustering(df)
    q_res = run_quantile_xgb(df, conn)
    conn.close()

    make_charts(var_res, vae_res, dtw_res, q_res)

    var_res.pop("irf_matrix")
    vae_res.pop("sub_df")
    dtw_res.pop("curves"); dtw_res.pop("labels")
    for k in ("y_te", "q10", "q50", "q90"): q_res.pop(k)

    print(json.dumps({
        "1_VAR_IRF": var_res,
        "2_TCN_1DCNN": tcn_res,
        "3_VAE_Manifold": vae_res,
        "4_DTW_Clustering": dtw_res,
        "5_Quantile_XGBoost": q_res,
    }, indent=2))


if __name__ == "__main__":
    main()
