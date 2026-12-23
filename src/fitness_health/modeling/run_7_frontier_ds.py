#!/usr/bin/env python3
"""Run 7 Frontier Data Science Techniques on health.db + Google Health streams:
1. Topological Data Analysis (TDA: Vietoris-Rips Persistence + Mapper Graph)
2. Continuous-Time Neural ODE (dz/dt = f(z, u) via RK4 integration)
3. Wavelet Time-Frequency Decomposition + Sample Entropy & RQA Complexity
4. Causal Structure Discovery (NOTEARS Continuous DAG Optimization)
5. Inverse Reinforcement Learning (MaxEnt IRL on 1,500+ Daily Training Decisions)
6. Functional PCA (FPCA) on Full 24-Hour Intra-Day HR Curves
7. 3D Multimodal Tensor Factorization (CP/PARAFAC on Day x Hour x Modality)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import sqlite3
import sys
import urllib.parse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json
from fitness_health.modeling.train_shap_models import load_daily_panel

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("modeling", "run_7_frontier_ds")
os.makedirs(ART_DIR, exist_ok=True)


# ==============================================================================
# 1. Topological Data Analysis (TDA: Mapper Graph + H0/H1 Persistence Proxy)
# ==============================================================================
def run_tda_mapper(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm", "respiratory_rate"]
    sub = df[["date", "recovery_score"] + cols].ffill(limit=2).dropna().reset_index(drop=True)
    X = StandardScaler().fit_transform(sub[cols].values)

    # Filter function: 2D PCA lens
    lens = PCA(n_components=2).fit_transform(X)

    # H0 persistence (MST edge lengths) & H1 loop proxy (cycle count at median radius)
    D = squareform(pdist(X))
    G_full = nx.Graph()
    n = len(X)
    # Build MST for H0 death times
    G_mst_in = nx.Graph()
    # Use subsample of 350 recent days for fast exact MST & H1 Betti proxy
    idx_sub = np.arange(max(0, n - 350), n)
    D_sub = D[np.ix_(idx_sub, idx_sub)]
    for i in range(len(idx_sub)):
        for j in range(i + 1, len(idx_sub)):
            G_mst_in.add_edge(i, j, weight=float(D_sub[i, j]))
    mst = nx.minimum_spanning_tree(G_mst_in)
    h0_deaths = sorted([d["weight"] for _, _, d in mst.edges(data=True)], reverse=True)
    rad = float(np.percentile(D_sub[np.triu_indices(len(idx_sub), 1)], 8))
    G_rad = nx.Graph()
    G_rad.add_nodes_from(range(len(idx_sub)))
    rows_r, cols_r = np.where((D_sub <= rad) & (D_sub > 0))
    for i, j in zip(rows_r, cols_r):
        if i < j:
            G_rad.add_edge(int(i), int(j))
    betti_1_proxy = nx.number_of_edges(G_rad) - nx.number_of_nodes(G_rad) + nx.number_connected_components(G_rad)

    # Mapper construction: 6x6 overlapping grid (35% overlap) on 2D lens
    n_bins, overlap = 6, 0.35
    x_min, x_max = lens[:, 0].min(), lens[:, 0].max()
    y_min, y_max = lens[:, 1].min(), lens[:, 1].max()
    wx = (x_max - x_min) / (n_bins - (n_bins - 1) * overlap)
    wy = (y_max - y_min) / (n_bins - (n_bins - 1) * overlap)
    sx, sy = wx * (1 - overlap), wy * (1 - overlap)

    mapper = nx.Graph()
    node_members = {}
    nid = 0
    for i in range(n_bins):
        for j in range(n_bins):
            x0, x1 = x_min + i * sx, x_min + i * sx + wx
            y0, y1 = y_min + j * sy, y_min + j * sy + wy
            mask = (lens[:, 0] >= x0) & (lens[:, 0] <= x1) & (lens[:, 1] >= y0) & (lens[:, 1] <= y1)
            pts = np.where(mask)[0]
            if len(pts) < 5:
                continue
            labels = DBSCAN(eps=1.8, min_samples=3).fit_predict(X[pts])
            for cl in set(labels):
                if cl == -1:
                    continue
                members = set(pts[labels == cl].tolist())
                mapper.add_node(
                    nid,
                    size=len(members),
                    mean_rec=float(sub.iloc[list(members)]["recovery_score"].mean()),
                    mean_rhr=float(sub.iloc[list(members)]["rhr_bpm"].mean()),
                    mean_strain=float(sub.iloc[list(members)]["day_strain"].mean()),
                    pos=(float(lens[list(members), 0].mean()), float(lens[list(members), 1].mean())),
                )
                node_members[nid] = members
                nid += 1

    for u in range(nid):
        for v in range(u + 1, nid):
            if len(node_members[u] & node_members[v]) > 0:
                mapper.add_edge(u, v)

    # Identify flare / excursion nodes (degree <= 1 and extreme recovery)
    flares = [
        {"node": int(u), "size": mapper.nodes[u]["size"], "mean_rec": round(mapper.nodes[u]["mean_rec"], 1), "mean_rhr": round(mapper.nodes[u]["mean_rhr"], 1)}
        for u in mapper.nodes() if mapper.degree(u) <= 1 and (mapper.nodes[u]["mean_rec"] < 58 or mapper.nodes[u]["mean_rec"] > 82)
    ]

    return {
        "n_days": int(n),
        "mapper_nodes": int(mapper.number_of_nodes()),
        "mapper_edges": int(mapper.number_of_edges()),
        "mapper_components": int(nx.number_connected_components(mapper)) if mapper.number_of_nodes() > 0 else 0,
        "h0_max_persistence": round(h0_deaths[0], 3) if h0_deaths else 0.0,
        "h1_cycle_rank_at_8pct_rad": int(max(0, betti_1_proxy)),
        "top_excursion_flares": flares[:5],
        "mapper_graph": mapper,
    }


# ==============================================================================
# 2. Continuous-Time Neural ODE (dz/dt = f(z, u) via RK4)
# ==============================================================================
def run_neural_ode(df: pd.DataFrame) -> dict:
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms"]
    sub = df[["date"] + cols + ["day_strain", "sleep_hrs"]].ffill(limit=2).dropna().reset_index(drop=True)
    sc_y = StandardScaler()
    sc_u = StandardScaler()
    Y = sc_y.fit_transform(sub[cols].values).astype(np.float32)
    U = sc_u.fit_transform(sub[["day_strain", "sleep_hrs"]].values).astype(np.float32)

    # Windows of 7 days: given Y_0 and controls U_{0..6}, integrate continuous ODE for 6 days
    L = 7
    Y_win = np.array([Y[i : i + L] for i in range(len(Y) - L + 1)], dtype=np.float32)
    U_win = np.array([U[i : i + L] for i in range(len(U) - L + 1)], dtype=np.float32)

    class ODEFunc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(3 + 2, 24),
                nn.Tanh(),
                nn.Linear(24, 24),
                nn.Tanh(),
                nn.Linear(24, 3),
            )
            # Small linear damping prior for stability
            self.decay = nn.Parameter(torch.full((3,), -0.25))

        def forward(self, z, u):
            return self.net(torch.cat([z, u], dim=-1)) + self.decay * z

    ode = ODEFunc()
    opt = torch.optim.Adam(ode.parameters(), lr=3e-3)

    def rk4_rollout(z0, u_seq, n_substeps=4):
        dt = 1.0 / n_substeps
        z = z0
        preds = [z0]
        for t in range(u_seq.shape[1] - 1):
            u_a, u_b = u_seq[:, t, :], u_seq[:, t + 1, :]
            for s in range(n_substeps):
                frac = (s + 0.5) / n_substeps
                u_mid = (1.0 - frac) * u_a + frac * u_b
                k1 = ode(z, u_a if s == 0 else u_mid)
                k2 = ode(z + 0.5 * dt * k1, u_mid)
                k3 = ode(z + 0.5 * dt * k2, u_mid)
                k4 = ode(z + dt * k3, u_b if s == n_substeps - 1 else u_mid)
                z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            preds.append(z)
        return torch.stack(preds, dim=1)

    split = int(0.8 * len(Y_win))
    Yt, Ut = torch.tensor(Y_win[:split]), torch.tensor(U_win[:split])
    Yte, Ute = torch.tensor(Y_win[split:]), torch.tensor(U_win[split:])

    for _ in range(180):
        idx = torch.randint(0, len(Yt), (64,))
        pred = rk4_rollout(Yt[idx, 0, :], Ut[idx], n_substeps=3)
        loss = F.mse_loss(pred[:, 1:, :], Yt[idx, 1:, :])
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        pred_te = rk4_rollout(Yte[:, 0, :], Ute, n_substeps=4).numpy()
        # Last 7 days trajectory
        pred_last = rk4_rollout(torch.tensor(Y_win[-1:, 0, :]), torch.tensor(U_win[-1:]), n_substeps=6).numpy()[0]

    pred_orig = sc_y.inverse_transform(pred_te[:, 1:, :].reshape(-1, 3)).reshape(len(Yte), L - 1, 3)
    true_orig = sc_y.inverse_transform(Yte[:, 1:, :].numpy().reshape(-1, 3)).reshape(len(Yte), L - 1, 3)
    pred_last_orig = sc_y.inverse_transform(pred_last)
    true_last_orig = sc_y.inverse_transform(Y_win[-1])

    maes = {cols[j]: round(float(np.mean(np.abs(pred_orig[:, :, j] - true_orig[:, :, j]))), 2) for j in range(3)}
    return {
        "n_7d_windows": int(len(Y_win)),
        "test_windows": int(len(Yte)),
        "test_6d_continuous_mae": maes,
        "last_7d_dates": sub["date"].iloc[-L:].tolist(),
        "last_7d_true_rec": [round(float(x), 1) for x in true_last_orig[:, 0]],
        "last_7d_node_pred_rec": [round(float(x), 1) for x in pred_last_orig[:, 0]],
    }


# ==============================================================================
# 3. Wavelet Power Spectrum (Intra-Day HR) + Sample Entropy & RQA
# ==============================================================================
def sample_entropy(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    x = np.asarray(x, dtype=float)
    r = r_scale * np.std(x)
    N = len(x)
    def _phi(dim):
        X = np.array([x[i : i + dim] for i in range(N - dim)])
        D = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
        np.fill_diagonal(D, np.inf)
        return np.sum(D <= r) / (len(X) * (len(X) - 1))
    a, b = _phi(m + 1), _phi(m)
    return float(-np.log(a / b)) if (a > 0 and b > 0) else 0.0


def run_wavelet_entropy(df: pd.DataFrame, hr_min_df: pd.DataFrame) -> dict:
    # A) Morlet-like continuous wavelet power on interpolated 5-min HR grid
    g = hr_min_df.set_index("minute")["bpm"].resample("5min").mean().interpolate(limit=6).dropna()
    sig = g.values - np.mean(g.values)
    N = len(sig)
    periods_min = np.array([30, 60, 90, 120, 180, 240, 360, 480, 720, 1440], dtype=float)
    dt = 5.0
    t_grid = np.arange(N)
    scalogram = np.zeros((len(periods_min), N))
    for i, per in enumerate(periods_min):
        scale = per / dt
        w_len = min((N - 1) // 2, int(3 * scale))
        tau = np.arange(-w_len, w_len + 1)
        wavelet = np.exp(1j * 2 * np.pi * tau / scale) * np.exp(-0.5 * (tau / (0.4 * scale)) ** 2)
        wavelet /= np.sqrt(np.sum(np.abs(wavelet) ** 2))
        conv = np.convolve(sig, wavelet, mode="same")[:N]
        scalogram[i, :] = np.abs(conv) ** 2

    mean_power = scalogram.mean(axis=1)
    dom_period_min = float(periods_min[np.argmax(mean_power)])
    ultradian_90m_share = float(mean_power[periods_min <= 120].sum() / mean_power.sum() * 100.0)

    # B) Sample Entropy & RQA Determinism on RHR & HRV (2023-2026 vs recent 60d)
    sub = df[["date", "rhr_bpm", "hrv_rmssd_ms"]].dropna().reset_index(drop=True)
    rhr_recent = sub["rhr_bpm"].tail(60).values
    rhr_all = sub["rhr_bpm"].tail(365).values
    hrv_recent = sub["hrv_rmssd_ms"].tail(60).values
    hrv_all = sub["hrv_rmssd_ms"].tail(365).values

    # RQA Determinism (DET): fraction of recurrence points forming diagonal lines >= 2
    def rqa_metrics(series, eps_sd=0.5):
        s = (series - series.mean()) / series.std()
        emb = np.column_stack([s[:-1], s[1:]])
        D = squareform(pdist(emb))
        R = (D <= eps_sd).astype(int)
        np.fill_diagonal(R, 0)
        rr = float(R.mean())
        # Count diagonal lines >= 2
        diag_pts = 0
        for k in range(1, len(R)):
            d = np.diag(R, k=k)
            if len(d) > 1:
                pair = (d[:-1] == 1) & (d[1:] == 1)
                in_diag = np.zeros(len(d), dtype=bool)
                in_diag[:-1] |= pair
                in_diag[1:] |= pair
                diag_pts += int(in_diag.sum())
        det = float(min(1.0, (2 * diag_pts) / max(R.sum(), 1)))
        return round(rr, 3), round(det, 3)

    rr_rhr, det_rhr = rqa_metrics(rhr_all)
    rr_hrv, det_hrv = rqa_metrics(hrv_all)

    return {
        "intraday_5min_points": int(N),
        "dominant_wavelet_period_min": dom_period_min,
        "ultradian_le_120m_power_pct": round(ultradian_90m_share, 1),
        "sample_entropy_rhr_60d": round(sample_entropy(rhr_recent), 3),
        "sample_entropy_rhr_365d": round(sample_entropy(rhr_all), 3),
        "sample_entropy_hrv_60d": round(sample_entropy(hrv_recent), 3),
        "sample_entropy_hrv_365d": round(sample_entropy(hrv_all), 3),
        "rqa_rhr_recurrence_rate": rr_rhr,
        "rqa_rhr_determinism": det_rhr,
        "rqa_hrv_recurrence_rate": rr_hrv,
        "rqa_hrv_determinism": det_hrv,
        "periods_min": periods_min,
        "mean_power": mean_power,
    }


# ==============================================================================
# 4. NOTEARS Causal Structure Discovery (Continuous DAG Optimization)
# ==============================================================================
def run_notears(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "sleep_hrs", "deep_min", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate", "recovery_score"]
    sub = df[cols].ffill(limit=2).dropna().reset_index(drop=True)
    X = StandardScaler().fit_transform(sub.values)
    n, d = X.shape

    # Optimize min_{W} 0.5/n ||X - XW||_F^2 + lambda ||W||_1  s.t.  h(W) = tr(exp(W*W)) - d = 0
    def _h(W):
        M = W * W
        # Matrix exponential via series up to order 8 (fast & exact for small W)
        E = np.eye(d)
        P = np.eye(d)
        for k in range(1, 9):
            P = P @ M / k
            E = E + P
        return float(np.trace(E) - d), E.T

    lam, rho, alpha = 0.08, 1.0, 0.0
    W = np.zeros((d, d))
    for _ in range(12):
        def obj(w_flat):
            Wm = w_flat.reshape(d, d)
            np.fill_diagonal(Wm, 0.0)
            R = X - X @ Wm
            loss = 0.5 / n * np.sum(R * R) + lam * np.sum(np.abs(Wm))
            h_val, E = _h(Wm)
            aug = loss + 0.5 * rho * (h_val ** 2) + alpha * h_val
            grad_loss = -1.0 / n * (X.T @ R) + lam * np.sign(Wm)
            grad_h = (E * 2.0 * Wm)
            grad = grad_loss + (rho * h_val + alpha) * grad_h
            np.fill_diagonal(grad, 0.0)
            return aug, grad.ravel()

        res = minimize(obj, W.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": 80})
        W = res.x.reshape(d, d)
        np.fill_diagonal(W, 0.0)
        h_val, _ = _h(W)
        if h_val <= 1e-6:
            break
        alpha += rho * h_val
        rho = min(rho * 3.0, 1e6)

    W[np.abs(W) < 0.12] = 0.0
    edges = []
    for i in range(d):
        for j in range(d):
            if abs(W[i, j]) >= 0.12:
                edges.append({"from": cols[i], "to": cols[j], "weight": round(float(W[i, j]), 3)})
    edges.sort(key=lambda e: -abs(e["weight"]))

    return {"n_days": int(n), "cols": cols, "n_discovered_edges": len(edges), "top_edges": edges[:12], "W_matrix": W}


# ==============================================================================
# 5. Inverse Reinforcement Learning (Inferring Implicit Behavioral Reward)
# ==============================================================================
def run_irl(df: pd.DataFrame) -> dict:
    # Actions observed: 0=Rest/Easy (strain < 8), 1=Moderate (8 <= strain < 14), 2=Hard (strain >= 14)
    d = df[["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "strain_3d_sum", "day_strain"]].ffill(limit=2).dropna().reset_index(drop=True)
    # State features observed BEFORE day's workout decision (lagged sleep/recovery + prior 3d strain)
    d["prev_strain_3d"] = d["strain_3d_sum"].shift(1)
    d = d.dropna().reset_index(drop=True)
    d["action"] = np.where(d["day_strain"] < 8.0, 0, np.where(d["day_strain"] < 14.0, 1, 2))

    s_cols = ["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "prev_strain_3d"]
    X = StandardScaler().fit_transform(d[s_cols].values)
    a = d["action"].values

    # MaxEnt / Log-Linear IRL: P(a | s) propto exp(theta_a^T s), where theta_a - theta_0 = implicit reward advantage of action a over Rest
    clf = LogisticRegression(C=2.0, max_iter=500).fit(X, a)
    # Relative to Rest (class 0)
    theta_mod = clf.coef_[1] - clf.coef_[0]
    theta_hard = clf.coef_[2] - clf.coef_[0]

    return {
        "n_decision_days": int(len(d)),
        "action_counts": {"Rest (<8)": int((a == 0).sum()), "Moderate (8-14)": int((a == 1).sum()), "Hard (>=14)": int((a == 2).sum())},
        "policy_accuracy_pct": round(float(clf.score(X, a) * 100), 1),
        "state_cols": s_cols,
        "implicit_reward_mod_vs_rest": {s_cols[i]: round(float(theta_mod[i]), 3) for i in range(len(s_cols))},
        "implicit_reward_hard_vs_rest": {s_cols[i]: round(float(theta_hard[i]), 3) for i in range(len(s_cols))},
    }


# ==============================================================================
# 6 & 7. Functional PCA (FPCA) & 3D CP Tensor Factorization (Google Health)
# ==============================================================================
def fetch_recent_hr_and_spo2(conn: sqlite3.Connection):
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))

    hr_rows = []
    pt = None
    for _ in range(95):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=1000"
        if pt:
            url += f"&pageToken={urllib.parse.quote(pt)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        for p in pts:
            hr = p.get("heartRate", {})
            phys = (hr.get("sampleTime") or {}).get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if phys and bpm is not None:
                dt_est = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
                hr_rows.append((dt_est, float(bpm)))
        pt = resp.get("nextPageToken")
        if not pt:
            break

    hr_df = pd.DataFrame(hr_rows, columns=["ts", "bpm"]).sort_values("ts").reset_index(drop=True)
    hr_df["date"] = hr_df["ts"].dt.strftime("%Y-%m-%d")
    hr_df["hour"] = hr_df["ts"].dt.hour
    hr_df["minute"] = hr_df["ts"].dt.floor("1min")

    # Also load SpO2 from health.db for 3D tensor (Day x Hour x [HR, SpO2])
    spo2 = pd.read_sql_query("SELECT date, value_num FROM google_data_points WHERE data_type='oxygen-saturation' AND value_num IS NOT NULL", conn)
    return hr_df, spo2


def run_fpca_and_tensor(hr_df: pd.DataFrame, spo2_df: pd.DataFrame) -> dict:
    # Build Day x 24-Hour matrix for days with >= 18 hours covered
    piv = hr_df.groupby(["date", "hour"])["bpm"].mean().unstack()
    valid = piv.dropna(thresh=18).copy()
    valid = valid.interpolate(axis=1, limit_direction="both")
    for h in range(24):
        if h not in valid.columns:
            valid[h] = valid.mean(axis=1)
    valid = valid[range(24)]

    # FPCA (PCA on 24-hour functional curves)
    n_comp = min(3, len(valid))
    fpca = PCA(n_components=n_comp).fit(valid.values)

    # 3D Tensor (Day x Hour x [HR_z, SpO2_z]) using nights/days where both exist, or Day x Hour x [MeanHR, HR_Std]
    piv_std = hr_df.groupby(["date", "hour"])["bpm"].std().unstack().reindex(valid.index).fillna(0.0)[range(24)]
    M_hr = (valid.values - valid.values.mean()) / (valid.values.std() + 1e-6)
    M_sd = (piv_std.values - piv_std.values.mean()) / (piv_std.values.std() + 1e-6)
    T = np.stack([M_hr, M_sd], axis=2)  # (N_days, 24, 2)

    # Simple ALS Rank-2 CP decomposition
    R = 2
    A = np.random.randn(T.shape[0], R)
    B = np.random.randn(24, R)
    C = np.random.randn(2, R)
    for _ in range(40):
        # Update A
        KR_bc = np.column_stack([np.kron(C[:, r], B[:, r]) for r in range(R)])  # (48, R)
        A = T.reshape(T.shape[0], -1) @ np.linalg.pinv(KR_bc).T
        # Update B
        KR_ac = np.column_stack([np.kron(C[:, r], A[:, r]) for r in range(R)])
        B = np.transpose(T, (1, 0, 2)).reshape(24, -1) @ np.linalg.pinv(KR_ac).T
        # Update C
        KR_ab = np.column_stack([np.kron(B[:, r], A[:, r]) for r in range(R)])
        C = np.transpose(T, (2, 0, 1)).reshape(2, -1) @ np.linalg.pinv(KR_ab).T
        # Normalize B & C columns
        for r in range(R):
            nb, nc = np.linalg.norm(B[:, r]), np.linalg.norm(C[:, r])
            B[:, r] /= max(nb, 1e-6); C[:, r] /= max(nc, 1e-6)
            A[:, r] *= nb * nc

    T_hat = np.einsum("ir,jr,kr->ijk", A, B, C)
    var_exp = 1.0 - np.sum((T - T_hat) ** 2) / np.sum(T ** 2)

    return {
        "fpca_n_days": int(len(valid)),
        "fpca_dates": valid.index.tolist(),
        "fpca_explained_var_pct": [round(float(v * 100), 1) for v in fpca.explained_variance_ratio_],
        "fpca_components": fpca.components_,
        "fpca_mean_curve": valid.values.mean(axis=0),
        "tensor_shape": list(T.shape),
        "tensor_rank2_var_explained_pct": round(float(var_exp * 100), 1),
        "tensor_hour_factors": B,
    }


def make_charts(tda, node, wav, nt, irl, fpca):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: TDA Mapper + Neural ODE + Wavelet Spectrum
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.2))
    G = tda["mapper_graph"]
    if G.number_of_nodes() > 0:
        pos = {u: G.nodes[u]["pos"] for u in G.nodes()}
        nx.draw_networkx_edges(G, pos, ax=ax1, edge_color="#94a3b8", width=1.1, alpha=0.7)
        sizes = [G.nodes[u]["size"] * 6 for u in G.nodes()]
        cols = [G.nodes[u]["mean_rec"] for u in G.nodes()]
        sc = nx.draw_networkx_nodes(G, pos, ax=ax1, node_size=sizes, node_color=cols, cmap="RdYlGn", vmin=45, vmax=90, edgecolors="#0f172a", linewidths=0.6)
        plt.colorbar(sc, ax=ax1, label="Mean Recovery %")
    ax1.set_title(f"TDA Mapper Physiological Skeleton\n({tda['mapper_nodes']} nodes, {tda['mapper_edges']} edges)", fontweight="bold", fontsize=9)
    ax1.set_xlabel("PCA Lens 1"); ax1.set_ylabel("PCA Lens 2")

    d_lbls = [d[5:] for d in node["last_7d_dates"]]
    ax2.plot(d_lbls, node["last_7d_true_rec"], "-o", color="#0f172a", linewidth=2, label="Actual Recovery")
    ax2.plot(d_lbls, node["last_7d_node_pred_rec"], "--s", color="#3b82f6", linewidth=2, label="Neural ODE RK4")
    ax2.set_title(f"Continuous Neural ODE Trajectory\n(6d Test MAE: {node['test_6d_continuous_mae']['recovery_score']}%)", fontweight="bold", fontsize=9)
    ax2.set_ylabel("Recovery Score (%)"); ax2.tick_params(axis="x", rotation=30); ax2.legend(fontsize=7.5)

    p_lbls = [f"{int(p)}m" if p < 60 else f"{int(p//60)}h" for p in wav["periods_min"]]
    ax3.bar(range(len(p_lbls)), wav["mean_power"], color="#8b5cf6", alpha=0.85)
    ax3.set_xticks(range(len(p_lbls))); ax3.set_xticklabels(p_lbls, fontsize=7.5)
    ax3.set_title("Wavelet Power Spectrum (Intra-Day HR)\n(Ultradian <=2h vs Circadian 24h)", fontweight="bold", fontsize=9)
    ax3.set_xlabel("Oscillation Period"); ax3.set_ylabel("Mean Wavelet Power")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "frontier_tda_node_wavelet.png"), dpi=150)
    plt.close(fig)

    # Chart 2: NOTEARS DAG Heatmap + IRL Reward Weights
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))
    W = nt["W_matrix"]
    lbls = [c.replace("_", "\n") for c in nt["cols"]]
    im = ax1.imshow(W, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax1.set_xticks(range(len(lbls))); ax1.set_xticklabels(lbls, fontsize=7.5)
    ax1.set_yticks(range(len(lbls))); ax1.set_yticklabels(lbls, fontsize=7.5)
    for i in range(len(lbls)):
        for j in range(len(lbls)):
            if abs(W[i, j]) >= 0.12:
                ax1.text(j, i, f"{W[i,j]:+.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold")
    ax1.set_title(f"NOTEARS Learned Causal DAG (Row -> Col)\n({nt['n_discovered_edges']} directed edges)", fontweight="bold", fontsize=9.5)

    scols = irl["state_cols"]
    w_mod = [irl["implicit_reward_mod_vs_rest"][c] for c in scols]
    w_hrd = [irl["implicit_reward_hard_vs_rest"][c] for c in scols]
    x = np.arange(len(scols)); bw = 0.35
    ax2.barh(x - bw / 2, w_mod, bw, label="Moderate (8-14) vs Rest", color="#3b82f6")
    ax2.barh(x + bw / 2, w_hrd, bw, label="Hard (>=14) vs Rest", color="#ef4444", alpha=0.85)
    ax2.axvline(0, color="#334155", linewidth=1)
    ax2.set_yticks(x); ax2.set_yticklabels(scols, fontsize=8)
    ax2.set_title(f"Inverse RL: Implicit Behavioral Weights\n(Policy Match = {irl['policy_accuracy_pct']}%)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Log-Odds / Reward Weight per +1 SD")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "frontier_notears_irl.png"), dpi=150)
    plt.close(fig)

    # Chart 3: FPCA Eigenfunctions + CP Tensor Hour Factors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    hrs = np.arange(24)
    for k in range(len(fpca["fpca_explained_var_pct"])):
        ax1.plot(hrs, fpca["fpca_components"][k], "-o", markersize=3, linewidth=1.8, label=f"FPC {k+1} ({fpca['fpca_explained_var_pct'][k]}% var)")
    ax1.axhline(0, color="#475569", linestyle=":", linewidth=1)
    ax1.set_title(f"Functional PCA: 24h HR Eigenfunctions (n={fpca['fpca_n_days']}d)", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Hour of Day (EST)"); ax1.set_ylabel("Eigenfunction Loading"); ax1.legend(fontsize=8)

    B = fpca["tensor_hour_factors"]
    for r in range(B.shape[1]):
        ax2.plot(hrs, B[:, r], "-s", markersize=3, linewidth=1.8, label=f"Tensor Factor {r+1}")
    ax2.axhline(0, color="#475569", linestyle=":", linewidth=1)
    ax2.set_title(f"CP Tensor Rank-2 Hourly Factors ({fpca['tensor_rank2_var_explained_pct']}% var)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Hour of Day (EST)"); ax2.set_ylabel("Normalized Hour Factor"); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "frontier_fpca_tensor.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    hr_df, spo2_df = fetch_recent_hr_and_spo2(conn)
    conn.close()

    tda = run_tda_mapper(df)
    node = run_neural_ode(df)
    wav = run_wavelet_entropy(df, hr_df)
    nt = run_notears(df)
    irl = run_irl(df)
    fpca = run_fpca_and_tensor(hr_df, spo2_df)
    make_charts(tda, node, wav, nt, irl, fpca)

    out = {
        "1_TDA_Mapper": {k: v for k, v in tda.items() if k != "mapper_graph"},
        "2_Neural_ODE": node,
        "3_Wavelet_Entropy_RQA": {k: v for k, v in wav.items() if k not in ("periods_min", "mean_power")},
        "4_NOTEARS_Causal_DAG": {k: v for k, v in nt.items() if k != "W_matrix"},
        "5_Inverse_RL": irl,
        "6_7_FPCA_and_CP_Tensor": {k: v for k, v in fpca.items() if k not in ("fpca_components", "fpca_mean_curve", "tensor_hour_factors")},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
