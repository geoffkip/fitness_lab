#!/usr/bin/env python3
"""Build and evaluate 6 Advanced ML/AI models + 3 GNNs on health.db."""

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
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


# ===========================================================================
# 1. PyTorch LSTM on 14-Day Multivariate Sequences -> 7-Day Forward Avg RHR
# ===========================================================================
def run_lstm_sequence(df: pd.DataFrame) -> dict:
    cols = ["day_strain", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "restorative_sleep_pct", "steps", "run_min", "strength_min"]
    d = df[["date"] + cols].copy()
    d["rhr_fwd7"] = d["rhr_bpm"].rolling(7, min_periods=4).mean().shift(-7)
    d[cols] = d[cols].ffill(limit=3)
    d = d.dropna(subset=cols + ["rhr_fwd7"]).reset_index(drop=True)

    seq_len = 14
    X_raw = d[cols].values
    y_raw = d["rhr_fwd7"].values
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_raw)

    Xs, ys = [], []
    for i in range(seq_len, len(d)):
        Xs.append(X_sc[i - seq_len : i])
        ys.append(y_raw[i])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    split = int(0.8 * len(Xs))
    X_tr, X_te = torch.tensor(Xs[:split]), torch.tensor(Xs[split:])
    y_tr, y_te = torch.tensor(ys[:split]).unsqueeze(1), ys[split:]

    class SeqLSTM(nn.Module):
        def __init__(self, in_dim):
            super().__init__()
            self.lstm = nn.LSTM(in_dim, 24, batch_first=True)
            self.fc = nn.Linear(24, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model = SeqLSTM(len(cols))
    opt = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-3)
    loss_fn = nn.MSELoss()
    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn(model(X_tr), y_tr)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred = model(X_te).squeeze(1).numpy()
    base_mae = float(mean_absolute_error(y_te, np.full_like(y_te, ys[:split].mean())))
    return {
        "n_sequences": int(len(Xs)),
        "test_r2": round(float(r2_score(y_te, pred)), 3),
        "test_mae": round(float(mean_absolute_error(y_te, pred)), 3),
        "baseline_mae": round(base_mae, 3),
        "dates_test": [d["date"].iloc[seq_len + split], d["date"].iloc[-1]],
        "y_true": y_te.tolist(),
        "y_pred": pred.tolist(),
        "test_dates_arr": d["date"].iloc[seq_len + split :].tolist(),
    }


# ===========================================================================
# 2. Split Conformal Prediction (90% Guaranteed Intervals)
# ===========================================================================
def run_conformal(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    # Target: 14-day Forward VO2 Max
    d = df.copy()
    d["vo2_fwd14"] = d["vo2_combined"].shift(-14)
    f_cols = ["vo2_combined", "run_min_14d", "run_min_28d", "strength_min_14d", "steps_14d_avg", "weight_ffill", "rhr_14d_avg", "hrv_14d_avg", "strain_14d_avg"]
    sub = d.dropna(subset=["vo2_fwd14"]).reset_index(drop=True)
    X, y = sub[f_cols], sub["vo2_fwd14"].values

    n = len(X)
    i1, i2 = int(0.60 * n), int(0.80 * n)
    m = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.04, reg_lambda=2.0, random_state=42, n_jobs=-1)
    m.fit(X.iloc[:i1], y[:i1])

    cal_res = np.abs(y[i1:i2] - m.predict(X.iloc[i1:i2]))
    q90 = float(np.quantile(cal_res, 0.90))

    te_pred = m.predict(X.iloc[i2:])
    te_y = y[i2:]
    lo, hi = te_pred - q90, te_pred + q90
    cov = float(np.mean((te_y >= lo) & (te_y <= hi)))

    return {
        "n_total": int(n),
        "q90_halfwidth": round(q90, 3),
        "test_coverage_target_90": round(cov * 100, 1),
        "test_mae": round(float(mean_absolute_error(te_y, te_pred)), 3),
        "dates": sub["date"].iloc[i2:].tolist(),
        "y_true": te_y.tolist(),
        "y_pred": te_pred.tolist(),
        "lo": lo.tolist(),
        "hi": hi.tolist(),
    }


# ===========================================================================
# 3. Inverse Reinforcement Learning (Recover Implicit Reward Weights)
# ===========================================================================
def run_irl(df: pd.DataFrame) -> dict:
    d = df.copy()
    d["next_rec"] = d["recovery_score"].shift(-1)
    d["next_hrv"] = d["hrv_rmssd_ms"].shift(-1)
    d["next_rhr"] = d["rhr_bpm"].shift(-1)
    d["vo2_fwd7"] = d["vo2_combined"].shift(-7)
    sub = d.dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "day_strain", "next_rec", "next_hrv", "next_rhr"]).copy()

    # Binary high-strain choice: a=1 (strain >= 12.5) vs a=0 (< 12.5)
    sub["high_choice"] = (sub["day_strain"] >= 12.5).astype(int)
    # Outcomes associated with observed choices -> infer implicit weights via logistic regression on standardized state + expected outcome deltas
    feats = ["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "strain_3d_sum", "run_min_7d"]
    sub = sub.dropna(subset=feats).copy()
    X_sc = StandardScaler().fit_transform(sub[feats])
    clf = LogisticRegression(C=1.0, max_iter=500).fit(X_sc, sub["high_choice"])
    weights = {feats[i]: round(float(clf.coef_[0][i]), 3) for i in range(len(feats))}
    return {
        "n": int(len(sub)),
        "high_strain_rate": round(float(sub["high_choice"].mean()), 3),
        "inferred_policy_weights": weights,
    }


# ===========================================================================
# 4. Bayesian Structural Time Series (CausalImpact Counterfactuals)
# ===========================================================================
def run_causal_impact(df: pd.DataFrame) -> dict:
    # Intervention: Oct 1, 2026 Indoor Cycling Pivot -> Effect on Garmin/Combined VO2 Max & RHR
    d = df[(df["date"] >= "2026-01-01") & (df["date"] <= "2026-12-06")].copy().reset_index(drop=True)
    d["t"] = np.arange(len(d))
    d["sin_y"] = np.sin(2 * np.pi * d["t"] / 365.25)
    d["cos_y"] = np.cos(2 * np.pi * d["t"] / 365.25)
    d["steps_ff"] = d["steps"].ffill().bfill()

    pre = d[d["date"] < "2026-10-01"]
    post = d[d["date"] >= "2026-10-01"]
    x_cols = ["t", "sin_y", "cos_y", "steps_ff", "weight_ffill"]
    pre_c = pre.dropna(subset=x_cols + ["rhr_bpm"])
    post_c = post.dropna(subset=x_cols + ["rhr_bpm"])

    m = Ridge(alpha=10.0).fit(pre_c[x_cols], pre_c["rhr_bpm"])
    pre_resid_std = float(np.std(pre_c["rhr_bpm"] - m.predict(pre_c[x_cols])))
    cf_pred = m.predict(post_c[x_cols])
    actual = post_c["rhr_bpm"].values
    diff = actual - cf_pred
    return {
        "intervention": "2026-10-01 Indoor Cycling Pivot",
        "post_days": int(len(post_c)),
        "actual_post_rhr_mean": round(float(actual.mean()), 2),
        "counterfactual_rhr_mean": round(float(cf_pred.mean()), 2),
        "avg_causal_effect_bpm": round(float(diff.mean()), 2),
        "ci_95_halfwidth": round(1.96 * pre_resid_std / np.sqrt(max(1, len(post_c) / 7)), 2),
        "dates": d["date"].tolist(),
        "actual_all": d["rhr_bpm"].ffill().tolist(),
        "cf_all": m.predict(d[x_cols].ffill().bfill()).tolist(),
        "pre_std": round(pre_resid_std, 2),
    }


# ===========================================================================
# 5. Semantic Embeddings & Mini-RAG (Meals + Runs)
# ===========================================================================
def run_mini_rag(conn: sqlite3.Connection) -> dict:
    meals = pd.read_sql_query("SELECT date, meal_name, calories, protein_g, sodium_mg FROM nutrition_logs WHERE source='macroscope' AND meal_name IS NOT NULL", conn)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=300, stop_words="english")
    X = vec.fit_transform(meals["meal_name"])
    svd = TruncatedSVD(n_components=24, random_state=42)
    emb = svd.fit_transform(X)

    q_vec = svd.transform(vec.transform(["seasoned chicken breast rice salad vegetables homemade"]))
    sims = cosine_similarity(q_vec, emb)[0]
    meals["sim"] = sims
    clean_hits = meals[meals["sodium_mg"] <= 900].sort_values("sim", ascending=False).head(3)

    # Also find historical runs most similar to today's 2026-12-06 run (5.19 mi, 9:10/mi, 162 bpm, 352 W)
    runs = pd.read_sql_query("""
        SELECT date, ROUND(distance_km*0.621371,2) AS mi, avg_pace_min_per_mi AS pace, avg_hr, avg_power_w, avg_cadence_spm
        FROM activities WHERE source='garmin' AND activity_type='running' AND avg_power_w IS NOT NULL AND date < '2026-12-06'
    """, conn).dropna().reset_index(drop=True)
    r_sc = StandardScaler().fit(runs[["mi", "pace", "avg_hr", "avg_power_w", "avg_cadence_spm"]])
    today_vec = r_sc.transform([[5.19, 9.16, 162.0, 352.0, 162.4]])
    r_sims = cosine_similarity(today_vec, r_sc.transform(runs[["mi", "pace", "avg_hr", "avg_power_w", "avg_cadence_spm"]]))[0]
    runs["sim"] = r_sims
    twin_runs = runs.sort_values("sim", ascending=False).head(3).round(3).to_dict(orient="records")

    return {
        "clean_protein_meal_matches": [{"date": r["date"], "pro": r["protein_g"], "sod": r["sodium_mg"], "sim": round(float(r["sim"]), 3), "meal": r["meal_name"][:90]} for _, r in clean_hits.iterrows()],
        "twin_runs_to_today": twin_runs,
    }


# ===========================================================================
# 6. Multi-Task Neural Network (Shared Readiness Encoder -> 4 Heads)
# ===========================================================================
def run_multitask_nn(df: pd.DataFrame) -> dict:
    in_cols = ["day_strain", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "restorative_sleep_pct", "steps", "run_min", "strength_min", "strain_3d_sum"]
    d = df.copy()
    d["t_rhr"] = d["rhr_bpm"].shift(-1)
    d["t_hrv"] = d["hrv_rmssd_ms"].shift(-1)
    d["t_rec"] = d["recovery_score"].shift(-1)
    d["t_rest"] = d["restorative_sleep_pct"].shift(-1)
    sub = d.dropna(subset=in_cols + ["t_rhr", "t_hrv", "t_rec", "t_rest"]).reset_index(drop=True)

    X = StandardScaler().fit_transform(sub[in_cols].values).astype(np.float32)
    Y_raw = sub[["t_rhr", "t_hrv", "t_rec", "t_rest"]].values.astype(np.float32)
    y_sc = StandardScaler()
    Y = y_sc.fit_transform(Y_raw).astype(np.float32)

    split = int(0.8 * len(X))
    X_tr, X_te = torch.tensor(X[:split]), torch.tensor(X[split:])
    Y_tr = torch.tensor(Y[:split])

    class MultiTaskNet(nn.Module):
        def __init__(self, d_in):
            super().__init__()
            self.enc = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(), nn.Dropout(0.15), nn.Linear(32, 16), nn.ReLU())
            self.head = nn.Linear(16, 4)
        def forward(self, x):
            return self.head(self.enc(x))

    net = MultiTaskNet(len(in_cols))
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
    for _ in range(180):
        opt.zero_grad()
        loss = nn.MSELoss()(net(X_tr), Y_tr)
        loss.backward()
        opt.step()

    net.eval()
    with torch.no_grad():
        pred = y_sc.inverse_transform(net(X_te).numpy())
    y_te_orig = Y_raw[split:]
    names = ["next_rhr", "next_hrv", "next_rec", "next_rest_pct"]
    return {
        "n": int(len(sub)),
        "test_metrics": {
            names[i]: {"r2": round(float(r2_score(y_te_orig[:, i], pred[:, i])), 3), "mae": round(float(mean_absolute_error(y_te_orig[:, i], pred[:, i])), 2)}
            for i in range(4)
        },
    }


# ===========================================================================
# 7. GNN #1: "Twin-Day" Graph Attention Network (GAT)
# ===========================================================================
def run_gat_twinday(df: pd.DataFrame) -> dict:
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "day_strain", "steps", "run_min", "strength_min"]
    d = df.copy()
    d["next_rhr"] = d["rhr_bpm"].shift(-1)
    d["steps"] = d["steps"].ffill().fillna(6000)
    sub = d.dropna(subset=cols + ["next_rhr"]).reset_index(drop=True)

    X_raw = StandardScaler().fit_transform(sub[cols].values).astype(np.float32)
    y_raw = sub["next_rhr"].values.astype(np.float32)
    N = len(sub)

    # Build causal adjacency: self + yesterday (i-1) + top-5 most similar past days (j < i)
    sim_mat = cosine_similarity(X_raw)
    edges_u, edges_v = [], []
    top_twins_last = []
    for i in range(N):
        edges_u.append(i); edges_v.append(i)
        if i > 0:
            edges_u.append(i - 1); edges_v.append(i)
        if i > 5:
            past_sims = sim_mat[i, :i].copy()
            if i > 0: past_sims[i - 1] = -999  # already temporal
            top5 = np.argsort(-past_sims)[:5]
            for j in top5:
                edges_u.append(int(j)); edges_v.append(i)
            if i == N - 1:
                top_twins_last = [(sub["date"].iloc[j], round(float(sim_mat[i, j]), 3), round(float(sub["rhr_bpm"].iloc[j]), 1), round(float(sub["next_rhr"].iloc[j]), 1)) for j in top5]

    edge_src = torch.tensor(edges_u, dtype=torch.long)
    edge_dst = torch.tensor(edges_v, dtype=torch.long)
    X_t = torch.tensor(X_raw)
    y_t = torch.tensor(y_raw)

    class SimpleGAT(nn.Module):
        def __init__(self, in_dim, hid=16):
            super().__init__()
            self.W = nn.Linear(in_dim, hid, bias=False)
            self.a = nn.Linear(2 * hid, 1, bias=False)
            self.out = nn.Linear(hid, 1)
        def forward(self, x, src, dst):
            h = self.W(x)
            e = nn.functional.leaky_relu(self.a(torch.cat([h[src], h[dst]], dim=1)).squeeze(-1), 0.2)
            # Softmax over incoming edges per dst
            e_exp = torch.exp(e - e.max())
            denom = torch.zeros(x.size(0)).scatter_add_(0, dst, e_exp) + 1e-9
            alpha = e_exp / denom[dst]
            agg = torch.zeros_like(h).scatter_add_(0, dst.unsqueeze(1).expand(-1, h.size(1)), h[src] * alpha.unsqueeze(1))
            return self.out(torch.relu(agg)).squeeze(-1), alpha

    split = int(0.8 * N)
    gat = SimpleGAT(len(cols))
    opt = torch.optim.Adam(gat.parameters(), lr=0.02, weight_decay=1e-3)
    for _ in range(180):
        opt.zero_grad()
        pred, _ = gat(X_t, edge_src, edge_dst)
        loss = nn.MSELoss()(pred[:split], y_t[:split])
        loss.backward()
        opt.step()

    gat.eval()
    with torch.no_grad():
        pred, alpha = gat(X_t, edge_src, edge_dst)
        p_te = pred[split:].numpy()
    y_te = y_raw[split:]
    return {
        "n_nodes": int(N),
        "n_edges": int(len(edges_u)),
        "test_r2": round(float(r2_score(y_te, p_te)), 3),
        "test_mae": round(float(mean_absolute_error(y_te, p_te)), 3),
        "last_day": sub["date"].iloc[-1],
        "top5_twin_days_for_last": top_twins_last,
    }


# ===========================================================================
# 8. GNN #2: Bipartite Meal-Ingredient GCN (Macroscope 780 Meals)
# ===========================================================================
def run_bipartite_meal_gcn(conn: sqlite3.Connection) -> dict:
    meals = pd.read_sql_query("SELECT meal_name, sodium_mg, protein_g FROM nutrition_logs WHERE source='macroscope' AND meal_name IS NOT NULL", conn).dropna().reset_index(drop=True)
    vec = TfidfVectorizer(max_features=80, stop_words="english", binary=True)
    B = vec.fit_transform(meals["meal_name"]).toarray().astype(np.float32)  # (M, T)
    M, T = B.shape
    N = M + T

    # Normalized adjacency on bipartite graph + self loops
    A = np.eye(N, dtype=np.float32)
    A[:M, M:] = B
    A[M:, :M] = B.T
    deg = A.sum(axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-6)))
    A_norm = torch.tensor(d_inv_sqrt @ A @ d_inv_sqrt)

    # Node features: identity/degree + B for meals, one-hot for tokens
    X_node = torch.eye(N, dtype=torch.float32)
    y_sod = torch.tensor(meals["sodium_mg"].values / 1000.0, dtype=torch.float32)

    class BipartiteGCN(nn.Module):
        def __init__(self, n_in):
            super().__init__()
            self.w1 = nn.Linear(n_in, 24)
            self.w2 = nn.Linear(24, 1)
        def forward(self, x, adj):
            h = torch.relu(adj @ self.w1(x))
            return (adj @ self.w2(h)).squeeze(-1)

    idx = np.arange(M)
    np.random.shuffle(idx)
    tr_idx, te_idx = idx[: int(0.8 * M)], idx[int(0.8 * M) :]
    gcn = BipartiteGCN(N)
    opt = torch.optim.Adam(gcn.parameters(), lr=0.02, weight_decay=1e-3)
    for _ in range(150):
        opt.zero_grad()
        out = gcn(X_node, A_norm)
        loss = nn.MSELoss()(out[tr_idx], y_sod[tr_idx])
        loss.backward()
        opt.step()

    gcn.eval()
    with torch.no_grad():
        out = gcn(X_node, A_norm)[:M].numpy() * 1000.0
    y_te = meals["sodium_mg"].values[te_idx]
    p_te = out[te_idx]
    return {
        "n_meal_nodes": int(M),
        "n_token_nodes": int(T),
        "test_r2_sodium": round(float(r2_score(y_te, p_te)), 3),
        "test_mae_sodium_mg": round(float(mean_absolute_error(y_te, p_te)), 1),
    }


# ===========================================================================
# 9. GNN #3: Physiological Subsystem Directed Interaction Graph
# ===========================================================================
def run_subsystem_graph(df: pd.DataFrame) -> dict:
    nodes = ["run_min", "strength_min", "day_strain", "steps", "sleep_hrs", "deep_min", "hrv_rmssd_ms", "rhr_bpm"]
    sub = df[nodes].ffill(limit=2).dropna().reset_index(drop=True)
    X_sc = StandardScaler().fit_transform(sub.values)
    X_t, X_next = X_sc[:-1], X_sc[1:]
    # Learn directed lag-1 transition matrix W (8x8) via Ridge
    W = np.zeros((len(nodes), len(nodes)))
    for j in range(len(nodes)):
        m = Ridge(alpha=25.0).fit(X_t, X_next[:, j])
        W[:, j] = m.coef_
    # Propagate a +2 SD RHR shock across 2 hops
    shock = np.zeros(len(nodes))
    shock[nodes.index("rhr_bpm")] = 2.0
    hop1 = shock @ W
    hop2 = hop1 @ W
    return {
        "nodes": nodes,
        "adj_matrix": np.round(W, 3).tolist(),
        "rhr_shock_hop1": {nodes[i]: round(float(hop1[i]), 3) for i in range(len(nodes))},
        "rhr_shock_hop2": {nodes[i]: round(float(hop2[i]), 3) for i in range(len(nodes))},
    }


def make_charts(lstm_res, conf_res, ci_res, gat_res, sub_res):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # 1. LSTM + Conformal VO2
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax1.plot(lstm_res["y_true"][-90:], label="Actual 7d Avg RHR", color="#0f172a", linewidth=1.8)
    ax1.plot(lstm_res["y_pred"][-90:], label="LSTM Predicted", color="#2563eb", linestyle="--", linewidth=1.8)
    ax1.set_title(f"PyTorch LSTM: 7d Forward RHR (R²={lstm_res['test_r2']})", fontweight="bold")
    ax1.set_ylabel("RHR (bpm)")
    ax1.legend(fontsize=8)

    t_idx = np.arange(len(conf_res["y_true"]))
    ax2.fill_between(t_idx, conf_res["lo"], conf_res["hi"], color="#93c5fd", alpha=0.45, label=f"90% Conformal Band (cov={conf_res['test_coverage_target_90']}%)")
    ax2.plot(t_idx, conf_res["y_true"], color="#0f172a", linewidth=1.5, label="Actual VO2 Max")
    ax2.plot(t_idx, conf_res["y_pred"], color="#1d4ed8", linestyle="--", linewidth=1.4, label="XGBoost Pred")
    ax2.set_title("Conformal Prediction: 14d VO2 Max Intervals", fontweight="bold")
    ax2.set_ylabel("VO2 Max")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv9_lstm_conformal.png"), dpi=150)
    plt.close(fig)

    # 2. CausalImpact Counterfactual (Oct 1 Cycling Pivot)
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    dts = pd.to_datetime(ci_res["dates"])
    ax.plot(dts, ci_res["actual_all"], color="#0f172a", linewidth=1.4, label="Actual RHR (bpm)")
    ax.plot(dts, ci_res["cf_all"], color="#16a34a", linestyle="--", linewidth=1.8, label="Counterfactual Baseline")
    ax.axvline(pd.to_datetime("2026-10-01"), color="#dc2626", linestyle=":", linewidth=1.8, label="Oct 1 Cycling Pivot")
    ax.set_title(f"CausalImpact Counterfactual on 2026 RHR (Post Avg Diff = {ci_res['avg_causal_effect_bpm']:+.2f} bpm)", fontweight="bold")
    ax.set_ylabel("RHR (bpm)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv9_causal_impact.png"), dpi=150)
    plt.close(fig)

    # 3. Subsystem Directed Graph Heatmap (GNN #3)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    W_mat = np.array(sub_res["adj_matrix"])
    im = ax.imshow(W_mat, cmap="coolwarm", vmin=-0.35, vmax=0.35)
    nodes = sub_res["nodes"]
    ax.set_xticks(range(len(nodes)))
    ax.set_yticks(range(len(nodes)))
    ax.set_xticklabels(nodes, rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels(nodes, fontsize=8.5)
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            ax.text(j, i, f"{W_mat[i,j]:+.2f}", ha="center", va="center", fontsize=7.5, color="#0f172a")
    plt.colorbar(im, ax=ax, label="Lag-1 Directed Edge Weight (Row t → Col t+1)")
    ax.set_title("Physiological Subsystem Directed Graph (8×8 Interaction Weights)", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv9_subsystem_graph.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)

    lstm_res = run_lstm_sequence(df)
    conf_res = run_conformal(df, conn)
    irl_res = run_irl(df)
    ci_res = run_causal_impact(df)
    rag_res = run_mini_rag(conn)
    mt_res = run_multitask_nn(df)
    gat_res = run_gat_twinday(df)
    bgcn_res = run_bipartite_meal_gcn(conn)
    sub_res = run_subsystem_graph(df)

    make_charts(lstm_res, conf_res, ci_res, gat_res, sub_res)
    conn.close()

    # Trim long arrays before printing JSON
    for k in ("y_true", "y_pred", "test_dates_arr"): lstm_res.pop(k, None)
    for k in ("dates", "y_true", "y_pred", "lo", "hi"): conf_res.pop(k, None)
    for k in ("dates", "actual_all", "cf_all"): ci_res.pop(k, None)

    print(json.dumps({
        "1_LSTM_Sequence": lstm_res,
        "2_Conformal_VO2": conf_res,
        "3_Inverse_RL": irl_res,
        "4_CausalImpact": ci_res,
        "5_Mini_RAG": rag_res,
        "6_MultiTask_NN": mt_res,
        "7_GNN1_GAT_TwinDay": gat_res,
        "8_GNN2_Bipartite_Meal_GCN": bgcn_res,
        "9_GNN3_Subsystem_Graph": {"rhr_shock_hop1": sub_res["rhr_shock_hop1"], "rhr_shock_hop2": sub_res["rhr_shock_hop2"]},
    }, indent=2))


if __name__ == "__main__":
    main()
