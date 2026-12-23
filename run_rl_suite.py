#!/usr/bin/env python3
"""Run 5 Offline RL algorithms on health.db: CQL, Constrained Safe RL (CMDP), Model-Based 7-Day MPC, Thompson Bandit, and AWR."""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.linear_model import BayesianRidge, LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)

ACTION_NAMES = ["0: Rest (<8)", "1: Mod/Lift (8-12)", "2: Aerobic (12-14.5)", "3: Hard (14.5+)"]
ACTION_STRAINS = [5.5, 10.0, 13.2, 16.0]


def prepare_mdp(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["next_rec"] = d["recovery_score"].shift(-1)
    d["next_hrv"] = d["hrv_rmssd_ms"].shift(-1)
    d["next_rhr"] = d["rhr_bpm"].shift(-1)
    d["next_rhr_vs_med"] = d["rhr_vs_med"].shift(-1)
    d["vo2_fwd7"] = d["vo2_combined"].shift(-7)

    def act_bin(st):
        if st < 8.0: return 0
        if st < 12.0: return 1
        if st < 14.5: return 2
        return 3

    state_cols = ["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "strain_3d_sum", "run_min_7d"]
    sub = d.dropna(subset=state_cols + ["day_strain", "next_rec", "next_hrv", "next_rhr"]).copy()
    sub["action"] = sub["day_strain"].apply(act_bin)
    sub["vo2_diff"] = (sub["vo2_fwd7"] - sub["vo2_combined"]).fillna(0.0)
    sub["unsafe_next"] = ((sub["next_rec"] < 34) | (sub["next_rhr_vs_med"] >= 3.5)).astype(float)
    sub["zone"] = pd.cut(sub["recovery_score"], bins=[-1, 33.9, 66.9, 101], labels=["Red", "Yellow", "Green"])
    sub["reward"] = (
        0.06 * sub["day_strain"]
        + 0.04 * (sub["next_hrv"] - sub["hrv_rmssd_ms"])
        - 0.35 * (sub["next_rhr"] - sub["rhr_bpm"])
        + 0.40 * sub["vo2_diff"]
        - 2.5 * (sub["next_rec"] < 34).astype(float)
        - 1.5 * (sub["next_rhr_vs_med"] >= 3.5).astype(float)
    )
    return sub.reset_index(drop=True)


def zone_top_actions(sub: pd.DataFrame, actions: np.ndarray) -> dict:
    out = {}
    for z in ["Green", "Yellow", "Red"]:
        idx = (sub["zone"] == z).values
        if idx.sum() > 0:
            vals, cnts = np.unique(actions[idx], return_counts=True)
            best_a = int(vals[np.argmax(cnts)])
            out[z] = {
                "top_action": ACTION_NAMES[best_a],
                "mix": {ACTION_NAMES[int(v)]: round(float(c / idx.sum()), 3) for v, c in zip(vals, cnts)},
            }
    return out


# 1. Conservative Q-Learning (CQL-regularized FQI)
def run_cql(sub: pd.DataFrame, state_cols: list) -> dict:
    S = sub[state_cols].values
    A = sub["action"].values
    R = sub["reward"].values
    S_next = sub[state_cols].shift(-1).ffill().values

    # Support count penalty per (zone, action)
    counts = {}
    for z in ["Green", "Yellow", "Red"]:
        for a in range(4):
            counts[(z, a)] = max(1, int(((sub["zone"] == z) & (sub["action"] == a)).sum()))
    pen = np.array([1.2 / np.sqrt(counts[(sub["zone"].iloc[i], int(A[i]))]) for i in range(len(sub))])
    R_cql = R - pen

    gamma = 0.70
    y_q = R_cql.copy()
    q_models = {}
    for _ in range(5):
        new_m = {}
        for a in range(4):
            mask = (A == a)
            m = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42, n_jobs=-1)
            m.fit(S[mask], y_q[mask])
            new_m[a] = m
        q_models = new_m
        q_next = np.column_stack([q_models[a].predict(S_next) for a in range(4)])
        y_q = R_cql + gamma * q_next.max(axis=1)

    q_mat = np.column_stack([q_models[a].predict(S) for a in range(4)])
    best_a = q_mat.argmax(axis=1)
    return {"policy_by_zone": zone_top_actions(sub, best_a), "best_actions": best_a}


# 2. Constrained Safe RL (CMDP: max Strain + VO2 s.t. P(unsafe) <= 5%)
def run_cmdp(sub: pd.DataFrame, state_cols: list) -> dict:
    S = sub[state_cols].values
    A = sub["action"].values
    R_fit = 0.08 * sub["day_strain"].values + 0.40 * sub["vo2_diff"].values
    C_safe = sub["unsafe_next"].values
    S_next = sub[state_cols].shift(-1).ffill().values

    # Fit Q_reward and Q_cost separately, then solve Lagrangian Q_L = Q_r - lam * Q_c
    gamma = 0.65
    qr_m, qc_m = {}, {}
    yr, yc = R_fit.copy(), C_safe.copy()
    for _ in range(4):
        nr, nc = {}, {}
        for a in range(4):
            mask = (A == a)
            nr[a] = xgb.XGBRegressor(n_estimators=70, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42, n_jobs=-1).fit(S[mask], yr[mask])
            nc[a] = xgb.XGBRegressor(n_estimators=70, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42, n_jobs=-1).fit(S[mask], yc[mask])
        qr_m, qc_m = nr, nc
        yr = R_fit + gamma * np.column_stack([qr_m[a].predict(S_next) for a in range(4)]).max(axis=1)
        yc = C_safe + gamma * np.column_stack([qc_m[a].predict(S_next) for a in range(4)]).min(axis=1)

    qr_mat = np.column_stack([qr_m[a].predict(S) for a in range(4)])
    qc_mat = np.column_stack([qc_m[a].predict(S) for a in range(4)])

    # Dual ascent on lambda to target <= 5% immediate unsafe risk (C_safe ~ 0.05 / (1-gamma) ~ 0.14 discounted)
    best_lam = 0.0
    for lam in np.linspace(0.5, 12.0, 24):
        act = (qr_mat - lam * qc_mat).argmax(axis=1)
        est_cost = float(np.mean([qc_mat[i, act[i]] for i in range(len(sub))]))
        best_lam = float(lam)
        if est_cost <= 0.16:
            break

    best_a = (qr_mat - best_lam * qc_mat).argmax(axis=1)
    return {
        "optimal_lambda": round(best_lam, 2),
        "policy_by_zone": zone_top_actions(sub, best_a),
        "best_actions": best_a,
    }


# 3. Model-Based RL (World Model + 7-Day MPC Trajectory Planner from Today Dec 6)
def run_model_based_mpc(sub: pd.DataFrame, state_cols: list) -> dict:
    # World model: (s_t, a_t) -> [next_rec, next_rhr_vs_med, next_hrv]
    X_wm = np.column_stack([sub[state_cols].values, sub["action"].values])
    m_rec = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(X_wm, sub["next_rec"].values)
    m_rhr = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(X_wm, sub["next_rhr_vs_med"].values)
    m_hrv = xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(X_wm, sub["next_hrv"].values)

    # Today's Dec 6 state: rec=54, rhr_vs_med=+5.0, hrv=129.5, sleep=5.95, strain_3d_sum=36.0, run_min_7d=95.0
    s0 = np.array([54.0, 5.0, 129.5, 5.95, 36.0, 95.0])

    def rollout(sched):
        s = s0.copy()
        recs, rhrs, hrvs = [s[0]], [s[1]], [s[2]]
        tot_score = 0.0
        for a in sched:
            x = np.append(s, a).reshape(1, -1)
            n_rec = float(np.clip(m_rec.predict(x)[0], 5, 99))
            n_rhr = float(m_rhr.predict(x)[0])
            n_hrv = float(m_hrv.predict(x)[0])
            st_val = ACTION_STRAINS[a]
            tot_score += 0.06 * st_val + 0.04 * (n_hrv - s[2]) - 0.35 * (n_rhr - s[1]) - (2.5 if n_rec < 34 else 0.0) - (1.5 if n_rhr >= 3.5 else 0.0)
            s = np.array([n_rec, n_rhr, n_hrv, 7.1, 0.67 * s[4] + st_val, max(0.0, s[5] + (45.0 if a >= 2 else -10.0))])
            recs.append(round(n_rec, 1))
            rhrs.append(round(n_rhr, 2))
            hrvs.append(round(n_hrv, 1))
        return {"score": round(tot_score, 2), "sched": [ACTION_NAMES[a] for a in sched], "rec_traj": recs, "rhr_delta_traj": rhrs}

    candidates = {
        "Recovery_First": [0, 1, 2, 1, 2, 0, 1],
        "Polarized_Build": [0, 1, 3, 1, 3, 1, 2],
        "Push_Through": [3, 3, 1, 3, 2, 3, 0],
    }
    res_scheds = {k: rollout(v) for k, v in candidates.items()}

    # Random shooting MPC (400 candidate 7-day schedules)
    best_mpc = None
    for _ in range(400):
        sc = np.random.choice([0, 1, 2, 3], size=7, p=[0.25, 0.35, 0.25, 0.15]).tolist()
        r = rollout(sc)
        if best_mpc is None or r["score"] > best_mpc["score"]:
            best_mpc = r
    res_scheds["MPC_Optimal_Search"] = best_mpc
    return res_scheds


# 4. Bayesian Thompson-Sampling Contextual Bandit
def run_thompson_bandit(sub: pd.DataFrame, state_cols: list) -> dict:
    scaler = StandardScaler()
    S_sc = scaler.fit_transform(sub[state_cols].values)
    A = sub["action"].values
    R = sub["reward"].values

    bandit_models = {}
    for a in range(4):
        mask = (A == a)
        bandit_models[a] = BayesianRidge().fit(S_sc[mask], R[mask])

    # Evaluate on today's Dec 6 state
    s_today = scaler.transform([[54.0, 5.0, 129.5, 5.95, 36.0, 95.0]])
    post = {}
    draws = np.zeros((1000, 4))
    for a in range(4):
        mu, sd = bandit_models[a].predict(s_today, return_std=True)
        post[ACTION_NAMES[a]] = {"mean": round(float(mu[0]), 3), "sd": round(float(sd[0]), 3)}
        draws[:, a] = np.random.normal(mu[0], sd[0], size=1000)
    win_probs = np.bincount(draws.argmax(axis=1), minlength=4) / 1000.0
    for a in range(4):
        post[ACTION_NAMES[a]]["thompson_win_prob"] = round(float(win_probs[a]), 3)

    # Also compute greedy-mean actions across dataset
    means_all = np.column_stack([bandit_models[a].predict(S_sc) for a in range(4)])
    best_a = means_all.argmax(axis=1)
    return {"today_dec6_posteriors": post, "policy_by_zone": zone_top_actions(sub, best_a), "best_actions": best_a}


# 5. Advantage-Weighted Regression (AWR)
def run_awr(sub: pd.DataFrame, state_cols: list) -> dict:
    scaler = StandardScaler()
    S_sc = scaler.fit_transform(sub[state_cols].values)
    S = sub[state_cols].values
    A = sub["action"].values
    R = sub["reward"].values

    v_mod = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(S, R)
    adv = R - v_mod.predict(S)
    weights = np.clip(np.exp(adv / 0.8), 0.05, 20.0)
    awr_policy = LogisticRegression(max_iter=500).fit(S_sc, A, sample_weight=weights)
    pred_a = awr_policy.predict(S_sc)
    return {"policy_by_zone": zone_top_actions(sub, pred_a), "best_actions": pred_a}


def make_charts(sub, cql_res, cmdp_res, ts_res, awr_res, mpc_res):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: Policy comparison heatmap across 4 RL algorithms x 3 Zones
    algos = [("CQL", cql_res["best_actions"]), ("CMDP (Safe)", cmdp_res["best_actions"]), ("Thompson Bandit", ts_res["best_actions"]), ("AWR", awr_res["best_actions"])]
    zones = ["Green", "Yellow", "Red"]
    mat = np.zeros((4, 3))
    for i, (_, acts) in enumerate(algos):
        for j, z in enumerate(zones):
            idx = (sub["zone"] == z).values
            mat[i, j] = float(np.mean([ACTION_STRAINS[int(a)] for a in acts[idx]])) if idx.sum() else 10.0

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    im = ax.imshow(mat, cmap="YlOrRd", vmin=5, vmax=16)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Green (≥67%)", "Yellow (34–66%)", "Red (<34%)"])
    ax.set_yticks(range(4)); ax.set_yticklabels([a[0] for a in algos])
    for i in range(4):
        for j in range(3):
            ax.text(j, i, f"{mat[i, j]:.1f} strain", ha="center", va="center", fontweight="bold", color="#0f172a")
    plt.colorbar(im, ax=ax, label="Recommended Target Strain")
    ax.set_title("Offline RL Policy Comparison: Recommended Strain by Morning Zone", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "rl5_policy_comparison.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Model-Based 7-Day MPC Rollouts from Today (Dec 6)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    days = list(range(8))
    colors = {"Recovery_First": "#16a34a", "Polarized_Build": "#2563eb", "Push_Through": "#dc2626", "MPC_Optimal_Search": "#7c3aed"}
    for name, res in mpc_res.items():
        ax1.plot(days, res["rec_traj"], "-o", markersize=4, linewidth=2, color=colors[name], label=f"{name} (score={res['score']})")
        ax2.plot(days, res["rhr_delta_traj"], "-s", markersize=4, linewidth=2, color=colors[name], label=name)
    ax1.axhline(34, color="#dc2626", linestyle=":", linewidth=1)
    ax1.set_title("Model-Based 7-Day Rollout: Recovery % from Dec 6", fontweight="bold")
    ax1.set_xlabel("Days Ahead"); ax1.set_ylabel("Predicted Recovery %")
    ax1.legend(fontsize=7.5)
    ax2.axhline(0, color="#64748b", linestyle=":", linewidth=1)
    ax2.set_title("Model-Based 7-Day Rollout: RHR vs 30d Median", fontweight="bold")
    ax2.set_xlabel("Days Ahead"); ax2.set_ylabel("RHR Delta (bpm)")
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "rl5_mpc_7day_rollout.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    conn.close()

    state_cols = ["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "strain_3d_sum", "run_min_7d"]
    sub = prepare_mdp(df)

    cql_res = run_cql(sub, state_cols)
    cmdp_res = run_cmdp(sub, state_cols)
    mpc_res = run_model_based_mpc(sub, state_cols)
    ts_res = run_thompson_bandit(sub, state_cols)
    awr_res = run_awr(sub, state_cols)

    make_charts(sub, cql_res, cmdp_res, ts_res, awr_res, mpc_res)

    for r in (cql_res, cmdp_res, ts_res, awr_res):
        r.pop("best_actions", None)

    print(json.dumps({
        "n_transitions": int(len(sub)),
        "1_CQL": cql_res,
        "2_CMDP_Safe_RL": cmdp_res,
        "3_Model_Based_MPC_Dec6": mpc_res,
        "4_Thompson_Bandit": ts_res,
        "5_AWR": awr_res,
    }, indent=2))


if __name__ == "__main__":
    main()
