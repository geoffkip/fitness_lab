#!/usr/bin/env python3
"""Run Offline RL (FQI), NLP (TF-IDF + NMF on Macroscope), Banister/Seasonal Time-Series, and IsolationForest Anomaly Detection."""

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
from sklearn.decomposition import NMF
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def run_rl_fqi(df: pd.DataFrame) -> dict:
    # Build transitions (s_t, a_t, r_t, s_{t+1})
    d = df.copy()
    d["next_rec"] = d["recovery_score"].shift(-1)
    d["next_hrv"] = d["hrv_rmssd_ms"].shift(-1)
    d["next_rhr"] = d["rhr_bpm"].shift(-1)
    d["next_rhr_vs_med"] = d["rhr_vs_med"].shift(-1)
    d["vo2_fwd7"] = d["vo2_combined"].shift(-7)

    # Discretize action from day_strain
    def act_bin(st):
        if st < 8.0: return 0
        if st < 12.0: return 1
        if st < 14.5: return 2
        return 3

    state_cols = ["recovery_score", "rhr_vs_med", "hrv_rmssd_ms", "sleep_hrs", "strain_3d_sum", "run_min_7d"]
    next_cols = ["next_rec", "next_rhr_vs_med", "next_hrv", "sleep_hrs", "strain_3d_sum", "run_min_7d"]
    sub = d.dropna(subset=state_cols + ["day_strain", "next_rec", "next_hrv", "next_rhr"]).copy()
    sub["action"] = sub["day_strain"].apply(act_bin)

    # Reward balances fitness/strain stimulus vs recovery & immune penalties
    vo2_diff = (sub["vo2_fwd7"] - sub["vo2_combined"]).fillna(0.0)
    sub["reward"] = (
        0.06 * sub["day_strain"]
        + 0.04 * (sub["next_hrv"] - sub["hrv_rmssd_ms"])
        - 0.35 * (sub["next_rhr"] - sub["rhr_bpm"])
        + 0.40 * vo2_diff
        - 2.5 * (sub["next_rec"] < 34).astype(float)
        - 1.5 * (sub["next_rhr_vs_med"] >= 3.5).astype(float)
    )

    S = sub[state_cols].values
    A = sub["action"].values
    R = sub["reward"].values
    S_next = sub[state_cols].shift(-1).ffill().values

    # Fitted Q-Iteration (5 iterations, gamma=0.7)
    gamma = 0.70
    q_models = {}
    # Init target = R
    y_q = R.copy()
    for it in range(5):
        new_q_models = {}
        for a in range(4):
            mask = (A == a)
            m = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42, n_jobs=-1)
            m.fit(S[mask], y_q[mask])
            new_q_models[a] = m
        q_models = new_q_models
        q_next_mat = np.column_stack([q_models[a].predict(S_next) for a in range(4)])
        y_q = R + gamma * q_next_mat.max(axis=1)

    q_mat = np.column_stack([q_models[a].predict(S) for a in range(4)])
    best_a = q_mat.argmax(axis=1)
    sub["rl_action"] = best_a
    sub["obs_q"] = [q_mat[i, A[i]] for i in range(len(sub))]
    sub["rl_q"] = q_mat.max(axis=1)

    action_names = ["0: Rest (<8)", "1: Mod/Lift (8-12)", "2: Aerobic (12-14.5)", "3: Hard (14.5+)"]
    # Policy table by Recovery Zone
    sub["zone"] = pd.cut(sub["recovery_score"], bins=[-1, 33.9, 66.9, 101], labels=["Red (<34%)", "Yellow (34-66%)", "Green (67%+)"])
    zone_q = sub.groupby("zone", observed=False)[["obs_q", "rl_q"]].mean().round(3).to_dict(orient="index")
    zone_act_dist = {}
    for z in ["Red (<34%)", "Yellow (34-66%)", "Green (67%+)"]:
        z_sub = sub[sub["zone"] == z]
        vc = z_sub["rl_action"].value_counts(normalize=True).round(3).to_dict()
        zone_act_dist[z] = {action_names[int(k)]: float(v) for k, v in vc.items()}

    # Chart: Heatmap of mean Q-value by Recovery Zone x Action
    heat = np.zeros((3, 4))
    z_labels = ["Green (67%+)", "Yellow (34-66%)", "Red (<34%)"]
    for zi, z in enumerate(z_labels):
        idx = (sub["zone"] == z).values
        if idx.sum() > 0:
            heat[zi, :] = q_mat[idx].mean(axis=0)

    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    im = ax.imshow(heat, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(action_names)
    ax.set_yticks(range(3))
    ax.set_yticklabels(z_labels)
    for i in range(3):
        for j in range(4):
            ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontweight="bold", color="#0f172a")
    plt.colorbar(im, ax=ax, label="Expected Q-Value (Long-Term Fitness/Recovery)")
    ax.set_title("Offline RL (Fitted Q-Iteration): Expected Value by Morning Zone & Action", fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "ml_rl_policy.png"), dpi=150)
    plt.close(fig)

    return {
        "n_transitions": int(len(sub)),
        "mean_observed_q": round(float(sub["obs_q"].mean()), 3),
        "mean_rl_policy_q": round(float(sub["rl_q"].mean()), 3),
        "zone_q_comparison": zone_q,
        "recommended_action_mix": zone_act_dist,
    }


def run_nlp_macroscope(conn: sqlite3.Connection) -> dict:
    meals = pd.read_sql_query("""
        SELECT id, date, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs
        WHERE source='macroscope' AND meal_name IS NOT NULL
    """, conn)
    # Clean prefix [meal_type]
    meals["clean_text"] = meals["meal_name"].str.replace(r"^\[[^\]]+\]\s*", "", regex=True)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=150, min_df=4, stop_words="english")
    X_tfidf = vec.fit_transform(meals["clean_text"])
    terms = np.array(vec.get_feature_names_out())

    nmf = NMF(n_components=5, random_state=42, max_iter=400)
    W_topics = nmf.fit_transform(X_tfidf)
    meals["topic"] = W_topics.argmax(axis=1)

    topics_summary = {}
    for t_id in range(5):
        top_words = terms[np.argsort(-nmf.components_[t_id])[:6]].tolist()
        t_sub = meals[meals["topic"] == t_id]
        topics_summary[f"Topic_{t_id}"] = {
            "n": int(len(t_sub)),
            "keywords": top_words,
            "avg_kcal": round(float(t_sub["calories"].mean()), 0),
            "avg_protein": round(float(t_sub["protein_g"].mean()), 1),
            "avg_sodium": round(float(t_sub["sodium_mg"].mean()), 0),
            "after_8pm_pct": round(float(t_sub["is_after_8pm"].mean() * 100), 1),
        }

    # Ridge regression: which text tokens drive Protein vs Sodium?
    r_pro = Ridge(alpha=2.0).fit(X_tfidf, meals["protein_g"].fillna(0))
    r_sod = Ridge(alpha=2.0).fit(X_tfidf, meals["sodium_mg"].fillna(0))
    top_pro_tokens = [(terms[i], round(float(r_pro.coef_[i]), 1)) for i in np.argsort(-r_pro.coef_)[:8]]
    top_sod_tokens = [(terms[i], round(float(r_sod.coef_[i]), 0)) for i in np.argsort(-r_sod.coef_)[:8]]

    # Chart: Topic Protein vs Sodium + Top Protein/Sodium tokens
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    t_keys = list(topics_summary.keys())
    t_labels = [f"T{i}: {', '.join(topics_summary[k]['keywords'][:2])}" for i, k in enumerate(t_keys)]
    x = np.arange(len(t_keys))
    ax1.bar(x - 0.18, [topics_summary[k]["avg_protein"] for k in t_keys], width=0.35, color="#2563eb", label="Avg Protein (g)")
    ax1b = ax1.twinx()
    ax1b.bar(x + 0.18, [topics_summary[k]["avg_sodium"] for k in t_keys], width=0.35, color="#ef4444", alpha=0.8, label="Avg Sodium (mg)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("Protein (g)", color="#2563eb")
    ax1b.set_ylabel("Sodium (mg)", color="#ef4444")
    ax1b.grid(False)
    ax1.set_title("NLP Meal Archetypes (NMF Topics)", fontweight="bold")

    tok_names = [t[0] for t in top_sod_tokens[:6]]
    tok_vals = [t[1] for t in top_sod_tokens[:6]]
    ax2.barh(tok_names[::-1], tok_vals[::-1], color="#f97316", alpha=0.88)
    ax2.set_xlabel("Sodium Impact (mg, Ridge Coef)")
    ax2.set_title("Top High-Sodium Text Tokens (Macroscope)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "ml_nlp_meals.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_meals": int(len(meals)),
        "topics": topics_summary,
        "top_protein_tokens": top_pro_tokens,
        "top_sodium_tokens": top_sod_tokens,
    }


def run_banister_and_seasonal(df: pd.DataFrame) -> dict:
    # Banister Impulse-Response on 2024-2026 WHOOP + VO2 Max
    d = df[df["date"] >= "2023-01-01"].copy().reset_index(drop=True)
    strain = d["day_strain"].fillna(d["day_strain"].median()).values
    # Grid search tau1 (fitness) and tau2 (fatigue) predicting rhr_bpm (lower = fitter)
    y_rhr = d["rhr_bpm"].values
    valid = ~np.isnan(y_rhr)

    best = {"r2": -999}
    for tau1 in [30, 42, 55]:
        for tau2 in [4, 7, 10]:
            fit_s = np.zeros(len(strain))
            fat_s = np.zeros(len(strain))
            d1, d2 = np.exp(-1.0 / tau1), np.exp(-1.0 / tau2)
            for t in range(1, len(strain)):
                fit_s[t] = fit_s[t - 1] * d1 + strain[t]
                fat_s[t] = fat_s[t - 1] * d2 + strain[t]
            X = np.column_stack([np.ones(valid.sum()), fit_s[valid], fat_s[valid]])
            beta = np.linalg.lstsq(X, y_rhr[valid], rcond=None)[0]
            pred = X @ beta
            r2 = 1.0 - np.sum((y_rhr[valid] - pred) ** 2) / np.sum((y_rhr[valid] - np.mean(y_rhr[valid])) ** 2)
            if r2 > best["r2"]:
                best = {"r2": round(float(r2), 3), "tau1_fitness_days": tau1, "tau2_fatigue_days": tau2, "fit_s": fit_s, "fat_s": fat_s, "beta": [round(float(x), 4) for x in beta]}

    # Seasonal RHR & Weight profile by month
    d_all = df.copy()
    d_all["month"] = pd.to_datetime(d_all["date"]).dt.month
    monthly_rhr = d_all.groupby("month")["rhr_bpm"].mean().round(2).to_dict()
    monthly_wt = d_all.groupby("month")["weight_lbs"].mean().round(2).to_dict()

    # Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    d26 = d[d["date"] >= "2025-06-01"]
    idx26 = d26.index.values
    ax1.plot(pd.to_datetime(d26["date"]), best["fit_s"][idx26] / 4.0, color="#16a34a", linewidth=2, label=f"Fitness (τ1={best['tau1_fitness_days']}d, scaled)")
    ax1.plot(pd.to_datetime(d26["date"]), best["fat_s"][idx26], color="#ef4444", linewidth=1.5, alpha=0.8, label=f"Fatigue (τ2={best['tau2_fatigue_days']}d)")
    ax1.set_title("Banister Fitness–Fatigue Impulse Response (2025–2026)", fontweight="bold")
    ax1.legend(fontsize=8)
    fig.autofmt_xdate(rotation=25)

    ms = sorted(monthly_rhr.keys())
    ax2.plot(ms, [monthly_rhr[m] for m in ms], "-o", color="#2563eb", linewidth=2, label="Avg RHR (bpm)")
    ax2.set_xticks(ms)
    ax2.set_xlabel("Month (1=Jan .. 12=Dec)")
    ax2.set_ylabel("RHR (bpm)", color="#2563eb")
    ax2.set_title("Multi-Year Seasonal RHR Profile", fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "ml_banister_seasonal.png"), dpi=150)
    plt.close(fig)

    return {
        "banister": {k: v for k, v in best.items() if k not in ("fit_s", "fat_s")},
        "seasonal_rhr_by_month": monthly_rhr,
        "seasonal_weight_by_month": monthly_wt,
    }


def run_anomaly_and_changepoints(df: pd.DataFrame) -> dict:
    anom_cols = ["rhr_vs_med", "hrv_rmssd_ms", "skin_temp_c", "respiratory_rate", "spo2_pct", "sleep_efficiency_pct"]
    sub = df[["date"] + anom_cols + ["rhr_bpm", "recovery_score"]].dropna().copy()
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(sub[anom_cols])
    iso = IsolationForest(contamination=0.03, random_state=42)
    sub["anom_flag"] = iso.fit_predict(X_sc)  # -1 = anomaly
    sub["anom_score"] = -iso.decision_function(X_sc)  # higher = more anomalous

    top_anoms = sub.sort_values("anom_score", ascending=False).head(8)[["date", "anom_score", "rhr_bpm", "rhr_vs_med", "hrv_rmssd_ms", "recovery_score"]].round(2).to_dict(orient="records")
    dec6 = sub[sub["date"] == "2026-12-06"][["date", "anom_score", "anom_flag", "rhr_bpm", "rhr_vs_med", "recovery_score"]].round(3).to_dict(orient="records")

    # Changepoint detection on Weight (60d rolling shift)
    wt = df[["date", "weight_lbs"]].dropna().copy()
    wt["roll60"] = wt["weight_lbs"].rolling(30, min_periods=15).mean()
    wt["shift"] = wt["roll60"].diff(20).abs()
    top_wt_cp = wt.sort_values("shift", ascending=False).head(5)[["date", "weight_lbs", "roll60"]].round(1).to_dict(orient="records")

    # Chart
    sub26 = sub[sub["date"] >= "2026-01-01"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 5.0))
    ax1.plot(pd.to_datetime(sub26["date"]), sub26["anom_score"], color="#475569", linewidth=1.2)
    flags = sub26[sub26["anom_flag"] == -1]
    ax1.scatter(pd.to_datetime(flags["date"]), flags["anom_score"], color="#dc2626", s=35, zorder=5, label="Detected Anomaly (Top 3%)")
    ax1.set_ylabel("Anomaly Score")
    ax1.set_title("2026 Multivariate Physiological Anomaly Detection (Isolation Forest)", fontweight="bold")
    ax1.legend(fontsize=8)

    ax2.plot(pd.to_datetime(wt["date"]), wt["weight_lbs"], color="#93c5fd", alpha=0.5, linewidth=0.9, label="Daily Weight")
    ax2.plot(pd.to_datetime(wt["date"]), wt["roll60"], color="#1d4ed8", linewidth=2, label="30-Entry Rolling Trend")
    ax2.set_ylabel("Weight (lbs)")
    ax2.set_title("2015–2026 Weight Trajectory & Trend Shifts", fontweight="bold")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "ml_anomaly_changepoints.png"), dpi=150)
    plt.close(fig)

    return {
        "n_days_scored": int(len(sub)),
        "total_anomalies": int((sub["anom_flag"] == -1).sum()),
        "dec_6_vaccine_score": dec6,
        "top_anomalies": top_anoms,
        "top_weight_shifts": top_wt_cp,
    }


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    out = {
        "rl_fqi": run_rl_fqi(df),
        "nlp_macroscope": run_nlp_macroscope(conn),
        "banister_seasonal": run_banister_and_seasonal(df),
        "anomaly_changepoints": run_anomaly_and_changepoints(df),
    }
    conn.close()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
