#!/usr/bin/env python3
"""Causal Analysis (5-Fold Cross-Fitted AIPW / Double Machine Learning) on WHOOP Journal
behaviors -> Next-Morning Recovery, RHR, HRV, and Deep Sleep, controlling for
baseline physiology, day_strain, next_sleep_hrs, weekday/weekend, and illness."""

import json
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import KFold

np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def aipw_ate(X: np.ndarray, T: np.ndarray, Y: np.ndarray):
    """5-fold cross-fitted Augmented Inverse Propensity Weighting (Doubly Robust ATE + SE)."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mu1 = np.zeros(len(Y))
    mu0 = np.zeros(len(Y))
    ehat = np.zeros(len(Y))

    for tr, te in kf.split(X):
        p_mod = xgb.XGBClassifier(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, random_state=42, eval_metric="logloss")
        p_mod.fit(X[tr], T[tr])
        ehat[te] = np.clip(p_mod.predict_proba(X[te])[:, 1], 0.05, 0.95)

        m1 = xgb.XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, random_state=42)
        m0 = xgb.XGBRegressor(n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0, random_state=42)
        m1.fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1])
        m0.fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0])
        mu1[te] = m1.predict(X[te])
        mu0[te] = m0.predict(X[te])

    psi = (mu1 - mu0) + T * (Y - mu1) / ehat - (1.0 - T) * (Y - mu0) / (1.0 - ehat)
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    z = ate / max(se, 1e-6)
    return ate, se, z


def main():
    conn = sqlite3.connect(DB_PATH)
    w = pd.read_sql_query("""
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, sleep_duration_min/60.0 AS sleep_hrs,
               deep_min, day_strain
        FROM daily_whoop ORDER BY date
    """, conn).sort_values("date").reset_index(drop=True)
    j = pd.read_sql_query("SELECT date, question, answered_yes FROM whoop_journal", conn)
    conn.close()

    w["dow"] = pd.to_datetime(w["date"]).dt.dayofweek
    w["is_weekend"] = (w["dow"] >= 5).astype(int)
    w["year"] = pd.to_datetime(w["date"]).dt.year
    for c in ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "sleep_hrs"]:
        w[f"next_{c}"] = w[c].shift(-1)

    piv = j.pivot(index="date", columns="question", values="answered_yes").reset_index()
    m = w.merge(piv, on="date", how="inner").dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain", "next_recovery_score", "next_sleep_hrs"]).reset_index(drop=True)

    # Confounders controlled for: prior morning recovery, rhr, hrv, day_strain, next_sleep_hrs, is_weekend, year, plus sick flag
    if "Feeling sick or ill?" in m.columns:
        m["sick_flag"] = m["Feeling sick or ill?"].fillna(0)
    else:
        m["sick_flag"] = 0

    ctrl_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain", "next_sleep_hrs", "is_weekend", "year", "sick_flag"]

    # Test top candidate behaviors (with >= 28 Yes & >= 28 No)
    candidates = [
        "Ate before workout?",
        "Connected with family and/or friends?",
        "Took a vacation day?",
        "Received massage therapy?",
        "Consumed dark chocolate?",
        "Feeling sick or ill?",
        "Spent time on work video calls?",
        "Worked from home?",
        "Avoided processed foods?",
        "Commuted to work?",
        "Experienced stress?",
        "Worked late?",
        "Have any alcoholic drinks?",
        "Consumed caffeine?",
        "Viewed a screen device in bed?",
        "Ate food close to bedtime?",
        "Hydrated sufficiently?",
        "Saw direct sunlight upon waking up?",
        "Used a sauna?",
    ]

    results = []
    for q in candidates:
        if q not in m.columns:
            continue
        use_ctrls = [c for c in ctrl_cols if not (q == "Feeling sick or ill?" and c == "sick_flag")]
        sub = m[[q, "next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_deep_min"] + use_ctrls].dropna()
        T = sub[q].values.astype(int)
        if (T == 1).sum() < 25 or (T == 0).sum() < 25:
            continue
        X = sub[use_ctrls].values
        naive_rec = float(sub.loc[T == 1, "next_recovery_score"].mean() - sub.loc[T == 0, "next_recovery_score"].mean())
        ate_rec, se_rec, z_rec = aipw_ate(X, T, sub["next_recovery_score"].values)
        ate_rhr, se_rhr, _ = aipw_ate(X, T, sub["next_rhr_bpm"].values)
        ate_hrv, se_hrv, _ = aipw_ate(X, T, sub["next_hrv_rmssd_ms"].values)
        results.append({
            "question": q,
            "n_yes": int((T == 1).sum()),
            "n_total": int(len(sub)),
            "naive_rec_delta": round(naive_rec, 2),
            "causal_ate_rec": round(ate_rec, 2),
            "se_rec": round(se_rec, 2),
            "z_score": round(z_rec, 2),
            "causal_ate_rhr": round(ate_rhr, 2),
            "causal_ate_hrv": round(ate_hrv, 2),
        })

    res_df = pd.DataFrame(results).sort_values("causal_ate_rec", ascending=False)

    # Chart: Naive vs Causal AIPW ATE
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 8.5})
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    y = np.arange(len(res_df))
    h = 0.36
    ax.barh(y - h / 2, res_df["naive_rec_delta"], h, color="#94a3b8", alpha=0.7, label="Unadjusted (Naive) Delta")
    cols_c = ["#10b981" if v >= 0 else "#ef4444" for v in res_df["causal_ate_rec"]]
    ax.barh(y + h / 2, res_df["causal_ate_rec"], h, xerr=1.96 * res_df["se_rec"], capsize=2, color=cols_c, alpha=0.9, label="Causal AIPW ATE (±95% CI)")
    ax.axvline(0, color="#0f172a", linewidth=1.1)
    ax.set_yticks(y); ax.set_yticklabels([f"{q} (n={n})" for q, n in zip(res_df["question"], res_df["n_yes"])], fontsize=8)
    ax.set_title("WHOOP Journal: Naive vs. Causal (AIPW) Effect on Next-Morning Recovery\n(Controlled for Baseline Recovery/RHR/HRV, Strain, Sleep, Weekend, Year & Illness)", fontweight="bold", fontsize=9.5)
    ax.set_xlabel("Effect on Next-Morning Recovery (% pts)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "whoop_journal_causal_ate.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(res_df.to_dict("records"), indent=2))


if __name__ == "__main__":
    main()
