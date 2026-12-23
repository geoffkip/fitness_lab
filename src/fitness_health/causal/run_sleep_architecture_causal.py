#!/usr/bin/env python3
"""Deep & REM Sleep Architecture Causal Optimizer.

Estimates 5-fold cross-fitted doubly robust (AIPW / DML) causal effects of
lifestyle behaviors, workout modalities, late eating, and sleep consistency on
Deep Sleep (slow-wave min) and REM Sleep (min) separately.
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("causal", "run_sleep_architecture_causal")
os.makedirs(ART_DIR, exist_ok=True)


def aipw_ate(X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    e_hat = np.zeros(len(Y))
    mu0 = np.zeros(len(Y))
    mu1 = np.zeros(len(Y))
    for tr, te in kf.split(X):
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, random_state=42)
        clf.fit(X[tr], T[tr])
        e_hat[te] = np.clip(clf.predict_proba(X[te])[:, 1], 0.05, 0.95)
        for val, arr in [(0, mu0), (1, mu1)]:
            m_idx = tr[T[tr] == val]
            if len(m_idx) < 10:
                arr[te] = np.mean(Y[tr])
            else:
                reg = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, random_state=42)
                reg.fit(X[m_idx], Y[m_idx])
                arr[te] = reg.predict(X[te])
    psi = (mu1 - mu0) + T * (Y - mu1) / e_hat - (1 - T) * (Y - mu0) / (1 - e_hat)
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    z = ate / max(se, 1e-6)
    return ate, se, z


def main() -> None:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        w = pd.read_sql_query(
            """
            SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, day_strain,
                   sleep_duration_min, rem_min, deep_min, light_min,
                   sleep_efficiency_pct, sleep_consistency_pct
            FROM daily_whoop ORDER BY date
            """,
            conn,
        )
        acts = pd.read_sql_query(
            "SELECT date, activity_type, duration_min FROM activities WHERE duration_min >= 10",
            conn,
        )
        jnl = pd.read_sql_query(
            "SELECT date, question, answered_yes FROM whoop_journal WHERE answered_yes IS NOT NULL",
            conn,
        )
    finally:
        conn.close()

    acts["is_run"] = acts["activity_type"].fillna("").str.lower().str.contains("run").astype(int)
    acts["is_lift"] = acts["activity_type"].fillna("").str.lower().str.contains("strength|weight|functional").astype(int)
    acts["is_cycle"] = acts["activity_type"].fillna("").str.lower().str.contains("cycl|bik").astype(int)
    act_d = acts.groupby("date", as_index=False)[["is_run", "is_lift", "is_cycle"]].max()

    jpiv = jnl.pivot_table(index="date", columns="question", values="answered_yes", aggfunc="max").reset_index()

    df = w.merge(act_d, on="date", how="left").merge(jpiv, on="date", how="left")
    for c in ("is_run", "is_lift", "is_cycle"):
        df[c] = df[c].fillna(0).astype(int)

    df["dt"] = pd.to_datetime(df["date"])
    df["dow"] = df["dt"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["year"] = df["dt"].dt.year
    df["high_strain"] = (df["day_strain"] >= 14.0).astype(int)
    df["high_consistency"] = (df["sleep_consistency_pct"] >= 80.0).astype(float)

    # Outcomes: tonight's Deep sleep (min), tonight's REM sleep (min), and Deep+REM %
    df["next_deep"] = df["deep_min"].shift(-1)
    df["next_rem"] = df["rem_min"].shift(-1)
    df["next_total_sleep"] = df["sleep_duration_min"].shift(-1)

    ctrl_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain", "sleep_duration_min", "is_weekend", "year"]
    treatments = [
        ("Running Day", "is_run"),
        ("Strength Day", "is_lift"),
        ("Cycling Day", "is_cycle"),
        ("High Strain (≥14)", "high_strain"),
        ("High Sleep Consistency (≥80%)", "high_consistency"),
        ("Hydrated sufficiently?", "Hydrated sufficiently?"),
        ("Connected with family/friends?", "Connected with family and/or friends?"),
        ("Worked from home?", "Worked from home?"),
        ("Work video calls?", "Spent time on work video calls?"),
        ("Ate close to bedtime?", "Ate food close to bedtime?"),
        ("Screen in bed?", "Viewed a screen device in bed?"),
        ("Consumed caffeine?", "Consumed caffeine?"),
        ("Experienced stress?", "Experienced stress?"),
    ]

    rows = []
    for label, col in treatments:
        if col not in df.columns:
            continue
        sub = df[[col, "next_deep", "next_rem", "next_total_sleep"] + ctrl_cols].dropna()
        T = sub[col].values.astype(int)
        if (T == 1).sum() < 25 or (T == 0).sum() < 25:
            continue
        X = sub[ctrl_cols].values
        d_ate, d_se, d_z = aipw_ate(X, T, sub["next_deep"].values)
        r_ate, r_se, r_z = aipw_ate(X, T, sub["next_rem"].values)
        t_ate, _, _ = aipw_ate(X, T, sub["next_total_sleep"].values)
        rows.append({
            "behavior": label,
            "n_yes": int((T == 1).sum()),
            "n_total": int(len(sub)),
            "deep_ate_min": round(d_ate, 2),
            "deep_se": round(d_se, 2),
            "deep_z": round(d_z, 2),
            "rem_ate_min": round(r_ate, 2),
            "rem_se": round(r_se, 2),
            "rem_z": round(r_z, 2),
            "total_sleep_ate_min": round(t_ate, 1),
        })

    res_df = pd.DataFrame(rows).sort_values("deep_ate_min", ascending=True)

    plt.rcParams.update({
        "figure.facecolor": "#0f1117",
        "axes.facecolor": "#161922",
        "axes.edgecolor": "#2d3343",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#232838",
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.0), sharey=True)
    y = np.arange(len(res_df))

    cols_d = ["#34d399" if v >= 0 else "#f87171" for v in res_df["deep_ate_min"]]
    axes[0].barh(y, res_df["deep_ate_min"], xerr=1.96 * res_df["deep_se"], capsize=2, color=cols_d, alpha=0.88)
    axes[0].axvline(0, color="#cbd5e1", lw=1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{b} (n={n})" for b, n in zip(res_df["behavior"], res_df["n_yes"])], fontsize=8.5)
    axes[0].set_xlabel("Causal Effect on Deep Sleep (minutes, ±95% CI)")
    axes[0].set_title("AIPW Causal Drivers of Deep (Slow-Wave) Sleep", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    cols_r = ["#38bdf8" if v >= 0 else "#fb923c" for v in res_df["rem_ate_min"]]
    axes[1].barh(y, res_df["rem_ate_min"], xerr=1.96 * res_df["rem_se"], capsize=2, color=cols_r, alpha=0.88)
    axes[1].axvline(0, color="#cbd5e1", lw=1)
    axes[1].set_xlabel("Causal Effect on REM Sleep (minutes, ±95% CI)")
    axes[1].set_title("AIPW Causal Drivers of REM Sleep", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_png = os.path.join(ART_DIR, "sleep_architecture_causal.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    summary = {
        "avg_deep_min": round(float(df["deep_min"].mean()), 1),
        "avg_rem_min": round(float(df["rem_min"].mean()), 1),
        "avg_total_sleep_hrs": round(float(df["sleep_duration_min"].mean() / 60.0), 2),
        "causal_effects": res_df.sort_values("deep_ate_min", ascending=False).to_dict("records"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
