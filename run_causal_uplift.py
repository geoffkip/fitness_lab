#!/usr/bin/env python3
"""Causal Uplift Modeling (T-Learner, X-Learner, R-Learner/DML) with Qini / Gini Uplift Curve & Quantile Uplift Evaluation."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def qini_and_auuc(y: np.ndarray, t: np.ndarray, uplift_pred: np.ndarray):
    """Compute Qini curve, Qini coefficient, AUUC, and Random baseline."""
    order = np.argsort(-uplift_pred)
    y_ord = y[order]
    t_ord = t[order]
    n = len(y)

    n_t_cum = np.cumsum(t_ord)
    n_c_cum = np.cumsum(1 - t_ord)
    y_t_cum = np.cumsum(y_ord * t_ord)
    y_c_cum = np.cumsum(y_ord * (1 - t_ord))

    # Avoid division by zero at very start
    with np.errstate(divide="ignore", invalid="ignore"):
        qini_vals = np.where(
            n_c_cum > 0,
            y_t_cum - y_c_cum * (n_t_cum / np.maximum(n_c_cum, 1)),
            0.0,
        )
        # Uplift curve in rate * fraction = (mu1(q) - mu0(q)) * (k/n)
        rate_t = np.where(n_t_cum > 0, y_t_cum / np.maximum(n_t_cum, 1), 0.0)
        rate_c = np.where(n_c_cum > 0, y_c_cum / np.maximum(n_c_cum, 1), 0.0)
        frac = np.arange(1, n + 1) / n
        uplift_curve = (rate_t - rate_c) * frac

    # Prepend (0, 0)
    frac_0 = np.concatenate([[0.0], frac])
    qini_0 = np.concatenate([[0.0], qini_vals])
    uplift_0 = np.concatenate([[0.0], uplift_curve])

    # Random baseline connects (0, 0) to (1, qini_0[-1])
    rand_qini = frac_0 * qini_0[-1]
    rand_uplift = frac_0 * uplift_0[-1]

    # Areas via trapezoidal rule
    area_qini_model = float(np.trapezoid(qini_0 - rand_qini, frac_0))
    # Theoretical max Qini for normalization (perfect ranking: treated positives first, control positives last)
    n_t = int(t.sum())
    n_c = int(n - n_t)
    # Approximate perfect Qini area using empirical ATE * 0.5 scaling or standard Qini normalization
    # Standard Qini coefficient = area(model - random) / area(perfect - random)
    # Construct perfect curve: assign +1 to treated y=1, 0 to others, -1 to control y=1
    perf_score = np.where((t == 1) & (y == 1), 1.0, np.where((t == 0) & (y == 1), -1.0, 0.0))
    p_ord = np.argsort(-perf_score)
    yp, tp = y[p_ord], t[p_ord]
    nt_p = np.cumsum(tp)
    nc_p = np.cumsum(1 - tp)
    yt_p = np.cumsum(yp * tp)
    yc_p = np.cumsum(yp * (1 - tp))
    with np.errstate(divide="ignore", invalid="ignore"):
        q_perf = np.where(nc_p > 0, yt_p - yc_p * (nt_p / np.maximum(nc_p, 1)), 0.0)
    q_perf_0 = np.concatenate([[0.0], q_perf])
    area_qini_perf = float(np.trapezoid(q_perf_0 - rand_qini, frac_0))
    qini_coeff = area_qini_model / area_qini_perf if area_qini_perf > 0 else 0.0

    # Uplift Gini = 2 * AUUC_above_random (normalized) or AUUC
    auuc = float(np.trapezoid(uplift_0, frac_0))
    auuc_gain = float(np.trapezoid(uplift_0 - rand_uplift, frac_0))

    return {
        "frac": frac_0,
        "qini": qini_0,
        "rand_qini": rand_qini,
        "uplift_curve": uplift_0,
        "rand_uplift": rand_uplift,
        "qini_coeff": round(qini_coeff, 4),
        "qini_area_gain": round(area_qini_model, 2),
        "auuc": round(auuc, 4),
        "auuc_gain": round(auuc_gain, 4),
    }


def quantile_uplift_table(y: np.ndarray, t: np.ndarray, uplift_pred: np.ndarray, n_bins: int = 5):
    """Compute empirical vs predicted uplift across predicted-CATE quantiles (Q1=highest)."""
    df_eval = pd.DataFrame({"y": y, "t": t, "pred": uplift_pred})
    # Sort descending so Q1 is highest predicted uplift
    df_eval["bin"] = pd.qcut(-df_eval["pred"], q=n_bins, labels=[f"Q{i+1}" for i in range(n_bins)], duplicates="drop")
    rows = []
    for b, grp in df_eval.groupby("bin", observed=False):
        g1 = grp[grp["t"] == 1]["y"]
        g0 = grp[grp["t"] == 0]["y"]
        p1 = float(g1.mean()) if len(g1) > 0 else np.nan
        p0 = float(g0.mean()) if len(g0) > 0 else np.nan
        emp_up = p1 - p0
        se = np.sqrt((p1 * (1 - p1) / max(len(g1), 1)) + (p0 * (1 - p0) / max(len(g0), 1)))
        rows.append({
            "quantile": str(b),
            "n_total": int(len(grp)),
            "n_treated": int(len(g1)),
            "n_control": int(len(g0)),
            "pred_uplift": round(float(grp["pred"].mean()), 4),
            "emp_uplift": round(float(emp_up), 4),
            "se": round(float(se), 4),
        })
    return rows


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    conn.close()

    # Temporally causal setup:
    # Covariates X_t on day t (before tonight's sleep)
    # Treatment T = 1 if tonight's sleep (date t+1 sleep_hrs) >= 7.0 hrs, else 0
    # Outcome Y = 1 if next morning's recovery_score (date t+1) >= 67 (Green), else 0
    df = df.sort_values("date").reset_index(drop=True)
    df["T_sleep_7h"] = (df["sleep_hrs"].shift(-1) >= 7.0).astype(float)
    df["Y_next_green"] = (df["recovery_score"].shift(-1) >= 67.0).astype(float)
    df.loc[df["sleep_hrs"].shift(-1).isna() | df["recovery_score"].shift(-1).isna(), ["T_sleep_7h", "Y_next_green"]] = np.nan

    x_cols = [
        "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "rhr_vs_med",
        "day_strain", "strain_3d_sum", "strain_7d_avg",
        "run_min_7d", "strength_min_14d", "rhr_14d_avg", "hrv_14d_avg",
    ]
    sub = df[["date"] + x_cols + ["T_sleep_7h", "Y_next_green"]].ffill(limit=2).dropna().reset_index(drop=True)

    X = sub[x_cols].values
    T = sub["T_sleep_7h"].values.astype(int)
    Y = sub["Y_next_green"].values.astype(int)

    # Chronological 70/30 train/test split
    split = int(0.70 * len(sub))
    X_tr, T_tr, Y_tr = X[:split], T[:split], Y[:split]
    X_te, T_te, Y_te = X[split:], T[split:], Y[split:]

    # Propensity model e(x) = P(T=1 | X)
    prop_mod = xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42, eval_metric="logloss")
    prop_mod.fit(X_tr, T_tr)
    e_tr = np.clip(prop_mod.predict_proba(X_tr)[:, 1], 0.05, 0.95)
    e_te = np.clip(prop_mod.predict_proba(X_te)[:, 1], 0.05, 0.95)

    # 1. T-Learner
    m1 = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42, eval_metric="logloss")
    m0 = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42, eval_metric="logloss")
    m1.fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
    m0.fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
    tau_t = m1.predict_proba(X_te)[:, 1] - m0.predict_proba(X_te)[:, 1]

    # 2. X-Learner
    d1 = Y_tr[T_tr == 1] - m0.predict_proba(X_tr[T_tr == 1])[:, 1]
    d0 = m1.predict_proba(X_tr[T_tr == 0])[:, 1] - Y_tr[T_tr == 0]
    g1 = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(X_tr[T_tr == 1], d1)
    g0 = xgb.XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=3.0, random_state=42).fit(X_tr[T_tr == 0], d0)
    tau_x = e_te * g0.predict(X_te) + (1.0 - e_te) * g1.predict(X_te)

    # 3. R-Learner (DML / Orthogonalized CATE with 5-fold cross-fitting on train)
    kf = KFold(n_splits=5, shuffle=False)
    m_hat = np.zeros(len(Y_tr))
    e_hat = np.zeros(len(Y_tr))
    for tr_i, val_i in kf.split(X_tr):
        ym = xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42, eval_metric="logloss").fit(X_tr[tr_i], Y_tr[tr_i])
        tm = xgb.XGBClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, reg_lambda=2.0, random_state=42, eval_metric="logloss").fit(X_tr[tr_i], T_tr[tr_i])
        m_hat[val_i] = ym.predict_proba(X_tr[val_i])[:, 1]
        e_hat[val_i] = np.clip(tm.predict_proba(X_tr[val_i])[:, 1], 0.05, 0.95)

    y_res = Y_tr - m_hat
    t_res = T_tr - e_hat
    pseudo_y = y_res / np.where(np.abs(t_res) < 0.05, np.sign(t_res) * 0.05 + 1e-6, t_res)
    weights = t_res ** 2
    r_mod = xgb.XGBRegressor(n_estimators=80, max_depth=2, learning_rate=0.04, reg_lambda=5.0, random_state=42)
    r_mod.fit(X_tr, pseudo_y, sample_weight=weights)
    tau_r = r_mod.predict(X_te)

    # Evaluate all 3 with Qini / Gini Uplift Curve
    evals = {
        "T_Learner": qini_and_auuc(Y_te, T_te, tau_t),
        "X_Learner": qini_and_auuc(Y_te, T_te, tau_x),
        "R_Learner_DML": qini_and_auuc(Y_te, T_te, tau_r),
    }

    best_name = max(evals.keys(), key=lambda k: evals[k]["qini_coeff"])
    best_tau = {"T_Learner": tau_t, "X_Learner": tau_x, "R_Learner_DML": tau_r}[best_name]
    q_table = quantile_uplift_table(Y_te, T_te, best_tau, n_bins=5)

    # Feature importance for CATE heterogeneity (from R-Learner & X-Learner)
    imp = dict(zip(x_cols, [round(float(v), 4) for v in r_mod.feature_importances_]))
    imp_sorted = dict(sorted(imp.items(), key=lambda kv: -kv[1]))

    # Plot Qini / Gini Uplift Curve + Quintile Uplift Bars
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3))

    colors = {"T_Learner": "#3b82f6", "X_Learner": "#10b981", "R_Learner_DML": "#8b5cf6"}
    for name, res in evals.items():
        ax1.plot(res["frac"] * 100, res["qini"], linewidth=2.1, color=colors[name],
                 label=f"{name} (Qini={res['qini_coeff']:.3f}, Gain={res['qini_area_gain']:.1f})")
    ax1.plot(evals[best_name]["frac"] * 100, evals[best_name]["rand_qini"], linestyle="--", color="#475569", linewidth=1.4, label="Random Targeting")
    ax1.set_title("Qini / Gini Uplift Curve (Test Set, T: Sleep >= 7.0h -> Green)", fontweight="bold")
    ax1.set_xlabel("% of Days Targeted (Sorted by Predicted Uplift)")
    ax1.set_ylabel("Cumulative Incremental Green Days (Qini)")
    ax1.legend(fontsize=8, loc="upper left")

    qs = [r["quantile"] for r in q_table]
    emp = [r["emp_uplift"] * 100 for r in q_table]
    ses = [r["se"] * 100 for r in q_table]
    prd = [r["pred_uplift"] * 100 for r in q_table]
    x = np.arange(len(qs))
    w = 0.36
    ax2.bar(x - w / 2, emp, w, yerr=ses, capsize=3, color="#0f172a", alpha=0.88, label="Empirical Uplift (±1 SE)")
    ax2.bar(x + w / 2, prd, w, color="#8b5cf6", alpha=0.75, label=f"Predicted CATE ({best_name})")
    ax2.axhline(0, color="#64748b", linewidth=1)
    ax2.set_xticks(x); ax2.set_xticklabels([f"{q}\n(n={r['n_total']})" for q, r in zip(qs, q_table)])
    ax2.set_title(f"Quantile Uplift Calibration ({best_name}, Q1=Highest)", fontweight="bold")
    ax2.set_ylabel("Green Recovery Uplift (% pts)")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "causal_qini_uplift.png"), dpi=150)
    plt.close(fig)

    ate_naive_te = float(Y_te[T_te == 1].mean() - Y_te[T_te == 0].mean())
    out = {
        "treatment": "T = 1 if next-night sleep_hrs >= 7.0h else 0",
        "outcome": "Y = 1 if next-day recovery_score >= 67 (Green) else 0",
        "n_total_days": int(len(sub)),
        "n_train": int(split),
        "n_test": int(len(Y_te)),
        "test_treated_pct": round(float(T_te.mean() * 100), 1),
        "test_naive_ate_pct_pts": round(ate_naive_te * 100, 1),
        "models": {
            k: {
                "qini_coeff": v["qini_coeff"],
                "qini_area_gain": v["qini_area_gain"],
                "auuc": v["auuc"],
                "auuc_gain": v["auuc_gain"],
            }
            for k, v in evals.items()
        },
        "best_model": best_name,
        "quintile_uplift_test": q_table,
        "r_learner_heterogeneity_importance": imp_sorted,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
