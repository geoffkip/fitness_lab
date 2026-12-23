#!/usr/bin/env python3
"""Run 5 advanced causal models (XGBoost DML, DiD, Dose-Response, Mediation, Sleep-Extension) on health.db."""

import json
import math
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import KFold

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def hc1_ols(X: np.ndarray, y: np.ndarray):
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    S = (X.T * (resid ** 2)) @ X
    cov = (n / max(1, n - k)) * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    tstat = beta / se
    pval = np.array([math.erfc(abs(t) / math.sqrt(2.0)) for t in tstat])
    return beta, se, pval


def dml_ate(W: pd.DataFrame, T: pd.Series, Y: pd.Series, is_binary_t: bool = True, mod: pd.Series = None):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_hat = np.zeros(len(Y))
    t_hat = np.zeros(len(T))
    for tr, te in kf.split(W):
        my = xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, random_state=42, n_jobs=-1)
        my.fit(W.iloc[tr], Y.iloc[tr])
        y_hat[te] = my.predict(W.iloc[te])
        if is_binary_t:
            mt = xgb.XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, eval_metric="logloss", random_state=42, n_jobs=-1)
            mt.fit(W.iloc[tr], T.iloc[tr])
            t_hat[te] = mt.predict_proba(W.iloc[te])[:, 1]
        else:
            mt = xgb.XGBRegressor(n_estimators=120, max_depth=3, learning_rate=0.04, subsample=0.8, reg_lambda=2.0, random_state=42, n_jobs=-1)
            mt.fit(W.iloc[tr], T.iloc[tr])
            t_hat[te] = mt.predict(W.iloc[te])

    y_res = Y.values - y_hat
    t_res = T.values - t_hat
    X = np.column_stack([np.ones(len(t_res)), t_res])
    beta, se, pval = hc1_ols(X, y_res)
    out = {
        "n": int(len(Y)),
        "ate": round(float(beta[1]), 3),
        "se": round(float(se[1]), 3),
        "p_val": round(float(pval[1]), 4),
    }
    if mod is not None:
        m_val = mod.values.astype(float)
        Xm = np.column_stack([np.ones(len(t_res)), t_res, m_val, t_res * m_val])
        bm, sem, pm = hc1_ols(Xm, y_res)
        out["cate_mod0"] = round(float(bm[1]), 3)
        out["cate_mod1"] = round(float(bm[1] + bm[3]), 3)
        out["interact_p"] = round(float(pm[3]), 4)
    return out, y_res, t_res


def main():
    conn = sqlite3.connect(DB_PATH)
    import sys
    sys.path.insert(0, "/home/antigravity")
    from train_shap_models import load_daily_panel
    df = load_daily_panel(conn)

    # 1. XGBoost DML + CATE (Green vs Yellow/Red morning)
    df1 = df.copy()
    df1["next_rec"] = df1["recovery_score"].shift(-1)
    df1["next_hrv"] = df1["hrv_rmssd_ms"].shift(-1)
    df1["next_rhr"] = df1["rhr_bpm"].shift(-1)
    df1["ran"] = (df1["run_min"] > 0).astype(int)
    df1["lifted"] = (df1["strength_min"] > 0).astype(int)
    df1["high_strain"] = (df1["day_strain"] >= 14.0).astype(int)
    df1["high_sod"] = (df1["sodium_mg"] > 3000).astype(float)
    df1["is_yellow_red"] = (df1["recovery_score"] < 67).astype(float)

    W_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "strain_7d_avg", "run_min_7d", "weight_ffill", "steps"]
    dml_res = {}
    for t_name, t_col, extra_filter in [
        ("Running Day", "ran", None),
        ("Strength Day", "lifted", None),
        ("High Strain (>=14)", "high_strain", None),
        ("High Sodium (>3000mg)", "high_sod", "sodium_mg"),
    ]:
        sub = df1.dropna(subset=["next_rec", "next_hrv", "next_rhr", t_col, "recovery_score"])
        if extra_filter:
            sub = sub.dropna(subset=[extra_filter])
        dml_res[t_name] = {}
        for y_name, y_col in [("Next_Recovery_%", "next_rec"), ("Next_HRV_ms", "next_hrv"), ("Next_RHR_bpm", "next_rhr")]:
            res, _, _ = dml_ate(sub[W_cols], sub[t_col].astype(int), sub[y_col], is_binary_t=True, mod=sub["is_yellow_red"])
            dml_res[t_name][y_name] = res

    # 2. Difference-in-Differences: Oct 20 Office (Mon-Wed) vs WFH (Thu-Fri)
    df2 = df[(df["date"] >= "2026-08-01") & (df["date"] <= "2026-12-06")].copy()
    df2["dt"] = pd.to_datetime(df2["date"])
    df2["wd"] = df2["dt"].dt.weekday
    df2 = df2[df2["wd"].isin([0, 1, 2, 3, 4])].copy()
    df2["office_group"] = df2["wd"].isin([0, 1, 2]).astype(int)  # 1=Mon-Wed, 0=Thu-Fri
    df2["post"] = (df2["date"] >= "2026-10-20").astype(int)
    df2["did"] = df2["office_group"] * df2["post"]
    df2["next_rec"] = df2["recovery_score"].shift(-1)
    df2["next_rhr"] = df2["rhr_bpm"].shift(-1)
    df2["next_hrv"] = df2["hrv_rmssd_ms"].shift(-1)
    df2["next_sleep_h"] = df2["sleep_hrs"].shift(-1)

    did_res = {}
    for col in ["steps", "day_strain", "next_sleep_h", "next_rec", "next_rhr", "next_hrv"]:
        sub = df2.dropna(subset=[col])
        X_did = np.column_stack([np.ones(len(sub)), sub["office_group"], sub["post"], sub["did"]])
        b, se, p = hc1_ols(X_did, sub[col].values)
        did_res[col] = {
            "n": int(len(sub)),
            "did_effect": round(float(b[3]), 2),
            "se": round(float(se[3]), 2),
            "p_val": round(float(p[3]), 4),
            "pre_office": round(float(sub[(sub["office_group"]==1)&(sub["post"]==0)][col].mean()), 2),
            "post_office": round(float(sub[(sub["office_group"]==1)&(sub["post"]==1)][col].mean()), 2),
            "pre_wfh": round(float(sub[(sub["office_group"]==0)&(sub["post"]==0)][col].mean()), 2),
            "post_wfh": round(float(sub[(sub["office_group"]==0)&(sub["post"]==1)][col].mean()), 2),
        }

    # 3. Continuous Causal Dose-Response: Weekly Run Minutes -> 14d VO2 Max & 7d Rolling RHR
    df3 = df.copy()
    df3["vo2_14d_fwd"] = df3["vo2_combined"].shift(-14)
    df3["rhr_7d_fwd"] = df3["rhr_bpm"].rolling(7, min_periods=4).mean().shift(-7)
    sub3 = df3.dropna(subset=["vo2_14d_fwd", "rhr_7d_fwd", "vo2_combined", "rhr_bpm"]).copy()
    W3 = sub3[["vo2_combined", "rhr_bpm", "hrv_rmssd_ms", "weight_ffill", "strength_min_14d", "steps_14d_avg"]]
    vo2_res_obj, y_vo2_res, t_run_res = dml_ate(W3, sub3["run_min_7d"], sub3["vo2_14d_fwd"], is_binary_t=False)
    rhr_res_obj, y_rhr_res, _ = dml_ate(W3, sub3["run_min_7d"], sub3["rhr_7d_fwd"], is_binary_t=False)

    sub3["run_bin"] = pd.cut(sub3["run_min_7d"], bins=[-1, 0, 60, 120, 180, 9999], labels=["0 min", "1–60", "61–120", "121–180", "180+"])
    sub3["y_vo2_res"] = y_vo2_res
    sub3["y_rhr_res"] = y_rhr_res
    dose_bins = sub3.groupby("run_bin", observed=False)[["y_vo2_res", "y_rhr_res"]].agg(["count", "mean"]).round(3)
    dose_dict = {str(idx): {"n": int(row[("y_vo2_res", "count")]), "vo2_delta": float(row[("y_vo2_res", "mean")]), "rhr_delta": float(row[("y_rhr_res", "mean")])} for idx, row in dose_bins.iterrows()}

    # 4. Causal Mediation: 2025->2026 Running Pace Gain (via Weight & Cadence)
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS distance_mi, avg_pace_min_per_mi AS pace,
               avg_hr, avg_cadence_spm AS cadence_spm, elevation_gain_m AS elev_gain_m
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND date >= '2025-01-01'
          AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
          AND avg_cadence_spm BETWEEN 140 AND 200
    """, conn).merge(df[["date", "weight_ffill"]], on="date", how="left").dropna()
    runs["is_2026"] = (runs["date"] >= "2026-01-01").astype(float)
    X_tot = np.column_stack([np.ones(len(runs)), runs["is_2026"], runs["avg_hr"], runs["distance_mi"], runs["elev_gain_m"]])
    b_tot, se_tot, p_tot = hc1_ols(X_tot, runs["pace"].values)
    X_med = np.column_stack([X_tot, runs["weight_ffill"], runs["cadence_spm"]])
    b_med, se_med, p_med = hc1_ols(X_med, runs["pace"].values)
    mediation = {
        "n": int(len(runs)),
        "total_2026_effect_min_mi": round(float(b_tot[1]), 3),
        "total_p": round(float(p_tot[1]), 4),
        "direct_2026_effect_min_mi": round(float(b_med[1]), 3),
        "direct_p": round(float(p_med[1]), 4),
        "weight_coef": round(float(b_med[5]), 4),
        "cadence_coef": round(float(b_med[6]), 4),
    }

    # 5. Causal Sleep-Extension (+1h Sleep -> Next-Day Running Economy W/bpm & Next-Day HRV)
    run_eff = pd.read_sql_query("""
        SELECT date, AVG(avg_power_w / avg_hr) AS watts_per_bpm
        FROM activities
        WHERE source='garmin' AND activity_type='running' AND avg_power_w > 100 AND avg_hr > 100
        GROUP BY date
    """, conn)
    df5 = df.merge(run_eff, on="date", how="left")
    df5["prev_strain"] = df5["day_strain"].shift(1)
    df5["prev_rhr"] = df5["rhr_bpm"].shift(1)
    df5["prev_hrv"] = df5["hrv_rmssd_ms"].shift(1)
    sub5_hrv = df5.dropna(subset=["sleep_hrs", "hrv_rmssd_ms", "prev_strain", "prev_rhr", "prev_hrv"])
    sleep_hrv, _, _ = dml_ate(sub5_hrv[["prev_strain", "prev_rhr", "prev_hrv", "run_min_7d"]], sub5_hrv["sleep_hrs"], sub5_hrv["hrv_rmssd_ms"], is_binary_t=False)
    sub5_eff = df5.dropna(subset=["sleep_hrs", "watts_per_bpm", "prev_strain", "prev_rhr", "prev_hrv"])
    sleep_eff, _, _ = dml_ate(sub5_eff[["prev_strain", "prev_rhr", "prev_hrv", "run_min_7d"]], sub5_eff["sleep_hrs"], sub5_eff["watts_per_bpm"], is_binary_t=False)

    # =========================================================================
    # Charts
    # =========================================================================
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: DML CATE (Green vs Yellow/Red Morning)
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    tr_names = ["Running Day", "Strength Day", "High Strain (>=14)", "High Sodium (>3000mg)"]
    y_pos = np.arange(len(tr_names))
    g_vals = [dml_res[t]["Next_Recovery_%"]["cate_mod0"] for t in tr_names]
    y_vals = [dml_res[t]["Next_Recovery_%"]["cate_mod1"] for t in tr_names]
    ax.axvline(0, color="#475569", linewidth=1)
    ax.barh(y_pos - 0.17, g_vals, height=0.32, color="#16a34a", label="On Green Morning (≥67%)")
    ax.barh(y_pos + 0.17, y_vals, height=0.32, color="#eab308", label="On Yellow/Red Morning (<67%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tr_names)
    ax.set_xlabel("Causal Effect on Next-Day Recovery % (XGBoost DML)")
    ax.set_title("Heterogeneous Causal Effects (CATE): Green vs. Yellow/Red Mornings", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv_dml_cate.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Dose-Response Curve (Weekly Run Min -> VO2 & RHR)
    bins_lbl = list(dose_dict.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax1.axhline(0, color="#64748b", linewidth=1)
    ax1.plot(bins_lbl, [dose_dict[b]["vo2_delta"] for b in bins_lbl], "-o", color="#2563eb", linewidth=2.2)
    ax1.set_title("Causal Dose–Response: Weekly Run Min → 14d VO2 Max", fontweight="bold")
    ax1.set_ylabel("Residualized VO2 Max Delta")
    ax2.axhline(0, color="#64748b", linewidth=1)
    ax2.plot(bins_lbl, [dose_dict[b]["rhr_delta"] for b in bins_lbl], "-s", color="#ef4444", linewidth=2.2)
    ax2.set_title("Causal Dose–Response: Weekly Run Min → 7d RHR", fontweight="bold")
    ax2.set_ylabel("Residualized RHR Delta (bpm)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv_dose_response.png"), dpi=150)
    plt.close(fig)

    # Chart 3: DiD Oct 20 Office vs WFH
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, metric, title in [(ax1, "steps", "Daily Steps (DiD)"), (ax2, "next_sleep_h", "Sleep Duration hrs (DiD)")]:
        d_m = did_res[metric]
        ax.plot(["Pre (Aug–Oct 19)", "Post (Oct 20–Dec 6)"], [d_m["pre_office"], d_m["post_office"]], "-o", color="#2563eb", linewidth=2.2, label="Mon–Wed (Office Post)")
        ax.plot(["Pre (Aug–Oct 19)", "Post (Oct 20–Dec 6)"], [d_m["pre_wfh"], d_m["post_wfh"]], "--s", color="#0d9488", linewidth=2.2, label="Thu–Fri (WFH Post)")
        ax.set_title(f"{title}: DiD = {d_m['did_effect']} (p={d_m['p_val']})", fontweight="bold")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "adv_did_office_wfh.png"), dpi=150)
    plt.close(fig)

    conn.close()
    print(json.dumps({
        "dml_res": dml_res,
        "did_res": did_res,
        "dose_vo2_linear": vo2_res_obj,
        "dose_rhr_linear": rhr_res_obj,
        "dose_bins": dose_dict,
        "mediation": mediation,
        "sleep_hrv": sleep_hrv,
        "sleep_eff": sleep_eff,
    }, indent=2))


if __name__ == "__main__":
    main()
