#!/usr/bin/env python3
"""
Rigorous Causal Analysis: Does Cycling Increase Running Cadence?
================================================================
Tests across all Garmin runs (2020-2026) with cadence data:
  1. Progressive Fixed-Effects OLS (naive -> +pace -> +controls -> +Year FE -> +WHOOP subset)
  2. Inverse Probability Weighting (IPW) & Propensity Score Matching (1:1 NN)
  3. Cross-Fitted Double Machine Learning (DML, GradientBoosting + Ridge)
  4. Lag-Decay Test (days since last ride: 1-2d, 3-5d, 6-10d, 11-20d, 21-30d)
  5. Placebo / Falsification Test (FUTURE cycling 1-14d after the run -> should be ~0!)
  6. Within-Year Stratified Effects (2020, 2021, 2022, 2023, 2024)
"""

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.2,
})


def load_data():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    cyc = pd.read_sql(
        """
        SELECT DISTINCT date FROM activities
        WHERE (LOWER(activity_type) LIKE '%cycl%' OR LOWER(activity_type) LIKE '%bik%' OR LOWER(activity_type) LIKE '%spin%')
          AND duration_min >= 10
        ORDER BY date
        """,
        conn,
    )
    runs = pd.read_sql(
        """
        SELECT date, distance_km * 0.621371 as dist_mi, duration_min,
               avg_pace_min_per_mi as pace_dec, avg_cadence_spm as cad,
               avg_hr, elevation_gain_m * 3.28084 as elev_ft
        FROM activities
        WHERE source='garmin' AND activity_type='running'
          AND avg_cadence_spm IS NOT NULL AND avg_cadence_spm > 120
          AND avg_pace_min_per_mi IS NOT NULL AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.5
          AND distance_km >= 3.0
        ORDER BY date
        """,
        conn,
    )
    dw = pd.read_sql(
        "SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms FROM daily_whoop",
        conn,
    )
    conn.close()

    runs["dt"] = pd.to_datetime(runs["date"])
    runs["yr"] = runs["dt"].dt.year
    runs["doy"] = runs["dt"].dt.dayofyear
    runs["season_sin"] = np.sin(2 * np.pi * runs["doy"] / 365.25)
    runs["season_cos"] = np.cos(2 * np.pi * runs["doy"] / 365.25)
    runs["elev_ft"] = runs["elev_ft"].fillna(0.0)
    runs["elev_per_mi"] = (runs["elev_ft"] / runs["dist_mi"]).clip(0, 250)
    runs["avg_hr"] = runs["avg_hr"].fillna(runs["avg_hr"].median())

    # Recent running volume (past 28d excluding today)
    all_dt = runs["dt"].values
    all_mi = runs["dist_mi"].values
    mi_28 = []
    n_28 = []
    for i, d in enumerate(all_dt):
        diff = (d - all_dt) / np.timedelta64(1, "D")
        m = (diff >= 1) & (diff <= 28)
        mi_28.append(all_mi[m].sum())
        n_28.append(m.sum())
    runs["run_mi_28d"] = mi_28
    runs["run_n_28d"] = n_28

    # Cycling exposure (PAST and FUTURE placebo!)
    cyc_dts = pd.to_datetime(cyc["date"]).values
    def cyc_feats(d):
        diff_past = (np.datetime64(d, "ns") - cyc_dts.astype("datetime64[ns]")) / np.timedelta64(1, "D")
        past_pos = diff_past[diff_past >= 1]
        days_since = float(past_pos.min()) if len(past_pos) else 999.0
        c_1_7 = int(((diff_past >= 1) & (diff_past <= 7)).sum())
        c_1_14 = int(((diff_past >= 1) & (diff_past <= 14)).sum())
        c_1_30 = int(((diff_past >= 1) & (diff_past <= 30)).sum())
        # Future placebo: cycling 1..7 and 1..14 days AFTER this run
        f_1_7 = int(((diff_past <= -1) & (diff_past >= -7)).sum())
        f_1_14 = int(((diff_past <= -1) & (diff_past >= -14)).sum())
        return pd.Series([days_since, c_1_7, c_1_14, c_1_30, f_1_7, f_1_14])

    runs[["days_since_cyc", "cyc_7d", "cyc_14d", "cyc_30d", "fut_cyc_7d", "fut_cyc_14d"]] = runs["dt"].apply(cyc_feats)
    runs["t_7d"] = (runs["cyc_7d"] > 0).astype(int)
    runs["t_14d"] = (runs["cyc_14d"] > 0).astype(int)
    runs["t_fut_7d"] = (runs["fut_cyc_7d"] > 0).astype(int)
    runs["t_fut_14d"] = (runs["fut_cyc_14d"] > 0).astype(int)

    runs = runs.merge(dw, on="date", how="left")
    return runs


def run_1_fe_ols(df):
    print("=" * 94)
    print("1. PROGRESSIVE FIXED-EFFECTS OLS (Testing Whether the Effect Survives Confounders & Year FE)")
    print("=" * 94)
    results = []
    specs = [
        ("Naive (no controls)",          "cad ~ t_14d", df),
        ("+ Pace only",                  "cad ~ t_14d + pace_dec", df),
        ("+ Pace, HR, Dist, Elev, Vol",  "cad ~ t_14d + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos", df),
        ("+ YEAR FIXED EFFECTS (core!)", "cad ~ t_14d + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos + C(yr)", df),
        ("Prior 7d + YEAR FE",           "cad ~ t_7d + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos + C(yr)", df),
        ("WHOOP subset + Year FE",       "cad ~ t_14d + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + recovery_score + rhr_bpm + C(yr)", df.dropna(subset=["recovery_score", "rhr_bpm"])),
    ]
    for name, formula, data in specs:
        tvar = "t_7d" if "t_7d" in formula else "t_14d"
        m = smf.ols(formula, data=data).fit(cov_type="HC1")
        est = float(m.params[tvar])
        se = float(m.bse[tvar])
        p = float(m.pvalues[tvar])
        ci = m.conf_int().loc[tvar]
        print(f"  {name:30s} (n={len(data):3d}) | {tvar}={est:+6.2f} spm (SE {se:.2f}) | "
              f"95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] | p={p:.4f}")
        results.append((name, est, se, p))
    return results


def run_2_ipw_psm(df):
    print("\n" + "=" * 94)
    print("2. PROPENSITY SCORE MATCHING (1:1 NN) & IPW (Including Year Fixed Effects)")
    print("=" * 94)
    # Exclude 2025 (0% treated) and 2026 (100% treated) for common support / positivity!
    sub = df[(df["yr"].isin([2020, 2021, 2022, 2023, 2024]))].copy().reset_index(drop=True)
    covs = ["pace_dec", "avg_hr", "dist_mi", "elev_per_mi", "run_mi_28d", "season_sin", "season_cos"]
    yr_dummies = pd.get_dummies(sub["yr"], prefix="yr", drop_first=True, dtype=float)
    X_raw = pd.concat([sub[covs], yr_dummies], axis=1)
    X = StandardScaler().fit_transform(X_raw.values)
    T = sub["t_14d"].values
    Y = sub["cad"].values

    clf = LogisticRegression(C=1.0, max_iter=500).fit(X, T)
    ps = np.clip(clf.predict_proba(X)[:, 1], 0.05, 0.95)
    sub["ps"] = ps

    # Stabilized IPW ATE
    p_t = T.mean()
    w = np.where(T == 1, p_t / ps, (1 - p_t) / (1 - ps))
    w = np.clip(w, 0.1, 10.0)
    m_ipw = sm.WLS(Y, sm.add_constant(T), weights=w).fit(cov_type="HC1")
    ipw_est, ipw_se, ipw_p = float(m_ipw.params[1]), float(m_ipw.bse[1]), float(m_ipw.pvalues[1])
    print(f"  Common-support sample (2020-2024): n={len(sub)} ({T.sum()} treated / {(1-T).sum()} control)")
    print(f"  Stabilized IPW ATE     : {ipw_est:+6.2f} spm (SE {ipw_se:.2f}) | p={ipw_p:.4f}")

    # 1:1 Nearest-Neighbor PSM (with caliper = 0.25 SD of logit PS)
    logit_ps = np.log(ps / (1 - ps))
    caliper = 0.25 * logit_ps.std()
    tr_idx = np.where(T == 1)[0]
    co_idx = np.where(T == 0)[0]
    diffs = []
    for i in tr_idx:
        dists = np.abs(logit_ps[co_idx] - logit_ps[i])
        j_best = np.argmin(dists)
        if dists[j_best] <= caliper:
            diffs.append(Y[i] - Y[co_idx[j_best]])
    diffs = np.array(diffs)
    psm_est = float(diffs.mean())
    psm_se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    psm_t = psm_est / psm_se
    from scipy import stats
    psm_p = float(2 * (1 - stats.t.cdf(abs(psm_t), df=len(diffs) - 1)))
    print(f"  1:1 PSM (caliper) ATT  : {psm_est:+6.2f} spm (SE {psm_se:.2f}, {len(diffs)} pairs) | p={psm_p:.4f}")
    return (ipw_est, ipw_se, ipw_p), (psm_est, psm_se, psm_p)


def run_3_dml(df):
    print("\n" + "=" * 94)
    print("3. CROSS-FITTED DOUBLE MACHINE LEARNING (DML — Nonlinear Confounder Control)")
    print("=" * 94)
    sub = df.copy().reset_index(drop=True)
    covs = ["pace_dec", "avg_hr", "dist_mi", "elev_per_mi", "run_mi_28d", "season_sin", "season_cos"]
    yr_dummies = pd.get_dummies(sub["yr"], prefix="yr", drop_first=True, dtype=float)
    X = pd.concat([sub[covs], yr_dummies], axis=1).values
    T = sub["t_14d"].values.astype(float)
    Y = sub["cad"].values.astype(float)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_res = np.zeros_like(Y)
    t_res = np.zeros_like(T)
    for tr, va in kf.split(X):
        my = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.05, random_state=42)
        my.fit(X[tr], Y[tr])
        y_res[va] = Y[va] - my.predict(X[va])

        mt = LogisticRegression(C=0.5, max_iter=500).fit(StandardScaler().fit_transform(X[tr]), T[tr])
        # fit scaler consistently
        sc = StandardScaler().fit(X[tr])
        mt = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X[tr]), T[tr])
        t_res[va] = T[va] - mt.predict_proba(sc.transform(X[va]))[:, 1]

    m_dml = sm.OLS(y_res, t_res).fit(cov_type="HC1")
    est, se, p = float(m_dml.params[0]), float(m_dml.bse[0]), float(m_dml.pvalues[0])
    ci = m_dml.conf_int()[0]
    print(f"  5-Fold DML ATE (incl. Year FE): {est:+6.2f} spm (SE {se:.2f}) | 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] | p={p:.4f}")
    return (est, se, p)


def run_4_lag_decay(df):
    print("\n" + "=" * 94)
    print("4. LAG-DECAY CURVE (Days Since Last Bike Ride, Controlling for Pace + Covs + Year FE)")
    print("=" * 94)
    sub = df.copy()
    bins = [0.5, 2.5, 5.5, 10.5, 20.5, 30.5, 10000]
    labels = ["1-2d", "3-5d", "6-10d", "11-20d", "21-30d", "31d+ (ref)"]
    sub["lag_bin"] = pd.cut(sub["days_since_cyc"], bins=bins, labels=labels)
    sub["lag_bin"] = pd.Categorical(sub["lag_bin"], categories=["31d+ (ref)", "1-2d", "3-5d", "6-10d", "11-20d", "21-30d"], ordered=True)

    m = smf.ols(
        "cad ~ C(lag_bin) + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos + C(yr)",
        data=sub,
    ).fit(cov_type="HC1")

    lag_res = []
    for lb in ["1-2d", "3-5d", "6-10d", "11-20d", "21-30d"]:
        key = f"C(lag_bin)[T.{lb}]"
        n_b = int((sub["lag_bin"] == lb).sum())
        est, se, p = float(m.params[key]), float(m.bse[key]), float(m.pvalues[key])
        print(f"  {lb:8s} (n={n_b:3d}): {est:+6.2f} spm (SE {se:.2f}) | p={p:.4f}")
        lag_res.append((lb, est, se, p, n_b))
    print(f"  (Reference: 31d+ no recent cycling, n={int((sub['lag_bin']=='31d+ (ref)').sum())})")
    return lag_res


def run_5_placebo(df):
    print("\n" + "=" * 94)
    print("5. PLACEBO / FALSIFICATION TEST (Does FUTURE Cycling Predict TODAY'S Cadence?)")
    print("=" * 94)
    tests = [
        ("REAL:   Past 1-7d cycling",   "t_7d"),
        ("PLACEBO: Future 1-7d cycling", "t_fut_7d"),
        ("REAL:   Past 1-14d cycling",  "t_14d"),
        ("PLACEBO: Future 1-14d cycling","t_fut_14d"),
    ]
    out = []
    for label, var in tests:
        m = smf.ols(
            f"cad ~ {var} + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos + C(yr)",
            data=df,
        ).fit(cov_type="HC1")
        est, se, p = float(m.params[var]), float(m.bse[var]), float(m.pvalues[var])
        print(f"  {label:30s}: {est:+6.2f} spm (SE {se:.2f}) | p={p:.4f}")
        out.append((label, est, se, p))
    # Joint horse-race: Past 1-14d vs Future 1-14d in same regression
    mj = smf.ols(
        "cad ~ t_14d + t_fut_14d + pace_dec + avg_hr + dist_mi + elev_per_mi + run_mi_28d + season_sin + season_cos + C(yr)",
        data=df,
    ).fit(cov_type="HC1")
    print(f"\n  Joint Horse-Race (BOTH in same Year-FE model):")
    print(f"    Past   1-14d: {mj.params['t_14d']:+6.2f} spm (SE {mj.bse['t_14d']:.2f}) | p={mj.pvalues['t_14d']:.4f}")
    print(f"    Future 1-14d: {mj.params['t_fut_14d']:+6.2f} spm (SE {mj.bse['t_fut_14d']:.2f}) | p={mj.pvalues['t_fut_14d']:.4f}")
    return out


def run_6_within_year(df):
    print("\n" + "=" * 94)
    print("6. WITHIN-YEAR STRATIFIED EFFECTS (Pace + Covs Controlled, Prior 14d Cycling)")
    print("=" * 94)
    yr_res = []
    for yr in [2020, 2021, 2022, 2023, 2024]:
        sub = df[df["yr"] == yr]
        n1 = int(sub["t_14d"].sum())
        n0 = int((1 - sub["t_14d"]).sum())
        if n1 < 5 or n0 < 5:
            continue
        m = smf.ols("cad ~ t_14d + pace_dec + avg_hr + dist_mi + elev_per_mi", data=sub).fit(cov_type="HC1")
        est, se, p = float(m.params["t_14d"]), float(m.bse["t_14d"]), float(m.pvalues["t_14d"])
        print(f"  {yr} ({n1:2d}T / {n0:2d}C): {est:+6.2f} spm (SE {se:.2f}) | p={p:.4f}")
        yr_res.append((str(yr), est, se, p))
    return yr_res


def make_plot(fe_res, ipw, psm, dml, lag_res, placebo_res, yr_res):
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4))
    fig.suptitle(
        "Causal Analysis: Does Cycling Actually Increase Your Running Cadence? (2020–2026)",
        fontsize=13.0, fontweight="bold", y=0.98,
    )

    # Panel 1: Forest Plot across Causal Estimators (with Year FE)
    ax = axes[0, 0]
    labels = [
        "Naive OLS\n(no controls)",
        "+ Pace only",
        "+ Covariates\n(no Year FE)",
        "Year-FE OLS\n(core test)",
        "IPW\n(Year FE)",
        "1:1 PSM\n(Year FE)",
        "5-Fold DML\n(Year FE)",
    ]
    vals = [fe_res[0], fe_res[1], fe_res[2], fe_res[3], ("IPW", *ipw), ("PSM", *psm), ("DML", *dml)]
    ests = [v[1] for v in vals]
    errs = [1.96 * v[2] for v in vals]
    cols = ["#f59e0b" if i < 3 else ("#22c55e" if v[3] < 0.05 else "#38bdf8") for i, v in enumerate(vals)]
    y_pos = np.arange(len(labels))
    for i in range(len(labels)):
        ax.errorbar(ests[i], y_pos[i], xerr=errs[i], fmt="o", color=cols[i], markersize=7,
                    elinewidth=2.0, capsize=3.5)
    ax.axvline(0, color="#f87171", linestyle="--", linewidth=1.3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Effect of Cycling (Prior 14d) on Cadence (spm, 95% CI)")
    ax.set_title("1. Causal Estimator Comparison (spm)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="x", alpha=0.45)

    # Panel 2: Lag-Decay Curve
    ax = axes[0, 1]
    l_names = [x[0] for x in lag_res]
    l_ests = [x[1] for x in lag_res]
    l_errs = [1.96 * x[2] for x in lag_res]
    l_cols = ["#22c55e" if x[3] < 0.05 else "#94a3b8" for x in lag_res]
    xp = np.arange(len(l_names))
    ax.bar(xp, l_ests, yerr=l_errs, color=l_cols, alpha=0.85, capsize=4, edgecolor="#0f1117")
    ax.axhline(0, color="#f87171", linestyle="--", linewidth=1.3)
    ax.set_xticks(xp)
    ax.set_xticklabels(l_names)
    ax.set_ylabel("Cadence Δ vs 31d+ No Cycling (spm)")
    ax.set_title("2. Lag-Decay Curve (Year FE + Controls)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.45)

    # Panel 3: Past vs Future Placebo Test
    ax = axes[1, 0]
    p_names = ["Past 1–7d\n(REAL)", "Future 1–7d\n(PLACEBO)", "Past 1–14d\n(REAL)", "Future 1–14d\n(PLACEBO)"]
    p_ests = [x[1] for x in placebo_res]
    p_errs = [1.96 * x[2] for x in placebo_res]
    p_cols = ["#22c55e", "#f87171", "#38bdf8", "#f87171"]
    xp = np.arange(len(p_names))
    ax.bar(xp, p_ests, yerr=p_errs, color=p_cols, alpha=0.85, capsize=4, edgecolor="#0f1117")
    ax.axhline(0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xp)
    ax.set_xticklabels(p_names, fontsize=8.5)
    ax.set_ylabel("Cadence Δ (spm, 95% CI)")
    ax.set_title("3. Falsification Test: Past vs Future Cycling", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.45)

    # Panel 4: Within-Year Stratified Effects
    ax = axes[1, 1]
    y_names = [x[0] for x in yr_res]
    y_ests = [x[1] for x in yr_res]
    y_errs = [1.96 * x[2] for x in yr_res]
    y_cols = ["#22c55e" if x[3] < 0.05 else "#a78bfa" for x in yr_res]
    xp = np.arange(len(y_names))
    ax.bar(xp, y_ests, yerr=y_errs, color=y_cols, alpha=0.85, capsize=4, edgecolor="#0f1117")
    ax.axhline(0, color="#f87171", linestyle="--", linewidth=1.3)
    ax.set_xticks(xp)
    ax.set_xticklabels(y_names)
    ax.set_ylabel("Within-Year Cadence Δ (spm, 95% CI)")
    ax.set_title("4. Within-Year Effects (2020–2024)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.45)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "cycling_cadence_causal.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


def main():
    df = load_data()
    fe_res = run_1_fe_ols(df)
    ipw, psm = run_2_ipw_psm(df)
    dml = run_3_dml(df)
    lag_res = run_4_lag_decay(df)
    placebo_res = run_5_placebo(df)
    yr_res = run_6_within_year(df)
    make_plot(fe_res, ipw, psm, dml, lag_res, placebo_res, yr_res)


if __name__ == "__main__":
    main()
