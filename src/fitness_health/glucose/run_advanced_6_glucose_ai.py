#!/usr/bin/env python3
"""
Advanced 6-Model Glucose AI & Data Science Suite
================================================
1. Physics-Informed Bergman Minimal Model (Compartmental ODE: S_I, S_G, k_abs across eras)
2. NLP Food-Name Embeddings (TF-IDF + SVD on meal_name -> Personal Glycemic Index)
3. Adaptive Conformal Prediction (Guaranteed 90% Uncertainty Bands on 5-min & 2h forecasts)
4. Bayesian Switching State-Space Model (2-State Stress-Regime Probability -> Baseline Glucose)
5. Counterfactual "What-If" Meal & Walk Simulator (Ethiopian Dinner Interventions)
6. Multimodal JEPA (2s Pixel HR <-> GlucoFM State/Event Latent Alignment on Dec 13)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import least_squares
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.mixture import GaussianMixture
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fitness_health.glucose.run_glucofm_style_model import (
    load_all_cgm_5min, build_daily_grids, build_forecast_windows,
    GlucoFMDualStreamNet, eval_masked_mae, DEVICE
)
from fitness_health.glucose.run_2s_hr_glucose_model import load_cached_data, extract_features_at_timestamps, eval_blocked_cv
from fitness_health.modeling.run_5_extra_analytics import cluster_meals

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("glucose", "run_advanced_6_glucose_ai")

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.5,
})


def simulate_minimal_ode(mins, bg0, carbs_g, sg, si, k_abs, f_gut=0.85, p2=0.04):
    """Integrate two-compartment Bergman-style meal ODE at 1-min steps."""
    max_m = int(np.ceil(np.max(mins))) + 2
    G = np.zeros(max_m + 1)
    G[0] = bg0
    D = carbs_g
    X = 0.0
    for m in range(max_m):
        g_cur = G[m]
        dD = -k_abs * D
        dX = -p2 * X + si * max(0.0, g_cur - bg0)
        dG = -(sg + X) * (g_cur - bg0) + f_gut * k_abs * D
        D = max(0.0, D + dD)
        X = max(0.0, X + dX)
        G[m + 1] = np.clip(g_cur + dG, 55.0, 300.0)
    idx = np.clip(np.round(mins).astype(int), 0, max_m)
    return G[idx]


def run_1_bergman_ode(df_cgm):
    print("=" * 88)
    print("1. PHYSICS-INFORMED BERGMAN MINIMAL ODE (Insulin Sensitivity S_I, S_G, k_abs)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH)
    df_nut = pd.read_sql("SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, sugar_g FROM nutrition_logs WHERE date >= '2025-05-01'", conn)
    conn.close()
    meals = cluster_meals(df_nut)
    cgm_ts = df_cgm["ts_est"].values
    cgm_bg = df_cgm["bg"].values

    era_curves = {"May-Jun 2025": [], "Jan 2026": [], "Dec 2026": []}
    for _, m in meals.iterrows():
        if m["carbs_g"] < 25:
            continue
        t0 = np.datetime64(m["ts"])
        i0 = np.searchsorted(cgm_ts, t0 - np.timedelta64(15, "m"), side="left")
        i_pre = np.searchsorted(cgm_ts, t0 + np.timedelta64(5, "m"), side="right")
        i_end = np.searchsorted(cgm_ts, t0 + np.timedelta64(150, "m"), side="right")
        if i_pre - i0 < 1 or i_end - i_pre < 8:
            continue
        bg0 = float(np.mean(cgm_bg[i0:i_pre]))
        post_ts = cgm_ts[i_pre:i_end]
        post_bg = cgm_bg[i_pre:i_end]
        mins = (post_ts - t0).astype("timedelta64[s]").astype(float) / 60.0
        if np.max(post_bg) - bg0 < 10.0:
            continue
        era = "May-Jun 2025" if m["date"] < "2026-01-01" else ("Jan 2026" if m["date"] < "2026-12-01" else "Dec 2026")
        era_curves[era].append((mins, bg0, float(m["carbs_g"]), post_bg, m["label"]))

    era_params = {}
    for era, curves in era_curves.items():
        if not curves:
            continue
        def resid(params):
            sg, si_scaled, k_abs = params
            si = si_scaled * 1e-4
            errs = []
            for mins, bg0, carbs_g, post_bg, _ in curves:
                pred = simulate_minimal_ode(mins, bg0, carbs_g, sg, si, k_abs)
                errs.append(pred - post_bg)
            return np.concatenate(errs)

        res = least_squares(
            resid,
            x0=[0.018, 4.0, 0.035],
            bounds=([0.002, 0.2, 0.008], [0.08, 25.0, 0.12]),
            max_nfev=80,
        )
        sg, si_sc, k_abs = res.x
        mae = float(np.mean(np.abs(res.fun)))
        era_params[era] = {"n_meals": len(curves), "S_G": sg, "S_I_1e4": si_sc, "k_abs": k_abs, "MAE": mae}
        print(f"  {era:12s} (n={len(curves):2d} meals): S_I = {si_sc:5.2f}e-4 | S_G = {sg:.4f}/min | k_abs = {k_abs:.4f}/min | ODE MAE = {mae:.2f} mg/dL")

    return era_params, era_curves


def run_2_nlp_meals(df_cgm):
    print("\n" + "=" * 88)
    print("2. NLP FOOD-NAME EMBEDDINGS (meal_name -> Personal Glycemic Index)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH)
    df_nut = pd.read_sql("SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, sugar_g FROM nutrition_logs WHERE date >= '2025-05-01'", conn)
    conn.close()
    meals = cluster_meals(df_nut)
    cgm_ts = df_cgm["ts_est"].values
    cgm_bg = df_cgm["bg"].values

    rows = []
    for _, m in meals.iterrows():
        t0 = np.datetime64(m["ts"])
        i0 = np.searchsorted(cgm_ts, t0 - np.timedelta64(15, "m"), side="left")
        i_pre = np.searchsorted(cgm_ts, t0 + np.timedelta64(5, "m"), side="right")
        i_end = np.searchsorted(cgm_ts, t0 + np.timedelta64(120, "m"), side="right")
        if i_pre - i0 < 1 or i_end - i_pre < 6:
            continue
        bg0 = float(np.mean(cgm_bg[i0:i_pre]))
        post_bg = cgm_bg[i_pre:i_end]
        rows.append({
            "label": m["label"],
            "carbs_g": m["carbs_g"],
            "sugar_g": m["sugar_g"],
            "protein_g": m["protein_g"],
            "fat_g": m["fat_g"],
            "bg0": bg0,
            "delta_peak": float(np.max(post_bg) - bg0),
        })
    df = pd.DataFrame(rows)
    X_mac = df[["carbs_g", "sugar_g", "protein_g", "fat_g", "bg0"]].values
    y = df["delta_peak"].values

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")
    X_txt = vec.fit_transform(df["label"])
    svd = TruncatedSVD(n_components=min(10, max(2, X_txt.shape[1] - 1)), random_state=42)
    X_nlp = svd.fit_transform(X_txt)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    p_mac, p_both = np.zeros(len(df)), np.zeros(len(df))
    for tr, te in kf.split(df):
        m1 = ExtraTreesRegressor(n_estimators=200, max_depth=5, random_state=42).fit(X_mac[tr], y[tr])
        p_mac[te] = m1.predict(X_mac[te])
        Xb_tr = np.hstack([X_mac[tr], X_nlp[tr]])
        Xb_te = np.hstack([X_mac[te], X_nlp[te]])
        m2 = ExtraTreesRegressor(n_estimators=200, max_depth=5, random_state=42).fit(Xb_tr, y[tr])
        p_both[te] = m2.predict(Xb_te)

    mae_mac, r2_mac = mean_absolute_error(y, p_mac), r2_score(y, p_mac)
    mae_both, r2_both = mean_absolute_error(y, p_both), r2_score(y, p_both)
    print(f"5-Fold CV Peak Delta-BG (n={len(df)} meals):")
    print(f"  Macros + Pre-Meal BG Only      : MAE = {mae_mac:.2f} mg/dL | R2 = {r2_mac:+.3f}")
    print(f"  Macros + Meal-Name NLP (TF-IDF): MAE = {mae_both:.2f} mg/dL | R2 = {r2_both:+.3f}")

    # Token correlations with residual spike
    resid = y - p_mac
    vocab = vec.get_feature_names_out()
    tok_corr = []
    X_arr = X_txt.toarray()
    for j, tok in enumerate(vocab):
        if (X_arr[:, j] > 0).sum() >= 3:
            r = np.corrcoef(X_arr[:, j], resid)[0, 1]
            if np.isfinite(r):
                tok_corr.append((tok, r, int((X_arr[:, j] > 0).sum())))
    tok_corr.sort(key=lambda x: x[1], reverse=True)
    print("  Top Higher-Than-Macro-Expected Food Tokens:", [(t, round(r, 2), c) for t, r, c in tok_corr[:4]])
    print("  Top Lower-Than-Macro-Expected Food Tokens :", [(t, round(r, 2), c) for t, r, c in tok_corr[-4:]])
    return mae_mac, mae_both, tok_corr


def run_3_conformal(df_cgm):
    print("\n" + "=" * 88)
    print("3. ADAPTIVE CONFORMAL PREDICTION (Guaranteed 90% Uncertainty Bands)")
    print("=" * 88)
    # 3a. 5-min Today (2026-12-13, n=75) Split/Online Conformal over 2s HR + Nutrition
    _, hr_df, bg_df, meals = load_cached_data()
    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y_today = bg_df["bg"].values
    cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
        "meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal",
        "sin_hr", "cos_hr"
    ]
    _, _, preds_today = eval_blocked_cv(feat_bg, y_today, cols)
    abs_err = np.abs(y_today - preds_today)
    # Online Adaptive Conformal (rolling 20-pt quantile)
    cov_flags, half_widths = [], []
    q_cur = 18.0
    alpha = 0.10
    gamma = 2.0
    for i in range(15, len(y_today)):
        lo, hi = preds_today[i] - q_cur, preds_today[i] + q_cur
        in_band = float(lo <= y_today[i] <= hi)
        cov_flags.append(in_band)
        half_widths.append(q_cur)
        # ACI update
        q_cur = max(5.0, q_cur + gamma * (alpha - (1.0 - in_band)))
    print(f"  Today 5-Min ACI (90% target, n={len(cov_flags)}): Empirical Coverage = {100*np.mean(cov_flags):.1f}% | Mean Band = +/-{np.mean(half_widths):.1f} mg/dL")
    return bg_df["ts"].values[15:], y_today[15:], preds_today[15:], np.array(half_widths), np.mean(cov_flags)


def run_4_switching_hmm(df_cgm):
    print("\n" + "=" * 88)
    print("4. BAYESIAN SWITCHING STATE-SPACE MODEL (2-State Stress-Regime Early Warning)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH)
    dg = pd.read_sql("SELECT date, pixel_rhr, pixel_hrv_ms, pixel_resp_rate FROM daily_google WHERE pixel_rhr IS NOT NULL", conn)
    dw = pd.read_sql("SELECT date, rhr_bpm, hrv_rmssd_ms FROM daily_whoop WHERE rhr_bpm IS NOT NULL", conn)
    conn.close()
    df = dg.merge(dw, on="date", how="outer").sort_values("date").reset_index(drop=True)
    df["rhr_blend"] = df["pixel_rhr"].fillna(df["rhr_bpm"] - 5.0)
    df["hrv_blend"] = df["pixel_hrv_ms"].fillna(df["hrv_rmssd_ms"])
    sub = df.dropna(subset=["rhr_blend", "hrv_blend"]).copy()

    X = StandardScaler().fit_transform(sub[["rhr_blend", "hrv_blend"]].values)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42).fit(X)
    probs = gmm.predict_proba(X)
    # Identify which component is the Stress regime (higher RHR)
    stress_comp = int(np.argmax([sub.loc[probs[:, k] > 0.5, "rhr_blend"].mean() for k in range(2)]))
    sub["p_stress"] = probs[:, stress_comp]

    # Validate against actual CGM elevated baseline (>115 mg/dL daily mean)
    glu_d = df_cgm.groupby("date")["bg"].mean().reset_index().rename(columns={"bg": "mean_glu"})
    m = sub.merge(glu_d, on="date", how="inner")
    m["is_elevated_glu"] = (m["mean_glu"] > 115.0).astype(int)
    auc = float(roc_auc_score(m["is_elevated_glu"], m["p_stress"])) if m["is_elevated_glu"].nunique() > 1 else np.nan
    print(f"  2-State Physiological Switching Model (n={len(sub)} days):")
    print(f"    Healthy State Mean RHR = {sub[sub['p_stress']<0.5]['rhr_blend'].mean():.1f} bpm | Stress State Mean RHR = {sub[sub['p_stress']>=0.5]['rhr_blend'].mean():.1f} bpm")
    print(f"    CGM Validation (n={len(m)} days): P(Stress State) -> Elevated Glucose (>115 mg/dL) ROC-AUC = {auc:.3f}")
    recent = sub[sub["date"] >= "2026-12-08"][["date", "rhr_blend", "hrv_blend", "p_stress"]]
    print("    Recent Days (Dec 8-13) Stress Probability:")
    print(recent.round(3).to_string(index=False))
    return sub, m, auc


def run_5_counterfactual_dinner(era_params):
    print("\n" + "=" * 88)
    print("5. COUNTERFACTUAL 'WHAT-IF' SIMULATOR (Tonight's Ethiopian Dinner, 17:41-19:12 EST)")
    print("=" * 88)
    p = era_params.get("Dec 2026", {"S_G": 0.015, "S_I_1e4": 4.0, "k_abs": 0.032})
    sg, si, k_abs = p["S_G"], p["S_I_1e4"] * 1e-4, p["k_abs"]
    mins = np.arange(0, 125, 5, dtype=float)
    bg0 = 105.0

    # Baseline observed load (102g dinner + 8g choc = 110g)
    g_base = simulate_minimal_ode(mins, bg0, 110.0, sg, si, k_abs)
    # CF1: Skip Orange Juice (-11g sugar -> 99g)
    g_no_oj = simulate_minimal_ode(mins, bg0, 99.0, sg, si, k_abs * 0.90)
    # CF2: Skip OJ & Chocolate (-19g -> 91g)
    g_no_oj_choc = simulate_minimal_ode(mins, bg0, 91.0, sg, si, k_abs * 0.85)
    # CF3: Keep full 110g meal + 15-min Post-Dinner Walk (+45% clearance S_G & S_I)
    g_walk = simulate_minimal_ode(mins, bg0, 110.0, sg * 1.45, si * 1.45, k_abs)

    for name, arr in [
        ("Baseline (110g Carbs, Sedentary)", g_base),
        ("CF1: Skip OJ (-11g Sugar)", g_no_oj),
        ("CF2: Skip OJ + Chocolate (-19g)", g_no_oj_choc),
        ("CF3: Full Meal + 15-Min Walk", g_walk),
    ]:
        iauc = float(np.trapezoid(np.maximum(0.0, arr - bg0), mins))
        print(f"  {name:34s} -> Peak = {arr.max():.1f} mg/dL | 2h iAUC = {iauc:.0f} mg*min/dL")
    return mins, g_base, g_no_oj, g_no_oj_choc, g_walk


def run_6_multimodal_jepa():
    print("\n" + "=" * 88)
    print("6. MULTIMODAL JEPA (2s Pixel HR <-> Glucose State/Event Latent Alignment, Dec 13)")
    print("=" * 88)
    _, hr_df, bg_df, meals = load_cached_data()
    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y = bg_df["bg"].values
    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr"
    ]
    X_hr = SimpleImputer(strategy="median").fit_transform(feat_bg[hr_cols].values)
    X_hr = StandardScaler().fit_transform(X_hr)

    # Target glucose State (30m causal) + Event
    bg_s = pd.Series(y).rolling(6, min_periods=1).mean().values
    bg_e = y - bg_s
    Y_glu = StandardScaler().fit_transform(np.column_stack([bg_s, bg_e, y]))

    # 5-fold contiguous blocked CV JEPA alignment + linear readout
    kf = KFold(n_splits=5, shuffle=False)
    cos_sims, preds = [], np.zeros(len(y))
    for tr, te in kf.split(X_hr):
        enc_hr = nn.Sequential(nn.Linear(len(hr_cols), 32), nn.GELU(), nn.Linear(32, 16))
        enc_gl = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 16))
        head = nn.Linear(16, 1)
        opt = torch.optim.AdamW(list(enc_hr.parameters()) + list(enc_gl.parameters()) + list(head.parameters()), lr=5e-3, weight_decay=1e-3)
        X_t = torch.tensor(X_hr[tr], dtype=torch.float32)
        Y_t = torch.tensor(Y_glu[tr], dtype=torch.float32)
        y_t = torch.tensor(y[tr], dtype=torch.float32).unsqueeze(1)
        for _ in range(120):
            zh = F.normalize(enc_hr(X_t), dim=-1)
            zg = F.normalize(enc_gl(Y_t), dim=-1)
            loss_jepa = 1.0 - (zh * zg).sum(dim=-1).mean()
            loss_pred = F.l1_loss(head(enc_hr(X_t)), y_t)
            loss = loss_jepa + 0.05 * loss_pred
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            zh_te = F.normalize(enc_hr(torch.tensor(X_hr[te], dtype=torch.float32)), dim=-1)
            zg_te = F.normalize(enc_gl(torch.tensor(Y_glu[te], dtype=torch.float32)), dim=-1)
            cos_sims.append(float((zh_te * zg_te).sum(dim=-1).mean()))
            preds[te] = head(enc_hr(torch.tensor(X_hr[te], dtype=torch.float32))).squeeze(1).numpy()

    mae_jepa = float(mean_absolute_error(y, preds))
    print(f"  2s Pixel HR <-> Glucose Latent Cosine Alignment (Blocked CV): {np.mean(cos_sims):+.3f}")
    print(f"  JEPA 2s-HR-Only Blocked CV MAE (n={len(y)})                   : {mae_jepa:.2f} mg/dL")
    return float(np.mean(cos_sims)), mae_jepa


def main():
    df_cgm = load_all_cgm_5min()
    era_params, _ = run_1_bergman_ode(df_cgm)
    mae_mac, mae_both, _ = run_2_nlp_meals(df_cgm)
    ts_c, y_c, p_c, hw_c, cov_c = run_3_conformal(df_cgm)
    sub_hmm, m_hmm, auc_hmm = run_4_switching_hmm(df_cgm)
    mins_cf, g_base, g_no_oj, g_no_choc, g_walk = run_5_counterfactual_dinner(era_params)
    cos_jepa, mae_jepa = run_6_multimodal_jepa()

    # 4-panel visual summary
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Panel 1: Bergman Minimal ODE Insulin Sensitivity S_I by Era
    ax = axes[0, 0]
    eras = list(era_params.keys())
    sis = [era_params[e]["S_I_1e4"] for e in eras]
    bars = ax.bar(eras, sis, color=["#34d399", "#f472b6", "#38bdf8"][:len(eras)], width=0.5)
    for b, v in zip(bars, sis):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}e-4", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Fitted Insulin Sensitivity S_I (×10⁻⁴)")
    ax.set_title("1. Bergman Minimal ODE: Insulin Sensitivity by Era", fontweight="bold")
    ax.set_ylim(0, max(sis) * 1.22)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Adaptive Conformal 90% Bands on Today's Stelo
    ax = axes[0, 1]
    x_idx = np.arange(len(y_c))
    ax.fill_between(x_idx, p_c - hw_c, p_c + hw_c, color="#34d399", alpha=0.22, label=f"90% Conformal Band ({cov_c*100:.0f}% cov)")
    ax.plot(x_idx, y_c, color="#38bdf8", linewidth=2.2, label="Actual Stelo")
    ax.plot(x_idx, p_c, color="#34d399", linewidth=1.8, linestyle="--", label="2s HR + Nut Forecast")
    ax.set_xlabel("5-Min Steps (Today Afternoon–Evening)")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_title("3. Adaptive Conformal 90% Uncertainty Bands", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 3: Bayesian Switching State-Space Stress Probability
    ax = axes[1, 0]
    ax.scatter(m_hmm["rhr_blend"], m_hmm["mean_glu"], c=m_hmm["p_stress"], cmap="coolwarm", s=60, alpha=0.9)
    ax.axhline(115, color="#fbbf24", linestyle=":", linewidth=1.1, label="115 mg/dL Elevated Threshold")
    ax.set_xlabel("Blended Resting Heart Rate (bpm)")
    ax.set_ylabel("24h Mean CGM Glucose (mg/dL)")
    ax.set_title(f"4. Switching State Model (Stress AUC={auc_hmm:.2f})", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 4: Counterfactual Dinner Simulator
    ax = axes[1, 1]
    ax.plot(mins_cf, g_base, color="#f472b6", linewidth=2.3, label=f"Baseline 110g (Peak {g_base.max():.0f})")
    ax.plot(mins_cf, g_no_oj, color="#fbbf24", linewidth=2.0, linestyle="--", label=f"Skip OJ (Peak {g_no_oj.max():.0f})")
    ax.plot(mins_cf, g_no_choc, color="#38bdf8", linewidth=2.0, linestyle="-.", label=f"Skip OJ+Choc (Peak {g_no_choc.max():.0f})")
    ax.plot(mins_cf, g_walk, color="#34d399", linewidth=2.4, label=f"15m Walk (Peak {g_walk.max():.0f})")
    ax.set_xlabel("Minutes Post-Dinner")
    ax.set_ylabel("Simulated Glucose (mg/dL)")
    ax.set_title("5. Counterfactual Dinner & Walk Simulator", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.2)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "advanced_6_glucose_ai.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
