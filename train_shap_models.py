#!/usr/bin/env python3
"""Train 6 XGBoost predictive health models on health.db and generate SHAP beeswarm & scatter plots."""

import json
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def load_daily_panel(conn: sqlite3.Connection) -> pd.DataFrame:
    w = pd.read_sql_query("SELECT * FROM daily_whoop ORDER BY date", conn)
    g = pd.read_sql_query("SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, vo2_max AS pixel_vo2 FROM daily_google ORDER BY date", conn)
    ga = pd.read_sql_query("SELECT date, vo2_max AS garmin_vo2 FROM daily_garmin ORDER BY date", conn)
    wt = pd.read_sql_query("SELECT date, AVG(value_num) AS weight_lbs FROM google_data_points WHERE data_type='weight' GROUP BY date", conn)
    bf = pd.read_sql_query("SELECT date, AVG(value_num) AS body_fat_pct FROM google_data_points WHERE data_type='body-fat' GROUP BY date", conn)
    nut = pd.read_sql_query("""
        SELECT date, SUM(calories) AS kcal, SUM(protein_g) AS protein_g, SUM(carbs_g) AS carbs_g,
               SUM(fat_g) AS fat_g, SUM(fiber_g) AS fiber_g, SUM(sodium_mg) AS sodium_mg, MAX(is_after_8pm) AS after_8pm
        FROM nutrition_logs WHERE source='macroscope' GROUP BY date
    """, conn)
    acts = pd.read_sql_query("SELECT date, source, activity_type, duration_min FROM activities WHERE source IN ('garmin','whoop')", conn)

    acts["mod"] = acts["activity_type"].fillna("").str.lower().apply(
        lambda t: "run" if "run" in t else ("strength" if ("strength" in t or "weight" in t) else ("cycle" if ("cycl" in t or "bik" in t) else "other"))
    )
    g_days = set(zip(acts.loc[acts["source"] == "garmin", "date"], acts.loc[acts["source"] == "garmin", "mod"]))
    acts = acts[~((acts["source"] == "whoop") & (acts.apply(lambda r: (r["date"], r["mod"]) in g_days, axis=1)))]

    act_daily = acts.groupby(["date", "mod"])["duration_min"].sum().unstack(fill_value=0.0).reset_index()
    for col in ("run", "strength", "cycle", "other"):
        if col not in act_daily.columns:
            act_daily[col] = 0.0
    act_daily = act_daily.rename(columns={"run": "run_min", "strength": "strength_min", "cycle": "cycle_min", "other": "other_min"})

    cal = pd.DataFrame({"date": pd.date_range("2019-01-01", "2026-12-06", freq="D").strftime("%Y-%m-%d")})
    df = cal.merge(w, on="date", how="left").merge(g, on="date", how="left").merge(ga, on="date", how="left")
    df = df.merge(wt, on="date", how="left").merge(bf, on="date", how="left").merge(nut, on="date", how="left").merge(act_daily, on="date", how="left")
    for col in ("run_min", "strength_min", "cycle_min", "other_min"):
        df[col] = df[col].fillna(0.0)

    df["weight_ffill"] = df["weight_lbs"].ffill(limit=14)
    df["bf_ffill"] = df["body_fat_pct"].ffill(limit=14)
    df["vo2_combined"] = df["garmin_vo2"].combine_first(df["pixel_vo2"]).ffill(limit=30)
    df["energy_kcal"] = df["energy_burned_kj"] * 0.239006
    df["sleep_hrs"] = df["sleep_duration_min"] / 60.0
    df["rhr_30d_med"] = df["rhr_bpm"].rolling(30, min_periods=10).median().shift(1)
    df["rhr_vs_med"] = df["rhr_bpm"] - df["rhr_30d_med"]
    df["strain_3d_sum"] = df["day_strain"].rolling(3, min_periods=1).sum()
    df["strain_7d_avg"] = df["day_strain"].rolling(7, min_periods=3).mean()
    df["run_min_7d"] = df["run_min"].rolling(7, min_periods=1).sum()
    df["run_min_14d"] = df["run_min"].rolling(14, min_periods=1).sum()
    df["run_min_28d"] = df["run_min"].rolling(28, min_periods=1).sum()
    df["strength_min_14d"] = df["strength_min"].rolling(14, min_periods=1).sum()
    df["steps_14d_avg"] = df["steps"].rolling(14, min_periods=3).mean()
    df["rhr_14d_avg"] = df["rhr_bpm"].rolling(14, min_periods=3).mean()
    df["hrv_14d_avg"] = df["hrv_rmssd_ms"].rolling(14, min_periods=3).mean()
    df["strain_14d_avg"] = df["day_strain"].rolling(14, min_periods=3).mean()
    return df


def evaluate_and_plot(
    name: str,
    prefix: str,
    X: pd.DataFrame,
    y: pd.Series,
    is_clf: bool = False,
) -> dict:
    tscv = TimeSeriesSplit(n_splits=5)
    oof_pred = np.full(len(y), np.nan)
    oof_base = np.full(len(y), np.nan)

    for tr_idx, te_idx in tscv.split(X):
        if is_clf:
            m = xgb.XGBClassifier(
                n_estimators=180, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                eval_metric="logloss", random_state=42, n_jobs=-1,
            )
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof_pred[te_idx] = m.predict_proba(X.iloc[te_idx])[:, 1]
        else:
            m = xgb.XGBRegressor(
                n_estimators=180, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                random_state=42, n_jobs=-1,
            )
            m.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            oof_pred[te_idx] = m.predict(X.iloc[te_idx])
            oof_base[te_idx] = float(y.iloc[tr_idx].mean())

    valid = ~np.isnan(oof_pred)
    y_val = y.iloc[valid]
    p_val = oof_pred[valid]
    metrics = {"n": int(len(X)), "cv_eval_n": int(valid.sum())}

    if is_clf:
        y_bin = (p_val >= 0.5).astype(int)
        metrics["pos_rate"] = round(float(y_val.mean()), 3)
        metrics["cv_roc_auc"] = round(float(roc_auc_score(y_val, p_val)), 3)
        metrics["cv_pr_auc"] = round(float(average_precision_score(y_val, p_val)), 3)
        metrics["cv_accuracy"] = round(float(accuracy_score(y_val, y_bin)), 3)
        metrics["cv_f1"] = round(float(f1_score(y_val, y_bin)), 3)
        final_model = xgb.XGBClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
    else:
        metrics["target_mean"] = round(float(y.mean()), 2)
        metrics["target_std"] = round(float(y.std()), 2)
        metrics["cv_r2"] = round(float(r2_score(y_val, p_val)), 3)
        metrics["cv_mae"] = round(float(mean_absolute_error(y_val, p_val)), 3)
        metrics["cv_rmse"] = round(float(root_mean_squared_error(y_val, p_val)), 3)
        metrics["baseline_mae"] = round(float(mean_absolute_error(y_val, oof_base[valid])), 3)
        final_model = xgb.XGBRegressor(
            n_estimators=180, max_depth=3, learning_rate=0.04,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=42, n_jobs=-1,
        )

    final_model.fit(X, y)
    explainer = shap.TreeExplainer(final_model)
    sv = explainer(X)
    if len(sv.values.shape) == 3:
        sv = sv[:, :, 1]

    mean_abs = np.abs(sv.values).mean(axis=0)
    order = np.argsort(-mean_abs)
    metrics["top_shap"] = [(X.columns[i], round(float(mean_abs[i]), 4)) for i in order[:6]]

    # 1. Beeswarm plot
    plt.figure(figsize=(8.8, 4.8))
    shap.plots.beeswarm(sv, max_display=min(10, X.shape[1]), show=False)
    plt.title(f"{name} (XGBoost) — SHAP Beeswarm", fontweight="bold", fontsize=11, pad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(ART_DIR, f"{prefix}_beeswarm.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    # 2. Scatter plots for top 2 features
    f1, f2 = X.columns[order[0]], X.columns[order[1]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    shap.plots.scatter(sv[:, f1], color=sv[:, f2], ax=ax1, show=False)
    ax1.set_title(f"SHAP Scatter: {f1}", fontweight="bold", fontsize=10)
    shap.plots.scatter(sv[:, f2], color=sv[:, f1], ax=ax2, show=False)
    ax2.set_title(f"SHAP Scatter: {f2}", fontweight="bold", fontsize=10)
    fig.suptitle(f"{name} (XGBoost) — Top Feature Dependence", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, f"{prefix}_scatter.png"), dpi=150, bbox_inches="tight")
    plt.close("all")

    return metrics


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    results = {}

    # 1. Pre-Run Performance (Pace min/mi) — native NaN handling keeps all valid Garmin runs!
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS distance_mi, avg_pace_min_per_mi AS pace,
               avg_hr, avg_cadence_spm AS cadence_spm, elevation_gain_m AS elev_gain_m
        FROM activities
        WHERE source='garmin' AND activity_type='running'
          AND date >= '2025-01-01'
          AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0
          AND avg_hr BETWEEN 125 AND 185
        ORDER BY date
    """, conn)
    m1_df = runs.merge(df[[
        "date", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs",
        "strain_7d_avg", "run_min_7d", "weight_ffill"
    ]], on="date", how="left")
    m1_df["lifted_yesterday"] = (df.set_index("date")["strength_min"].shift(1).reindex(m1_df["date"]).values > 0).astype(float)
    f1_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "strain_7d_avg", "run_min_7d", "lifted_yesterday", "weight_ffill", "distance_mi", "elev_gain_m", "cadence_spm"]
    m1_clean = m1_df.dropna(subset=["pace"])
    results["1_PreRun_Pace"] = evaluate_and_plot(
        "Model 1: Pre-Run Pace (min/mi)", "shap_m1_pace",
        m1_clean[f1_cols], m1_clean["pace"], is_clf=False
    )

    # 2. Next-Day WHOOP Recovery %
    df2 = df.copy()
    df2["next_recovery"] = df2["recovery_score"].shift(-1)
    df2["ran_today"] = (df2["run_min"] > 0).astype(float)
    df2["lifted_today"] = (df2["strength_min"] > 0).astype(float)
    f2_cols = ["day_strain", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "restorative_sleep_pct", "skin_temp_c", "respiratory_rate", "spo2_pct", "steps", "ran_today", "lifted_today", "strain_3d_sum", "rhr_vs_med"]
    m2_clean = df2.dropna(subset=["next_recovery"])
    results["2_NextDay_Recovery"] = evaluate_and_plot(
        "Model 2: Next-Day Recovery %", "shap_m2_recovery",
        m2_clean[f2_cols], m2_clean["next_recovery"], is_clf=False
    )

    # 3. 14-Day Forward VO2 Max
    df3 = df.copy()
    df3["vo2_fwd_14d"] = df3["vo2_combined"].shift(-14)
    f3_cols = ["vo2_combined", "run_min_14d", "run_min_28d", "strength_min_14d", "steps_14d_avg", "weight_ffill", "bf_ffill", "rhr_14d_avg", "hrv_14d_avg", "strain_14d_avg"]
    m3_clean = df3.dropna(subset=["vo2_fwd_14d"])
    results["3_VO2_14d_Forecast"] = evaluate_and_plot(
        "Model 3: 14-Day Forward VO2 Max", "shap_m3_vo2",
        m3_clean[f3_cols], m3_clean["vo2_fwd_14d"], is_clf=False
    )

    # 4. Tonight's Restorative Sleep %
    df4 = df.copy()
    df4["next_restorative_pct"] = df4["restorative_sleep_pct"].shift(-1)
    df4["ran_today"] = (df4["run_min"] > 0).astype(float)
    df4["lifted_today"] = (df4["strength_min"] > 0).astype(float)
    df4["cycled_today"] = (df4["cycle_min"] > 0).astype(float)
    f4_cols = ["day_strain", "steps", "ran_today", "lifted_today", "cycled_today", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "energy_kcal"]
    m4_clean = df4.dropna(subset=["next_restorative_pct"])
    results["4_Sleep_Restorative_Pct"] = evaluate_and_plot(
        "Model 4: Tonight's Restorative Sleep %", "shap_m4_sleep",
        m4_clean[f4_cols], m4_clean["next_restorative_pct"], is_clf=False
    )

    # 5. Latent Physiological Regime (KMeans 4-state -> XGBoost Peak State Classifier)
    reg_cols = ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "day_strain", "sleep_hrs"]
    df5 = df.dropna(subset=reg_cols).copy()
    scaler = StandardScaler()
    km = KMeans(n_clusters=4, random_state=42, n_init=20)
    df5["cluster"] = km.fit_predict(scaler.fit_transform(df5[reg_cols]))
    cluster_means = df5.groupby("cluster")[["rhr_bpm", "hrv_rmssd_ms", "recovery_score"]].mean()
    peak_cluster = int((cluster_means["hrv_rmssd_ms"] - 3.0 * cluster_means["rhr_bpm"]).idxmax())
    df5["is_peak_next"] = (df5["cluster"].shift(-1) == peak_cluster).astype(float)
    df5 = df5.dropna(subset=["is_peak_next"])
    f5_cols = ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "day_strain", "sleep_hrs", "steps", "run_min_7d", "strain_7d_avg", "restorative_sleep_pct", "rhr_vs_med"]
    results["5_Latent_Peak_Regime"] = evaluate_and_plot(
        "Model 5: Peak Physiological Regime (Next-Day)", "shap_m5_regime",
        df5[f5_cols], df5["is_peak_next"], is_clf=True
    )
    results["5_Latent_Peak_Regime"]["cluster_means"] = cluster_means.round(1).to_dict(orient="index")
    results["5_Latent_Peak_Regime"]["peak_cluster"] = peak_cluster

    # 6. 7-Day Weight Delta (lbs)
    df6 = df.copy()
    df6["weight_delta_7d"] = df6["weight_ffill"].shift(-7) - df6["weight_ffill"]
    f6_cols = ["kcal", "protein_g", "carbs_g", "fat_g", "sodium_mg", "after_8pm", "energy_kcal", "steps", "day_strain", "weight_ffill"]
    m6_clean = df6.dropna(subset=["weight_delta_7d"])
    results["6_Weight_Delta_7d"] = evaluate_and_plot(
        "Model 6: 7-Day Weight Delta (lbs)", "shap_m6_weight",
        m6_clean[f6_cols], m6_clean["weight_delta_7d"], is_clf=False
    )

    conn.close()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
