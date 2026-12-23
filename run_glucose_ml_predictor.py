#!/usr/bin/env python3
"""
Non-Invasive Blood Glucose Estimation from Multi-Device Wearable Physiology
(WHOOP + Pixel Watch + Garmin) against Dexcom Stelo CGM (n=45 clean days, 1,000+ hourly bins).
"""

import json
import os
import sqlite3
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 10,
})


def load_dataset():
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql("SELECT value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose'", conn)
    est = timezone(timedelta(hours=-5))
    ts_list = []
    for s in raw["raw_json"]:
        phys = json.loads(s)["bloodGlucose"]["sampleTime"]["physicalTime"]
        ts_list.append(datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None))
    raw["ts"] = pd.to_datetime(ts_list)
    raw["date"] = raw["ts"].dt.strftime("%Y-%m-%d")
    raw["hour"] = raw["ts"].dt.hour
    cgm = raw.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    cgm["gap_days"] = cgm["ts"].diff().dt.total_seconds().fillna(0) / 86400.0
    cgm["block"] = (cgm["gap_days"] > 7).cumsum() + 1

    dw = pd.read_sql("""
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, spo2_pct, skin_temp_c,
               respiratory_rate, day_strain, sleep_duration_min, deep_min, rem_min,
               sleep_efficiency_pct, avg_hr_bpm, max_hr_bpm
        FROM daily_whoop
    """, conn)
    dg = pd.read_sql("""
        SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, pixel_skin_temp_c, pixel_temp_dev_c
        FROM daily_google
    """, conn)
    gar = pd.read_sql("""
        SELECT date, rhr_bpm AS gar_rhr, stress_avg, body_battery_high, body_battery_low
        FROM daily_garmin
    """, conn)
    conn.close()

    daily_cgm = cgm.groupby("date").agg(
        block=("block", "first"),
        n_pts=("mgdl", "count"),
        mean_glu=("mgdl", "mean"),
        sd_glu=("mgdl", "std"),
    ).reset_index()
    overnight = cgm[(cgm["hour"] >= 0) & (cgm["hour"] < 6)].groupby("date").agg(
        on_mean=("mgdl", "mean")
    ).reset_index()
    daily_cgm = daily_cgm.merge(overnight, on="date", how="left")
    daily_cgm = daily_cgm[daily_cgm["n_pts"] >= 100].copy()

    df = daily_cgm.merge(dw, on="date", how="inner").merge(dg, on="date", how="left").merge(gar, on="date", how="left")
    df = df.sort_values("date").reset_index(drop=True)

    # Hourly dataset for circadian + wearable prediction
    hourly_cgm = cgm[cgm["date"].isin(set(df["date"]))].groupby(["date", "hour"]).agg(
        hr_mean_glu=("mgdl", "mean"),
        n_hr=("mgdl", "count"),
    ).reset_index()
    hdf = hourly_cgm.merge(df.drop(columns=["n_pts", "mean_glu", "sd_glu", "on_mean"]), on="date", how="inner")
    hdf["sin_hr"] = np.sin(2 * np.pi * hdf["hour"] / 24.0)
    hdf["cos_hr"] = np.cos(2 * np.pi * hdf["hour"] / 24.0)

    return df, hdf


def eval_daily_models(df, features, target_col, label):
    sub = df[features + [target_col, "block", "date"]].dropna(subset=[target_col]).copy()
    valid_feats = [f for f in features if sub[f].notna().sum() > 0]
    X = sub[valid_feats].values
    y = sub[target_col].values
    loo = LeaveOneOut()

    models = {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 25))),
        "RandomForest": make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42)),
        "GBR": make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=42)),
    }

    print(f"\n--- {label} (LOOCV, n={len(sub)} days) ---")
    best_name, best_r2, best_preds = None, -999, None
    for name, pipe in models.items():
        preds = np.zeros_like(y, dtype=float)
        for tr, te in loo.split(X):
            pipe.fit(X[tr], y[tr])
            preds[te] = pipe.predict(X[te])
        r2 = r2_score(y, preds)
        mae = mean_absolute_error(y, preds)
        rmse = root_mean_squared_error(y, preds)
        r_corr = np.corrcoef(y, preds)[0, 1]
        print(f"  {name:14s}: R² = {r2:+.3f} | r = {r_corr:+.3f} | MAE = {mae:.2f} mg/dL | RMSE = {rmse:.2f} mg/dL")
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_preds = preds

    # Also test WITHIN-ERA demeaned accuracy of best model (can it predict day-to-day fluctuations?)
    sub["pred"] = best_preds
    sub["y_dm"] = sub[target_col] - sub.groupby("block")[target_col].transform("mean")
    sub["p_dm"] = sub["pred"] - sub.groupby("block")["pred"].transform("mean")
    r_within = np.corrcoef(sub["y_dm"], sub["p_dm"])[0, 1]
    mae_within = mean_absolute_error(sub["y_dm"], sub["p_dm"])
    print(f"  -> Best ({best_name}) WITHIN-ERA day-to-day tracking: r_within = {r_within:+.3f}, demeaned MAE = {mae_within:.2f} mg/dL")

    # Feature importance from RF on full data
    rf_pipe = models["RandomForest"]
    rf_pipe.fit(X, y)
    imps = rf_pipe.named_steps["randomforestregressor"].feature_importances_
    imp_df = pd.DataFrame({"feature": valid_feats, "importance": imps}).sort_values("importance", ascending=False)
    print("  Top 6 Feature Importances:")
    for _, r in imp_df.head(6).iterrows():
        print(f"    {r['feature']:22s}: {r['importance']:.3f}")

    return sub, best_name, best_r2, imp_df


def main():
    df, hdf = load_dataset()
    wearable_feats = [
        "rhr_bpm", "hrv_rmssd_ms", "skin_temp_c", "respiratory_rate", "spo2_pct",
        "recovery_score", "day_strain", "sleep_duration_min", "deep_min", "rem_min",
        "sleep_efficiency_pct", "avg_hr_bpm", "max_hr_bpm",
        "pixel_rhr", "pixel_resp_rate", "steps",
        "gar_rhr", "stress_avg", "body_battery_high", "body_battery_low"
    ]

    print("=" * 80)
    print("MULTI-DEVICE NON-INVASIVE GLUCOSE PREDICTION BENCHMARK (WHOOP + PIXEL + GARMIN)")
    print("=" * 80)

    sub_on, b_on, r2_on, imp_on = eval_daily_models(df, wearable_feats, "on_mean", "Target 1: Overnight Fasting Glucose (00-06h)")
    sub_day, b_day, r2_day, imp_day = eval_daily_models(df, wearable_feats, "mean_glu", "Target 2: Daily 24h Mean Glucose")

    # Target 3: Hourly Glucose (Circadian + Wearable Physiology, 5-fold GroupKFold by date)
    hr_feats = ["hour", "sin_hr", "cos_hr"] + wearable_feats
    X_h = hdf[hr_feats].values
    y_h = hdf["hr_mean_glu"].values
    dates = hdf["date"].values
    unique_dates = np.unique(dates)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds_h = np.zeros_like(y_h, dtype=float)
    pipe_h = make_pipeline(SimpleImputer(strategy="median"), GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.05, random_state=42))
    for tr_d, te_d in kf.split(unique_dates):
        te_set = set(unique_dates[te_d])
        mask_te = np.array([d in te_set for d in dates])
        pipe_h.fit(X_h[~mask_te], y_h[~mask_te])
        preds_h[mask_te] = pipe_h.predict(X_h[mask_te])
    r2_h = r2_score(y_h, preds_h)
    mae_h = mean_absolute_error(y_h, preds_h)
    rmse_h = root_mean_squared_error(y_h, preds_h)
    print(f"\n--- Target 3: Hourly Glucose Trajectory (5-Fold Date-Grouped CV, n={len(hdf)} hours) ---")
    print(f"  GBR (Circadian + Wearables): R² = {r2_h:+.3f} | r = {np.corrcoef(y_h, preds_h)[0,1]:+.3f} | MAE = {mae_h:.2f} mg/dL | RMSE = {rmse_h:.2f} mg/dL")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: LOOCV Predicted vs Actual Overnight Fasting Glucose
    sc = axes[0].scatter(sub_on["on_mean"], sub_on["pred"], c=sub_on["block"], cmap="cool",
                         s=70, alpha=0.9, edgecolors="#e2e8f0", linewidths=0.6)
    lims = [min(sub_on["on_mean"].min(), sub_on["pred"].min()) - 4, max(sub_on["on_mean"].max(), sub_on["pred"].max()) + 4]
    axes[0].plot(lims, lims, "--", color="#94a3b8", linewidth=1.5, label="Perfect 1:1")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    mae_on = mean_absolute_error(sub_on["on_mean"], sub_on["pred"])
    axes[0].set_xlabel("Actual Stelo Overnight Glucose (00–06h, mg/dL)")
    axes[0].set_ylabel(f"LOOCV Predicted Glucose ({b_on}, mg/dL)")
    axes[0].set_title(f"Non-Invasive Overnight Glucose Prediction\n(LOOCV R² = {r2_on:.3f}, MAE = {mae_on:.1f} mg/dL)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(alpha=0.3)

    # Right: Top Feature Importances
    top_imp = imp_on.head(10).sort_values("importance")
    axes[1].barh(range(len(top_imp)), top_imp["importance"], color="#38bdf8", height=0.58)
    axes[1].set_yticks(range(len(top_imp)))
    axes[1].set_yticklabels(top_imp["feature"], fontsize=9.5)
    axes[1].set_xlabel("Random Forest Feature Importance")
    axes[1].set_title("Top Wearable Predictors of Overnight Glucose", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "glucose_ml_predictor.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
