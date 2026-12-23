#!/usr/bin/env python3
"""Run 4 SOTA ML/AI algorithms: TabPFN, Chronos Zero-Shot Forecasting, Sentence-Transformer RAG, and EconML CausalForestDML."""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def run_tabpfn(df: pd.DataFrame, conn: sqlite3.Connection) -> dict:
    try:
        from tabpfn import TabPFNRegressor
    except Exception as e:
        return {"error": f"import failed: {e}"}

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
    m1_clean = m1_df.dropna(subset=["pace"]).reset_index(drop=True)
    X, y = m1_clean[f1_cols], m1_clean["pace"].values

    tscv = TimeSeriesSplit(n_splits=5)
    oof = np.full(len(y), np.nan)
    try:
        for tr, te in tscv.split(X):
            m = TabPFNRegressor(device="cpu")
            m.fit(X.iloc[tr], y[tr])
            oof[te] = m.predict(X.iloc[te])
        v = ~np.isnan(oof)
        return {
            "n": int(len(X)),
            "cv_r2": round(float(r2_score(y[v], oof[v])), 3),
            "cv_mae": round(float(mean_absolute_error(y[v], oof[v])), 3),
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:220]}"}


def run_chronos(df: pd.DataFrame) -> dict:
    from chronos import ChronosPipeline

    pipe = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-tiny",
        device_map="cpu",
        torch_dtype=torch.float32,
    )
    # Forecast last 30 days of RHR from prior 180 days (zero-shot)
    rhr_s = df[["date", "rhr_bpm"]].dropna().reset_index(drop=True)
    ctx = torch.tensor(rhr_s["rhr_bpm"].iloc[-210:-30].values, dtype=torch.float32)
    actual_30 = rhr_s["rhr_bpm"].iloc[-30:].values
    dates_30 = rhr_s["date"].iloc[-30:].tolist()

    fc = pipe.predict(ctx, prediction_length=30, num_samples=40)[0].numpy()
    med_30 = np.median(fc, axis=0)
    q10_30 = np.quantile(fc, 0.10, axis=0)
    q90_30 = np.quantile(fc, 0.90, axis=0)
    cov80 = float(np.mean((actual_30 >= q10_30) & (actual_30 <= q90_30)))

    # Also 14-day forward forecast from today (2026-12-06)
    ctx_now = torch.tensor(rhr_s["rhr_bpm"].iloc[-180:].values, dtype=torch.float32)
    fc_fwd = pipe.predict(ctx_now, prediction_length=14, num_samples=40)[0].numpy()
    med_fwd = np.median(fc_fwd, axis=0)
    q10_fwd = np.quantile(fc_fwd, 0.10, axis=0)
    q90_fwd = np.quantile(fc_fwd, 0.90, axis=0)

    # Chart
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(range(30), actual_30, color="#0f172a", linewidth=2, label="Actual RHR (Last 30d)")
    ax.plot(range(30), med_30, color="#2563eb", linestyle="--", linewidth=2, label="Chronos Zero-Shot Median")
    ax.fill_between(range(30), q10_30, q90_30, color="#93c5fd", alpha=0.45, label=f"Chronos 80% Band (cov={cov80*100:.0f}%)")
    ax.plot(range(30, 44), med_fwd, color="#16a34a", linestyle="-.", linewidth=2, label="14-Day Forward Forecast")
    ax.fill_between(range(30, 44), q10_fwd, q90_fwd, color="#86efac", alpha=0.4)
    ax.axvline(29.5, color="#dc2626", linestyle=":", linewidth=1.4, label="Today (Dec 6)")
    ax.set_title("Amazon Chronos-T5-Tiny Zero-Shot RHR Forecast (30d Backtest + 14d Forward)", fontweight="bold")
    ax.set_ylabel("RHR (bpm)")
    ax.set_xlabel("Days")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "sota_chronos_rhr.png"), dpi=150)
    plt.close(fig)

    return {
        "backtest_30d_mae": round(float(mean_absolute_error(actual_30, med_30)), 3),
        "backtest_80pct_coverage": round(cov80 * 100, 1),
        "fwd_14d_median_range": [round(float(med_fwd.min()), 2), round(float(med_fwd.max()), 2)],
        "fwd_day14_median": round(float(med_fwd[-1]), 2),
    }


def run_transformer_rag(conn: sqlite3.Connection) -> dict:
    from sentence_transformers import SentenceTransformer

    meals = pd.read_sql_query("SELECT date, meal_name, calories, protein_g, sodium_mg, sugar_g FROM nutrition_logs WHERE source='macroscope' AND meal_name IS NOT NULL", conn)
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    embs = model.encode(meals["meal_name"].tolist(), normalize_embeddings=True, show_progress_bar=False)

    queries = [
        ("high protein homemade dinner low sodium", lambda m: m[m["sodium_mg"] <= 900]),
        ("late night sweet dessert snack", lambda m: m),
    ]
    out = {}
    for q, filt in queries:
        qv = model.encode([q], normalize_embeddings=True, show_progress_bar=False)
        sims = (embs @ qv[0])
        m_sub = meals.copy()
        m_sub["sim"] = sims
        m_sub = filt(m_sub).sort_values("sim", ascending=False).head(3)
        out[q] = [
            {"date": r["date"], "sim": round(float(r["sim"]), 3), "kcal": r["calories"], "pro": r["protein_g"], "sod": r["sodium_mg"], "meal": r["meal_name"][:95]}
            for _, r in m_sub.iterrows()
        ]
    return out


def run_econml_causal_forest(df: pd.DataFrame) -> dict:
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    d = df.copy()
    d["next_rec"] = d["recovery_score"].shift(-1)
    d["next_rhr"] = d["rhr_bpm"].shift(-1)
    d["ran"] = (d["run_min"] > 0).astype(int)
    d["lifted"] = (d["strength_min"] > 0).astype(int)

    X_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_hrs", "strain_7d_avg"]
    W_cols = ["run_min_7d", "weight_ffill", "steps"]
    sub = d.dropna(subset=X_cols + W_cols + ["next_rec", "next_rhr"]).reset_index(drop=True)

    cf_rec = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42),
        model_t=RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42),
        discrete_treatment=True,
        n_estimators=120,
        random_state=42,
    )
    cf_rec.fit(sub["next_rec"].values, sub["ran"].values, X=sub[X_cols].values, W=sub[W_cols].values)
    cates_rec = cf_rec.effect(sub[X_cols].values)

    cf_rhr = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=80, max_depth=5, random_state=42),
        model_t=RandomForestClassifier(n_estimators=80, max_depth=5, random_state=42),
        discrete_treatment=True,
        n_estimators=120,
        random_state=42,
    )
    cf_rhr.fit(sub["next_rhr"].values, sub["ran"].values, X=sub[X_cols].values, W=sub[W_cols].values)
    cates_rhr = cf_rhr.effect(sub[X_cols].values)

    # Personalized CATE for today's morning state (Dec 6: rec=54, rhr=45, hrv=129.5, sleep=5.95, strain_7d=10.0)
    today_x = np.array([[54.0, 45.0, 129.5, 5.95, 10.0]])
    today_rec_eff = float(cf_rec.effect(today_x)[0])
    today_rhr_eff = float(cf_rhr.effect(today_x)[0])

    # Chart: Distribution of Personalized CATEs for Running -> Next-Day Recovery %
    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    ax.hist(cates_rec, bins=24, color="#2563eb", alpha=0.82, edgecolor="#ffffff")
    ax.axvline(float(np.mean(cates_rec)), color="#0f172a", linestyle="--", linewidth=1.8, label=f"Mean CATE: {np.mean(cates_rec):.2f}%")
    ax.axvline(today_rec_eff, color="#dc2626", linestyle="-", linewidth=2.2, label=f"Today's Personalized CATE (54% Yellow, 45 bpm): {today_rec_eff:.2f}%")
    ax.set_title("EconML CausalForestDML: Personalized Running Effect on Next-Day Recovery %", fontweight="bold")
    ax.set_xlabel("Predicted Individualized Treatment Effect (Recovery %)")
    ax.set_ylabel("Days")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "sota_causal_forest.png"), dpi=150)
    plt.close(fig)

    return {
        "n": int(len(sub)),
        "mean_cate_recovery_pct": round(float(np.mean(cates_rec)), 2),
        "cate_rec_p10_p90": [round(float(np.quantile(cates_rec, 0.1)), 2), round(float(np.quantile(cates_rec, 0.9)), 2)],
        "mean_cate_rhr_bpm": round(float(np.mean(cates_rhr)), 2),
        "today_dec6_personalized_run_effect": {
            "recovery_pct": round(today_rec_eff, 2),
            "rhr_bpm": round(today_rhr_eff, 2),
        },
    }


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)

    res = {
        "1_TabPFN_PreRun_Pace": run_tabpfn(df, conn),
        "2_Chronos_ZeroShot_RHR": run_chronos(df),
        "3_Transformer_RAG": run_transformer_rag(conn),
        "4_EconML_CausalForest": run_econml_causal_forest(df),
    }
    conn.close()
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
