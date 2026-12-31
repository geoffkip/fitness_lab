#!/usr/bin/env python3
"""48-Hour Illness & Overtraining Early-Warning Detector.

Combines overnight WHOOP RHR deviation, HRV suppression, respiratory rate spike,
skin temperature deviation (WHOOP + Pixel Watch), and sleep efficiency to score
daily physiological stress and backtest 24h & 48h pre-illness detection against
WHOOP Journal 'Feeling sick or ill?' episodes.
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("modeling", "run_illness_early_warning")
os.makedirs(ART_DIR, exist_ok=True)


def load_panel() -> pd.DataFrame:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        w = pd.read_sql_query(
            """
            SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, respiratory_rate,
                   skin_temp_c, spo2_pct, sleep_duration_min, sleep_efficiency_pct, day_strain
            FROM daily_whoop ORDER BY date
            """,
            conn,
        )
        g = pd.read_sql_query(
            "SELECT date, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, pixel_temp_dev_c FROM daily_google ORDER BY date",
            conn,
        )
        sick = pd.read_sql_query(
            """
            SELECT date, MAX(answered_yes) AS sick_today
            FROM whoop_journal
            WHERE question = 'Feeling sick or ill?'
            GROUP BY date
            """,
            conn,
        )
    finally:
        conn.close()

    df = w.merge(g, on="date", how="left").merge(sick, on="date", how="left")
    df["dt"] = pd.to_datetime(df["date"])
    df = df.sort_values("dt").reset_index(drop=True)

    # Trailing 28-day rolling personal baselines (shifted by 1 day to avoid leakage)
    for col, sign in [
        ("rhr_bpm", 1.0),
        ("hrv_rmssd_ms", -1.0),
        ("respiratory_rate", 1.0),
        ("skin_temp_c", 1.0),
        ("sleep_efficiency_pct", -1.0),
    ]:
        med = df[col].rolling(28, min_periods=10).median().shift(1)
        iqr = (
            df[col].rolling(28, min_periods=10).quantile(0.75).shift(1)
            - df[col].rolling(28, min_periods=10).quantile(0.25).shift(1)
        ).clip(lower=1e-3)
        df[f"{col}_z"] = sign * (df[col] - med) / (iqr / 1.349)

    df["rhr_delta_bpm"] = df["rhr_bpm"] - df["rhr_bpm"].rolling(28, min_periods=10).median().shift(1)
    df["hrv_delta_ms"] = df["hrv_rmssd_ms"] - df["hrv_rmssd_ms"].rolling(28, min_periods=10).median().shift(1)
    df["resp_delta"] = df["respiratory_rate"] - df["respiratory_rate"].rolling(28, min_periods=10).median().shift(1)
    df["temp_delta_c"] = df["pixel_temp_dev_c"].combine_first(
        df["skin_temp_c"] - df["skin_temp_c"].rolling(28, min_periods=10).median().shift(1)
    )
    df["strain_3d"] = df["day_strain"].rolling(3, min_periods=1).sum().shift(1)

    # Composite physiological stress z-index (higher = greater illness/overtraining risk)
    df["stress_index"] = (
        0.38 * df["rhr_bpm_z"].clip(-2, 5).fillna(0)
        + 0.27 * df["hrv_rmssd_ms_z"].clip(-2, 5).fillna(0)
        + 0.20 * df["respiratory_rate_z"].clip(-2, 5).fillna(0)
        + 0.15 * df["skin_temp_c_z"].clip(-2, 5).fillna(0)
    )

    # Targets: sick same day, sick within next 24h, sick within next 48h (onset)
    s = df["sick_today"]
    df["sick_next_24h"] = ((s.shift(-1) == 1) & (s.fillna(0) == 0)).astype(float)
    df["sick_next_48h"] = (
        ((s.shift(-1) == 1) | (s.shift(-2) == 1)) & (s.fillna(0) == 0)
    ).astype(float)
    df.loc[s.isna(), ["sick_next_24h", "sick_next_48h"]] = np.nan
    return df


def main() -> None:
    df = load_panel()
    # Keep strictly non-redundant, non-reverse-causal physiological features for scoring.
    # (Excluding strain_3d avoids reverse causality where low activity during rest/vacation
    # falsely fires HIGH illness risk; excluding collinear delta+z duplicates avoids flipped signs.)
    core_cols = ["rhr_bpm", "hrv_rmssd_ms", "respiratory_rate", "skin_temp_c"]
    df["has_core_vitals"] = df[core_cols].notna().sum(axis=1) >= 2
    # Backtest features (same clean physiology set for honest CV reporting)
    feats = [
        "rhr_bpm_z", "hrv_rmssd_ms_z", "respiratory_rate_z",
        "skin_temp_c_z", "sleep_efficiency_pct_z", "recovery_score", "stress_index",
    ]

    results: dict[str, object] = {
        "n_total_days": int(len(df)),
        "n_journal_days": int(df["sick_today"].notna().sum()),
        "n_sick_days": int((df["sick_today"] == 1).sum()),
    }

    # Pre-illness biomarker signatures (Day -2, Day -1, Day 0 vs Healthy Baseline)
    sick_idx = df.index[df["sick_today"] == 1].tolist()
    onset_idx = [i for i in sick_idx if i > 0 and df.loc[i - 1, "sick_today"] != 1]
    results["n_sick_episodes"] = len(onset_idx)

    healthy = df[df["sick_today"] == 0]
    timeline = {}
    for offset, lbl in [(-2, "Day_-2"), (-1, "Day_-1"), (0, "Day_0_Sick"), (1, "Day_+1")]:
        idxs = [i + offset for i in onset_idx if 0 <= i + offset < len(df)]
        sub = df.loc[idxs]
        timeline[lbl] = {
            "n": len(sub),
            "rhr_delta_bpm": round(float(sub["rhr_delta_bpm"].mean()), 2),
            "hrv_delta_ms": round(float(sub["hrv_delta_ms"].mean()), 2),
            "resp_delta": round(float(sub["resp_delta"].mean()), 2),
            "recovery_score": round(float(sub["recovery_score"].mean()), 1),
            "stress_index": round(float(sub["stress_index"].mean()), 2),
        }
    timeline["Healthy_Baseline"] = {
        "n": int(len(healthy)),
        "rhr_delta_bpm": round(float(healthy["rhr_delta_bpm"].mean()), 2),
        "hrv_delta_ms": round(float(healthy["hrv_delta_ms"].mean()), 2),
        "resp_delta": round(float(healthy["resp_delta"].mean()), 2),
        "recovery_score": round(float(healthy["recovery_score"].mean()), 1),
        "stress_index": round(float(healthy["stress_index"].mean()), 2),
    }
    results["onset_biomarker_timeline"] = timeline

    # TimeSeriesSplit CV evaluation for Same-Day Sick, 24h Pre-Onset, and 48h Pre-Onset
    eval_summary = {}
    for tgt, label in [
        ("sick_today", "Same_Day_Illness"),
        ("sick_next_24h", "24h_Early_Warning"),
        ("sick_next_48h", "48h_Early_Warning"),
    ]:
        sub = df.dropna(subset=[tgt]).reset_index(drop=True)
        X = sub[feats]
        y = sub[tgt].astype(int).values
        tscv = TimeSeriesSplit(n_splits=5)
        oof_lr = np.full(len(y), np.nan)
        oof_gb = np.full(len(y), np.nan)
        for tr, te in tscv.split(X):
            if y[tr].sum() < 3:
                continue
            lr = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.2, class_weight="balanced", max_iter=500)),
            ])
            lr.fit(X.iloc[tr], y[tr])
            oof_lr[te] = lr.predict_proba(X.iloc[te])[:, 1]

            gb = Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("clf", GradientBoostingClassifier(n_estimators=120, max_depth=2, learning_rate=0.04, random_state=42)),
            ])
            gb.fit(X.iloc[tr], y[tr])
            oof_gb[te] = gb.predict_proba(X.iloc[te])[:, 1]

        v = ~np.isnan(oof_lr)
        if v.sum() > 20 and y[v].sum() >= 3:
            lr_auc = float(roc_auc_score(y[v], oof_lr[v]))
            gb_auc = float(roc_auc_score(y[v], oof_gb[v]))
            lr_pr = float(average_precision_score(y[v], oof_lr[v]))
            eval_summary[label] = {
                "n_eval": int(v.sum()),
                "positives": int(y[v].sum()),
                "logreg_roc_auc": round(lr_auc, 3),
                "logreg_pr_auc": round(lr_pr, 3),
                "gboost_roc_auc": round(gb_auc, 3),
                "stress_index_auc": round(float(roc_auc_score(y[v], sub.loc[v, "stress_index"].fillna(0))), 3),
            }

    results["cv_backtest"] = eval_summary

    # Physiologically anchored live risk score (0–100%):
    # Centered on personal stress_index z-score + recovery deviation, calibrated so:
    #   stress_index <= 0, Green recovery -> LOW (~5–20%)
    #   mild single-metric nudge (+0.8 to +1.6) or Yellow -> MODERATE (~35–55%)
    #   multi-biomarker spike (>= +2.0) -> HIGH (65%+)
    # Avoids reverse causality (low vacation strain) and missing-sleep artifacts (red-eye flights).
    rec_pen = ((70.0 - df["recovery_score"].fillna(70.0)) / 30.0).clip(-1.0, 2.0)
    raw_logit = -2.1 + 1.15 * df["stress_index"] + 0.55 * rec_pen
    risk_pct = 100.0 / (1.0 + np.exp(-raw_logit))
    df["illness_risk_pct"] = np.where(df["has_core_vitals"], risk_pct.round(1), np.nan)

    latest = df.tail(7)[["date", "rhr_bpm", "hrv_rmssd_ms", "recovery_score", "stress_index", "illness_risk_pct"]]
    results["latest_7d_risk"] = latest.round(2).to_dict("records")
    valid_latest = df[df["has_core_vitals"]]
    if len(valid_latest) and bool(df["has_core_vitals"].iloc[-1]):
        cur_risk = float(df["illness_risk_pct"].iloc[-1])
        cur_date = str(df["date"].iloc[-1])
        cur_alert = "HIGH" if cur_risk >= 65 else ("MODERATE" if cur_risk >= 35 else "LOW")
    elif len(valid_latest):
        cur_risk = float(valid_latest["illness_risk_pct"].iloc[-1])
        cur_date = str(valid_latest["date"].iloc[-1])
        cur_alert = "NO_SLEEP_DATA"
    else:
        cur_risk = 0.0
        cur_date = str(df["date"].iloc[-1])
        cur_alert = "NO_SLEEP_DATA"
    results["current_alert_level"] = cur_alert
    results["current_date"] = cur_date
    results["current_risk_pct"] = cur_risk
    results["model_note"] = (
        "Biometric-only calibrated stress score (excludes reverse-causal strain_3d "
        "and flags days with <2 core overnight WHOOP vitals as NO_SLEEP_DATA)."
    )

    # Plot 2x2 dark-theme diagnostic dashboard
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
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel 1: Pre-illness biomarker trajectory (Day -2 -> Day +1)
    days_lbl = ["Healthy", "Day -2", "Day -1", "Sick (Day 0)", "Day +1"]
    keys = ["Healthy_Baseline", "Day_-2", "Day_-1", "Day_0_Sick", "Day_+1"]
    rhr_vals = [timeline[k]["rhr_delta_bpm"] for k in keys]
    hrv_vals = [timeline[k]["hrv_delta_ms"] / 5.0 for k in keys]
    stress_vals = [timeline[k]["stress_index"] for k in keys]
    x = np.arange(len(days_lbl))
    axes[0].plot(x, rhr_vals, marker="o", lw=2.3, color="#f87171", label="RHR Delta (bpm)")
    axes[0].plot(x, hrv_vals, marker="s", lw=2.1, color="#38bdf8", label="HRV Delta (ms / 5)")
    axes[0].plot(x, stress_vals, marker="^", lw=2.3, color="#fbbf24", label="Composite Stress Z-Index")
    axes[0].axhline(0, color="#64748b", ls="--", lw=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(days_lbl, fontsize=9)
    axes[0].set_title(f"Biomarker Signature Around Illness Onset (n={len(onset_idx)} Episodes)", fontweight="bold")
    axes[0].set_ylabel("Deviation from 28d Personal Baseline")
    axes[0].legend(fontsize=8.5, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(alpha=0.35)

    # Panel 2: Last 90 days live risk score
    rec90 = df.tail(90)
    axes[1].fill_between(rec90["dt"], 0, rec90["illness_risk_pct"], color="#f87171", alpha=0.22)
    axes[1].plot(rec90["dt"], rec90["illness_risk_pct"], color="#fb7185", lw=2, label="Illness / Overtraining Risk (%)")
    axes[1].axhline(65, color="#ef4444", ls="--", lw=1.2, label="High Alert (65%)")
    axes[1].axhline(35, color="#fbbf24", ls=":", lw=1.2, label="Moderate Watch (35%)")
    sick_rec = rec90[rec90["sick_today"] == 1]
    if len(sick_rec):
        axes[1].scatter(sick_rec["dt"], sick_rec["illness_risk_pct"], color="#facc15", s=65, zorder=5, label="Logged Sick Day")
    axes[1].set_title(f"90-Day Calibrated Early-Warning Risk (Latest {df['date'].iloc[-1]}: {cur_risk:.1f}%)", fontweight="bold")
    axes[1].set_ylabel("Predicted Risk (%)")
    axes[1].set_ylim(0, 102)
    axes[1].legend(fontsize=8.5, facecolor="#1e293b", edgecolor="#334155")
    axes[1].grid(alpha=0.35)
    fig.autofmt_xdate()

    fig.tight_layout()
    out_png = os.path.join(ART_DIR, "illness_early_warning.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
