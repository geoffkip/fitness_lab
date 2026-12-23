#!/usr/bin/env python3
"""Personal Optimal Meal Playbook & Recommender.

Scores real logged meals from Macroscope & Google Health across 3 dimensions:
  1. Glycemic Cleanliness (low CGM postprandial spike when CGM-paired, or low sugar/carb-to-fiber ratio)
  2. Nutrient Density (high protein & fiber per calorie)
  3. Autonomic / Recovery Safety (low sodium & favorable next-morning WHOOP RHR/recovery)
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "run_optimal_meal_playbook")
os.makedirs(ART_DIR, exist_ok=True)


def _infer_slot(meal_name: str, logged_at: str) -> str:
    low = (meal_name or "").lower()
    for tag in ("breakfast", "lunch", "dinner", "snack"):
        if f"[{tag}]" in low:
            return tag
    try:
        hr = int(str(logged_at)[11:13])
        if hr < 11:
            return "breakfast"
        if hr < 15:
            return "lunch"
        if hr < 21:
            return "dinner"
        return "snack"
    except Exception:
        return "other"


def main() -> None:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        meals = pd.read_sql_query(
            """
            SELECT id, source, date, logged_at, meal_name, calories, protein_g,
                   carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
            FROM nutrition_logs
            WHERE calories BETWEEN 120 AND 1800
            ORDER BY logged_at
            """,
            conn,
        )
        whoop = pd.read_sql_query(
            "SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms FROM daily_whoop ORDER BY date",
            conn,
        )
        cgm_rows = pd.read_sql_query(
            "SELECT date, value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND value_num BETWEEN 40 AND 400",
            conn,
        )
    finally:
        conn.close()

    # Next-morning WHOOP outcome attached to each meal's date
    whoop["next_recovery"] = whoop["recovery_score"].shift(-1)
    whoop["next_rhr_delta"] = whoop["rhr_bpm"].shift(-1) - whoop["rhr_bpm"].rolling(14, min_periods=5).median()
    meals = meals.merge(whoop[["date", "next_recovery", "next_rhr_delta"]], on="date", how="left")
    meals["slot"] = [
        _infer_slot(mn, la) for mn, la in zip(meals["meal_name"], meals["logged_at"])
    ]

    # Match CGM 2-hour postprandial spike when CGM timestamps exist
    cgm_ts = []
    for val, rj in zip(cgm_rows["mgdl"], cgm_rows["raw_json"]):
        try:
            d = json.loads(rj)
            phys = (d.get("bloodGlucose", {}).get("sampleTime") or {}).get("physicalTime")
            if phys:
                cgm_ts.append((phys, float(val)))
        except Exception:
            pass
    cgm_df = pd.DataFrame(cgm_ts, columns=["ts_utc", "mgdl"])
    if len(cgm_df):
        cgm_df["ts"] = pd.to_datetime(cgm_df["ts_utc"], format="ISO8601", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
        cgm_df = cgm_df.sort_values("ts").reset_index(drop=True)

    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    deltas = []
    for t in meals["ts"]:
        if pd.isna(t) or len(cgm_df) == 0:
            deltas.append(np.nan)
            continue
        pre = cgm_df[(cgm_df["ts"] >= t - pd.Timedelta(minutes=25)) & (cgm_df["ts"] <= t + pd.Timedelta(minutes=5))]
        post = cgm_df[(cgm_df["ts"] >= t + pd.Timedelta(minutes=15)) & (cgm_df["ts"] <= t + pd.Timedelta(minutes=135))]
        if len(pre) >= 1 and len(post) >= 3:
            deltas.append(float(post["mgdl"].max() - pre["mgdl"].mean()))
        else:
            deltas.append(np.nan)
    meals["cgm_spike_mgdl"] = deltas

    # Prefer descriptive Macroscope meals (more complete nutrition + rich meal names)
    mac = meals[meals["source"] == "macroscope"].copy()
    if len(mac) < 30:
        mac = meals.copy()

    mac["protein_pct_kcal"] = (mac["protein_g"].fillna(0) * 4.0 / mac["calories"]).clip(0, 0.8) * 100.0
    mac["fiber_per_1000"] = (mac["fiber_g"].fillna(0) / mac["calories"] * 1000.0).clip(0, 60)
    mac["sodium_per_1000"] = (mac["sodium_mg"].fillna(0) / mac["calories"] * 1000.0).clip(0, 6000)
    mac["sugar_per_1000"] = (mac["sugar_g"].fillna(0) / mac["calories"] * 1000.0).clip(0, 200)

    # Composite Optimal Meal Score (0-100): high protein & fiber, low sodium & sugar, bonus for flat CGM & green next-day
    def _norm(s: pd.Series, invert: bool = False) -> pd.Series:
        lo, hi = s.quantile(0.05), s.quantile(0.95)
        z = ((s - lo) / max(1e-6, hi - lo)).clip(0, 1)
        return (1.0 - z) if invert else z

    glyc_score = mac["cgm_spike_mgdl"].apply(lambda v: np.clip(1.0 - max(0.0, v) / 60.0, 0, 1) if pd.notna(v) else np.nan)
    glyc_proxy = _norm(mac["sugar_per_1000"], invert=True) * 0.6 + _norm(mac["fiber_per_1000"]) * 0.4
    mac["glycemic_score"] = glyc_score.combine_first(glyc_proxy)
    mac["protein_score"] = _norm(mac["protein_pct_kcal"])
    mac["sodium_safety"] = _norm(mac["sodium_per_1000"], invert=True)
    mac["recovery_bonus"] = ((mac["next_recovery"].fillna(71.0) - 40.0) / 55.0).clip(0, 1)

    mac["meal_score"] = (
        100.0 * (
            0.35 * mac["protein_score"]
            + 0.30 * mac["glycemic_score"]
            + 0.20 * mac["sodium_safety"]
            + 0.15 * mac["recovery_bonus"]
        )
    ).round(1)

    mac["clean_name"] = mac["meal_name"].str.replace(r"^\[[^\]]+\]\s*", "", regex=True).str.slice(0, 72)
    top_overall = mac.sort_values("meal_score", ascending=False).head(12)
    bottom_overall = mac.sort_values("meal_score", ascending=True).head(6)

    by_slot = {}
    for slot in ("breakfast", "lunch", "dinner", "snack"):
        sub = mac[mac["slot"] == slot].sort_values("meal_score", ascending=False).head(3)
        by_slot[slot] = [
            {
                "date": r["date"],
                "meal": r["clean_name"],
                "score": float(r["meal_score"]),
                "kcal": round(float(r["calories"]), 0),
                "protein_g": round(float(r["protein_g"] or 0), 1),
                "fiber_g": round(float(r["fiber_g"] or 0), 1),
                "sodium_mg": round(float(r["sodium_mg"] or 0), 0),
                "cgm_spike": round(float(r["cgm_spike_mgdl"]), 1) if pd.notna(r["cgm_spike_mgdl"]) else None,
            }
            for _, r in sub.iterrows()
        ]

    # Plot 2-panel Personal Optimal Meal Playbook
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
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))

    sc = axes[0].scatter(
        mac["sodium_mg"].clip(upper=2500),
        mac["protein_pct_kcal"],
        c=mac["meal_score"],
        cmap="viridis",
        s=np.clip(mac["calories"] / 12.0, 20, 140),
        alpha=0.82,
        edgecolors="#0f172a",
        linewidths=0.5,
    )
    axes[0].axvline(800, color="#34d399", ls="--", lw=1.2, alpha=0.7, label="Low-Sodium Target (<800 mg)")
    axes[0].axhline(25, color="#38bdf8", ls="--", lw=1.2, alpha=0.7, label="High-Protein Target (>25% kcal)")
    axes[0].set_xlabel("Meal Sodium (mg, clipped at 2,500)")
    axes[0].set_ylabel("Protein Share (% of Meal Calories)")
    axes[0].set_title(f"Personal Meal Quality Map (n={len(mac)} Macroscope Meals)", fontweight="bold")
    axes[0].legend(fontsize=8, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(alpha=0.3)
    cb = fig.colorbar(sc, ax=axes[0])
    cb.set_label("Composite Optimal Meal Score (0–100)")

    top8 = top_overall.head(8).iloc[::-1]
    axes[1].barh(range(len(top8)), top8["meal_score"], color="#10b981", alpha=0.9)
    axes[1].set_yticks(range(len(top8)))
    axes[1].set_yticklabels([f"[{s[:1].upper()}] {n[:36]}" for s, n in zip(top8["slot"], top8["clean_name"])], fontsize=8.2)
    axes[1].set_xlim(0, 105)
    axes[1].set_xlabel("Optimal Meal Score (0–100)")
    axes[1].set_title("Top 8 Highest-Scoring Personal Meals", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    out_png = os.path.join(ART_DIR, "optimal_meal_playbook.png")
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    summary = {
        "n_meals_scored": int(len(mac)),
        "n_cgm_paired": int(mac["cgm_spike_mgdl"].notna().sum()),
        "mean_meal_score": round(float(mac["meal_score"].mean()), 1),
        "p90_meal_score": round(float(mac["meal_score"].quantile(0.90)), 1),
        "top_by_slot": by_slot,
        "lowest_scoring_examples": [
            {
                "date": r["date"],
                "meal": r["clean_name"][:55],
                "score": float(r["meal_score"]),
                "sodium_mg": round(float(r["sodium_mg"] or 0), 0),
                "protein_g": round(float(r["protein_g"] or 0), 1),
            }
            for _, r in bottom_overall.head(4).iterrows()
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
