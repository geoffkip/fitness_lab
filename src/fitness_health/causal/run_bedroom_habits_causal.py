#!/usr/bin/env python3
"""Bedroom & Micro-Habits Causal Audit (Cat, Shared Bed, Sleep Noise, Sunlight, Shower, Stretching, Social Media).

Uses HC3-robust Year-Fixed-Effects OLS controlling for alcohol, late meals, vacation,
and prior-day strain to isolate the true causal impact of everyday bedroom and lifestyle
micro-habits on WHOOP Recovery, RHR, HRV, Total Sleep, Deep, REM, and Sleep Efficiency.
"""

from __future__ import annotations

import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("causal", "run_bedroom_habits_causal")
os.makedirs(ART_DIR, exist_ok=True)

TARGET_HABITS = {
    "Had a cat in the room while sleeping?": "cat_in_room",
    "Shared your bed?": "shared_bed",
    "Listened to noise while asleep?": "sleep_noise",
    "Saw direct sunlight upon waking up?": "morning_sunlight",
    "Took a hot shower before bed?": "hot_shower",
    "Spent time stretching?": "stretching",
    "Spend time outdoors?": "outdoors",
    "Used social media?": "social_media",
}

HABIT_LABELS = {
    "cat_in_room": "Cat in Bedroom",
    "shared_bed": "Shared Bed",
    "sleep_noise": "Sleep Noise / Audio",
    "morning_sunlight": "Morning Sunlight",
    "hot_shower": "Hot Shower Pre-Bed",
    "stretching": "Stretching",
    "outdoors": "Time Outdoors",
    "social_media": "Social Media",
}

CONFOUNDERS = {
    "Have any alcoholic drinks?": "alcohol",
    "Ate food close to bedtime?": "late_meal",
    "Took a vacation day?": "vacation",
}


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        whoop = pd.read_sql_query(
            """
            SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms,
                   sleep_duration_min, deep_min, rem_min, sleep_efficiency_pct, day_strain
            FROM daily_whoop ORDER BY date
            """,
            conn,
        )
        j_all = pd.read_sql_query("SELECT date, question, answered_yes FROM whoop_journal", conn)

    print("=== BEDROOM & MICRO-HABITS CAUSAL AUDIT ===")
    if whoop.empty or j_all.empty:
        print("Insufficient WHOOP / journal data.")
        return

    qmap = {**TARGET_HABITS, **CONFOUNDERS}
    j_sub = j_all[j_all["question"].isin(qmap)].copy()
    if j_sub.empty:
        print("None of the target bedroom/micro-habit journal questions present.")
        return

    j_sub["col"] = j_sub["question"].map(qmap)
    jp = j_sub.pivot_table(index="date", columns="col", values="answered_yes", aggfunc="max").reset_index()
    df = whoop.merge(jp, on="date", how="inner")
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df["sleep_min"] = df["sleep_duration_min"]
    df["restorative_min"] = df["deep_min"].fillna(0.0) + df["rem_min"].fillna(0.0)
    df["strain_prev"] = df["day_strain"].shift(1)

    for col in ("alcohol", "late_meal", "vacation"):
        if col not in df.columns:
            df[col] = 0.0

    results = []
    for col, lbl in HABIT_LABELS.items():
        if col not in df.columns:
            continue
        sub = df.dropna(subset=[col, "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_min"]).copy()
        n_yes = int((sub[col] == 1).sum())
        n_no = int((sub[col] == 0).sum())
        if n_yes < 15 or n_no < 15:
            continue
        yr_dums = pd.get_dummies(sub["year"], prefix="yr", drop_first=True, dtype=float)
        X = pd.concat([sub[[col, "alcohol", "late_meal", "vacation", "strain_prev"]].fillna(0.0), yr_dums], axis=1)
        X = sm.add_constant(X)

        row_res = {"habit": lbl, "col": col, "n": len(sub), "n_yes": n_yes}
        for out_col, key in [
            ("recovery_score", "rec"),
            ("rhr_bpm", "rhr"),
            ("hrv_rmssd_ms", "hrv"),
            ("sleep_min", "slp"),
            ("deep_min", "deep"),
            ("rem_min", "rem"),
            ("sleep_efficiency_pct", "eff"),
        ]:
            y = sub[out_col].dropna()
            if len(y) < 30:
                row_res[f"{key}_b"] = np.nan
                row_res[f"{key}_se"] = np.nan
                row_res[f"{key}_p"] = np.nan
                continue
            fit = sm.OLS(y, X.loc[y.index]).fit(cov_type="HC3")
            row_res[f"{key}_b"] = float(fit.params[col])
            row_res[f"{key}_se"] = float(fit.bse[col])
            row_res[f"{key}_p"] = float(fit.pvalues[col])
        results.append(row_res)

    rdf = pd.DataFrame(results).sort_values("rec_b", ascending=False) if results else pd.DataFrame()
    if rdf.empty:
        print("No habits met minimum sample threshold.")
        return

    print(f"Evaluated {len(rdf)} bedroom/micro-habits with Year-FE + Alcohol/LateMeal/Vacation/Strain controls:\n")
    for _, r in rdf.iterrows():
        sig = "***" if r["rec_p"] < 0.001 else ("**" if r["rec_p"] < 0.01 else ("*" if r["rec_p"] < 0.05 else ""))
        print(
            f"  {r['habit']:20s} (n={int(r['n']):4d}, yes={int(r['n_yes']):3d}): "
            f"Rec {r['rec_b']:+5.2f}% (p={r['rec_p']:.4f}){sig:3s} | "
            f"RHR {r['rhr_b']:+5.2f} | HRV {r['hrv_b']:+5.2f}ms | "
            f"Sleep {r['slp_b']:+5.1f}m (Deep {r['deep_b']:+4.1f}m, REM {r['rem_b']:+4.1f}m, Eff {r['eff_b']:+4.2f}%)"
        )

    # Plot 1x2 forest & heatmap
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Bedroom & Micro-Habits Causal Audit (Year-FE + Confounder Controlled)", fontsize=14, fontweight="bold")

    # 1. Forest plot Recovery (%)
    ax = axes[0]
    ys = np.arange(len(rdf))
    cols = ["#10b981" if b > 0 else "#ef4444" for b in rdf["rec_b"]]
    ax.barh(ys, rdf["rec_b"], xerr=1.96 * rdf["rec_se"], color=cols, alpha=0.85, capsize=4)
    ax.axvline(0, color="#0f172a", lw=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(rdf["habit"])
    ax.invert_yaxis()
    for i, (_, r) in enumerate(rdf.iterrows()):
        sig = "**" if r["rec_p"] < 0.01 else ("*" if r["rec_p"] < 0.05 else "")
        ax.text(r["rec_b"] + (0.25 if r["rec_b"] >= 0 else -0.25), i, f"{r['rec_b']:+.1f}% {sig}", va="center", ha="left" if r["rec_b"] >= 0 else "right", fontsize=9, fontweight="bold")
    ax.set_title("Controlled Effect on WHOOP Recovery (%) (±95% CI)")
    ax.set_xlabel("β (% Recovery Points)")

    # 2. Deep & REM sleep effects
    ax = axes[1]
    ax.barh(ys - 0.18, rdf["deep_b"], height=0.34, color="#6366f1", label="Δ Deep Sleep (min)")
    ax.barh(ys + 0.18, rdf["rem_b"], height=0.34, color="#38bdf8", label="Δ REM Sleep (min)")
    ax.axvline(0, color="#0f172a", lw=1.2)
    ax.set_yticks(ys)
    ax.set_yticklabels(rdf["habit"])
    ax.invert_yaxis()
    ax.set_title("Controlled Effect on Deep & REM Sleep (min)")
    ax.set_xlabel("Δ Minutes per Night")
    ax.legend()

    plt.tight_layout()
    out = os.path.join(ART_DIR, "bedroom_habits_causal.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
