#!/usr/bin/env python3
"""Alcohol & Caffeine Damage-Control Playbook.

Estimates controlled Year-FE effects of Alcohol (234 days) and Caffeine (811 days),
then tests concrete interaction / mitigation strategies on alcohol nights:
  - Sufficient hydration vs. under-hydrated
  - Skipping late meals vs. eating near bed
  - Vacation vs. normal workday
  - Skipping next-day running vs. running after drinking
And compares Caffeine's workout performance upside against sleep/RHR trade-offs.
"""

from __future__ import annotations

import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("causal", "run_alcohol_caffeine_playbook")
os.makedirs(ART_DIR, exist_ok=True)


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
        runs = pd.read_sql_query(
            """
            SELECT date, distance_km, duration_min, avg_hr
            FROM activities
            WHERE source='garmin' AND activity_type IN ('running', 'treadmill_running')
              AND distance_km >= 2.0 AND duration_min >= 12.0 AND avg_hr >= 110
            """,
            conn,
        )

    print("=== ALCOHOL & CAFFEINE DAMAGE-CONTROL PLAYBOOK ===")
    if whoop.empty or j_all.empty:
        print("Insufficient WHOOP / journal data.")
        return

    qmap = {
        "Have any alcoholic drinks?": "alcohol",
        "Consumed caffeine?": "caffeine",
        "Hydrated sufficiently?": "hydrated",
        "Ate food close to bedtime?": "late_meal",
        "Took a vacation day?": "vacation",
        "Saw direct sunlight upon waking up?": "sunlight",
        "Viewed a screen device in bed?": "screen_bed",
    }
    js = j_all[j_all["question"].isin(qmap)].copy()
    if js.empty:
        print("Alcohol/caffeine journal questions not found.")
        return
    js["col"] = js["question"].map(qmap)
    jp = js.pivot_table(index="date", columns="col", values="answered_yes", aggfunc="max").reset_index()

    df = whoop.merge(jp, on="date", how="inner")
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df["sleep_h"] = df["sleep_duration_min"] / 60.0
    df["strain_prev"] = df["day_strain"].shift(1)
    for col in ("alcohol", "caffeine", "hydrated", "late_meal", "vacation", "sunlight", "screen_bed"):
        if col not in df.columns:
            df[col] = np.nan

    # Add same-day running EF
    if not runs.empty:
        runs["ef"] = ((runs["distance_km"] * 1000.0) / runs["duration_min"]) / runs["avg_hr"]
        runs["pace_min"] = runs["duration_min"] / (runs["distance_km"] * 0.621371)
        r_day = runs.groupby("date")[["ef", "pace_min", "avg_hr"]].mean().reset_index()
        df = df.merge(r_day, on="date", how="left")
    else:
        df["ef"] = np.nan
        df["pace_min"] = np.nan

    # 1. Main controlled Year-FE effects of Alcohol and Caffeine
    reg = df.dropna(subset=["alcohol", "caffeine", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_h"]).copy()
    if len(reg) >= 40:
        yr_d = pd.get_dummies(reg["year"], prefix="yr", drop_first=True, dtype=float)
        X = pd.concat([reg[["alcohol", "caffeine", "hydrated", "late_meal", "vacation", "strain_prev"]].fillna(0.0), yr_d], axis=1)
        X = sm.add_constant(X)
        print(f"Main Controlled Year-FE Effects (n={len(reg)} days | Alcohol={int(reg['alcohol'].sum())}, Caffeine={int(reg['caffeine'].sum())}):")
        for var, lbl in [("alcohol", "Alcohol"), ("caffeine", "Caffeine")]:
            parts = []
            for out_c, olbl in [
                ("recovery_score", "Rec"),
                ("rhr_bpm", "RHR"),
                ("hrv_rmssd_ms", "HRV"),
                ("sleep_h", "Sleep"),
                ("sleep_efficiency_pct", "Eff"),
                ("day_strain", "Strain"),
            ]:
                y = reg[out_c].dropna()
                fit = sm.OLS(y, X.loc[y.index]).fit(cov_type="HC3")
                parts.append(f"{olbl} {fit.params[var]:+.2f} (p={fit.pvalues[var]:.3f})")
            print(f"  {lbl:9s}: " + " | ".join(parts))

    # 2. Alcohol Damage-Control Mitigators (among alcohol == 1 days vs alcohol == 0)
    alc1 = df[df["alcohol"] == 1].dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms"])
    alc0 = df[df["alcohol"] == 0].dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms"])
    mit_rows = []
    if len(alc1) >= 20:
        print(f"\n--- Alcohol Damage-Control Mitigators (within n={len(alc1)} alcohol nights) ---")
        checks = [
            ("hydrated", 1, "Hydrated = YES", "Hydrated = NO"),
            ("late_meal", 0, "No Late Meal", "Ate Late"),
            ("vacation", 1, "On Vacation", "Workday"),
            ("screen_bed", 0, "No Screen in Bed", "Screen in Bed"),
            ("sunlight", 1, "Morning Sunlight", "No Sunlight"),
        ]
        for col, good_val, good_lbl, bad_lbl in checks:
            sub_a = alc1.dropna(subset=[col])
            g1 = sub_a[sub_a[col] == good_val]
            g0 = sub_a[sub_a[col] != good_val]
            if len(g1) >= 8 and len(g0) >= 8:
                d_rec = g1["recovery_score"].mean() - g0["recovery_score"].mean()
                d_rhr = g1["rhr_bpm"].mean() - g0["rhr_bpm"].mean()
                d_hrv = g1["hrv_rmssd_ms"].mean() - g0["hrv_rmssd_ms"].mean()
                _, p_rec = stats.ttest_ind(g1["recovery_score"], g0["recovery_score"], equal_var=False)
                mit_rows.append(
                    {
                        "pair": f"{good_lbl}\nvs {bad_lbl}",
                        "good_rec": g1["recovery_score"].mean(),
                        "bad_rec": g0["recovery_score"].mean(),
                        "d_rec": d_rec,
                        "d_rhr": d_rhr,
                        "d_hrv": d_hrv,
                        "p_rec": p_rec,
                    }
                )
                print(
                    f"  {good_lbl:18s} (n={len(g1):3d}) vs {bad_lbl:15s} (n={len(g0):3d}): "
                    f"Rec {g1['recovery_score'].mean():5.1f}% vs {g0['recovery_score'].mean():5.1f}% (Δ{d_rec:+5.1f}%, p={p_rec:.3f}) | "
                    f"ΔRHR {d_rhr:+.2f} | ΔHRV {d_hrv:+.1f} ms"
                )

    # 3. Running performance after Alcohol vs No Alcohol, and Caffeine vs No Caffeine
    r_sub = df.dropna(subset=["ef", "alcohol", "caffeine"])
    if len(r_sub) >= 20:
        print(f"\n--- Running Performance (n={len(r_sub)} journaled run days) ---")
        for col, lbl in [("alcohol", "After Alcohol"), ("caffeine", "With Caffeine")]:
            g1 = r_sub[r_sub[col] == 1]
            g0 = r_sub[r_sub[col] == 0]
            if len(g1) >= 8 and len(g0) >= 8:
                _, p_ef = stats.ttest_ind(g1["ef"], g0["ef"], equal_var=False)
                print(
                    f"  {lbl:14s} (n={len(g1):3d} vs {len(g0):3d}): "
                    f"EF {g1['ef'].mean():.3f} vs {g0['ef'].mean():.3f} (Δ{g1['ef'].mean()-g0['ef'].mean():+.4f}, p={p_ef:.3f}) | "
                    f"Pace {g1['pace_min'].mean():.2f} vs {g0['pace_min'].mean():.2f}/mi"
                )

    # Plot 1x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Alcohol & Caffeine Damage-Control Playbook", fontsize=14, fontweight="bold")

    # 1. Alcohol Damage-Control Mitigators
    ax = axes[0]
    if mit_rows:
        mdf = pd.DataFrame(mit_rows)
        x = np.arange(len(mdf))
        ax.bar(x - 0.18, mdf["good_rec"], width=0.35, color="#10b981", label="Mitigator Active")
        ax.bar(x + 0.18, mdf["bad_rec"], width=0.35, color="#ef4444", alpha=0.82, label="Without Mitigator")
        if not alc0.empty:
            ax.axhline(alc0["recovery_score"].mean(), color="#38bdf8", ls="--", lw=1.5, label=f"Zero-Alcohol Baseline ({alc0['recovery_score'].mean():.1f}%)")
        ax.set_xticks(x)
        ax.set_xticklabels(mdf["pair"], fontsize=8.5)
        ax.set_ylim(45, 86)
        ax.set_ylabel("Next-Morning WHOOP Recovery (%)")
        ax.legend(fontsize=8.5)
    ax.set_title("How to Cut the Alcohol Penalty on Drinking Nights")

    # 2. 2x2 Matrix: Alcohol x Caffeine on Recovery & RHR
    ax = axes[1]
    if len(reg) >= 30:
        combos = [
            ("No Alc\nNo Caff", (reg["alcohol"] == 0) & (reg["caffeine"] == 0)),
            ("No Alc\n+ Caffeine", (reg["alcohol"] == 0) & (reg["caffeine"] == 1)),
            ("Alcohol\nNo Caff", (reg["alcohol"] == 1) & (reg["caffeine"] == 0)),
            ("Alcohol\n+ Caffeine", (reg["alcohol"] == 1) & (reg["caffeine"] == 1)),
        ]
        lbls, recs, rhrs = [], [], []
        for nm, m in combos:
            g = reg[m]
            if len(g) >= 5:
                lbls.append(f"{nm}\n(n={len(g)})")
                recs.append(g["recovery_score"].mean())
                rhrs.append(g["rhr_bpm"].mean())
        x = np.arange(len(lbls))
        ax.bar(x - 0.18, recs, width=0.35, color="#6366f1", label="Recovery (%)")
        ax.set_ylabel("WHOOP Recovery (%)", color="#6366f1")
        ax.set_ylim(50, 84)
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(x + 0.18, rhrs, marker="o", lw=2.5, color="#f59e0b", label="RHR (bpm)")
        ax2.set_ylabel("Resting HR (bpm)", color="#f59e0b")
        ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Alcohol × Caffeine Interaction on Recovery & RHR")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "alcohol_caffeine_playbook.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
