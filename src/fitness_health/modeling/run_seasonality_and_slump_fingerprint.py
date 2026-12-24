#!/usr/bin/env python3
"""8-Year Seasonality, Heat Penalty, Year-over-Year Evolution & Slump Fingerprint.

Quantifies:
  1. Monthly biological rhythm (Jan–Dec) across RHR, HRV, Sleep, Running Pace, EF & VO2 Max
  2. Exact Summer Heat Penalty (Jun–Aug) vs. Fall Peak (Sep–Nov) & Winter (Dec–Feb)
  3. Year-over-Year physiological evolution (2020–2026)
  4. Early warning biometric & biomechanical signature 7–14 days BEFORE major RHR/fitness slumps.
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("modeling", "run_seasonality_and_slump_fingerprint")
os.makedirs(ART_DIR, exist_ok=True)


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        whoop = pd.read_sql_query(
            "SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, sleep_duration_min, day_strain FROM daily_whoop ORDER BY date",
            conn,
        )
        acts = pd.read_sql_query(
            """
            SELECT date, activity_type, distance_km, duration_min, avg_hr, raw_json
            FROM activities
            WHERE source='garmin' AND activity_type IN ('running', 'treadmill_running')
              AND distance_km >= 2.0 AND duration_min >= 12.0 AND avg_hr >= 110
            ORDER BY date
            """,
            conn,
        )

    print("=== 8-YEAR SEASONALITY, HEAT PENALTY & SLUMP FINGERPRINT ===")
    if whoop.empty and acts.empty:
        print("Insufficient longitudinal data.")
        return

    if not whoop.empty:
        whoop["dt"] = pd.to_datetime(whoop["date"])
        whoop["month"] = whoop["dt"].dt.month
        whoop["year"] = whoop["dt"].dt.year
        whoop["sleep_h"] = whoop["sleep_duration_min"] / 60.0

    if not acts.empty:
        acts["dt"] = pd.to_datetime(acts["date"])
        acts["month"] = acts["dt"].dt.month
        acts["year"] = acts["dt"].dt.year
        acts["dist_mi"] = acts["distance_km"] * 0.621371
        acts["pace_min"] = acts["duration_min"] / acts["dist_mi"]
        acts["ef"] = ((acts["distance_km"] * 1000.0) / acts["duration_min"]) / acts["avg_hr"]
        acts["is_outdoor"] = (acts["activity_type"] == "running").astype(int)

        def _get_gct(rj: str | None) -> float:
            if not rj:
                return np.nan
            try:
                v = json.loads(rj).get("avgGroundContactTime")
                return float(v) if v is not None else np.nan
            except Exception:
                return np.nan

        acts["gct_ms"] = acts["raw_json"].apply(_get_gct)

    # 1. Seasonal Comparison (Winter Dec-Feb, Spring Mar-May, Summer Jun-Aug, Fall Sep-Nov)
    def _season(m: int) -> str:
        if m in (12, 1, 2):
            return "Winter"
        if m in (3, 4, 5):
            return "Spring"
        if m in (6, 7, 8):
            return "Summer"
        return "Fall"

    season_order = ["Winter", "Spring", "Summer", "Fall"]
    if not whoop.empty:
        whoop["season"] = whoop["month"].apply(_season)
        print("\n--- WHOOP Physiology by Season ---")
        for s in season_order:
            g = whoop[whoop["season"] == s]
            if len(g):
                print(
                    f"  {s:7s} (n={len(g):3d}d): Rec={g['recovery_score'].mean():5.1f}%, "
                    f"RHR={g['rhr_bpm'].mean():4.1f}, HRV={g['hrv_rmssd_ms'].mean():5.1f}ms, "
                    f"Sleep={g['sleep_h'].mean():4.2f}h, Strain={g['day_strain'].mean():4.1f}"
                )

    out_runs = acts[acts["is_outdoor"] == 1].copy() if not acts.empty else pd.DataFrame()
    if len(out_runs) >= 20:
        out_runs["season"] = out_runs["month"].apply(_season)
        print("\n--- Outdoor Running Performance by Season ---")
        for s in season_order:
            g = out_runs[out_runs["season"] == s]
            if len(g) >= 5:
                print(
                    f"  {s:7s} (n={len(g):3d} runs): Pace={g['pace_min'].mean():.2f}/mi, "
                    f"AvgHR={g['avg_hr'].mean():5.1f} bpm, EF={g['ef'].mean():.3f}"
                )
        sum_r = out_runs[out_runs["season"] == "Summer"]
        fal_r = out_runs[out_runs["season"] == "Fall"]
        win_r = out_runs[out_runs["season"] == "Winter"]
        if len(sum_r) >= 10 and len(fal_r) >= 10:
            d_ef = sum_r["ef"].mean() - fal_r["ef"].mean()
            d_sec = (sum_r["pace_min"].mean() - fal_r["pace_min"].mean()) * 60.0
            _, p_ef = stats.ttest_ind(sum_r["ef"], fal_r["ef"], equal_var=False)
            print(
                f"  Summer Heat Penalty vs. Fall: EF {d_ef:+.4f} (p={p_ef:.4f}) | "
                f"Pace {d_sec:+.1f} sec/mi | AvgHR {sum_r['avg_hr'].mean()-fal_r['avg_hr'].mean():+.1f} bpm"
            )
        if len(sum_r) >= 10 and len(win_r) >= 10:
            _, p_w = stats.ttest_ind(sum_r["ef"], win_r["ef"], equal_var=False)
            print(
                f"  Summer Heat Penalty vs. Winter: EF {sum_r['ef'].mean()-win_r['ef'].mean():+.4f} (p={p_w:.4f}) | "
                f"Pace {(sum_r['pace_min'].mean()-win_r['pace_min'].mean())*60:+.1f} sec/mi"
            )

    # 2. Peak Month Discovery
    m_whoop = whoop.groupby("month")[["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_h"]].mean() if not whoop.empty else pd.DataFrame()
    m_runs = out_runs.groupby("month")[["ef", "pace_min", "avg_hr"]].mean() if not out_runs.empty else pd.DataFrame()
    if not m_runs.empty:
        mnames = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
        best_m = int(m_runs["ef"].idxmax())
        worst_m = int(m_runs["ef"].idxmin())
        print(
            f"\nPeak Outdoor Efficiency Month: {mnames[best_m]} (EF={m_runs.loc[best_m, 'ef']:.3f}, Pace={m_runs.loc[best_m, 'pace_min']:.2f}/mi) | "
            f"Toughest Month: {mnames[worst_m]} (EF={m_runs.loc[worst_m, 'ef']:.3f}, Pace={m_runs.loc[worst_m, 'pace_min']:.2f}/mi)"
        )

    # 3. Slump / Overreaching Early Warning Signature (7-day rolling RHR jump >= +2.0 bpm above 28d baseline)
    slump_pre = pd.DataFrame()
    if len(whoop) >= 90:
        w = whoop.sort_values("dt").set_index("dt").copy()
        w["rhr_7d"] = w["rhr_bpm"].rolling(7).mean()
        w["rhr_28d"] = w["rhr_bpm"].rolling(28).mean()
        w["rhr_surge"] = w["rhr_7d"] - w["rhr_28d"]
        w["strain_7d"] = w["day_strain"].rolling(7).mean()
        w["sleep_7d"] = w["sleep_h"].rolling(7).mean()

        # Find distinct slump onsets (separated by >= 21 days)
        slump_dates = []
        for dt_i, val in w["rhr_surge"].dropna().items():
            if val >= 1.8:
                if not slump_dates or (dt_i - slump_dates[-1]).days >= 21:
                    slump_dates.append(dt_i)
        if slump_dates:
            pre_rows = []
            for sd in slump_dates:
                for off in range(-14, 15):
                    td = sd + pd.Timedelta(days=off)
                    if td in w.index:
                        r = w.loc[td]
                        pre_rows.append(
                            {
                                "day": off,
                                "rec": r["recovery_score"],
                                "rhr": r["rhr_bpm"],
                                "hrv": r["hrv_rmssd_ms"],
                                "strain": r["day_strain"],
                                "sleep": r["sleep_h"],
                            }
                        )
            slump_pre = pd.DataFrame(pre_rows).groupby("day").mean()
            print(
                f"\n--- Fatigue / RHR-Surge Slump Fingerprint (n={len(slump_dates)} distinct slumps, RHR 7d >= +1.8 bpm above 28d) ---\n"
                f"  Days -14..-7 (Normal): Rec={slump_pre.loc[-14:-7, 'rec'].mean():.1f}%, Strain={slump_pre.loc[-14:-7, 'strain'].mean():.1f}, Sleep={slump_pre.loc[-14:-7, 'sleep'].mean():.2f}h\n"
                f"  Days -6..-1  (Lead-In): Rec={slump_pre.loc[-6:-1, 'rec'].mean():.1f}%, Strain={slump_pre.loc[-6:-1, 'strain'].mean():.1f}, Sleep={slump_pre.loc[-6:-1, 'sleep'].mean():.2f}h\n"
                f"  Days  0..+3  (Trough):  Rec={slump_pre.loc[0:3, 'rec'].mean():.1f}%, RHR={slump_pre.loc[0:3, 'rhr'].mean():.1f}, HRV={slump_pre.loc[0:3, 'hrv'].mean():.1f}ms\n"
                f"  Days +7..+14 (Comeback): Rec={slump_pre.loc[7:14, 'rec'].mean():.1f}%, RHR={slump_pre.loc[7:14, 'rhr'].mean():.1f}, HRV={slump_pre.loc[7:14, 'hrv'].mean():.1f}ms"
            )

    # Plot 2x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("8-Year Seasonality, Heat Penalty & Fatigue-Slump Fingerprint", fontsize=14, fontweight="bold")
    mlbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]

    # 1. Monthly Outdoor EF & Avg HR (Heat Penalty)
    ax = axes[0, 0]
    if not m_runs.empty:
        ax.plot(m_runs.index, m_runs["ef"], marker="o", lw=2.5, color="#10b981", label="Outdoor EF")
        ax.set_ylabel("Running Efficiency (EF)", color="#10b981")
        ax.axvspan(6, 8, color="#ef4444", alpha=0.10, label="Summer Heat")
        ax2 = ax.twinx()
        ax2.plot(m_runs.index, m_runs["avg_hr"], marker="s", lw=2.0, color="#ef4444", label="Avg Run HR (bpm)")
        ax2.set_ylabel("Avg Run HR (bpm)", color="#ef4444")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(mlbls)
        ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Monthly Running Efficiency & Summer Heat Penalty")

    # 2. Monthly WHOOP HRV & Sleep
    ax = axes[0, 1]
    if not m_whoop.empty:
        ax.plot(m_whoop.index, m_whoop["hrv_rmssd_ms"], marker="o", lw=2.4, color="#6366f1", label="HRV (ms)")
        ax.set_ylabel("HRV (ms)", color="#6366f1")
        ax2 = ax.twinx()
        ax2.plot(m_whoop.index, m_whoop["sleep_h"], marker="s", lw=2.0, color="#38bdf8", label="Sleep (hrs)")
        ax2.set_ylabel("Sleep Duration (hrs)", color="#38bdf8")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(mlbls)
    ax.set_title("Annual Biological Rhythm: HRV & Sleep by Month")

    # 3. Year-over-Year Evolution (Outdoor EF & WHOOP RHR)
    ax = axes[1, 0]
    if not out_runs.empty:
        yr_r = out_runs.groupby("year")[["ef"]].mean()
        ax.plot(yr_r.index, yr_r["ef"], marker="o", lw=2.5, color="#10b981", label="Outdoor Running EF")
        ax.set_ylabel("Outdoor Running EF", color="#10b981")
        if not whoop.empty:
            yr_w = whoop.groupby("year")[["rhr_bpm"]].mean()
            ax2 = ax.twinx()
            ax2.plot(yr_w.index, yr_w["rhr_bpm"], marker="D", lw=2.2, color="#f59e0b", label="WHOOP RHR (bpm)")
            ax2.set_ylabel("WHOOP RHR (bpm)", color="#f59e0b")
    ax.set_title("Multi-Year Evolution: Running Efficiency & Resting HR")

    # 4. Fatigue Slump Lead-In & Comeback Curve (-14d to +14d)
    ax = axes[1, 1]
    if not slump_pre.empty:
        ax.plot(slump_pre.index, slump_pre["rec"], marker="o", lw=2.3, color="#ef4444", label="WHOOP Recovery (%)")
        ax.axvline(0, color="#0f172a", ls="--", lw=1.2, label="Slump Onset (Day 0)")
        ax.set_ylabel("Recovery (%)", color="#ef4444")
        ax2 = ax.twinx()
        ax2.plot(slump_pre.index, slump_pre["rhr"], marker="s", lw=2.0, color="#6366f1", label="RHR (bpm)")
        ax2.set_ylabel("RHR (bpm)", color="#6366f1")
        ax.set_xlabel("Days Relative to Slump Onset")
        ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Fatigue Slump Lead-In & 14-Day Comeback Curve")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "seasonality_and_slump_fingerprint.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
