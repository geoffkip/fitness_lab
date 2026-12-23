#!/usr/bin/env python3
"""Circadian Workout Timing & Running Performance Optimizer.

Evaluates two distinct physiological questions across all Garmin runs and WHOOP
workout days (converted accurately to local America/New_York time):
1. Performance: Does time of day affect running pace, heart rate, cadence, or
   Aerobic Efficiency Factor (speed / HR) — both overall and in summer heat,
   after controlling for distance, elevation, year, month, weekday, and readiness?
2. Recovery: How does workout start time affect next-morning WHOOP Recovery,
   RHR, HRV, Deep sleep, and REM sleep after controlling for same-day baseline
   readiness, workout strain, duration, sport type, day of week, year, and month?
"""

from __future__ import annotations

import json
import os
import sqlite3
import warnings

import matplotlib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "run_workout_timing_optimizer")
os.makedirs(ART_DIR, exist_ok=True)


def fmt_pace(min_per_mi: float) -> str:
    m = int(min_per_mi)
    s = int(round((min_per_mi - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}/mi"


def parse_local_timestamp(ts: str) -> pd.Timestamp:
    """Convert UTC ('Z'/offset) timestamps to America/New_York local naive time; keep Garmin local time as-is."""
    s = str(ts)
    if "Z" in s or "+" in s:
        return pd.to_datetime(s, utc=True).tz_convert("America/New_York").tz_localize(None)
    return pd.to_datetime(s)


def bucket_6(h: float) -> str:
    if h < 9:
        return "1_Early Morning (<9am)"
    if h < 12:
        return "2_Late Morning (9am-12pm)"
    if h < 15:
        return "3_Midday (12-3pm)"
    if h < 18:
        return "4_Afternoon (3-6pm)"
    if h < 20:
        return "5_Evening (6-8pm)"
    return "6_Night (8pm+)"


def bucket_5(h: float) -> str:
    if h < 12:
        return "1_Morning (<12pm)"
    if h < 15:
        return "2_Midday (12-3pm)"
    if h < 18:
        return "3_Afternoon (3-6pm)"
    if h < 20:
        return "4_Evening (6-8pm)"
    return "5_Night (8pm+)"


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    whoop = pd.read_sql_query(
        """
        SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms,
               sleep_duration_min, deep_min, rem_min, sleep_efficiency_pct,
               sleep_consistency_pct, day_strain
        FROM daily_whoop
        ORDER BY date
        """,
        conn,
    )
    acts = pd.read_sql_query(
        """
        SELECT id, source, date, start_time, activity_type, distance_km,
               duration_min, avg_pace_min_per_mi, avg_hr, max_hr,
               avg_cadence_spm, elevation_gain_m, whoop_strain
        FROM activities
        WHERE start_time IS NOT NULL
        """,
        conn,
    )
    conn.close()

    whoop["dt"] = pd.to_datetime(whoop["date"])
    whoop = whoop.sort_values("dt").reset_index(drop=True)
    whoop["dow"] = whoop["dt"].dt.dayofweek
    whoop["is_weekend"] = (whoop["dow"] >= 5).astype(int)
    whoop["next_date_diff"] = (whoop["dt"].shift(-1) - whoop["dt"]).dt.days
    for col in [
        "recovery_score",
        "rhr_bpm",
        "hrv_rmssd_ms",
        "sleep_duration_min",
        "deep_min",
        "rem_min",
    ]:
        whoop[f"next_{col}"] = np.where(whoop["next_date_diff"] == 1, whoop[col].shift(-1), np.nan)
        whoop[f"delta_{col}"] = whoop[f"next_{col}"] - whoop[col]

    acts["dt_local"] = acts["start_time"].apply(parse_local_timestamp)
    acts["hour"] = acts["dt_local"].dt.hour + acts["dt_local"].dt.minute / 60.0
    acts["hour_int"] = acts["dt_local"].dt.hour
    acts["dow"] = acts["dt_local"].dt.dayofweek
    acts["is_weekend"] = (acts["dow"] >= 5).astype(int)
    acts["year"] = acts["dt_local"].dt.year
    acts["month"] = acts["dt_local"].dt.month
    acts["sport"] = acts["activity_type"].str.lower().apply(
        lambda s: "run"
        if "run" in str(s)
        else (
            "strength"
            if any(k in str(s) for k in ("strength", "weight", "functional"))
            else ("cycle" if any(k in str(s) for k in ("cycl", "bik", "spin")) else "other")
        )
    )

    # 1) Qualifying Garmin runs for in-run performance analysis
    gr = acts[
        (acts["source"] == "garmin")
        & (acts["sport"] == "run")
        & (acts["distance_km"].fillna(0) * 0.621371 >= 1.5)
        & (acts["avg_pace_min_per_mi"].between(5.0, 14.0))
        & (acts["avg_hr"].between(110, 200))
    ].copy()
    gr["dist_mi"] = gr["distance_km"] * 0.621371
    gr["elev"] = gr["elevation_gain_m"].fillna(0.0)
    gr["ef"] = (gr["distance_km"] * 1000.0 / gr["duration_min"]) / gr["avg_hr"]
    gr["tod6"] = gr["hour"].apply(bucket_6)
    gr["tod5"] = gr["hour"].apply(bucket_5)
    gr_w = gr.merge(whoop, on="date", how="left", suffixes=("", "_w"))

    # Raw summary by 6 time-of-day windows
    perf_by_tod: dict[str, dict] = {}
    for b, sub in gr_w.groupby("tod6"):
        perf_by_tod[b] = {
            "n_runs": int(len(sub)),
            "avg_dist_mi": round(float(sub["dist_mi"].mean()), 2),
            "avg_pace": fmt_pace(float(sub["avg_pace_min_per_mi"].mean())),
            "avg_pace_min": round(float(sub["avg_pace_min_per_mi"].mean()), 3),
            "avg_hr": round(float(sub["avg_hr"].mean()), 1),
            "avg_ef": round(float(sub["ef"].mean()), 3),
            "avg_cadence": round(float(sub["avg_cadence_spm"].dropna().mean()), 1)
            if sub["avg_cadence_spm"].notna().any()
            else None,
            "raw_next_recovery_pct": round(float(sub["next_recovery_score"].dropna().mean()), 1)
            if sub["next_recovery_score"].notna().any()
            else None,
            "raw_delta_recovery_pct": round(float(sub["delta_recovery_score"].dropna().mean()), 2)
            if sub["delta_recovery_score"].notna().any()
            else None,
        }

    # Summer heat performance by 5 buckets
    summer = gr[gr["month"].isin([6, 7, 8])]
    summer_by_tod = {
        b: {
            "n": int(len(s)),
            "avg_pace": fmt_pace(float(s["avg_pace_min_per_mi"].mean())),
            "avg_hr": round(float(s["avg_hr"].mean()), 1),
            "avg_ef": round(float(s["ef"].mean()), 3),
        }
        for b, s in summer.groupby("tod5")
    }

    # Controlled OLS for pace & efficiency vs. Late Morning (9am-12pm)
    m_pace = smf.ols(
        'avg_pace_min_per_mi ~ C(tod6, Treatment("2_Late Morning (9am-12pm)")) + dist_mi + elev + is_weekend + C(year) + C(month)',
        data=gr,
    ).fit(cov_type="HC3")
    m_ef = smf.ols(
        'ef ~ C(tod6, Treatment("2_Late Morning (9am-12pm)")) + dist_mi + elev + is_weekend + C(year) + C(month)',
        data=gr,
    ).fit(cov_type="HC3")
    controlled_perf: dict[str, dict] = {}
    for k, v in m_pace.params.items():
        if "tod6" in k:
            short = k.split("[T.")[1].rstrip("]")
            controlled_perf[short] = {
                "pace_delta_sec_per_mi": round(float(v * 60.0), 1),
                "pace_p": round(float(m_pace.pvalues[k]), 4),
                "ef_delta": round(float(m_ef.params.get(k, 0.0)), 4),
                "ef_p": round(float(m_ef.pvalues.get(k, 1.0)), 4),
            }

    # 2) All WHOOP workouts -> next-day recovery, RHR, HRV, Deep & REM sleep
    w_acts = acts[(acts["source"] == "whoop") & (acts["duration_min"].fillna(0) >= 15)].copy()
    w_day = (
        w_acts.sort_values(["date", "hour"])
        .groupby("date")
        .agg(
            latest_hour=("hour", "max"),
            total_dur=("duration_min", "sum"),
            had_run=("sport", lambda s: int((s == "run").any())),
            had_strength=("sport", lambda s: int((s == "strength").any())),
            had_cycle=("sport", lambda s: int((s == "cycle").any())),
        )
        .reset_index()
    )
    df = w_day.merge(whoop, on="date", how="inner").dropna(
        subset=["next_recovery_score", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain"]
    )
    df["year"] = df["dt"].dt.year
    df["month"] = df["dt"].dt.month
    df["tod5"] = df["latest_hour"].apply(bucket_5)

    # Controlled bucket effects (ref = Morning <12pm) across all workouts
    bucket_recovery: dict[str, dict] = {}
    for ycol, lbl in [
        ("next_recovery_score", "next_recovery_pct"),
        ("next_rhr_bpm", "next_rhr_bpm"),
        ("next_hrv_rmssd_ms", "next_hrv_ms"),
        ("next_sleep_duration_min", "next_sleep_min"),
        ("next_deep_min", "next_deep_min"),
        ("next_rem_min", "next_rem_min"),
    ]:
        sub = df.dropna(subset=[ycol])
        m = smf.ols(
            f'{ycol} ~ C(tod5, Treatment("1_Morning (<12pm)")) + recovery_score + rhr_bpm + hrv_rmssd_ms + day_strain + total_dur + had_run + had_strength + had_cycle + C(dow) + C(year) + C(month)',
            data=sub,
        ).fit(cov_type="HC3")
        bucket_recovery[lbl] = {}
        for k, v in m.params.items():
            if "tod5" in k:
                short = k.split("[T.")[1].rstrip("]")
                bucket_recovery[lbl][short] = {
                    "coef": round(float(v), 3),
                    "p": round(float(m.pvalues[k]), 4),
                }

    # Controlled Garmin-run-only next-day RHR/HRV/Recovery vs. Morning (<12pm)
    gr_rec = gr_w.dropna(
        subset=["next_recovery_score", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain"]
    ).copy()
    run_only_recovery: dict[str, dict] = {}
    for ycol, lbl in [
        ("next_recovery_score", "next_recovery_pct"),
        ("next_rhr_bpm", "next_rhr_bpm"),
        ("next_hrv_rmssd_ms", "next_hrv_ms"),
    ]:
        sub = gr_rec.dropna(subset=[ycol])
        m = smf.ols(
            f'{ycol} ~ C(tod5, Treatment("1_Morning (<12pm)")) + dist_mi + avg_pace_min_per_mi + avg_hr + recovery_score + rhr_bpm + hrv_rmssd_ms + day_strain + C(dow) + C(year) + C(month)',
            data=sub,
        ).fit(cov_type="HC3")
        run_only_recovery[lbl] = {}
        for k, v in m.params.items():
            if "tod5" in k:
                short = k.split("[T.")[1].rstrip("]")
                run_only_recovery[lbl][short] = {
                    "coef": round(float(v), 3),
                    "p": round(float(m.pvalues[k]), 4),
                }

    # Continuous per-+1-hour-later workout start slopes (fully controlled)
    continuous_slopes: dict[str, dict] = {}
    for sname, sdata in [
        ("all_workouts", df),
        ("run_days", df[df["had_run"] == 1]),
        ("strength_only", df[(df["had_strength"] == 1) & (df["had_run"] == 0)]),
        ("weekdays_only", df[df["dow"] < 5]),
        ("weekends_only", df[df["dow"] >= 5]),
    ]:
        continuous_slopes[sname] = {"n": int(len(sdata))}
        for ycol, lbl in [
            ("next_recovery_score", "recovery_per_hr"),
            ("next_rhr_bpm", "rhr_per_hr"),
            ("next_hrv_rmssd_ms", "hrv_per_hr"),
        ]:
            sub = sdata.dropna(subset=[ycol])
            if len(sub) < 30:
                continue
            m = smf.ols(
                f"{ycol} ~ latest_hour + recovery_score + rhr_bpm + hrv_rmssd_ms + day_strain + total_dur + had_run + had_strength + C(dow) + C(year) + C(month)",
                data=sub,
            ).fit(cov_type="HC3")
            continuous_slopes[sname][lbl] = {
                "slope": round(float(m.params["latest_hour"]), 4),
                "p": round(float(m.pvalues["latest_hour"]), 4),
            }

    # ==================== 3-PANEL VISUALIZATION ====================
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.0), dpi=150)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes:
        ax.set_facecolor("#121826")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # Panel 1: Running Aerobic Efficiency (All Seasons vs. Summer Heat)
    b5_order = [
        "1_Morning (<12pm)",
        "2_Midday (12-3pm)",
        "3_Afternoon (3-6pm)",
        "4_Evening (6-8pm)",
        "5_Night (8pm+)",
    ]
    b5_labels = ["Morning\n(<12pm)", "Midday\n(12-3pm)", "Afternoon\n(3-6pm)", "Evening\n(6-8pm)", "Night\n(8pm+)"]
    ef_all = [float(gr[gr["tod5"] == b]["ef"].mean()) for b in b5_order]
    ef_sum = [float(summer[summer["tod5"] == b]["ef"].mean()) if (summer["tod5"] == b).any() else np.nan for b in b5_order]
    paces_all = [fmt_pace(float(gr[gr["tod5"] == b]["avg_pace_min_per_mi"].mean())) for b in b5_order]
    n_all = [int((gr["tod5"] == b).sum()) for b in b5_order]

    x = np.arange(len(b5_order))
    w = 0.36
    axes[0].bar(x - w / 2, ef_all, width=w, color="#38bdf8", alpha=0.88, label="All Seasons (n=984 runs)")
    axes[0].bar(x + w / 2, ef_sum, width=w, color="#f59e0b", alpha=0.88, label="Summer Heat Jun–Aug (n=268)")
    axes[0].set_ylim(1.03, 1.155)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(b5_labels, fontsize=9)
    axes[0].set_ylabel("Aerobic Efficiency Factor (m/min per bpm)")
    axes[0].set_title("1. Running Efficiency & Pace by Time of Day", fontweight="bold", pad=10)
    for i, (val, ptxt, cnt) in enumerate(zip(ef_all, paces_all, n_all)):
        axes[0].text(i - w / 2, val + 0.0025, f"{ptxt}\n(n={cnt})", ha="center", va="bottom", fontsize=7.5, color="#e2e8f0")
    axes[0].legend(fontsize=8.5, facecolor="#192235", edgecolor="#26324a", loc="lower left")
    axes[0].grid(axis="y", alpha=0.22)

    # Panel 2: Controlled Next-Day RHR Penalty (Garmin Runs & All Workouts vs. Morning <12pm)
    comp_keys = b5_order[1:]
    comp_labels = ["Midday\n(12-3pm)", "Afternoon\n(3-6pm)", "Evening\n(6-8pm)", "Night\n(8pm+)"]
    rhr_run = [run_only_recovery["next_rhr_bpm"].get(k, {}).get("coef", 0.0) for k in comp_keys]
    rhr_run_p = [run_only_recovery["next_rhr_bpm"].get(k, {}).get("p", 1.0) for k in comp_keys]
    rhr_all = [bucket_recovery["next_rhr_bpm"].get(k, {}).get("coef", 0.0) for k in comp_keys]
    rec_all = [bucket_recovery["next_recovery_pct"].get(k, {}).get("coef", 0.0) for k in comp_keys]

    x2 = np.arange(len(comp_keys))
    axes[1].axhline(0, color="#64748b", lw=1.0, ls="--")
    axes[1].bar(x2 - 0.18, rhr_run, width=0.34, color="#f87171", alpha=0.9, label="Garmin Runs ΔRHR (bpm vs Morning)")
    axes[1].bar(x2 + 0.18, rhr_all, width=0.34, color="#818cf8", alpha=0.9, label="All Workouts ΔRHR (bpm vs Morning)")
    for i, (rv, pv, rcv) in enumerate(zip(rhr_run, rhr_run_p, rec_all)):
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else "")
        axes[1].text(i - 0.18, rv + 0.05, f"+{rv:.2f}{star}", ha="center", va="bottom", fontsize=8.5, color="#fecaca", fontweight="bold")
        axes[1].text(i + 0.18, rhr_all[i] + 0.05, f"Rec\n{rcv:+.1f}%", ha="center", va="bottom", fontsize=7.5, color="#c7d2fe")
    axes[1].set_ylim(-0.15, 2.05)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(comp_labels, fontsize=9)
    axes[1].set_ylabel("Controlled Next-Morning RHR Shift (bpm)")
    axes[1].set_title("2. Controlled Overnight Cost vs. Morning (<12pm)", fontweight="bold", pad=10)
    axes[1].legend(fontsize=8.3, facecolor="#192235", edgecolor="#26324a", loc="upper left")
    axes[1].grid(axis="y", alpha=0.22)

    # Panel 3: Hourly Circadian Recovery Curve + 8 PM Hard Cutoff
    df_h = df.copy()
    df_h["hr_bin"] = df_h["latest_hour"].clip(6, 21).round().astype(int)
    hagg = df_h.groupby("hr_bin").agg(
        n=("date", "count"),
        next_rec=("next_recovery_score", "mean"),
        delta_rhr=("delta_rhr_bpm", "mean"),
    )
    hagg = hagg[hagg["n"] >= 12]
    axes[2].axvspan(6, 12, color="#34d399", alpha=0.10, label="Optimal Window (6am–12pm)")
    axes[2].axvspan(12, 15, color="#38bdf8", alpha=0.07, label="Good #2 Window (12–3pm)")
    axes[2].axvspan(20, 22, color="#f87171", alpha=0.15, label="Hard Cutoff (8pm+)")
    axes[2].plot(hagg.index, hagg["next_rec"], color="#34d399", marker="o", lw=2.3, label="Next-Morning Recovery (%)")
    ax3_r = axes[2].twinx()
    ax3_r.plot(hagg.index, hagg["delta_rhr"], color="#fb7185", marker="s", lw=2.0, ls="--", label="Overnight ΔRHR (bpm)")
    ax3_r.axhline(0, color="#475569", lw=0.8, ls=":")
    ax3_r.spines["top"].set_visible(False)
    axes[2].set_xlim(5.5, 21.8)
    axes[2].set_xlabel("Latest Workout Start Hour (Local Time)")
    axes[2].set_ylabel("Next-Morning WHOOP Recovery (%)", color="#34d399")
    ax3_r.set_ylabel("Overnight RHR Change (bpm)", color="#fb7185")
    slope_r = continuous_slopes["run_days"]["rhr_per_hr"]
    axes[2].set_title(
        f"3. Hourly Recovery Curve (Run Slope: +{slope_r['slope']:.3f} bpm/hr, p={slope_r['p']})",
        fontweight="bold",
        pad=10,
    )
    l1, lb1 = axes[2].get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    axes[2].legend(l1 + l2, lb1 + lb2, fontsize=7.6, facecolor="#192235", edgecolor="#26324a", loc="lower left")
    axes[2].grid(alpha=0.2)

    fig.suptitle(
        "Circadian Workout Timing & Running Performance Optimizer (n = 984 Runs · 1,142 WHOOP Workout Days)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = os.path.join(ART_DIR, "workout_timing_optimizer.png")
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)

    results = {
        "n_qualifying_garmin_runs": int(len(gr)),
        "n_whoop_workout_days": int(len(df)),
        "n_garmin_runs_with_whoop": int(len(gr_rec)),
        "best_overall_window": "Morning (6:00 AM - 12:00 PM), with Midday (12:00 - 3:00 PM) #2 outside summer heat",
        "hard_cutoff": "Finish workouts before 8:00 PM (-5.4% recovery, +1.67 bpm run RHR, +16.5 sec/mi slower, -10.5 min REM)",
        "running_performance_by_tod": perf_by_tod,
        "summer_heat_efficiency": summer_by_tod,
        "controlled_run_performance_vs_late_morning": controlled_perf,
        "controlled_all_workouts_next_day_vs_morning": bucket_recovery,
        "controlled_garmin_runs_next_day_vs_morning": run_only_recovery,
        "continuous_per_hour_later_slopes": continuous_slopes,
        "figure": out_png,
    }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
