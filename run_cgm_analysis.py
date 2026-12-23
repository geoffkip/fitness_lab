#!/usr/bin/env python3
"""
Dexcom Stelo CGM Cross-Analysis (36,479 readings across 49 days: 2025-05-21 to 2026-05-10):
  1. Circadian & Block-by-Block Glycemic Profile
  2. CGM vs. Nutrition Logs (Macro correlations & post-meal spikes)
  3. Overnight & Evening Glucose vs. Sleep, HRV, RHR & Recovery (+ Reverse Sleep Debt -> Glucose)
  4. CGM vs. WHOOP Journal Behaviors (Stress, WFH, Alcohol, Sugar, Exercise, Sunlight)
  5. CGM Around & During Runs (Pre-run, Intra-run delta, Post-run recovery)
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
from scipy import stats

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


def load_cgm():
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql("SELECT date, value_num AS mgdl, raw_json FROM google_data_points WHERE data_type='blood-glucose'", conn)
    est = timezone(timedelta(hours=-5))

    ts_list = []
    for s in raw["raw_json"]:
        p = json.loads(s)
        phys = p["bloodGlucose"]["sampleTime"]["physicalTime"]
        dt_est = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
        ts_list.append(dt_est)

    raw["ts"] = pd.to_datetime(ts_list)
    raw["date"] = raw["ts"].dt.strftime("%Y-%m-%d")
    raw["hour"] = raw["ts"].dt.hour
    raw = raw.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)

    dw = pd.read_sql("SELECT * FROM daily_whoop ORDER BY date", conn)
    dg = pd.read_sql("SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_temp_dev_c FROM daily_google ORDER BY date", conn)
    nut_raw = pd.read_sql("SELECT * FROM nutrition_logs", conn)
    j = pd.read_sql("""
        SELECT w.date, w.question, w.answered_yes
        FROM whoop_journal w
        JOIN (SELECT date FROM whoop_journal GROUP BY date HAVING SUM(answered_yes) > 0) a
          ON w.date = a.date
    """, conn)
    runs = pd.read_sql("""
        SELECT date, start_time, duration_min, distance_km, avg_pace_min_per_mi, avg_hr, max_hr, avg_power_w, avg_cadence_spm
        FROM activities
        WHERE source='garmin' AND (LOWER(activity_type) LIKE '%run%' OR LOWER(name) LIKE '%run%')
        ORDER BY date
    """, conn)
    conn.close()
    return raw, dw, dg, nut_raw, j, runs


def run_analysis():
    cgm, dw, dg, nut_raw, j, runs = load_cgm()

    # Assign sensor wear blocks (gaps > 7 days = new sensor)
    cgm["gap_days"] = cgm["ts"].diff().dt.total_seconds().fillna(0) / 86400.0
    cgm["block"] = (cgm["gap_days"] > 7).cumsum() + 1

    print("=" * 80)
    print("1. CIRCADIAN & SENSOR-BLOCK GLYCEMIC PROFILE (n=%d readings, %d days)" % (len(cgm), cgm["date"].nunique()))
    print("=" * 80)
    blk = cgm.groupby("block").agg(
        start=("date", "min"),
        end=("date", "max"),
        days=("date", "nunique"),
        n=("mgdl", "count"),
        mean=("mgdl", "mean"),
        sd=("mgdl", "std"),
        p50=("mgdl", "median"),
        max=("mgdl", "max"),
        tir_70_140=("mgdl", lambda s: 100 * ((s >= 70) & (s <= 140)).mean()),
        gt_140=("mgdl", lambda s: 100 * (s > 140).mean()),
    ).round(2)
    blk["cv_pct"] = (100 * blk["sd"] / blk["mean"]).round(1)
    print(blk.to_string())

    # Hourly circadian curve
    hr_prof = cgm.groupby("hour").agg(
        n=("mgdl", "count"),
        mean=("mgdl", "mean"),
        p25=("mgdl", lambda s: np.percentile(s, 25)),
        p75=("mgdl", lambda s: np.percentile(s, 75)),
        gt_140=("mgdl", lambda s: 100 * (s > 140).mean()),
    ).round(2)
    print("\nCircadian Summary by Time Window:")
    for name, h1, h2 in [("Overnight Fasting (00-06h)", 0, 5), ("Morning (06-12h)", 6, 11), ("Afternoon (12-18h)", 12, 17), ("Evening (18-24h)", 18, 23)]:
        sub = cgm[(cgm["hour"] >= h1) & (cgm["hour"] <= h2)]["mgdl"]
        print(f"  {name:28s}: mean={sub.mean():.1f}, sd={sub.std():.1f}, >140={100*(sub>140).mean():.1f}%, max={sub.max():.0f}")

    # Daily CGM summary features
    daily_cgm = cgm.groupby("date").agg(
        n_pts=("mgdl", "count"),
        mean_glu=("mgdl", "mean"),
        sd_glu=("mgdl", "std"),
        min_glu=("mgdl", "min"),
        max_glu=("mgdl", "max"),
        pct_gt140=("mgdl", lambda s: 100 * (s > 140).mean()),
        pct_70_140=("mgdl", lambda s: 100 * ((s >= 70) & (s <= 140)).mean()),
    ).reset_index()
    daily_cgm["cv_glu"] = 100 * daily_cgm["sd_glu"] / daily_cgm["mean_glu"]

    # Overnight (00:00-06:00) and Evening (18:00-24:00) splits
    overnight = cgm[(cgm["hour"] >= 0) & (cgm["hour"] < 6)].groupby("date").agg(
        overnight_mean=("mgdl", "mean"),
        overnight_sd=("mgdl", "std"),
        overnight_min=("mgdl", "min"),
        overnight_max=("mgdl", "max"),
    ).reset_index()
    evening = cgm[cgm["hour"] >= 18].groupby("date").agg(
        evening_mean=("mgdl", "mean"),
        evening_max=("mgdl", "max"),
        evening_gt140=("mgdl", lambda s: 100 * (s > 140).mean()),
    ).reset_index()

    daily_cgm = daily_cgm.merge(overnight, on="date", how="left").merge(evening, on="date", how="left")
    # Keep days with reasonable coverage (>= 100 readings, i.e., >= ~8 hours)
    daily_clean = daily_cgm[daily_cgm["n_pts"] >= 100].copy()
    print(f"\nClean CGM days (>=100 readings): {len(daily_clean)} / {len(daily_cgm)}")

    # ==========================================================================
    # 2. CGM vs. NUTRITION LOGS (n~17 days)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("2. CGM vs. NUTRITION LOGS")
    print("=" * 80)
    # Deduplicate nutrition_logs by source preference or exact timestamp/meal_name
    nut_dedup = nut_raw.drop_duplicates(subset=["date", "meal_name", "calories"]).copy()
    nut_day = nut_dedup.groupby("date").agg(
        n_meals=("meal_name", "count"),
        calories=("calories", "sum"),
        carbs_g=("carbs_g", "sum"),
        sugar_g=("sugar_g", "sum"),
        fiber_g=("fiber_g", "sum"),
        protein_g=("protein_g", "sum"),
        fat_g=("fat_g", "sum"),
        sodium_mg=("sodium_mg", "sum"),
        late_meals=("is_after_8pm", "sum"),
    ).reset_index()
    nut_day = nut_day[(nut_day["calories"] >= 800) & (nut_day["calories"] <= 5000)]

    m_nut = daily_clean.merge(nut_day, on="date", how="inner")
    print(f"Overlapping clean CGM + Nutrition days: {len(m_nut)}")
    if len(m_nut) >= 5:
        for nc in ["calories", "carbs_g", "sugar_g", "fiber_g", "protein_g", "fat_g", "late_meals"]:
            for gc in ["mean_glu", "max_glu", "cv_glu", "pct_gt140"]:
                sub = m_nut[[nc, gc]].dropna()
                if len(sub) >= 5 and sub[nc].std() > 0:
                    r, p = stats.pearsonr(sub[nc], sub[gc])
                    if abs(r) >= 0.25 or p < 0.15:
                        print(f"  {nc:12s} vs {gc:10s}: r={r:+.3f} (p={p:.3f}, n={len(sub)})")

    # ==========================================================================
    # 3. OVERNIGHT / EVENING GLUCOSE vs. SLEEP, HRV, RHR & RECOVERY
    # ==========================================================================
    print("\n" + "=" * 80)
    print("3. GLUCOSE vs. SLEEP, HRV, RHR & RECOVERY (n=49 days)")
    print("=" * 80)
    # Align Day t evening/overnight(t+1) with Day t+1 WHOOP morning metrics
    dw_s = dw.copy()
    dw_s = dw_s.sort_values("date").reset_index(drop=True)
    # In daily_whoop, date D is the morning of wake-up! So overnight(00-06h) on date D is the sleep ending on date D!
    # Evening(18-24h) on date D-1 precedes sleep ending on date D.
    eve_shift = evening.copy()
    eve_shift["date"] = (pd.to_datetime(eve_shift["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    eve_shift = eve_shift.rename(columns={"evening_mean": "prev_eve_mean", "evening_max": "prev_eve_max", "evening_gt140": "prev_eve_gt140"})

    m_sleep = daily_clean.merge(dw_s, on="date", how="inner").merge(dg, on="date", how="left").merge(eve_shift, on="date", how="left")
    print(f"Matched CGM + Sleep/Recovery days: {len(m_sleep)}")

    glu_predictors = ["overnight_mean", "overnight_sd", "overnight_max", "prev_eve_mean", "prev_eve_max", "mean_glu", "cv_glu"]
    sleep_outcomes = ["recovery_score", "hrv_rmssd_ms", "rhr_bpm", "deep_min", "rem_min", "sleep_efficiency_pct", "sleep_duration_min", "pixel_hrv_ms", "pixel_rhr"]

    print("\nSignificant / Notable Correlations (|r| >= 0.20 or p < 0.15):")
    for gp in glu_predictors:
        for so in sleep_outcomes:
            sub = m_sleep[[gp, so]].dropna()
            if len(sub) >= 12 and sub[gp].std() > 0:
                r, p = stats.pearsonr(sub[gp], sub[so])
                if abs(r) >= 0.22 or p < 0.12:
                    print(f"  {gp:16s} vs {so:22s}: r={r:+.3f} (p={p:.4f}, n={len(sub)})")

    # Median split on overnight_mean & prev_eve_max
    med_on = m_sleep["overnight_mean"].median()
    hi_on = m_sleep[m_sleep["overnight_mean"] >= med_on]
    lo_on = m_sleep[m_sleep["overnight_mean"] < med_on]
    print(f"\nOvernight Glucose Median Split (threshold = {med_on:.1f} mg/dL):")
    for col in ["recovery_score", "hrv_rmssd_ms", "rhr_bpm", "deep_min", "rem_min", "sleep_efficiency_pct"]:
        print(f"  {col:22s}: Low (<{med_on:.0f}) = {lo_on[col].mean():.2f} vs High (>={med_on:.0f}) = {hi_on[col].mean():.2f}")

    # ==========================================================================
    # 4. CGM vs. WHOOP JOURNAL BEHAVIORS (n=40 active days)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("4. CGM vs. WHOOP JOURNAL BEHAVIORS (n=40 overlapping active days)")
    print("=" * 80)
    jw = j.pivot_table(index="date", columns="question", values="answered_yes", aggfunc="max").reset_index()
    mj = daily_clean.merge(jw, on="date", how="inner")
    print(f"Clean CGM + Active Journal days: {len(mj)}")
    j_res = []
    for col in jw.columns:
        if col == "date":
            continue
        sub = mj[[col, "mean_glu", "cv_glu", "pct_gt140", "max_glu"]].dropna()
        g1 = sub[sub[col] == 1]
        g0 = sub[sub[col] == 0]
        if len(g1) >= 5 and len(g0) >= 5:
            _, p_m = stats.mannwhitneyu(g1["mean_glu"], g0["mean_glu"], alternative="two-sided")
            _, p_c = stats.mannwhitneyu(g1["cv_glu"], g0["cv_glu"], alternative="two-sided")
            j_res.append({
                "question": col,
                "n_yes": len(g1),
                "n_no": len(g0),
                "mean_yes": g1["mean_glu"].mean(),
                "mean_no": g0["mean_glu"].mean(),
                "diff_mean": g1["mean_glu"].mean() - g0["mean_glu"].mean(),
                "p_mean": p_m,
                "diff_cv": g1["cv_glu"].mean() - g0["cv_glu"].mean(),
                "p_cv": p_c,
            })
    j_df = pd.DataFrame(j_res).sort_values("p_mean")
    print(j_df.head(15).round(2).to_string(index=False))

    # ==========================================================================
    # 5. CGM DURING & AROUND RUNS (n=12 runs)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("5. CGM AROUND & DURING RUNS")
    print("=" * 80)
    run_rows = []
    for _, r in runs.iterrows():
        if not r["start_time"]:
            continue
        # Garmin start_time is local EST string like '2025-05-24 10:15:00'
        try:
            st = pd.to_datetime(r["start_time"])
            et = st + pd.Timedelta(minutes=float(r["duration_min"]))
        except Exception:
            continue
        pre = cgm[(cgm["ts"] >= st - pd.Timedelta(minutes=30)) & (cgm["ts"] < st)]["mgdl"]
        dur = cgm[(cgm["ts"] >= st) & (cgm["ts"] <= et)]["mgdl"]
        post = cgm[(cgm["ts"] > et) & (cgm["ts"] <= et + pd.Timedelta(minutes=60))]["mgdl"]
        if len(pre) >= 2 and len(dur) >= 3:
            run_rows.append({
                "date": r["date"],
                "dist_mi": float(r["distance_km"]) * 0.621371 if pd.notna(r["distance_km"]) else np.nan,
                "pace": r["avg_pace_min_per_mi"],
                "avg_hr": r["avg_hr"],
                "pre_30m_glu": pre.mean(),
                "intra_mean_glu": dur.mean(),
                "intra_peak_glu": dur.max(),
                "post_60m_glu": post.mean() if len(post) >= 2 else np.nan,
                "delta_run": dur.iloc[-1] - dur.iloc[0],
            })
    rdf = pd.DataFrame(run_rows)
    print(f"Runs with full CGM window coverage: {len(rdf)}")
    if len(rdf) > 0:
        print(rdf.round(2).to_string(index=False))
        print("\nMean across runs: Pre-run=%.1f mg/dL, Intra-run=%.1f mg/dL (peak %.1f), Post-60m=%.1f mg/dL, Start->End delta=%+.1f mg/dL" % (
            rdf["pre_30m_glu"].mean(), rdf["intra_mean_glu"].mean(), rdf["intra_peak_glu"].mean(),
            rdf["post_60m_glu"].mean(), rdf["delta_run"].mean()
        ))

    # ==========================================================================
    # PLOTS
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Circadian 24h Glucose Profile (mean + IQR band)
    h = hr_prof.index.values
    axes[0].fill_between(h, hr_prof["p25"], hr_prof["p75"], color="#38bdf8", alpha=0.22, label="25th–75th Percentile")
    axes[0].plot(h, hr_prof["mean"], color="#38bdf8", linewidth=2.5, marker="o", markersize=4, label="Mean Glucose (mg/dL)")
    axes[0].axhline(140, color="#f472b6", linestyle="--", linewidth=1.2, label="140 mg/dL Tight Threshold")
    axes[0].axhline(100, color="#34d399", linestyle=":", linewidth=1.2, label="100 mg/dL")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_xlabel("Hour of Day (EST)")
    axes[0].set_ylabel("Glucose (mg/dL)")
    axes[0].set_title("Circadian Glucose Profile (n = 36,479 Stelo Readings)", fontweight="bold")
    axes[0].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
    axes[0].grid(alpha=0.3)

    # Right: Overnight Mean Glucose vs Next-Morning WHOOP RHR / HRV
    sub_sc = m_sleep[["overnight_mean", "rhr_bpm", "recovery_score"]].dropna()
    sc = axes[1].scatter(sub_sc["overnight_mean"], sub_sc["rhr_bpm"], c=sub_sc["recovery_score"],
                         cmap="viridis", s=55, alpha=0.88, edgecolors="#e2e8f0", linewidths=0.5)
    m_fit, b_fit = np.polyfit(sub_sc["overnight_mean"], sub_sc["rhr_bpm"], 1)
    xs = np.linspace(sub_sc["overnight_mean"].min(), sub_sc["overnight_mean"].max(), 50)
    axes[1].plot(xs, m_fit * xs + b_fit, color="#f472b6", linewidth=2, linestyle="--")
    r_on, p_on = stats.pearsonr(sub_sc["overnight_mean"], sub_sc["rhr_bpm"])
    axes[1].set_xlabel("Overnight Fasting Glucose (00:00–06:00, mg/dL)")
    axes[1].set_ylabel("Next-Morning WHOOP RHR (bpm)")
    axes[1].set_title(f"Overnight Glucose vs. Morning RHR (r = {r_on:+.3f}, p = {p_on:.3f})", fontweight="bold")
    cbar = plt.colorbar(sc, ax=axes[1])
    cbar.set_label("WHOOP Recovery (%)")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    p1 = os.path.join(ART_DIR, "cgm_circadian_and_sleep.png")
    plt.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close()

    # Plot 2: Journal Effects on Glucose + Run Glucose Dynamics
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Top Journal Behaviors Moving Mean Glucose
    top_j = j_df.head(8).sort_values("diff_mean")
    colors = ["#34d399" if v < 0 else "#f472b6" for v in top_j["diff_mean"]]
    axes[0].barh(range(len(top_j)), top_j["diff_mean"], color=colors, height=0.55)
    axes[0].axvline(0, color="#64748b", linestyle="--", linewidth=1)
    axes[0].set_yticks(range(len(top_j)))
    axes[0].set_yticklabels([f"{q.replace('?','')} (n={n})" for q, n in zip(top_j["question"], top_j["n_yes"])], fontsize=9)
    axes[0].set_xlabel("Difference in Mean Daily Glucose (mg/dL, Yes minus No)")
    axes[0].set_title("WHOOP Journal Behaviors vs. Daily Mean Glucose", fontweight="bold")
    axes[0].grid(axis="x", alpha=0.3)

    # Right: Pre-Run -> Intra-Run -> Post-Run Glucose Trajectory
    if len(rdf) > 0:
        stages = ["Pre-Run\n(-30m)", "Intra-Run\n(Mean)", "Intra-Run\n(Peak)", "Post-Run\n(+60m)"]
        means = [rdf["pre_30m_glu"].mean(), rdf["intra_mean_glu"].mean(), rdf["intra_peak_glu"].mean(), rdf["post_60m_glu"].mean()]
        for _, rr in rdf.iterrows():
            axes[1].plot(range(4), [rr["pre_30m_glu"], rr["intra_mean_glu"], rr["intra_peak_glu"], rr["post_60m_glu"]],
                         color="#475569", alpha=0.45, linewidth=1.2, marker="o", markersize=3)
        axes[1].plot(range(4), means, color="#38bdf8", linewidth=3, marker="o", markersize=8, label="Mean Across Runs")
        for idx, val in enumerate(means):
            axes[1].text(idx, val + 4, f"{val:.1f}", ha="center", va="bottom", fontweight="bold", color="#f8fafc")
        axes[1].set_xticks(range(4))
        axes[1].set_xticklabels(stages)
        axes[1].set_ylabel("Glucose (mg/dL)")
        axes[1].set_title(f"Glucose Dynamics Around Runs (n = {len(rdf)} Garmin Runs)", fontweight="bold")
        axes[1].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155")
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    p2 = os.path.join(ART_DIR, "cgm_journal_and_runs.png")
    plt.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plots:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    run_analysis()
