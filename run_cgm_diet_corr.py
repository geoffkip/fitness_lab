#!/usr/bin/env python3
"""
CGM vs. Diet (Macroscope) Correlation & Meal-Level Postprandial Spike Analysis
Using clean Macroscope logs + Dexcom Stelo CGM (Jan 10-25, 2026 & May 10, 2026).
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


def main():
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

    meals = pd.read_sql("""
        SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs
        WHERE source = 'macroscope'
          AND date IN (SELECT DISTINCT date FROM google_data_points WHERE data_type='blood-glucose')
        ORDER BY logged_at
    """, conn)
    conn.close()

    # 1. Daily Macro Correlations (Jan 11-25, n=15 full days; plus May 10 if needed)
    daily_cgm = cgm.groupby("date").agg(
        n_cgm=("mgdl", "count"),
        mean_glu=("mgdl", "mean"),
        sd_glu=("mgdl", "std"),
        max_glu=("mgdl", "max"),
        pct_gt140=("mgdl", lambda s: 100 * (s > 140).mean()),
    ).reset_index()
    daily_cgm["cv_glu"] = 100 * daily_cgm["sd_glu"] / daily_cgm["mean_glu"]

    overnight = cgm[(cgm["hour"] >= 0) & (cgm["hour"] < 6)].groupby("date").agg(
        overnight_mean=("mgdl", "mean")
    ).reset_index()
    daily_cgm = daily_cgm.merge(overnight, on="date", how="left")

    daily_mac = meals.groupby("date").agg(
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
    daily_mac["carb_fiber_ratio"] = daily_mac["carbs_g"] / daily_mac["fiber_g"].clip(lower=1.0)
    daily_mac["net_carbs_g"] = daily_mac["carbs_g"] - daily_mac["fiber_g"]

    # Clean full days (>= 200 5-min CGM readings and >= 1500 kcal)
    m_day = daily_cgm.merge(daily_mac, on="date", how="inner")
    m_full = m_day[(m_day["n_cgm"] >= 200) & (m_day["calories"] >= 1500)].copy()

    # Also next-day overnight glucose (after Day t diet -> Day t+1 00:00-06:00)
    on_next = overnight.copy()
    on_next["date"] = (pd.to_datetime(on_next["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    on_next = on_next.rename(columns={"overnight_mean": "next_overnight_glu"})
    m_full = m_full.merge(on_next, on="date", how="left")

    print("=" * 80)
    print(f"1. DAILY DIET vs. GLUCOSE CORRELATIONS (n={len(m_full)} full Jan 2026 days, Macroscope)")
    print("=" * 80)
    diet_cols = ["calories", "carbs_g", "net_carbs_g", "sugar_g", "fiber_g", "carb_fiber_ratio", "protein_g", "fat_g", "late_meals"]
    glu_cols = ["mean_glu", "max_glu", "pct_gt140", "cv_glu", "next_overnight_glu"]
    rows_corr = []
    for dc in diet_cols:
        for gc in glu_cols:
            sub = m_full[[dc, gc]].dropna()
            if len(sub) >= 8 and sub[dc].std() > 0:
                r, p = stats.pearsonr(sub[dc], sub[gc])
                rows_corr.append({"macro": dc, "glucose_metric": gc, "r": r, "p": p, "n": len(sub)})
    cdf = pd.DataFrame(rows_corr).sort_values("p")
    print(cdf.head(18).round(3).to_string(index=False))

    # 2. Meal-Level Postprandial Spike Analysis
    print("\n" + "=" * 80)
    print("2. MEAL-LEVEL POSTPRANDIAL GLUCOSE SPIKES (-30m baseline -> +120m peak)")
    print("=" * 80)
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meal_res = []
    for _, mr in meals.iterrows():
        if pd.isna(mr["ts"]):
            continue
        t0 = mr["ts"]
        pre = cgm[(cgm["ts"] >= t0 - pd.Timedelta(minutes=30)) & (cgm["ts"] <= t0)]["mgdl"]
        post = cgm[(cgm["ts"] > t0) & (cgm["ts"] <= t0 + pd.Timedelta(minutes=120))]["mgdl"]
        if len(pre) >= 2 and len(post) >= 6:
            base_g = pre.mean()
            peak_g = post.max()
            mean_post = post.mean()
            delta_peak = peak_g - base_g
            delta_mean = mean_post - base_g
            meal_res.append({
                "date": mr["date"],
                "time": t0.strftime("%H:%M"),
                "hour": t0.hour + t0.minute / 60.0,
                "meal_name": str(mr["meal_name"])[:42],
                "kcal": mr["calories"],
                "carbs_g": mr["carbs_g"],
                "sugar_g": mr["sugar_g"],
                "fiber_g": mr["fiber_g"],
                "protein_g": mr["protein_g"],
                "fat_g": mr["fat_g"],
                "pre_glu": base_g,
                "peak_glu": peak_g,
                "delta_peak": delta_peak,
                "delta_mean": delta_mean,
            })
    mdf = pd.DataFrame(meal_res)
    print(f"Analyzed {len(mdf)} individual timestamped meals.")

    print("\nMeal Macro Correlations with Post-Meal Glucose Excursion (delta_peak & peak_glu):")
    for mc in ["kcal", "carbs_g", "sugar_g", "fiber_g", "protein_g", "fat_g", "hour"]:
        sub = mdf[[mc, "delta_peak", "peak_glu", "delta_mean"]].dropna()
        r_dp, p_dp = stats.pearsonr(sub[mc], sub["delta_peak"])
        r_pk, p_pk = stats.pearsonr(sub[mc], sub["peak_glu"])
        r_dm, p_dm = stats.pearsonr(sub[mc], sub["delta_mean"])
        print(f"  {mc:10s}: delta_peak r={r_dp:+.3f} (p={p_dp:.4f}) | peak_glu r={r_pk:+.3f} (p={p_pk:.4f}) | delta_mean r={r_dm:+.3f} (p={p_dm:.4f})")

    # Split high-carb vs low-carb meals, and high-protein/fiber vs low
    hi_c = mdf[mdf["carbs_g"] >= 45]
    lo_c = mdf[mdf["carbs_g"] < 25]
    print(f"\nHigh-Carb Meals (>=45g, n={len(hi_c)}) vs Low-Carb Meals (<25g, n={len(lo_c)}):")
    print(f"  delta_peak: {hi_c['delta_peak'].mean():+.1f} vs {lo_c['delta_peak'].mean():+.1f} mg/dL (p={stats.mannwhitneyu(hi_c['delta_peak'], lo_c['delta_peak'])[1]:.4f})")
    print(f"  peak_glu  : {hi_c['peak_glu'].mean():.1f} vs {lo_c['peak_glu'].mean():.1f} mg/dL")

    hi_s = mdf[mdf["sugar_g"] >= 20]
    lo_s = mdf[mdf["sugar_g"] < 8]
    print(f"High-Sugar Meals (>=20g, n={len(hi_s)}) vs Low-Sugar (<8g, n={len(lo_s)}):")
    print(f"  delta_peak: {hi_s['delta_peak'].mean():+.1f} vs {lo_s['delta_peak'].mean():+.1f} mg/dL (p={stats.mannwhitneyu(hi_s['delta_peak'], lo_s['delta_peak'])[1]:.4f})")

    print("\nTop 10 Highest Glucose-Spiking Meals (delta_peak):")
    print(mdf.sort_values("delta_peak", ascending=False)[["date","time","meal_name","carbs_g","sugar_g","protein_g","pre_glu","peak_glu","delta_peak"]].head(10).round(1).to_string(index=False))

    print("\nTop 10 Flattest / Lowest-Spike Meals (with >=300 kcal):")
    mdf_300 = mdf[mdf["kcal"] >= 300]
    print(mdf_300.sort_values("delta_peak", ascending=True)[["date","time","meal_name","carbs_g","sugar_g","protein_g","pre_glu","peak_glu","delta_peak"]].head(10).round(1).to_string(index=False))

    # ==========================================================================
    # PLOTS
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Meal Carbs vs Post-Meal Glucose Excursion (delta_peak)
    sc = axes[0].scatter(mdf["carbs_g"], mdf["delta_peak"], c=mdf["sugar_g"], cmap="plasma",
                         s=55, alpha=0.88, edgecolors="#e2e8f0", linewidths=0.5)
    m_fit, b_fit = np.polyfit(mdf["carbs_g"], mdf["delta_peak"], 1)
    xs = np.linspace(0, mdf["carbs_g"].max(), 50)
    axes[0].plot(xs, m_fit * xs + b_fit, color="#38bdf8", linewidth=2, linestyle="--")
    r_c, p_c = stats.pearsonr(mdf["carbs_g"], mdf["delta_peak"])
    axes[0].axhline(0, color="#64748b", linestyle=":", linewidth=1)
    axes[0].set_xlabel("Meal Carbohydrates (g)")
    axes[0].set_ylabel("2-Hour Post-Meal Glucose Spike (ΔPeak, mg/dL)")
    axes[0].set_title(f"Meal Carbs vs. 2-Hour Glucose Spike (n={len(mdf)} meals, r={r_c:+.3f}, p={p_c:.3g})", fontweight="bold")
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label("Meal Sugar (g)")
    axes[0].grid(alpha=0.3)

    # Right: Daily Sugar / Carbs vs Daily Mean Glucose (n=15 full days)
    r_ds, p_ds = stats.pearsonr(m_full["sugar_g"], m_full["mean_glu"])
    axes[1].scatter(m_full["sugar_g"], m_full["mean_glu"], color="#f472b6", s=75, edgecolors="#e2e8f0", linewidths=0.6)
    m2, b2 = np.polyfit(m_full["sugar_g"], m_full["mean_glu"], 1)
    xs2 = np.linspace(m_full["sugar_g"].min(), m_full["sugar_g"].max(), 50)
    axes[1].plot(xs2, m2 * xs2 + b2, color="#34d399", linewidth=2, linestyle="--")
    for _, rr in m_full.iterrows():
        axes[1].text(rr["sugar_g"] + 1.2, rr["mean_glu"] + 0.3, rr["date"][5:], fontsize=8, color="#94a3b8")
    axes[1].set_xlabel("Daily Logged Sugar (g, Macroscope)")
    axes[1].set_ylabel("Daily Mean Glucose (mg/dL)")
    axes[1].set_title(f"Daily Sugar vs. Mean Glucose (n={len(m_full)} full days, r={r_ds:+.3f}, p={p_ds:.3g})", fontweight="bold")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "cgm_diet_correlations.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
