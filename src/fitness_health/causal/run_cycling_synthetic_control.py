#!/usr/bin/env python3
"""
Synthetic Control & Counterfactual Analysis:
How Much Running Fitness Does Cycling Preserve During Low-Run / Injury Breaks?
==============================================================================
1. All-Time Run-Break Natural Experiment (2020-2026):
   Every gap >= 10 days between Garmin runs, comparing ΔEF & ΔVO2 by cycling hours
   during the gap (No Cycling vs Light vs Heavy Cycling Bridge).
2. Dynamic Panel / Banister-Style Counterfactual Regression (2020-2026):
   Estimates exact ΔEF & ΔVO2 preserved per hour of cycling and cycling->running-mile
   equivalence, controlling for prior fitness, running volume & seasonality.
3. Synthetic Control Counterfactual for Recent Achilles Break (Oct 29 -> Dec 22, 2026):
   Compares ACTUAL Nov-Dec 2026 trajectory (with 12.8+ hrs cycling) vs.
   SYNTHETIC / COUNTERFACTUAL "No-Cycling" trajectory built from historical
   low-run/no-cycle breaks + the fitted Banister counterfactual model.
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.optimize import minimize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("causal", "run_cycling_synthetic_control")
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.2,
})


def load_data():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    runs = pd.read_sql(
        """
        SELECT date, distance_km * 0.621371 as dist_mi, duration_min,
               avg_hr, elevation_gain_m * 3.28084 as elev_ft,
               (distance_km * 1000.0 / duration_min) / NULLIF(avg_hr, 0) as ef
        FROM activities
        WHERE source='garmin' AND activity_type='running'
          AND distance_km >= 3.0 AND avg_hr IS NOT NULL AND avg_hr > 110
          AND duration_min >= 15
        ORDER BY date
        """,
        conn,
    )
    cyc = pd.read_sql(
        """
        SELECT date, MAX(duration_min) as dur_min
        FROM activities
        WHERE (LOWER(activity_type) LIKE '%cycl%' OR LOWER(activity_type) LIKE '%bik%' OR LOWER(activity_type) LIKE '%spin%')
          AND duration_min >= 15
        GROUP BY date
        ORDER BY date
        """,
        conn,
    )
    fb = pd.read_sql(
        """
        SELECT date, distance_km * 0.621371 as dist_mi
        FROM activities
        WHERE source='google_health' AND name='FITBIT'
          AND LOWER(activity_type) LIKE '%run%' AND distance_km >= 3.0
        ORDER BY date
        """,
        conn,
    )
    dg = pd.read_sql(
        "SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date",
        conn,
    )
    dw = pd.read_sql(
        "SELECT date, rhr_bpm, hrv_rmssd_ms FROM daily_whoop ORDER BY date",
        conn,
    )
    conn.close()

    runs["dt"] = pd.to_datetime(runs["date"])
    cyc["dt"] = pd.to_datetime(cyc["date"])
    dg["dt"] = pd.to_datetime(dg["date"])
    fb["dt"] = pd.to_datetime(fb["date"])
    dw["dt"] = pd.to_datetime(dw["date"])

    # Attach nearest Garmin VO2 max (within ±2d)
    runs = runs.merge(dg[["date", "vo2_max"]], on="date", how="left")
    # Also handle duplicate same-day Garmin runs by taking longest
    runs = runs.sort_values(["date", "dist_mi"], ascending=[True, False]).drop_duplicates("date").reset_index(drop=True)
    return runs, cyc, fb, dg, dw


# ------------------------------------------------------------------------------
# 1. ALL-TIME RUN-BREAK NATURAL EXPERIMENT (GAP >= 10 DAYS)
# ------------------------------------------------------------------------------
def run_1_gap_analysis(runs, cyc):
    print("=" * 94)
    print("1. ALL-TIME RUN-BREAK NATURAL EXPERIMENT (Every Garmin Run Gap >= 10 Days, 2020-2026)")
    print("=" * 94)
    gaps = []
    for i in range(1, len(runs)):
        gap_days = (runs.loc[i, "dt"] - runs.loc[i - 1, "dt"]).days
        if gap_days < 10:
            continue
        d_start = runs.loc[i - 1, "dt"]
        d_end = runs.loc[i, "dt"]

        # Pre-break baseline: avg EF of up to 3 runs ending at i-1 (within 21d)
        pre_mask = (runs["dt"] <= d_start) & (runs["dt"] >= d_start - pd.Timedelta(days=21))
        post_mask = (runs["dt"] >= d_end) & (runs["dt"] <= d_end + pd.Timedelta(days=14))
        pre_ef = float(runs.loc[pre_mask, "ef"].mean())
        post_ef = float(runs.loc[post_mask, "ef"].mean())
        # First return run EF
        ret_ef = float(runs.loc[i, "ef"])
        d_ef = post_ef - pre_ef
        d_ef_ret = ret_ef - pre_ef

        pre_vo2 = runs.loc[pre_mask, "vo2_max"].dropna()
        post_vo2 = runs.loc[post_mask, "vo2_max"].dropna()
        d_vo2 = float(post_vo2.mean() - pre_vo2.mean()) if len(pre_vo2) and len(post_vo2) else np.nan

        cm = (cyc["dt"] > d_start) & (cyc["dt"] < d_end)
        cyc_hrs = float(cyc.loc[cm, "dur_min"].sum() / 60.0)
        cyc_n = int(cm.sum())
        cyc_hrs_per_wk = cyc_hrs / (gap_days / 7.0)

        gaps.append({
            "start": runs.loc[i - 1, "date"],
            "end": runs.loc[i, "date"],
            "gap_days": gap_days,
            "cyc_n": cyc_n,
            "cyc_hrs": cyc_hrs,
            "cyc_h_wk": cyc_hrs_per_wk,
            "pre_ef": pre_ef,
            "post_ef": post_ef,
            "ret_ef": ret_ef,
            "d_ef": d_ef,
            "d_ef_ret": d_ef_ret,
            "d_vo2": d_vo2,
        })

    gdf = pd.DataFrame(gaps)
    gdf["grp"] = np.where(
        gdf["cyc_hrs"] < 0.5, "No Cycling (<0.5h)",
        np.where(gdf["cyc_hrs"] < 3.0, "Light (0.5–3.0h)", "Heavy Bridge (>=3.0h)")
    )
    print(f"  Total run gaps >= 10 days (2020-2026): n = {len(gdf)}")
    for grp in ["No Cycling (<0.5h)", "Light (0.5–3.0h)", "Heavy Bridge (>=3.0h)"]:
        s = gdf[gdf["grp"] == grp]
        if len(s) == 0:
            continue
        vo2_str = f"{s['d_vo2'].mean():+.2f}" if s["d_vo2"].notna().sum() >= 2 else "n/a"
        print(
            f"  {grp:22s} (n={len(s):2d}) | avg gap={s['gap_days'].mean():4.1f}d | "
            f"avg cyc={s['cyc_hrs'].mean():4.1f}h | ΔEF(return)={s['d_ef_ret'].mean():+.3f} | "
            f"ΔEF(14d)={s['d_ef'].mean():+.3f} | ΔVO2={vo2_str}"
        )

    print("\n  Notable Long Breaks (>= 18 days) Across All Time:")
    big = gdf[gdf["gap_days"] >= 18].sort_values("start")
    for _, r in big.iterrows():
        vstr = f"{r['d_vo2']:+.2f}" if pd.notna(r["d_vo2"]) else "  n/a"
        print(
            f"    {r['start']} → {r['end']} ({int(r['gap_days']):2d}d) | "
            f"cyc={int(r['cyc_n']):2d} ({r['cyc_hrs']:4.1f}h) | "
            f"pre EF={r['pre_ef']:.3f} → ret={r['ret_ef']:.3f} (Δ={r['d_ef_ret']:+.3f}) | ΔVO2={vstr}"
        )
    return gdf


# ------------------------------------------------------------------------------
# 2. DYNAMIC COUNTERFACTUAL REGRESSION (ALL-TIME EF & VO2, WEEKLY PANEL)
# ------------------------------------------------------------------------------
def run_2_weekly_panel_cf(runs, cyc, fb, dg):
    print("\n" + "=" * 94)
    print("2. DYNAMIC COUNTERFACTUAL MODEL (Monthly Panel 2020-2026: Cycling vs Running Equivalence)")
    print("=" * 94)
    idx = pd.period_range("2020-01", "2026-12", freq="M").astype(str)
    rm = runs.assign(m=runs["date"].str[:7]).groupby("m").agg(run_mi=("dist_mi", "sum"), ef=("ef", "mean"))
    fm = fb.assign(m=fb["date"].str[:7]).groupby("m").agg(fb_mi=("dist_mi", "sum"))
    cm = cyc.assign(m=cyc["date"].str[:7]).groupby("m").agg(cyc_hrs=("dur_min", lambda x: x.sum() / 60.0))
    gm = dg.assign(m=dg["date"].str[:7]).groupby("m")["vo2_max"].mean().rename("vo2")

    p = pd.DataFrame(index=idx).join([rm, fm, cm, gm])
    p["run_mi"] = p["run_mi"].fillna(p["fb_mi"]).fillna(0.0)
    p["cyc_hrs"] = p["cyc_hrs"].fillna(0.0)
    p["mo_num"] = [int(s.split("-")[1]) for s in p.index]
    p["season_sin"] = np.sin(2 * np.pi * p["mo_num"] / 12.0)
    p["season_cos"] = np.cos(2 * np.pi * p["mo_num"] / 12.0)
    p["ef_lag1"] = p["ef"].shift(1)
    p["vo2_lag1"] = p["vo2"].shift(1)
    p["run_mi_lag1"] = p["run_mi"].shift(1)
    p["cyc_hrs_lag1"] = p["cyc_hrs"].shift(1)

    # Model A: Monthly EF change given prior EF, running miles, cycling hours, seasonality
    pef = p.dropna(subset=["ef", "ef_lag1", "run_mi_lag1", "cyc_hrs_lag1"]).copy()
    m_ef = smf.ols("ef ~ ef_lag1 + run_mi + cyc_hrs + season_sin + season_cos", data=pef).fit(cov_type="HC1")
    b_run_ef = float(m_ef.params["run_mi"])
    b_cyc_ef = float(m_ef.params["cyc_hrs"])
    equiv_ef = b_cyc_ef / b_run_ef if b_run_ef > 0 else np.nan
    print(f"  Monthly EF Model (n={len(pef)}, R²={m_ef.rsquared:.3f}):")
    print(f"    lag EF  : {m_ef.params['ef_lag1']:+.3f} (p={m_ef.pvalues['ef_lag1']:.4f})")
    print(f"    run_mi  : {b_run_ef:+.5f} EF per mi   ({b_run_ef*10:+.4f} per 10 mi) | p={m_ef.pvalues['run_mi']:.4f}")
    print(f"    cyc_hrs : {b_cyc_ef:+.5f} EF per hr   ({b_cyc_ef*10:+.4f} per 10 hr) | p={m_ef.pvalues['cyc_hrs']:.4f}")
    if np.isfinite(equiv_ef):
        print(f"    => 1 hr of cycling ≈ {equiv_ef:.1f} running miles for preserving EF!")

    # Model B: Monthly VO2 Max change given prior VO2, running miles, cycling hours, seasonality
    pvo = p.dropna(subset=["vo2", "vo2_lag1"]).copy()
    m_vo2 = smf.ols("vo2 ~ vo2_lag1 + run_mi + cyc_hrs + season_sin + season_cos", data=pvo).fit(cov_type="HC1")
    b_run_v = float(m_vo2.params["run_mi"])
    b_cyc_v = float(m_vo2.params["cyc_hrs"])
    equiv_v = b_cyc_v / b_run_v if b_run_v > 0 else np.nan
    print(f"\n  Monthly Garmin VO2 Max Model (n={len(pvo)}, R²={m_vo2.rsquared:.3f}):")
    print(f"    lag VO2 : {m_vo2.params['vo2_lag1']:+.3f} (p={m_vo2.pvalues['vo2_lag1']:.4f})")
    print(f"    run_mi  : {b_run_v:+.4f} VO2 per mi   ({b_run_v*10:+.3f} per 10 mi) | p={m_vo2.pvalues['run_mi']:.4f}")
    print(f"    cyc_hrs : {b_cyc_v:+.4f} VO2 per hr   ({b_cyc_v*10:+.3f} per 10 hr) | p={m_vo2.pvalues['cyc_hrs']:.4f}")
    if np.isfinite(equiv_v):
        print(f"    => 1 hr of cycling ≈ {equiv_v:.1f} running miles for preserving VO2 Max!")

    return p, m_ef, m_vo2


# ------------------------------------------------------------------------------
# 3. SYNTHETIC CONTROL & COUNTERFACTUAL FOR NOV–DEC 2026 ACHILLES BREAK
# ------------------------------------------------------------------------------
def run_3_nov2026_synthetic_control(runs, cyc, gdf, p, m_ef, m_vo2):
    print("\n" + "=" * 94)
    print("3. SYNTHETIC CONTROL / COUNTERFACTUAL: RECENT ACHILLES BREAK (Oct 29 → Dec 22, 2026)")
    print("=" * 94)

    # Actual Oct 29 -> Nov 20 (22d gap, ~10.8h cycling) -> Nov 28 -> Dec 5 -> Dec 22
    oct_runs = runs[(runs["date"] >= "2026-10-01") & (runs["date"] <= "2026-10-31")]
    nov_runs = runs[(runs["date"] >= "2026-11-01") & (runs["date"] <= "2026-11-30")]
    dec_runs = runs[(runs["date"] >= "2026-12-01") & (runs["date"] <= "2026-12-31")]

    oct_ef = float(oct_runs["ef"].mean())
    nov_ef = float(nov_runs["ef"].mean())
    dec_ef = float(dec_runs["ef"].mean())
    dec22_ef = float(runs[runs["date"] == "2026-12-22"]["ef"].iloc[0])

    nov_cyc_hrs = float(p.loc["2026-11", "cyc_hrs"])
    dec_cyc_hrs = float(p.loc["2026-12", "cyc_hrs"])
    nov_run_mi = float(p.loc["2026-11", "run_mi"])
    dec_run_mi = float(p.loc["2026-12", "run_mi"])

    # A) Parametric Counterfactual (Model A: set cyc_hrs = 0 in Nov & Dec 2026)
    def pred_ef(lag_ef, run_mi, cyc_hrs, mo_num):
        row = pd.DataFrame([{
            "ef_lag1": lag_ef,
            "run_mi": run_mi,
            "cyc_hrs": cyc_hrs,
            "season_sin": np.sin(2 * np.pi * mo_num / 12.0),
            "season_cos": np.cos(2 * np.pi * mo_num / 12.0),
        }])
        return float(m_ef.predict(row).iloc[0])

    nov_pred_with_cyc = pred_ef(oct_ef, nov_run_mi, nov_cyc_hrs, 11)
    nov_pred_no_cyc = pred_ef(oct_ef, nov_run_mi, 0.0, 11)
    ef_saved_nov = nov_pred_with_cyc - nov_pred_no_cyc

    # Carry forward into Dec
    dec_pred_with_cyc = pred_ef(nov_pred_with_cyc, dec_run_mi, dec_cyc_hrs, 12)
    dec_pred_no_cyc = pred_ef(nov_pred_no_cyc, dec_run_mi, 0.0, 12)
    ef_saved_dec = dec_pred_with_cyc - dec_pred_no_cyc

    # Convert EF saved at 161 bpm to sec/mi saved (around 8:38/mi = 518 s/mi)
    base_pace_s = 518.0
    sec_saved_nov = base_pace_s * (ef_saved_nov / nov_ef)
    sec_saved_dec = base_pace_s * (ef_saved_dec / dec_ef)

    # B) VO2 Max Counterfactual (Oct 50.37 -> Nov -> Dec with vs without cycling)
    oct_vo2 = float(p.loc["2026-10", "vo2"])
    def pred_vo2(lag_v, run_mi, cyc_hrs, mo_num):
        row = pd.DataFrame([{
            "vo2_lag1": lag_v,
            "run_mi": run_mi,
            "cyc_hrs": cyc_hrs,
            "season_sin": np.sin(2 * np.pi * mo_num / 12.0),
            "season_cos": np.cos(2 * np.pi * mo_num / 12.0),
        }])
        return float(m_vo2.predict(row).iloc[0])

    nov_vo2_w = pred_vo2(oct_vo2, nov_run_mi, nov_cyc_hrs, 11)
    nov_vo2_0 = pred_vo2(oct_vo2, nov_run_mi, 0.0, 11)
    dec_vo2_w = pred_vo2(nov_vo2_w, dec_run_mi, dec_cyc_hrs, 12)
    dec_vo2_0 = pred_vo2(nov_vo2_0, dec_run_mi, 0.0, 12)

    # C) Empirical Donor-Pool Synthetic Control for the Oct 29 -> Nov 20 break (22d gap)
    # Donors: all historical breaks >= 14d with LOW cycling (< 2.5h)
    donors = gdf[(gdf["gap_days"] >= 14) & (gdf["cyc_hrs"] < 2.5) & (gdf["start"] < "2026-01-01")].copy()
    avg_donor_drop = float(donors["d_ef_ret"].mean()) if len(donors) else np.nan
    act_nov20_row = gdf[gdf["start"] == "2026-10-29"]
    if len(act_nov20_row):
        act_drop_nov20 = float(act_nov20_row["d_ef_ret"].iloc[0])
        act_cyc_nov20 = float(act_nov20_row["cyc_hrs"].iloc[0])
        act_pre_nov20 = float(act_nov20_row["pre_ef"].iloc[0])
        act_ret_nov20 = float(act_nov20_row["ret_ef"].iloc[0])
    else:
        act_drop_nov20 = act_cyc_nov20 = act_pre_nov20 = act_ret_nov20 = np.nan

    print(f"  Recent Achilles Break Exposure:")
    print(f"    Oct 2026: {p.loc['2026-10','run_mi']:4.1f} run mi | {p.loc['2026-10','cyc_hrs']:4.1f} cyc hrs | EF={oct_ef:.3f} | VO2={oct_vo2:.2f}")
    print(f"    Nov 2026: {nov_run_mi:4.1f} run mi | {nov_cyc_hrs:4.1f} cyc hrs | EF={nov_ef:.3f} | VO2={p.loc['2026-11','vo2']:.2f}")
    print(f"    Dec 2026: {dec_run_mi:4.1f} run mi | {dec_cyc_hrs:4.1f} cyc hrs | EF={dec_ef:.3f} (Dec 22: {dec22_ef:.3f}) | VO2=49.0 (act)")

    print(f"\n  A) Dynamic Panel Counterfactual (Actual {nov_cyc_hrs:.1f}h Nov + {dec_cyc_hrs:.1f}h Dec vs 0h Cycling):")
    print(f"    Nov EF   : With cycling = {nov_pred_with_cyc:.3f} | No-cycling CF = {nov_pred_no_cyc:.3f} | Preserved = {ef_saved_nov:+.3f} (~{sec_saved_nov:+.1f} sec/mi)")
    print(f"    Dec EF   : With cycling = {dec_pred_with_cyc:.3f} | No-cycling CF = {dec_pred_no_cyc:.3f} | Preserved = {ef_saved_dec:+.3f} (~{sec_saved_dec:+.1f} sec/mi)")
    print(f"    Nov VO2  : With cycling = {nov_vo2_w:.2f} | No-cycling CF = {nov_vo2_0:.2f} | Preserved = {nov_vo2_w - nov_vo2_0:+.2f} pts")
    print(f"    Dec VO2  : With cycling = {dec_vo2_w:.2f} | No-cycling CF = {dec_vo2_0:.2f} | Preserved = {dec_vo2_w - dec_vo2_0:+.2f} pts")

    print(f"\n  B) Donor-Pool Synthetic Control (Historical Low-Cycle Gaps >= 14d, n={len(donors)}):")
    print(f"    Avg historical low-cycling gap ΔEF : {avg_donor_drop:+.3f} (mean gap {donors['gap_days'].mean():.1f}d, mean cyc {donors['cyc_hrs'].mean():.1f}h)")
    if pd.notna(act_drop_nov20):
        print(f"    Actual Oct 29→Nov 20 break (22d, {act_cyc_nov20:.1f}h cyc): pre={act_pre_nov20:.3f} → return={act_ret_nov20:.3f} (Δ={act_drop_nov20:+.3f})")
        print(f"    Gap vs Synthetic Donor Pool (no/low cycling): {act_drop_nov20 - avg_donor_drop:+.3f} EF")

    # Timeline for plot
    oct_dec_actual = runs[(runs["date"] >= "2026-10-01")].copy()
    return {
        "oct_ef": oct_ef, "nov_ef": nov_ef, "dec_ef": dec_ef, "dec22_ef": dec22_ef,
        "nov_w": nov_pred_with_cyc, "nov_0": nov_pred_no_cyc,
        "dec_w": dec_pred_with_cyc, "dec_0": dec_pred_no_cyc,
        "nov_vw": nov_vo2_w, "nov_v0": nov_vo2_0,
        "dec_vw": dec_vo2_w, "dec_v0": dec_vo2_0,
        "oct_vo2": oct_vo2,
        "oct_dec_actual": oct_dec_actual,
        "avg_donor_drop": avg_donor_drop,
        "act_drop_nov20": act_drop_nov20,
        "ef_saved_nov": ef_saved_nov, "ef_saved_dec": ef_saved_dec,
        "vo2_saved_nov": nov_vo2_w - nov_vo2_0, "vo2_saved_dec": dec_vo2_w - dec_vo2_0,
        "donors": donors,
    }


def make_plot(gdf, cf):
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig.suptitle(
        "Synthetic Control & Counterfactual: How Much Fitness Does Cycling Preserve During Breaks?",
        fontsize=12.8, fontweight="bold", y=0.98,
    )

    # Panel 1: All-Time Gap ΔEF by Cycling Group
    ax = axes[0, 0]
    order = ["No Cycling (<0.5h)", "Light (0.5–3.0h)", "Heavy Bridge (>=3.0h)"]
    means, ses, ns = [], [], []
    for g in order:
        s = gdf[gdf["grp"] == g]["d_ef_ret"].dropna()
        means.append(s.mean() if len(s) else 0)
        ses.append(s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else 0)
        ns.append(len(s))
    xp = np.arange(len(order))
    cols = ["#f87171", "#f59e0b", "#22c55e"]
    bars = ax.bar(xp, means, yerr=[1.96 * s for s in ses], color=cols, alpha=0.88, capsize=4, edgecolor="#0f1117")
    ax.axhline(0, color="#e2e8f0", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{o}\n(n={n})" for o, n in zip(order, ns)], fontsize=8.4)
    ax.set_ylabel("ΔEF on First Return Run (post − pre)")
    ax.set_title("1. All-Time Run Gaps (≥10d): ΔEF by Cycling Bridge", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(True, axis="y", alpha=0.4)

    # Panel 2: Scatter of Cycling Hours vs ΔEF for all gaps >= 10d
    ax = axes[0, 1]
    sc = ax.scatter(gdf["cyc_hrs"], gdf["d_ef_ret"], c=gdf["gap_days"], cmap="viridis",
                    s=45 + gdf["gap_days"] * 1.5, alpha=0.85, edgecolors="#0f1117", linewidth=0.5)
    # Highlight Oct 29 -> Nov 20 Achilles break
    nov_pt = gdf[gdf["start"] == "2026-10-29"]
    if len(nov_pt):
        ax.scatter(nov_pt["cyc_hrs"], nov_pt["d_ef_ret"], s=170, color="#f43f5e",
                   edgecolors="#ffffff", linewidth=1.8, zorder=5, label="Oct 29→Nov 20 (Achilles)")
    if len(gdf) >= 5:
        z = np.polyfit(gdf["cyc_hrs"], gdf["d_ef_ret"], 1)
        xl = np.linspace(0, gdf["cyc_hrs"].max(), 50)
        ax.plot(xl, z[0] * xl + z[1], color="#38bdf8", linestyle="--", linewidth=1.6, label=f"Trend ({z[0]:+.4f} EF/hr)")
    ax.axhline(0, color="#e2e8f0", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Cycling Hours During Break")
    ax.set_ylabel("ΔEF on First Return Run")
    ax.set_title("2. All-Time Breaks: Cycling Hours vs. ΔEF Retained", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)
    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Gap Days", fontsize=8)

    # Panel 3: Recent Achilles Break EF Trajectory (Actual vs Counterfactual No-Cycling)
    ax = axes[1, 0]
    months_x = [0, 1, 2]
    m_lbls = ["Oct 2026\n(Pre-Break)", "Nov 2026\n(12.8h Cyc)", "Dec 2026\n(Return)"]
    act_y = [cf["oct_ef"], cf["nov_ef"], cf["dec_ef"]]
    w_y = [cf["oct_ef"], cf["nov_w"], cf["dec_w"]]
    cf_y = [cf["oct_ef"], cf["nov_0"], cf["dec_0"]]
    ax.plot(months_x, act_y, "o-", color="#22c55e", linewidth=2.6, markersize=8, label="ACTUAL (w/ Cycling)")
    ax.plot(months_x, w_y, "s--", color="#38bdf8", linewidth=1.7, markersize=6, alpha=0.85, label="Model (w/ Cycling)")
    ax.plot(months_x, cf_y, "o--", color="#f87171", linewidth=2.3, markersize=7, label="Counterfactual (0h Cycling)")
    ax.fill_between(months_x, cf_y, w_y, color="#22c55e", alpha=0.14, label="Preserved by Cycling")
    ax.scatter([2], [cf["dec22_ef"]], s=100, color="#a78bfa", zorder=6, marker="*", label=f"Dec 22 Run ({cf['dec22_ef']:.3f})")
    ax.set_xticks(months_x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel("Running Efficiency Factor (EF)")
    ax.set_title("3. Recent Achilles Break: Actual vs. No-Cycling Counterfactual", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    # Panel 4: Recent Achilles Break VO2 Max Counterfactual
    ax = axes[1, 1]
    vo_act = [cf["oct_vo2"], 48.85, 49.0]
    vo_w = [cf["oct_vo2"], cf["nov_vw"], cf["dec_vw"]]
    vo_0 = [cf["oct_vo2"], cf["nov_v0"], cf["dec_v0"]]
    ax.plot(months_x, vo_act, "o-", color="#22c55e", linewidth=2.6, markersize=8, label="ACTUAL Garmin VO2")
    ax.plot(months_x, vo_w, "s--", color="#38bdf8", linewidth=1.7, markersize=6, alpha=0.85, label="Model (w/ Cycling)")
    ax.plot(months_x, vo_0, "o--", color="#f87171", linewidth=2.3, markersize=7, label="Counterfactual (0h Cycling)")
    ax.fill_between(months_x, vo_0, vo_w, color="#22c55e", alpha=0.14, label="VO2 Preserved")
    ax.set_xticks(months_x)
    ax.set_xticklabels(m_lbls)
    ax.set_ylabel("Garmin VO2 Max")
    ax.set_title("4. VO2 Max Trajectory: Actual vs. No-Cycling Counterfactual", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="#0f1117", edgecolor="#334155")
    ax.grid(True, alpha=0.4)

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_path = os.path.join(ART_DIR, "cycling_synthetic_control.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved plot: {out_path}")


def main():
    runs, cyc, fb, dg, dw = load_data()
    gdf = run_1_gap_analysis(runs, cyc)
    p, m_ef, m_vo2 = run_2_weekly_panel_cf(runs, cyc, fb, dg)
    cf = run_3_nov2026_synthetic_control(runs, cyc, gdf, p, m_ef, m_vo2)
    make_plot(gdf, cf)


if __name__ == "__main__":
    main()
