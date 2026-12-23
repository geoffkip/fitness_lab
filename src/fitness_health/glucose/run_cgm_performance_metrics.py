#!/usr/bin/env python3
"""
How Glucose Affects Running Performance & All Other Physiological Metrics
Using ALL 49 Dexcom Stelo CGM days (May-Jun 2025 + Jan 2026 + May 2026):
  1. Running Performance & Biomechanics (Pace, EF, Avg HR, Power, Cadence, GCT, Vertical Ratio)
  2. Other Physiological Metrics (WHOOP, Pixel Watch, Garmin) — both RAW and WITHIN-BLOCK (demeaned)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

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

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("glucose", "run_cgm_performance_metrics")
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
    cgm["gap_days"] = cgm["ts"].diff().dt.total_seconds().fillna(0) / 86400.0
    cgm["block"] = (cgm["gap_days"] > 7).cumsum() + 1

    dw = pd.read_sql("SELECT * FROM daily_whoop ORDER BY date", conn)
    dg = pd.read_sql("SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate, pixel_skin_temp_c, pixel_temp_dev_c FROM daily_google ORDER BY date", conn)
    gar = pd.read_sql("SELECT date, rhr_bpm AS gar_rhr, stress_avg, body_battery_high, body_battery_low FROM daily_garmin ORDER BY date", conn)
    runs = pd.read_sql("""
        SELECT date, source, start_time, duration_min, distance_km, avg_pace_min_per_mi, avg_hr, max_hr, avg_power_w, avg_cadence_spm, whoop_strain, raw_json
        FROM activities
        WHERE LOWER(activity_type) LIKE '%run%' OR LOWER(name) LIKE '%run%'
        ORDER BY date, start_time
    """, conn)
    conn.close()

    # Daily CGM summary
    daily = cgm.groupby("date").agg(
        block=("block", "first"),
        n_pts=("mgdl", "count"),
        mean_glu=("mgdl", "mean"),
        sd_glu=("mgdl", "std"),
        max_glu=("mgdl", "max"),
        pct_gt140=("mgdl", lambda s: 100 * (s > 140).mean()),
    ).reset_index()
    daily["cv_glu"] = 100 * daily["sd_glu"] / daily["mean_glu"]

    overnight = cgm[(cgm["hour"] >= 0) & (cgm["hour"] < 6)].groupby("date").agg(
        on_mean=("mgdl", "mean"),
        on_sd=("mgdl", "std"),
    ).reset_index()
    daily = daily.merge(overnight, on="date", how="left")
    daily_clean = daily[daily["n_pts"] >= 100].copy()

    # Previous day CGM shifted forward to date D
    prev_cgm = daily_clean[["date", "mean_glu", "cv_glu", "pct_gt140"]].copy()
    prev_cgm["date"] = (pd.to_datetime(prev_cgm["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    prev_cgm = prev_cgm.rename(columns={"mean_glu": "prev_mean_glu", "cv_glu": "prev_cv_glu", "pct_gt140": "prev_pct_gt140"})

    # ==========================================================================
    # 1. RUNNING PERFORMANCE & BIOMECHANICS
    # ==========================================================================
    print("=" * 80)
    print("1. GLUCOSE vs. RUNNING PERFORMANCE & BIOMECHANICS (ALL CGM DATA)")
    print("=" * 80)

    gar_runs = runs[runs["source"] == "garmin"].copy()
    run_rows = []
    for _, r in gar_runs.iterrows():
        if not r["start_time"]:
            continue
        st = pd.to_datetime(r["start_time"])
        et = st + pd.Timedelta(minutes=float(r["duration_min"]))
        pre = cgm[(cgm["ts"] >= st - pd.Timedelta(minutes=30)) & (cgm["ts"] < st)]["mgdl"]
        dur = cgm[(cgm["ts"] >= st) & (cgm["ts"] <= et)]["mgdl"]
        post = cgm[(cgm["ts"] > et) & (cgm["ts"] <= et + pd.Timedelta(minutes=60))]["mgdl"]
        day_row = daily_clean[daily_clean["date"] == r["date"]]
        if len(dur) >= 3 or len(day_row) == 1:
            raw_j = json.loads(r["raw_json"]) if r["raw_json"] else {}
            pace = r["avg_pace_min_per_mi"]
            hr = r["avg_hr"]
            ef = (1609.34 / pace) / hr if (pace and hr and pace > 0 and hr > 0) else np.nan
            run_rows.append({
                "date": r["date"],
                "dist_mi": (r["distance_km"] or 0) * 0.621371,
                "pace": pace,
                "avg_hr": hr,
                "max_hr": r["max_hr"],
                "ef_m_per_beat": ef,
                "power_w": r["avg_power_w"],
                "cadence_spm": r["avg_cadence_spm"],
                "gct_ms": raw_j.get("avgGroundContactTime"),
                "vert_ratio": raw_j.get("avgVerticalRatio"),
                "pre_30m_glu": pre.mean() if len(pre) >= 2 else np.nan,
                "intra_mean_glu": dur.mean() if len(dur) >= 3 else np.nan,
                "delta_run_glu": (dur.iloc[-1] - dur.iloc[0]) if len(dur) >= 3 else np.nan,
                "post_60m_glu": post.mean() if len(post) >= 2 else np.nan,
                "on_mean": day_row["on_mean"].iloc[0] if len(day_row) == 1 else np.nan,
                "day_mean_glu": day_row["mean_glu"].iloc[0] if len(day_row) == 1 else np.nan,
            })

    rdf = pd.DataFrame(run_rows)
    rdf = rdf.merge(prev_cgm, on="date", how="left")
    print(f"Total Garmin runs with CGM data: {len(rdf)} (intra-run CGM n={rdf['intra_mean_glu'].notna().sum()})")
    print(rdf[["date","dist_mi","pace","avg_hr","ef_m_per_beat","cadence_spm","gct_ms","pre_30m_glu","intra_mean_glu","delta_run_glu","on_mean"]].round(2).to_string(index=False))

    print("\nCorrelations: Glucose -> Running Performance & Mechanics:")
    g_feats = ["pre_30m_glu", "intra_mean_glu", "delta_run_glu", "on_mean", "prev_mean_glu", "prev_cv_glu"]
    r_outs = ["pace", "avg_hr", "ef_m_per_beat", "power_w", "cadence_spm", "gct_ms", "vert_ratio"]
    for gf in g_feats:
        for ro in r_outs:
            sub = rdf[[gf, ro]].dropna()
            if len(sub) >= 6 and sub[gf].std() > 0 and sub[ro].std() > 0:
                r_val, p_val = stats.pearsonr(sub[gf], sub[ro])
                if abs(r_val) >= 0.30 or p_val < 0.15:
                    print(f"  {gf:15s} vs {ro:14s}: r={r_val:+.3f} (p={p_val:.3f}, n={len(sub)})")

    # ==========================================================================
    # 2. OTHER PHYSIOLOGICAL METRICS (RAW + WITHIN-ERA DEMEANED)
    # ==========================================================================
    print("\n" + "=" * 80)
    print("2. GLUCOSE vs. ALL OTHER METRICS (RAW & WITHIN-SENSOR-ERA DEMEANED, n=45 days)")
    print("=" * 80)
    m = daily_clean.merge(dw, on="date", how="inner").merge(dg, on="date", how="left").merge(gar, on="date", how="left")

    # Demean within block (May-Jun 2025 vs Jan 2026) to remove era/illness baseline offset
    g_cols = ["mean_glu", "cv_glu", "on_mean", "pct_gt140"]
    m_cols = [
        "recovery_score", "hrv_rmssd_ms", "rhr_bpm", "day_strain",
        "sleep_duration_min", "deep_min", "rem_min", "sleep_efficiency_pct",
        "respiratory_rate", "skin_temp_c", "spo2_pct",
        "pixel_rhr", "pixel_hrv_ms", "steps", "pixel_temp_dev_c",
        "stress_avg", "body_battery_high", "body_battery_low"
    ]

    rows_all = []
    for gc in g_cols:
        for mc in m_cols:
            sub = m[["block", gc, mc]].dropna()
            if len(sub) < 12 or sub[gc].std() == 0 or sub[mc].std() == 0:
                continue
            r_raw, p_raw = stats.pearsonr(sub[gc], sub[mc])
            # Within-block demeaned
            sub_dm = sub.copy()
            sub_dm[gc] = sub_dm[gc] - sub_dm.groupby("block")[gc].transform("mean")
            sub_dm[mc] = sub_dm[mc] - sub_dm.groupby("block")[mc].transform("mean")
            if sub_dm[gc].std() > 0 and sub_dm[mc].std() > 0:
                r_within, p_within = stats.pearsonr(sub_dm[gc], sub_dm[mc])
            else:
                r_within, p_within = np.nan, np.nan
            if p_within < 0.15 or p_raw < 0.05:
                rows_all.append({
                    "glucose_metric": gc,
                    "physio_metric": mc,
                    "n": len(sub),
                    "r_raw": r_raw,
                    "p_raw": p_raw,
                    "r_within_era": r_within,
                    "p_within_era": p_within,
                })

    res_df = pd.DataFrame(rows_all).sort_values("p_within_era")
    print(res_df.round(3).to_string(index=False))

    # ==========================================================================
    # PLOTS
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    # Left: Pre-run / Intra-run Glucose vs Running Pace & EF
    sub_run = rdf[["pre_30m_glu", "ef_m_per_beat", "pace", "avg_hr"]].dropna()
    sc1 = axes[0].scatter(sub_run["pre_30m_glu"], sub_run["ef_m_per_beat"], c=sub_run["avg_hr"],
                          cmap="coolwarm", s=85, edgecolors="#e2e8f0", linewidths=0.7)
    m1, b1 = np.polyfit(sub_run["pre_30m_glu"], sub_run["ef_m_per_beat"], 1)
    xs1 = np.linspace(sub_run["pre_30m_glu"].min(), sub_run["pre_30m_glu"].max(), 50)
    axes[0].plot(xs1, m1 * xs1 + b1, color="#38bdf8", linewidth=2, linestyle="--")
    r_ef, p_ef = stats.pearsonr(sub_run["pre_30m_glu"], sub_run["ef_m_per_beat"])
    axes[0].set_xlabel("Pre-Run Glucose (-30m, mg/dL)")
    axes[0].set_ylabel("Running Efficiency Factor (m/beat)")
    axes[0].set_title(f"Pre-Run Glucose vs. Running Economy (n={len(sub_run)}, r={r_ef:+.3f}, p={p_ef:.3f})", fontweight="bold")
    c1 = plt.colorbar(sc1, ax=axes[0])
    c1.set_label("Run Avg HR (bpm)")
    axes[0].grid(alpha=0.3)

    # Right: Within-Era (Demeaned) Glucose Effects on Physiology
    top_w = res_df.dropna(subset=["r_within_era"]).head(10).sort_values("r_within_era")
    labels = [f"{r['glucose_metric']} → {r['physio_metric']}" for _, r in top_w.iterrows()]
    cols = ["#34d399" if v > 0 else "#f472b6" for v in top_w["r_within_era"]]
    axes[1].barh(range(len(top_w)), top_w["r_within_era"], color=cols, height=0.55)
    axes[1].axvline(0, color="#64748b", linestyle="--", linewidth=1)
    axes[1].set_yticks(range(len(top_w)))
    axes[1].set_yticklabels(labels, fontsize=8.5)
    axes[1].set_xlabel("Within-Era Partial Correlation (r, controlling for May-Jun 2025 vs Jan 2026)")
    axes[1].set_title("True Day-to-Day Glucose Associations (Era-Adjusted, n=45 days)", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    p_out = os.path.join(ART_DIR, "cgm_runs_and_within_era_metrics.png")
    plt.savefig(p_out, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {p_out}")


if __name__ == "__main__":
    main()
