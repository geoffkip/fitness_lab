#!/usr/bin/env python3
"""Run 4 deep analytics suites across health.db + live Google Health API:
1. Multi-Day Intra-Day Stress, Vagal Cooldown & 5-min Sleep HRV Architecture
2. Macroscope Meal Timing & Macro-to-Sleep Causal Impact
3. Multi-Year Running Economy (Efficiency Factor) & Race Readiness (2019-2026)
4. 3-Device Sensor Fusion (WHOOP vs Pixel Watch 4) & Nocturnal SpO2 Audit
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import json
import os
import sqlite3
import sys
import urllib.parse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

from fitness_health.ingestion.sync_health import _get_google_token, http_get_json
from fitness_health.modeling.train_shap_models import load_daily_panel

np.random.seed(42)

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("modeling", "run_deep_analytics_4")
os.makedirs(ART_DIR, exist_ok=True)


# ==============================================================================
# 1. Intra-Day Stress, Vagal Cooldown & 5-Min Sleep HRV Architecture
# ==============================================================================
def run_intraday_stress_hrv(conn: sqlite3.Connection) -> dict:
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))

    # A) Pull up to 60 pages of ~2s HR (~60,000 samples -> ~2-3 recent days)
    hr_rows = []
    page_token = None
    for _ in range(65):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=1000"
        if page_token:
            url += f"&pageToken={urllib.parse.quote(page_token)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        for p in pts:
            hr = p.get("heartRate", {})
            st = hr.get("sampleTime", {})
            phys = st.get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if phys and bpm is not None:
                dt_est = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
                hr_rows.append((dt_est, float(bpm)))
        page_token = resp.get("nextPageToken")
        if not page_token:
            break

    hr_df = pd.DataFrame(hr_rows, columns=["ts", "bpm"]).sort_values("ts").reset_index(drop=True)
    hr_df["date"] = hr_df["ts"].dt.strftime("%Y-%m-%d")
    hr_df["minute"] = hr_df["ts"].dt.floor("1min")
    hr_df["hour"] = hr_df["ts"].dt.hour

    # Exclude workout intervals from activities
    acts = pd.read_sql_query("SELECT date, start_time, end_time FROM activities WHERE date >= ?", conn, params=(hr_df["date"].min(),))
    w_wins = []
    for _, a in acts.iterrows():
        if pd.notna(a["start_time"]) and pd.notna(a["end_time"]):
            s = datetime.fromisoformat(str(a["start_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None) - timedelta(minutes=5)
            e = datetime.fromisoformat(str(a["end_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None) + timedelta(minutes=5)
            w_wins.append((s, e))

    m_df = hr_df.groupby("minute")["bpm"].mean().reset_index()
    m_df["is_w"] = m_df["minute"].apply(lambda t: any(s <= t <= e for s, e in w_wins))
    m_nw = m_df[~m_df["is_w"]].copy()
    m_nw["hour"] = m_nw["minute"].dt.hour
    hourly_circadian = m_nw.groupby("hour")["bpm"].agg(["mean", "median", "count"]).reset_index()

    # Detect non-workout spikes (> day_daytime_mean + 1.5*std) and measure vagal cooldown half-life
    daytime = m_nw[(m_nw["hour"] >= 8) & (m_nw["hour"] <= 21)].set_index("minute")["bpm"]
    roll5 = daytime.rolling(5, min_periods=3).mean()
    thresh = float(daytime.mean() + 1.5 * daytime.std())
    base_day = float(daytime.median())

    spikes = []
    half_lives = []
    sorted_peaks = roll5[roll5 >= thresh].sort_values(ascending=False)
    for ts, pk_val in sorted_peaks.items():
        if all(abs((ts - p_ts).total_seconds()) >= 2700 for p_ts in spikes):
            spikes.append(ts)
            target_half = base_day + 0.5 * (pk_val - base_day)
            after = roll5[(roll5.index > ts) & (roll5.index <= ts + timedelta(minutes=45))]
            cooled = after[after <= target_half]
            if len(cooled) > 0:
                hl_min = (cooled.index[0] - ts).total_seconds() / 60.0
                half_lives.append(hl_min)

    # B) Pull 3 pages of 5-min sleep HRV (RMSSD + LF/HF power)
    hrv_rows = []
    pt2 = None
    for _ in range(4):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate-variability/dataPoints?pageSize=1000"
        if pt2:
            url += f"&pageToken={urllib.parse.quote(pt2)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        for p in pts:
            hv = p.get("heartRateVariability", {})
            st = hv.get("sampleTime", {}).get("physicalTime")
            rmssd = hv.get("rootMeanSquareOfSuccessiveDifferencesMilliseconds")
            meta = hv.get("metadata", {})
            lf = meta.get("lowFrequencyPower")
            hf = meta.get("highFrequencyPower")
            if st and rmssd is not None:
                dt_est = datetime.fromisoformat(st.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
                # Assign night date (if hour >= 20, assign next day's morning)
                n_date = (dt_est + timedelta(hours=4)).strftime("%Y-%m-%d")
                hrv_rows.append((n_date, dt_est, float(rmssd), float(lf) if lf else np.nan, float(hf) if hf else np.nan))
        pt2 = resp.get("nextPageToken")
        if not pt2:
            break

    hv_df = pd.DataFrame(hrv_rows, columns=["date", "ts", "rmssd", "lf", "hf"]).sort_values("ts")
    hv_df["lf_hf"] = hv_df["lf"] / hv_df["hf"].replace(0, np.nan)

    # Split each night into 1st half vs 2nd half
    night_stats = []
    for d, grp in hv_df.groupby("date"):
        if len(grp) < 20:
            continue
        mid = len(grp) // 2
        night_stats.append({
            "date": d,
            "rmssd_1st_half": grp.iloc[:mid]["rmssd"].mean(),
            "rmssd_2nd_half": grp.iloc[mid:]["rmssd"].mean(),
            "lf_hf_median": grp["lf_hf"].median(),
            "n_windows": len(grp),
        })
    ns_df = pd.DataFrame(night_stats)
    whoop = pd.read_sql_query("SELECT date, recovery_score, rhr_bpm FROM daily_whoop", conn)
    ns_m = ns_df.merge(whoop, on="date", how="inner").dropna()

    r_1st = float(pearsonr(ns_m["rmssd_1st_half"], ns_m["recovery_score"])[0]) if len(ns_m) >= 5 else np.nan
    r_2nd = float(pearsonr(ns_m["rmssd_2nd_half"], ns_m["recovery_score"])[0]) if len(ns_m) >= 5 else np.nan
    r_lfhf = float(pearsonr(ns_m["lf_hf_median"], ns_m["recovery_score"])[0]) if len(ns_m) >= 5 else np.nan

    return {
        "hr_samples_pulled": int(len(hr_df)),
        "hr_date_range": f"{hr_df['date'].min()} to {hr_df['date'].max()}",
        "daytime_nonworkout_mean_bpm": round(float(daytime.mean()), 1),
        "spike_threshold_bpm": round(thresh, 1),
        "n_nonworkout_spikes_detected": int(len(spikes)),
        "median_vagal_cooldown_half_life_min": round(float(np.median(half_lives)), 1) if half_lives else None,
        "sleep_hrv_nights_analyzed": int(len(ns_m)),
        "sleep_hrv_1st_half_mean_ms": round(float(ns_m["rmssd_1st_half"].mean()), 1) if len(ns_m) else None,
        "sleep_hrv_2nd_half_mean_ms": round(float(ns_m["rmssd_2nd_half"].mean()), 1) if len(ns_m) else None,
        "corr_1st_half_hrv_vs_recovery": round(r_1st, 3) if not np.isnan(r_1st) else None,
        "corr_2nd_half_hrv_vs_recovery": round(r_2nd, 3) if not np.isnan(r_2nd) else None,
        "corr_lf_hf_vs_recovery": round(r_lfhf, 3) if not np.isnan(r_lfhf) else None,
        "hourly_circadian_df": hourly_circadian,
        "ns_df": ns_m,
    }


# ==============================================================================
# 2. Macroscope Meal Timing & Macro-to-Sleep Causal Analysis
# ==============================================================================
def run_nutrition_timing(conn: sqlite3.Connection, df_daily: pd.DataFrame) -> dict:
    nut = pd.read_sql_query("""
        SELECT date, logged_at, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs WHERE source='macroscope' AND logged_at IS NOT NULL
    """, conn)
    nut["dt"] = pd.to_datetime(nut["logged_at"], errors="coerce")
    nut["hr_float"] = nut["dt"].dt.hour + nut["dt"].dt.minute / 60.0
    nut["is_dinner"] = nut["hr_float"] >= 17.0

    daily_n = nut.groupby("date").agg(
        total_kcal=("calories", "sum"),
        total_protein=("protein_g", "sum"),
        total_sodium=("sodium_mg", "sum"),
        last_meal_hr=("hr_float", "max"),
        any_after_8pm=("is_after_8pm", "max"),
        dinner_kcal=("calories", lambda s: s[nut.loc[s.index, "is_dinner"]].sum()),
        dinner_protein=("protein_g", lambda s: s[nut.loc[s.index, "is_dinner"]].sum()),
        dinner_sodium=("sodium_mg", lambda s: s[nut.loc[s.index, "is_dinner"]].sum()),
    ).reset_index()

    # Merge with NEXT morning's recovery/RHR/HRV/deep_min/resp_rate
    w = df_daily[["date", "day_strain", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "respiratory_rate", "sleep_hrs"]].copy()
    w = w.sort_values("date").reset_index(drop=True)
    for col in ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "respiratory_rate", "sleep_hrs"]:
        w[f"next_{col}"] = w[col].shift(-1)

    m = daily_n.merge(w, on="date", how="inner").dropna(subset=["next_rhr_bpm", "next_hrv_rmssd_ms", "day_strain", "next_sleep_hrs"]).reset_index(drop=True)

    late = m[m["any_after_8pm"] == 1]
    early = m[m["any_after_8pm"] == 0]

    # Controlled Ridge regression for effect of last_meal_hr & dinner_sodium (per SD) controlling for day_strain & next_sleep_hrs
    feats = ["last_meal_hr", "dinner_sodium", "dinner_protein", "total_kcal", "day_strain", "next_sleep_hrs"]
    sub_reg = m[feats + ["next_rhr_bpm", "next_hrv_rmssd_ms", "next_respiratory_rate", "next_recovery_score"]].dropna()
    X_raw = sub_reg[feats].values
    X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
    effects = {}
    for tgt in ["next_rhr_bpm", "next_hrv_rmssd_ms", "next_respiratory_rate", "next_recovery_score"]:
        mod = Ridge(alpha=5.0).fit(X_std, sub_reg[tgt].values)
        effects[tgt] = {feats[i]: round(float(mod.coef_[i]), 3) for i in range(4)}

    return {
        "n_macroscope_days_matched": int(len(m)),
        "after_8pm_days": int(len(late)),
        "before_8pm_days": int(len(early)),
        "after_8pm_vs_before_8pm": {
            "next_rhr_bpm": [round(float(late["next_rhr_bpm"].mean()), 2), round(float(early["next_rhr_bpm"].mean()), 2)],
            "next_hrv_ms": [round(float(late["next_hrv_rmssd_ms"].mean()), 1), round(float(early["next_hrv_rmssd_ms"].mean()), 1)],
            "next_resp_rpm": [round(float(late["next_respiratory_rate"].mean()), 2), round(float(early["next_respiratory_rate"].mean()), 2)],
            "next_recovery_pct": [round(float(late["next_recovery_score"].mean()), 1), round(float(early["next_recovery_score"].mean()), 1)],
        },
        "controlled_1sd_effects": effects,
        "m_df": m,
    }


# ==============================================================================
# 3. Multi-Year Running Economy (Efficiency Factor) & Race Readiness (2019-2026)
# ==============================================================================
def run_running_economy(conn: sqlite3.Connection) -> dict:
    runs = pd.read_sql_query("""
        SELECT date, distance_km, duration_min, avg_pace_min_per_mi AS pace, avg_hr, max_hr
        FROM activities
        WHERE source='garmin' AND activity_type='running'
          AND distance_km >= 1.5 AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
        ORDER BY date
    """, conn)
    runs["dt"] = pd.to_datetime(runs["date"])
    runs["year"] = runs["dt"].dt.year
    runs["month"] = runs["dt"].dt.month
    runs["season"] = runs["month"].map(lambda m: "Winter" if m in (12, 1, 2) else ("Spring" if m in (3, 4, 5) else ("Summer" if m in (6, 7, 8) else "Fall")))
    # Speed in meters/min = 1609.344 / pace_min_per_mi; Efficiency Factor EF = speed / avg_hr
    runs["speed_m_min"] = 1609.344 / runs["pace"]
    runs["ef"] = runs["speed_m_min"] / runs["avg_hr"]
    # Estimated pace at 155 bpm using EF
    runs["pace_at_155bpm"] = 1609.344 / (runs["ef"] * 155.0)

    by_year = runs.groupby("year").agg(
        n_runs=("ef", "count"),
        mean_ef=("ef", "mean"),
        mean_pace_155=("pace_at_155bpm", "mean"),
        mean_pace=("pace", "mean"),
        mean_hr=("avg_hr", "mean"),
    ).reset_index()

    by_season_recent = runs[runs["year"] >= 2024].groupby("season").agg(
        n_runs=("ef", "count"),
        mean_ef=("ef", "mean"),
        mean_pace_155=("pace_at_155bpm", "mean"),
    ).reset_index()

    r25_26 = runs[runs["year"] >= 2025]
    top_ef_25_26 = r25_26.nlargest(5, "ef")
    # Estimate 5K/10K/HM readiness from top-quartile 2025-2026 EF at threshold HR (~172 bpm)
    p75_ef = float(r25_26["ef"].quantile(0.75))
    thr_speed_m_min = p75_ef * 170.0  # ~threshold HR 170 bpm
    est_5k_min = 5000.0 / (thr_speed_m_min * 1.03)
    est_10k_min = 10000.0 / (thr_speed_m_min * 0.99)
    est_hm_min = 21097.5 / (thr_speed_m_min * 0.94)

    return {
        "total_garmin_runs": int(len(runs)),
        "ef_by_year": [
            {
                "year": int(r["year"]),
                "n_runs": int(r["n_runs"]),
                "mean_ef": round(float(r["mean_ef"]), 3),
                "pace_at_155bpm": round(float(r["mean_pace_155"]), 2),
                "mean_pace": round(float(r["mean_pace"]), 2),
            }
            for _, r in by_year.iterrows()
        ],
        "recent_seasonal_ef": [
            {"season": r["season"], "n": int(r["n_runs"]), "mean_ef": round(float(r["mean_ef"]), 3), "pace_at_155bpm": round(float(r["mean_pace_155"]), 2)}
            for _, r in by_season_recent.iterrows()
        ],
        "estimated_race_readiness_2025_26": {
            "p75_ef": round(p75_ef, 3),
            "est_5k_min": round(est_5k_min, 1),
            "est_10k_min": round(est_10k_min, 1),
            "est_hm_min": round(est_hm_min, 1),
        },
        "runs_df": runs,
        "by_year_df": by_year,
    }


# ==============================================================================
# 4. 3-Device Sensor Fusion & Nocturnal SpO2 Audit
# ==============================================================================
def run_sensor_fusion_spo2(conn: sqlite3.Connection, df_daily: pd.DataFrame, runs_df: pd.DataFrame) -> dict:
    ov = df_daily.dropna(subset=["rhr_bpm", "pixel_rhr", "hrv_rmssd_ms", "pixel_hrv_ms"]).copy()
    r_rhr = float(pearsonr(ov["rhr_bpm"], ov["pixel_rhr"])[0])
    r_hrv = float(pearsonr(ov["hrv_rmssd_ms"], ov["pixel_hrv_ms"])[0])
    ov_resp = ov.dropna(subset=["respiratory_rate", "pixel_resp_rate"])
    r_resp = float(pearsonr(ov_resp["respiratory_rate"], ov_resp["pixel_resp_rate"])[0]) if len(ov_resp) >= 10 else np.nan

    # Blended readiness vs WHOOP alone predicting running EF
    rm = runs_df.merge(
        df_daily[["date", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "pixel_rhr", "pixel_hrv_ms", "sleep_hrs"]],
        on="date", how="inner"
    ).dropna(subset=["recovery_score", "pixel_rhr", "pixel_hrv_ms", "ef"]).reset_index(drop=True)

    r_whoop_ef = float(pearsonr(rm["recovery_score"], rm["ef"])[0]) if len(rm) >= 15 else np.nan
    if len(rm) >= 20:
        split = int(0.7 * len(rm))
        X_w = rm[["recovery_score"]].values
        X_b = rm[["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "pixel_rhr", "pixel_hrv_ms", "sleep_hrs"]].values
        y = rm["ef"].values
        m_w = Ridge(alpha=5.0).fit(X_w[:split], y[:split])
        m_b = Ridge(alpha=10.0).fit(X_b[:split], y[:split])
        mae_w = float(np.mean(np.abs(y[split:] - m_w.predict(X_w[split:]))))
        mae_b = float(np.mean(np.abs(y[split:] - m_b.predict(X_b[split:]))))
    else:
        mae_w, mae_b = np.nan, np.nan

    # Nocturnal SpO2 audit
    spo2 = pd.read_sql_query("""
        SELECT date, COUNT(*) AS n_pts, MIN(value_num) AS spo2_min, AVG(value_num) AS spo2_mean,
               SUM(CASE WHEN value_num < 92.0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*) AS pct_below_92
        FROM google_data_points
        WHERE data_type='oxygen-saturation' AND value_num IS NOT NULL
        GROUP BY date
        HAVING n_pts >= 50
        ORDER BY date
    """, conn)
    sp_m = spo2.merge(df_daily[["date", "awake_min", "recovery_score", "deep_min"]], on="date", how="inner").dropna()
    r_sp_awake = float(pearsonr(sp_m["spo2_min"], sp_m["awake_min"])[0]) if len(sp_m) >= 10 else np.nan
    r_sp_rec = float(pearsonr(sp_m["spo2_mean"], sp_m["recovery_score"])[0]) if len(sp_m) >= 10 else np.nan

    return {
        "overlap_days_whoop_pixel": int(len(ov)),
        "corr_whoop_vs_pixel": {
            "rhr": round(r_rhr, 3),
            "hrv": round(r_hrv, 3),
            "resp_rate": round(r_resp, 3) if not np.isnan(r_resp) else None,
        },
        "mean_bias_pixel_minus_whoop": {
            "rhr_bpm": round(float((ov["pixel_rhr"] - ov["rhr_bpm"]).mean()), 2),
            "hrv_ms": round(float((ov["pixel_hrv_ms"] - ov["hrv_rmssd_ms"]).mean()), 2),
        },
        "run_ef_prediction_n": int(len(rm)),
        "corr_whoop_recovery_vs_ef": round(r_whoop_ef, 3) if not np.isnan(r_whoop_ef) else None,
        "test_ef_mae_whoop_only": round(mae_w, 4) if not np.isnan(mae_w) else None,
        "test_ef_mae_blended_3sensor": round(mae_b, 4) if not np.isnan(mae_b) else None,
        "spo2_nights_audited": int(len(sp_m)),
        "spo2_overall_mean_pct": round(float(sp_m["spo2_mean"].mean()), 2),
        "spo2_mean_nightly_min_pct": round(float(sp_m["spo2_min"].mean()), 2),
        "spo2_pct_readings_below_92": round(float(sp_m["pct_below_92"].mean()), 2),
        "corr_spo2_min_vs_awake_min": round(r_sp_awake, 3) if not np.isnan(r_sp_awake) else None,
        "corr_spo2_mean_vs_recovery": round(r_sp_rec, 3) if not np.isnan(r_sp_rec) else None,
        "ov_df": ov,
        "sp_df": sp_m,
    }


def make_charts(s1, s2, s3, s4):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: Circadian HR + Sleep HRV 1st vs 2nd Half + Nutrition Dinner Cutoff
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    hc = s1["hourly_circadian_df"]
    ax1.plot(hc["hour"], hc["mean"], "-o", color="#0f172a", linewidth=2, markersize=4, label="Non-Workout Mean")
    ax1.fill_between(hc["hour"], hc["mean"], hc["median"], color="#3b82f6", alpha=0.15)
    ax1.set_title("Circadian Non-Workout HR Curve\n(Pixel Watch 4)", fontweight="bold", fontsize=9)
    ax1.set_xlabel("Hour of Day (EST)"); ax1.set_ylabel("HR (bpm)")
    ax1.set_xticks(range(0, 24, 3))

    ns = s1["ns_df"]
    if len(ns) > 0:
        ax2.scatter(ns["rmssd_1st_half"], ns["rmssd_2nd_half"], c=ns["recovery_score"], cmap="RdYlGn", s=36, alpha=0.85, edgecolors="#334155", linewidth=0.4)
        lims = [min(ns["rmssd_1st_half"].min(), ns["rmssd_2nd_half"].min()) - 5, max(ns["rmssd_1st_half"].max(), ns["rmssd_2nd_half"].max()) + 5]
        ax2.plot(lims, lims, "--", color="#64748b", linewidth=1)
        ax2.set_title("Overnight HRV: 1st vs 2nd Half of Sleep\n(Colored by Recovery %)", fontweight="bold", fontsize=9)
        ax2.set_xlabel("1st Half RMSSD (ms)"); ax2.set_ylabel("2nd Half RMSSD (ms)")

    m_nut = s2["m_df"]
    e8 = m_nut[m_nut["any_after_8pm"] == 0]
    l8 = m_nut[m_nut["any_after_8pm"] == 1]
    labels = ["RHR (bpm)", "Resp Rate\n(rpm)", "HRV/10\n(ms)", "Recovery/10\n(%)"]
    vals_e = [e8["next_rhr_bpm"].mean(), e8["next_respiratory_rate"].mean(), e8["next_hrv_rmssd_ms"].mean() / 10.0, e8["next_recovery_score"].mean() / 10.0]
    vals_l = [l8["next_rhr_bpm"].mean(), l8["next_respiratory_rate"].mean(), l8["next_hrv_rmssd_ms"].mean() / 10.0, l8["next_recovery_score"].mean() / 10.0]
    x = np.arange(len(labels)); w = 0.35
    ax3.bar(x - w / 2, vals_e, w, label=f"Before 8 PM (n={len(e8)})", color="#10b981")
    ax3.bar(x + w / 2, vals_l, w, label=f"After 8 PM (n={len(l8)})", color="#ef4444", alpha=0.85)
    ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=8)
    ax3.set_title("Macroscope Meal Cutoff (8 PM)\nNext-Morning Biometrics", fontweight="bold", fontsize=9)
    ax3.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "deep4_stress_nutrition.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Running EF 2019-2026 + WHOOP vs Pixel HRV + SpO2 Min vs Awake
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.0))
    by_y = s3["by_year_df"]
    ax1.plot(by_y["year"], by_y["mean_ef"], "-o", color="#2563eb", linewidth=2.2)
    ax1.set_title("Garmin Running Efficiency Factor\n(Speed m/min ÷ Avg HR, 2019–2026)", fontweight="bold", fontsize=9)
    ax1.set_xlabel("Year"); ax1.set_ylabel("Efficiency Factor (m/min/bpm)")

    ov = s4["ov_df"]
    ax2.scatter(ov["hrv_rmssd_ms"], ov["pixel_hrv_ms"], s=14, alpha=0.5, color="#8b5cf6")
    lims2 = [min(ov["hrv_rmssd_ms"].min(), ov["pixel_hrv_ms"].min()), max(ov["hrv_rmssd_ms"].max(), ov["pixel_hrv_ms"].max())]
    ax2.plot(lims2, lims2, "--", color="#0f172a", linewidth=1)
    ax2.set_title(f"WHOOP vs Pixel Watch 4 HRV\n(r = {s4['corr_whoop_vs_pixel']['hrv']})", fontweight="bold", fontsize=9)
    ax2.set_xlabel("WHOOP HRV (ms)"); ax2.set_ylabel("Pixel Watch HRV (ms)")

    sp = s4["sp_df"]
    ax3.scatter(sp["spo2_min"], sp["awake_min"], s=24, alpha=0.7, color="#0ea5e9")
    ax3.set_title(f"Nocturnal Min SpO2 vs Awake Time\n(n={len(sp)} nights, r={s4['corr_spo2_min_vs_awake_min']})", fontweight="bold", fontsize=9)
    ax3.set_xlabel("Min SpO2 (%)"); ax3.set_ylabel("Awake Time (min)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "deep4_running_fusion_spo2.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    df_daily = load_daily_panel(conn)

    s1 = run_intraday_stress_hrv(conn)
    s2 = run_nutrition_timing(conn, df_daily)
    s3 = run_running_economy(conn)
    s4 = run_sensor_fusion_spo2(conn, df_daily, s3["runs_df"])
    make_charts(s1, s2, s3, s4)
    conn.close()

    out = {
        "1_Intraday_Stress_HRV": {k: v for k, v in s1.items() if not k.endswith("_df")},
        "2_Macroscope_Nutrition_Timing": {k: v for k, v in s2.items() if not k.endswith("_df")},
        "3_Running_Economy_2019_2026": {k: v for k, v in s3.items() if not k.endswith("_df")},
        "4_Sensor_Fusion_SpO2": {k: v for k, v in s4.items() if not k.endswith("_df")},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
