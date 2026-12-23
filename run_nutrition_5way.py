#!/usr/bin/env python3
"""5-Way Nutrition Analytics across health.db:
1. Nutrition -> Running Performance (EF, Pace@155, Strain)
2. Nutrition -> Sleep (Duration, Deep, REM, Efficiency, Awake)
3. Nutrition -> Recovery (WHOOP Recovery Score, Green %)
4. Nutrition -> Heart Rate & Autonomics (RHR, HRV, Resp Rate)
5. Nutrition -> Run Form (Cadence, Stride, GCT, Vertical Oscillation, Vertical Ratio)
"""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def load_clean_daily_nutrition(conn: sqlite3.Connection) -> pd.DataFrame:
    # Prefer macroscope; supplement with clean non-duplicated google_health days (1200 <= kcal <= 4200)
    mac = pd.read_sql_query("""
        SELECT date, logged_at, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs WHERE source='macroscope'
    """, conn)
    gh = pd.read_sql_query("""
        SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, fiber_g, sugar_g, sodium_mg, is_after_8pm
        FROM nutrition_logs WHERE source='google_health'
    """, conn)
    # Deduplicate google_health exact duplicate items on same date/time/meal
    gh = gh.drop_duplicates(subset=["date", "logged_at", "meal_name", "calories"])

    def agg_nut(df_in, src_name):
        d = df_in.copy()
        d["dt"] = pd.to_datetime(d["logged_at"], errors="coerce")
        d["hr"] = d["dt"].dt.hour + d["dt"].dt.minute / 60.0
        g = d.groupby("date").agg(
            kcal=("calories", "sum"),
            protein_g=("protein_g", "sum"),
            carbs_g=("carbs_g", "sum"),
            fat_g=("fat_g", "sum"),
            fiber_g=("fiber_g", "sum"),
            sugar_g=("sugar_g", "sum"),
            sodium_mg=("sodium_mg", "sum"),
            after_8pm=("is_after_8pm", "max"),
            last_meal_hr=("hr", "max"),
            n_items=("calories", "count"),
        ).reset_index()
        g["nut_source"] = src_name
        return g[(g["kcal"] >= 1200) & (g["kcal"] <= 4200)]

    m_day = agg_nut(mac, "macroscope")
    g_day = agg_nut(gh, "google_health")
    g_day = g_day[~g_day["date"].isin(set(m_day["date"]))]
    comb = pd.concat([m_day, g_day], ignore_index=True).sort_values("date").reset_index(drop=True)
    comb["prot_pct"] = (comb["protein_g"] * 4.0 / comb["kcal"]) * 100.0
    comb["carb_pct"] = (comb["carbs_g"] * 4.0 / comb["kcal"]) * 100.0
    comb["fat_pct"] = (comb["fat_g"] * 9.0 / comb["kcal"]) * 100.0
    return comb


def load_runs_with_form(conn: sqlite3.Connection) -> pd.DataFrame:
    runs = pd.read_sql_query("""
        SELECT date, distance_km*0.621371 AS dist_mi, avg_pace_min_per_mi AS pace,
               avg_hr, avg_cadence_spm AS cadence, raw_json
        FROM activities
        WHERE source='garmin' AND activity_type='running'
          AND distance_km >= 1.5 AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
        ORDER BY date
    """, conn)
    def ex(rj):
        if not rj: return pd.Series([np.nan]*5)
        d = json.loads(rj)
        return pd.Series([d.get("avgStrideLength"), d.get("avgVerticalOscillation"), d.get("avgGroundContactTime"), d.get("avgVerticalRatio"), d.get("avgPower")])
    runs[["stride_cm", "vert_osc_cm", "gct_ms", "vert_ratio_pct", "power_w"]] = runs["raw_json"].apply(ex)
    runs["ef"] = (1609.344 / runs["pace"]) / runs["avg_hr"]
    runs["pace_at_155"] = 1609.344 / (runs["ef"] * 155.0)
    # Keep 1st/longest run per date
    return runs.sort_values(["date", "dist_mi"], ascending=[True, False]).drop_duplicates("date").drop(columns=["raw_json"])


def corr_table(df_in: pd.DataFrame, x_cols, y_cols) -> dict:
    res = {}
    for y in y_cols:
        res[y] = {}
        for x in x_cols:
            sub = df_in[[x, y]].dropna()
            if len(sub) >= 12 and sub[x].std() > 0 and sub[y].std() > 0:
                r, p = pearsonr(sub[x], sub[y])
                res[y][x] = {"r": round(float(r), 3), "p": round(float(p), 4), "n": int(len(sub))}
            else:
                res[y][x] = {"r": None, "p": None, "n": int(len(sub))}
    return res


def controlled_betas(df_in: pd.DataFrame, nut_cols, ctrl_cols, y_cols) -> dict:
    res = {}
    for y in y_cols:
        sub = df_in[nut_cols + ctrl_cols + [y]].dropna()
        if len(sub) < 20:
            res[y] = {}
            continue
        X = sub[nut_cols + ctrl_cols].values
        Xs = (X - X.mean(axis=0)) / np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
        mod = Ridge(alpha=5.0).fit(Xs, sub[y].values)
        res[y] = {nut_cols[i]: round(float(mod.coef_[i]), 3) for i in range(len(nut_cols))}
    return res


def main():
    conn = sqlite3.connect(DB_PATH)
    nut = load_clean_daily_nutrition(conn)
    runs = load_runs_with_form(conn)
    w = pd.read_sql_query("""
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, respiratory_rate,
               day_strain, sleep_duration_min/60.0 AS sleep_hrs, deep_min, rem_min,
               sleep_efficiency_pct, awake_min
        FROM daily_whoop ORDER BY date
    """, conn)
    g = pd.read_sql_query("SELECT date, pixel_rhr, pixel_hrv_ms FROM daily_google ORDER BY date", conn)
    conn.close()

    daily = w.merge(g, on="date", how="left").sort_values("date").reset_index(drop=True)
    # Next-day targets (night following nutrition date d)
    next_cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate", "sleep_hrs", "deep_min", "rem_min", "sleep_efficiency_pct", "awake_min", "pixel_rhr"]
    for c in next_cols:
        daily[f"next_{c}"] = daily[c].shift(-1)

    # Next-day runs (run on date d+1 fueled by nutrition on date d)
    runs_next = runs.copy()
    runs_next["prev_date"] = (pd.to_datetime(runs_next["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    runs_next = runs_next.drop(columns=["date"]).rename(columns={"prev_date": "date"})

    df_d = nut.merge(daily, on="date", how="inner")
    df_r_next = nut.merge(runs_next, on="date", how="inner").merge(daily[["date", "recovery_score", "sleep_hrs"]], on="date", how="left")
    df_r_same = nut.merge(runs, on="date", how="inner")

    nut_cols = ["kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "sugar_g", "sodium_mg", "last_meal_hr"]

    # 1. Sleep
    sleep_ys = ["next_sleep_hrs", "next_deep_min", "next_rem_min", "next_sleep_efficiency_pct", "next_awake_min"]
    sleep_corr = corr_table(df_d, nut_cols, sleep_ys)
    sleep_beta = controlled_betas(df_d, ["kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "sodium_mg", "last_meal_hr"], ["day_strain"], sleep_ys)

    # 2. Recovery & Heart Rate
    rec_hr_ys = ["next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_respiratory_rate", "next_pixel_rhr"]
    rec_hr_corr = corr_table(df_d, nut_cols, rec_hr_ys)
    rec_hr_beta = controlled_betas(df_d, ["kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "sodium_mg", "last_meal_hr"], ["day_strain", "next_sleep_hrs"], rec_hr_ys)

    # 3. Performance & Run Form (Prev-day nutrition -> Next-day run)
    perf_ys = ["ef", "pace_at_155", "pace", "avg_hr", "power_w"]
    form_ys = ["cadence", "stride_cm", "gct_ms", "vert_osc_cm", "vert_ratio_pct"]
    perf_corr = corr_table(df_r_next, nut_cols, perf_ys)
    form_corr = corr_table(df_r_next, nut_cols, form_ys)

    # Group comparisons (High vs Low splits)
    def split_comp(df_in, col, thresh, ys):
        hi = df_in[df_in[col] >= thresh]
        lo = df_in[df_in[col] < thresh]
        return {
            "n_hi": int(len(hi)), "n_lo": int(len(lo)),
            **{y: [round(float(hi[y].mean()), 2), round(float(lo[y].mean()), 2)] for y in ys if y in df_in.columns}
        }

    splits = {
        "protein_ge_115g_vs_lt115g_nextday": split_comp(df_d, "protein_g", 115, ["next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_deep_min"]),
        "sodium_ge_2800mg_vs_lt2800mg_nextday": split_comp(df_d, "sodium_mg", 2800, ["next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_respiratory_rate"]),
        "fiber_ge_28g_vs_lt28g_nextday": split_comp(df_d, "fiber_g", 28, ["next_recovery_score", "next_deep_min", "next_sleep_efficiency_pct"]),
        "carbs_ge_240g_vs_lt240g_nextday_run": split_comp(df_r_next, "carbs_g", 240, ["ef", "pace_at_155", "cadence", "gct_ms", "vert_ratio_pct"]),
        "kcal_ge_2400_vs_lt2400_nextday_run": split_comp(df_r_next, "kcal", 2400, ["ef", "pace_at_155", "stride_cm", "power_w"]),
    }

    # Charts
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: Controlled Beta Heatmap (Sleep, Recovery, HR) + High Sodium vs High Protein Split
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    x_lbls = ["kcal", "protein_g", "carbs_g", "fat_g", "fiber_g", "sodium_mg", "last_meal_hr"]
    y_lbls = ["next_sleep_hrs", "next_deep_min", "next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_respiratory_rate"]
    all_betas = {**sleep_beta, **rec_hr_beta}
    mat = np.array([[all_betas[y].get(x, 0.0) for x in x_lbls] for y in y_lbls])
    # Normalize each row by row max abs for color clarity while annotating raw beta
    mat_norm = mat / np.maximum(np.abs(mat).max(axis=1, keepdims=True), 1e-6)
    im = ax1.imshow(mat_norm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax1.set_xticks(range(len(x_lbls))); ax1.set_xticklabels(["Kcal", "Prot", "Carb", "Fat", "Fiber", "Sodium", "LastHr"], fontsize=8)
    ax1.set_yticks(range(len(y_lbls))); ax1.set_yticklabels(["Sleep (h)", "Deep (m)", "Recovery (%)", "RHR (bpm)", "HRV (ms)", "Resp (rpm)"], fontsize=8)
    for i in range(len(y_lbls)):
        for j in range(len(x_lbls)):
            ax1.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=7.5, color="#0f172a", fontweight="bold")
    ax1.set_title("Controlled Effect (+1 SD Nutrient, Adj. for Strain)\non Next-Night Sleep, Recovery & HR", fontweight="bold", fontsize=9.5)

    # Panel 2: High Sodium vs Low Sodium & High Protein vs Low Protein on Recovery
    cats = ["High Prot\n(>=115g)", "Low Prot\n(<115g)", "Low Sod\n(<2.8g)", "High Sod\n(>=2.8g)"]
    rec_vals = [
        splits["protein_ge_115g_vs_lt115g_nextday"]["next_recovery_score"][0],
        splits["protein_ge_115g_vs_lt115g_nextday"]["next_recovery_score"][1],
        splits["sodium_ge_2800mg_vs_lt2800mg_nextday"]["next_recovery_score"][1],
        splits["sodium_ge_2800mg_vs_lt2800mg_nextday"]["next_recovery_score"][0],
    ]
    rhr_vals = [
        splits["protein_ge_115g_vs_lt115g_nextday"]["next_rhr_bpm"][0],
        splits["protein_ge_115g_vs_lt115g_nextday"]["next_rhr_bpm"][1],
        splits["sodium_ge_2800mg_vs_lt2800mg_nextday"]["next_rhr_bpm"][1],
        splits["sodium_ge_2800mg_vs_lt2800mg_nextday"]["next_rhr_bpm"][0],
    ]
    bars = ax2.bar(range(4), rec_vals, color=["#10b981", "#94a3b8", "#3b82f6", "#ef4444"], alpha=0.88)
    for b, rv, rhr in zip(bars, rec_vals, rhr_vals):
        ax2.text(b.get_x() + b.get_width() / 2, rv + 1.2, f"{rv:.1f}%\n({rhr:.1f} bpm)", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(cats, fontsize=8)
    ax2.set_ylim(0, 92)
    ax2.set_title("Next-Morning Recovery & RHR by Protein / Sodium", fontweight="bold", fontsize=9.5)
    ax2.set_ylabel("Next-Morning Recovery (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "nut5_sleep_recovery_hr.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Pre-Run Nutrition -> Running Efficiency & Form
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    r_sub = df_r_next.dropna(subset=["carbs_g", "ef"])
    if len(r_sub) >= 5:
        sc1 = ax1.scatter(r_sub["carbs_g"], r_sub["ef"], c=r_sub["protein_g"], cmap="viridis", s=45, alpha=0.85, edgecolors="#0f172a", linewidth=0.5)
        plt.colorbar(sc1, ax=ax1, label="Prev-Day Protein (g)")
        m_lin, b_lin = np.polyfit(r_sub["carbs_g"], r_sub["ef"], 1)
        xs = np.linspace(r_sub["carbs_g"].min(), r_sub["carbs_g"].max(), 50)
        ax1.plot(xs, m_lin * xs + b_lin, "--", color="#ef4444", linewidth=1.6)
    ax1.set_title(f"Prev-Day Carbs vs Next-Day Run Efficiency (n={len(r_sub)})", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Previous-Day Carbs (g)"); ax1.set_ylabel("Efficiency Factor (Speed / Avg HR)")

    form_sub = df_r_next.dropna(subset=["kcal", "gct_ms", "cadence"])
    if len(form_sub) >= 5:
        ax2.scatter(form_sub["kcal"], form_sub["gct_ms"], s=45, color="#6366f1", alpha=0.8, label="Ground Contact Time (ms)")
        m2, b2 = np.polyfit(form_sub["kcal"], form_sub["gct_ms"], 1)
        xs2 = np.linspace(form_sub["kcal"].min(), form_sub["kcal"].max(), 50)
        ax2.plot(xs2, m2 * xs2 + b2, "--", color="#0f172a", linewidth=1.5)
    ax2.set_title(f"Prev-Day Calories vs Ground Contact Time (n={len(form_sub)})", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Previous-Day Calories (kcal)"); ax2.set_ylabel("Ground Contact Time (ms)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "nut5_performance_form.png"), dpi=150)
    plt.close(fig)

    out = {
        "n_clean_nutrition_days": int(len(nut)),
        "source_counts": nut["nut_source"].value_counts().to_dict(),
        "n_prev_day_nutrition_plus_run": int(len(df_r_next)),
        "n_same_day_nutrition_plus_run": int(len(df_r_same)),
        "1_sleep_correlations": sleep_corr,
        "1_sleep_controlled_betas": sleep_beta,
        "2_3_recovery_hr_correlations": rec_hr_corr,
        "2_3_recovery_hr_controlled_betas": rec_hr_beta,
        "4_performance_correlations": perf_corr,
        "5_run_form_correlations": form_corr,
        "high_vs_low_splits": splits,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
