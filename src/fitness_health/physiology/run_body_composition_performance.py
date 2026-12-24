#!/usr/bin/env python3
"""Body Composition (Weight & Body Fat %) vs. Running Performance & Physiology.

Analyzes 11 years of weight (2015-2026) and 7 years of body fat % (2019-2026)
paired with Garmin VO2 Max, running pace, running power (W/kg), Running Efficiency (EF),
WHOOP RHR/HRV/Recovery, and 28-day training/nutrition drivers.
"""

from __future__ import annotations

import json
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
ART_DIR = get_artifact_dir("physiology", "run_body_composition_performance")
os.makedirs(ART_DIR, exist_ok=True)


def load_body_comp_panel(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = pd.read_sql_query(
        "SELECT date, AVG(value_num) AS weight_lb FROM google_data_points "
        "WHERE data_type='weight' AND value_num BETWEEN 120 AND 260 GROUP BY date ORDER BY date",
        conn,
    )
    bf = pd.read_sql_query(
        "SELECT date, AVG(value_num) AS body_fat_pct FROM google_data_points "
        "WHERE data_type='body-fat' AND value_num BETWEEN 6 AND 35 GROUP BY date ORDER BY date",
        conn,
    )
    bc = pd.merge(w, bf, on="date", how="outer").sort_values("date")
    if bc.empty:
        return pd.DataFrame(), pd.DataFrame()

    bc["dt"] = pd.to_datetime(bc["date"])
    full_idx = pd.date_range(bc["dt"].min(), bc["dt"].max(), freq="D")
    daily_bc = bc.set_index("dt")[["weight_lb", "body_fat_pct"]].reindex(full_idx)
    daily_bc["weight_interp"] = daily_bc["weight_lb"].interpolate(limit=45)
    daily_bc["bf_interp"] = daily_bc["body_fat_pct"].interpolate(limit=45)
    daily_bc["lean_mass_lb"] = daily_bc["weight_interp"] * (1.0 - daily_bc["bf_interp"] / 100.0)
    daily_bc["fat_mass_lb"] = daily_bc["weight_interp"] * (daily_bc["bf_interp"] / 100.0)
    daily_bc["date"] = daily_bc.index.strftime("%Y-%m-%d")

    whoop = pd.read_sql_query(
        "SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, sleep_duration_min, day_strain FROM daily_whoop",
        conn,
    )
    garmin = pd.read_sql_query("SELECT date, vo2_max AS garmin_vo2 FROM daily_garmin", conn)
    google = pd.read_sql_query("SELECT date, steps, vo2_max AS pixel_vo2 FROM daily_google", conn)
    nut = pd.read_sql_query(
        "SELECT date, SUM(calories) AS kcal, SUM(protein_g) AS protein_g FROM nutrition_logs GROUP BY date",
        conn,
    )

    acts = pd.read_sql_query(
        "SELECT date, activity_type, distance_km, duration_min, avg_hr, raw_json FROM activities WHERE source='garmin'",
        conn,
    )
    run_rows = []
    for _, row in acts.iterrows():
        if row["activity_type"] not in ("running", "treadmill_running"):
            continue
        dk, dm, hr = row["distance_km"], row["duration_min"], row["avg_hr"]
        if not (dk and dm and hr and dk >= 2.0 and dm >= 12.0 and hr >= 110):
            continue
        dist_mi = dk * 0.621371
        pace_min = dm / dist_mi
        speed_m_min = (dk * 1000.0) / dm
        ef = speed_m_min / hr
        pwr = np.nan
        if row["raw_json"]:
            try:
                pwr = json.loads(row["raw_json"]).get("avgPower")
            except Exception:
                pass
        run_rows.append(
            {
                "date": row["date"],
                "pace_min": pace_min,
                "ef": ef,
                "avg_hr": hr,
                "avg_power": float(pwr) if pwr is not None else np.nan,
                "dist_mi": dist_mi,
            }
        )
    runs_df = pd.DataFrame(run_rows)
    if not runs_df.empty:
        runs_df = runs_df.merge(daily_bc[["date", "weight_interp", "bf_interp", "lean_mass_lb"]], on="date", how="left")
        runs_df["w_per_kg"] = runs_df["avg_power"] / (runs_df["weight_interp"] * 0.453592)

    panel = (
        daily_bc.reset_index(drop=True)
        .merge(whoop, on="date", how="left")
        .merge(garmin, on="date", how="left")
        .merge(google, on="date", how="left")
        .merge(nut, on="date", how="left")
    )
    panel["dt"] = pd.to_datetime(panel["date"])
    return panel, runs_df


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        panel, runs_df = load_body_comp_panel(conn)

    print("=== BODY COMPOSITION (WEIGHT & BODY FAT %) VS. PERFORMANCE ===")
    if panel.empty:
        print("No weight or body-fat records available.")
        return

    w_obs = panel.dropna(subset=["weight_lb"])
    bf_obs = panel.dropna(subset=["body_fat_pct"])
    print(
        f"Observed Weight: n={len(w_obs)} ({w_obs['date'].min()} to {w_obs['date'].max()}), "
        f"mean={w_obs['weight_lb'].mean():.1f} lb, range={w_obs['weight_lb'].min():.1f}–{w_obs['weight_lb'].max():.1f} lb, "
        f"latest={w_obs['weight_lb'].iloc[-1]:.1f} lb"
    )
    if not bf_obs.empty:
        print(
            f"Observed Body Fat: n={len(bf_obs)} ({bf_obs['date'].min()} to {bf_obs['date'].max()}), "
            f"mean={bf_obs['body_fat_pct'].mean():.1f}%, range={bf_obs['body_fat_pct'].min():.1f}–{bf_obs['body_fat_pct'].max():.1f}%, "
            f"latest={bf_obs['body_fat_pct'].iloc[-1]:.1f}%"
        )

    # Correlations with VO2 Max & WHOOP
    vo2_sub = panel.dropna(subset=["weight_interp", "garmin_vo2"])
    if len(vo2_sub) >= 20:
        r_w_v, p_w_v = stats.pearsonr(vo2_sub["weight_interp"], vo2_sub["garmin_vo2"])
        X = sm.add_constant(vo2_sub["weight_interp"])
        b_w_v = sm.OLS(vo2_sub["garmin_vo2"], X).fit().params["weight_interp"]
        print(f"Weight -> Garmin VO2 Max (n={len(vo2_sub)}): r={r_w_v:+.3f} (p={p_w_v:.4f}), slope={b_w_v:+.3f} VO2/lb")
    bf_vo2 = panel.dropna(subset=["bf_interp", "garmin_vo2"])
    if len(bf_vo2) >= 20:
        r_bf_v, p_bf_v = stats.pearsonr(bf_vo2["bf_interp"], bf_vo2["garmin_vo2"])
        b_bf_v = sm.OLS(bf_vo2["garmin_vo2"], sm.add_constant(bf_vo2["bf_interp"])).fit().params["bf_interp"]
        print(f"Body Fat % -> Garmin VO2 Max (n={len(bf_vo2)}): r={r_bf_v:+.3f} (p={p_bf_v:.4f}), slope={b_bf_v:+.3f} VO2/%BF")

    # Running pace, EF, W/kg vs weight & body fat
    r_sub = runs_df.dropna(subset=["weight_interp", "pace_min", "ef"]) if not runs_df.empty else pd.DataFrame()
    if len(r_sub) >= 20:
        # Pace controlling for avg_hr
        fit_p = sm.OLS(r_sub["pace_min"] * 60.0, sm.add_constant(r_sub[["weight_interp", "avg_hr"]])).fit(cov_type="HC3")
        sec_per_lb = float(fit_p.params["weight_interp"])
        p_sec = float(fit_p.pvalues["weight_interp"])
        r_ef, p_ef = stats.pearsonr(r_sub["weight_interp"], r_sub["ef"])
        print(
            f"Weight -> Running Pace (HR-controlled, n={len(r_sub)} runs): "
            f"{sec_per_lb:+.2f} sec/mi per +1 lb (p={p_sec:.4f}) | Weight-EF r={r_ef:+.3f} (p={p_ef:.4f})"
        )
        bf_r = r_sub.dropna(subset=["bf_interp"])
        if len(bf_r) >= 20:
            fit_bf = sm.OLS(bf_r["pace_min"] * 60.0, sm.add_constant(bf_r[["bf_interp", "avg_hr"]])).fit(cov_type="HC3")
            print(
                f"Body Fat % -> Running Pace (HR-controlled, n={len(bf_r)} runs): "
                f"{fit_bf.params['bf_interp']:+.2f} sec/mi per +1% BF (p={fit_bf.pvalues['bf_interp']:.4f})"
            )

    # Weight tier sweet-spot table
    tier_rows = []
    if len(panel.dropna(subset=["weight_interp"])) >= 30:
        bins = [0, 183, 186, 189, 192, 300]
        labels = ["<183 lb", "183–186 lb", "186–189 lb", "189–192 lb", "192+ lb"]
        panel["w_tier"] = pd.cut(panel["weight_interp"], bins=bins, labels=labels)
        print("\n--- Weight Tier Sweet Spot ---")
        for lbl in labels:
            g = panel[panel["w_tier"] == lbl]
            gr = r_sub[pd.cut(r_sub["weight_interp"], bins=bins, labels=labels) == lbl] if not r_sub.empty else pd.DataFrame()
            if len(g) >= 15:
                row_d = {
                    "tier": lbl,
                    "days": len(g),
                    "vo2": g["garmin_vo2"].mean(),
                    "rec": g["recovery_score"].mean(),
                    "hrv": g["hrv_rmssd_ms"].mean(),
                    "rhr": g["rhr_bpm"].mean(),
                    "ef": gr["ef"].mean() if len(gr) >= 3 else np.nan,
                    "pace": gr["pace_min"].mean() if len(gr) >= 3 else np.nan,
                }
                tier_rows.append(row_d)
                print(
                    f"  {lbl:11s} (n={len(g):4d}d): VO2={row_d['vo2']:4.1f}, Rec={row_d['rec']:4.1f}%, "
                    f"HRV={row_d['hrv']:5.1f}ms, RHR={row_d['rhr']:4.1f}, EF={row_d['ef']:.3f}"
                )

    # Plot 2x2 figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Body Composition (2015–2026) vs. Running Performance, VO2 Max & Recovery", fontsize=14, fontweight="bold")

    # 1. Multi-year Weight & Body Fat timeline
    ax = axes[0, 0]
    ax.plot(w_obs["dt"], w_obs["weight_lb"], "o-", ms=2.5, lw=1.5, color="#3b82f6", alpha=0.85, label="Weight (lb)")
    ax.set_ylabel("Weight (lb)", color="#3b82f6")
    if not bf_obs.empty:
        ax2 = ax.twinx()
        ax2.plot(bf_obs["dt"], bf_obs["body_fat_pct"], "s-", ms=2.2, lw=1.4, color="#f59e0b", alpha=0.8, label="Body Fat (%)")
        ax2.set_ylabel("Body Fat (%)", color="#f59e0b")
    ax.set_title("Long-Term Weight & Body Fat % Trajectory")

    # 2. Weight vs Garmin VO2 Max
    ax = axes[0, 1]
    if len(vo2_sub) >= 10:
        sc = ax.scatter(vo2_sub["weight_interp"], vo2_sub["garmin_vo2"], c=vo2_sub["bf_interp"].fillna(14.5), cmap="viridis", alpha=0.65, s=22)
        z = np.polyfit(vo2_sub["weight_interp"], vo2_sub["garmin_vo2"], 1)
        xs = np.linspace(vo2_sub["weight_interp"].min(), vo2_sub["weight_interp"].max(), 50)
        ax.plot(xs, np.polyval(z, xs), color="#ef4444", lw=2.2, label=f"Slope {z[0]:+.2f} VO2/lb")
        plt.colorbar(sc, ax=ax, label="Body Fat (%)")
        ax.legend()
    ax.set_title("Weight vs. Garmin VO2 Max (Colored by Body Fat %)")
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("Garmin VO2 Max")

    # 3. Weight vs Running Efficiency (EF)
    ax = axes[1, 0]
    if len(r_sub) >= 10:
        ax.scatter(r_sub["weight_interp"], r_sub["ef"], alpha=0.55, s=24, color="#10b981")
        z2 = np.polyfit(r_sub["weight_interp"], r_sub["ef"], 1)
        xs2 = np.linspace(r_sub["weight_interp"].min(), r_sub["weight_interp"].max(), 50)
        ax.plot(xs2, np.polyval(z2, xs2), color="#0f172a", lw=2.0)
    ax.set_title("Weight vs. Running Efficiency (EF = Speed / HR)")
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("Running Efficiency (m/min per bpm)")

    # 4. Weight Tier Sweet Spot (VO2 & HRV)
    ax = axes[1, 1]
    if tier_rows:
        tdf = pd.DataFrame(tier_rows)
        x = np.arange(len(tdf))
        ax.bar(x - 0.18, tdf["vo2"], width=0.35, color="#6366f1", label="Garmin VO2 Max")
        ax.set_ylabel("Garmin VO2 Max", color="#6366f1")
        ax.set_xticks(x)
        ax.set_xticklabels(tdf["tier"])
        ax2 = ax.twinx()
        ax2.plot(x + 0.18, tdf["hrv"], marker="o", lw=2.3, color="#10b981", label="WHOOP HRV (ms)")
        ax2.set_ylabel("WHOOP HRV (ms)", color="#10b981")
        ax.legend(loc="upper left")
    ax.set_title("Performance & Recovery Sweet Spot by Weight Tier")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "body_composition_performance.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
