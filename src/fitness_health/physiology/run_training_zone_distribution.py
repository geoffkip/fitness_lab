#!/usr/bin/env python3
"""HR & Power Training Zone Distribution (80/20 Polarized vs. Zone 3 Gray Zone).

Analyzes Garmin hrTimeInZone_1..5 (1,037 runs) and powerTimeInZone_1..5 (561 runs)
to measure your exact Zone 1-2 (Easy) vs. Zone 3 (Moderate/Gray Zone) vs. Zone 4-5
(Threshold/VO2) mix by year, its link to 28-day VO2 Max & Running Efficiency gains,
and next-morning WHOOP Recovery/RHR cost per minute in each HR zone.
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

from fitness_health.config import get_artifact_dir, get_db_path

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("physiology", "run_training_zone_distribution")
os.makedirs(ART_DIR, exist_ok=True)


def load_zone_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT date, activity_type, distance_km, duration_min, avg_hr, raw_json
        FROM activities
        WHERE source='garmin' AND activity_type IN ('running', 'treadmill_running') AND raw_json IS NOT NULL
        ORDER BY date
        """
    ).fetchall()
    recs = []
    for dt, at, dk, dm, hr, rj in rows:
        try:
            d = json.loads(rj)
        except Exception:
            continue
        z = [float(d.get(f"hrTimeInZone_{i}") or 0.0) / 60.0 for i in range(1, 6)]
        tot_z = sum(z)
        if tot_z < 5.0:
            continue
        pz = [float(d.get(f"powerTimeInZone_{i}") or 0.0) / 60.0 for i in range(1, 6)]
        tot_pz = sum(pz)
        ef = ((dk * 1000.0) / dm) / hr if (dk and dm and hr and dm > 0 and hr > 100) else np.nan
        recs.append(
            {
                "date": dt,
                "year": int(dt[:4]),
                "type": at,
                "z1": z[0],
                "z2": z[1],
                "z3": z[2],
                "z4": z[3],
                "z5": z[4],
                "tot_min": tot_z,
                "easy_pct": (z[0] + z[1]) / tot_z * 100.0,
                "gray_pct": z[2] / tot_z * 100.0,
                "hard_pct": (z[3] + z[4]) / tot_z * 100.0,
                "pz_easy_pct": (pz[0] + pz[1]) / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
                "pz_mod_pct": pz[2] / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
                "pz_hard_pct": (pz[3] + pz[4]) / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
                "ef": ef,
                "vo2": d.get("vO2MaxValue"),
            }
        )
    return pd.DataFrame(recs)


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        zdf = load_zone_runs(conn)
        whoop = pd.read_sql_query("SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms FROM daily_whoop ORDER BY date", conn)
        gvo2 = pd.read_sql_query("SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date", conn)

    print("=== HR & POWER TRAINING ZONE DISTRIBUTION (80/20 POLARIZED AUDIT) ===")
    if zdf.empty:
        print("No Garmin HR zone records found.")
        return

    tot_min = zdf["tot_min"].sum()
    z_shares = [zdf[f"z{i}"].sum() / tot_min * 100.0 for i in range(1, 6)]
    easy_all = z_shares[0] + z_shares[1]
    gray_all = z_shares[2]
    hard_all = z_shares[3] + z_shares[4]
    print(
        f"All Runs (n={len(zdf)}, {tot_min/60.0:.1f} hrs): "
        f"Z1={z_shares[0]:.1f}%, Z2={z_shares[1]:.1f}%, Z3={z_shares[2]:.1f}%, Z4={z_shares[3]:.1f}%, Z5={z_shares[4]:.1f}%"
    )
    print(
        f"3-Zone Split: Easy (Z1–Z2) = {easy_all:.1f}% | Gray Zone (Z3) = {gray_all:.1f}% | Hard (Z4–Z5) = {hard_all:.1f}% "
        f"(80/20 Polarized benchmark: ~80% Easy / <10% Gray / 10–20% Hard)"
    )

    pz_sub = zdf.dropna(subset=["pz_easy_pct"])
    if not pz_sub.empty:
        print(
            f"Power Zones (n={len(pz_sub)} runs): Easy (P1–P2) = {pz_sub['pz_easy_pct'].mean():.1f}% | "
            f"Moderate (P3) = {pz_sub['pz_mod_pct'].mean():.1f}% | Hard (P4–P5) = {pz_sub['pz_hard_pct'].mean():.1f}%"
        )

    # Year-by-year breakdown
    yr_df = zdf.groupby("year")[["z1", "z2", "z3", "z4", "z5", "tot_min"]].sum()
    yr_df["easy_pct"] = (yr_df["z1"] + yr_df["z2"]) / yr_df["tot_min"] * 100.0
    yr_df["gray_pct"] = yr_df["z3"] / yr_df["tot_min"] * 100.0
    yr_df["hard_pct"] = (yr_df["z4"] + yr_df["z5"]) / yr_df["tot_min"] * 100.0
    print("\n--- Year-by-Year HR Zone Distribution ---")
    for yr, r in yr_df.iterrows():
        print(f"  {yr}: Easy(Z1-2)={r['easy_pct']:5.1f}% | Gray(Z3)={r['gray_pct']:5.1f}% | Hard(Z4-5)={r['hard_pct']:5.1f}% ({r['tot_min']/60.0:5.1f}h)")

    # Recovery & RHR cost per 10 min in Easy vs Gray vs Hard zone (next-morning WHOOP)
    daily_z = zdf.groupby("date")[["z1", "z2", "z3", "z4", "z5"]].sum().reset_index()
    daily_z["easy_m"] = daily_z["z1"] + daily_z["z2"]
    daily_z["gray_m"] = daily_z["z3"]
    daily_z["hard_m"] = daily_z["z4"] + daily_z["z5"]
    whoop["next_rec"] = whoop["recovery_score"].shift(-1)
    whoop["next_rhr"] = whoop["rhr_bpm"].shift(-1)
    whoop["d_rhr"] = whoop["next_rhr"] - whoop["rhr_bpm"]
    mw = whoop.merge(daily_z, on="date", how="inner").dropna(subset=["next_rec", "d_rhr", "recovery_score"])

    cost_rows = []
    if len(mw) >= 30:
        X = sm.add_constant(mw[["easy_m", "gray_m", "hard_m", "recovery_score"]] / pd.Series({"easy_m": 10.0, "gray_m": 10.0, "hard_m": 10.0, "recovery_score": 1.0}))
        fit_rec = sm.OLS(mw["next_rec"], X).fit(cov_type="HC3")
        fit_rhr = sm.OLS(mw["d_rhr"], X).fit(cov_type="HC3")
        print(f"\n--- Next-Morning WHOOP Recovery & RHR Cost per +10 Min in Zone (n={len(mw)} run days) ---")
        for col, lbl in [("easy_m", "Easy (Z1–Z2)"), ("gray_m", "Gray Zone (Z3)"), ("hard_m", "Hard (Z4–Z5)")]:
            b_rec, p_rec = float(fit_rec.params[col]), float(fit_rec.pvalues[col])
            b_rhr, p_rhr = float(fit_rhr.params[col]), float(fit_rhr.pvalues[col])
            cost_rows.append({"zone": lbl, "d_rec": b_rec, "d_rhr": b_rhr, "p_rhr": p_rhr})
            print(f"  {lbl:15s}: ΔNext-Day Recovery = {b_rec:+.2f}% (p={p_rec:.4f}) | ΔNext-Day RHR = {b_rhr:+.3f} bpm (p={p_rhr:.4f})")

    # Rolling 28-day zone minutes vs 28-day VO2 Max change
    if not gvo2.empty and len(daily_z) >= 30:
        full_d = pd.DataFrame({"date": pd.date_range(zdf["date"].min(), zdf["date"].max(), freq="D").strftime("%Y-%m-%d")})
        full_d = full_d.merge(daily_z[["date", "easy_m", "gray_m", "hard_m"]], on="date", how="left").fillna(0.0)
        full_d = full_d.merge(gvo2, on="date", how="left")
        for col in ("easy_m", "gray_m", "hard_m"):
            full_d[f"{col}_28d"] = full_d[col].rolling(28).sum() / 60.0
        full_d["vo2_28d_chg"] = full_d["vo2_max"] - full_d["vo2_max"].shift(28)
        vreg = full_d.dropna(subset=["vo2_28d_chg", "easy_m_28d"]).copy()
        if len(vreg) >= 30:
            Xv = sm.add_constant(vreg[["easy_m_28d", "gray_m_28d", "hard_m_28d"]])
            fv = sm.OLS(vreg["vo2_28d_chg"], Xv).fit(cov_type="HC3")
            print(f"\n--- 28-Day VO2 Max Gain per +1 Hour/28d in Zone (n={len(vreg)} obs) ---")
            for col, lbl in [("easy_m_28d", "Easy (Z1–Z2)"), ("gray_m_28d", "Gray Zone (Z3)"), ("hard_m_28d", "Hard (Z4–Z5)")]:
                print(f"  {lbl:15s}: {fv.params[col]:+.3f} VO2 pts / hr (p={fv.pvalues[col]:.4f})")

    # Plot 2x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Garmin HR & Power Training Zone Distribution (80/20 Polarized Audit)", fontsize=14, fontweight="bold")

    # 1. Overall 5-zone bar
    ax = axes[0, 0]
    cols5 = ["#94a3b8", "#38bdf8", "#f59e0b", "#f97316", "#ef4444"]
    ax.bar(["Z1\nRecovery", "Z2\nAerobic", "Z3\nGray/Tempo", "Z4\nThreshold", "Z5\nVO2 Max"], z_shares, color=cols5, alpha=0.9)
    for i, v in enumerate(z_shares):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, max(z_shares) + 12)
    ax.set_ylabel("% of Total Running Time")
    ax.set_title(f"Career 5-Zone HR Distribution (n={len(zdf)} runs)")

    # 2. Year-by-year stacked 3-zone
    ax = axes[0, 1]
    yrs = [str(y) for y in yr_df.index]
    ax.bar(yrs, yr_df["easy_pct"], color="#10b981", label="Easy (Z1–Z2)")
    ax.bar(yrs, yr_df["gray_pct"], bottom=yr_df["easy_pct"], color="#f59e0b", label="Gray Zone (Z3)")
    ax.bar(yrs, yr_df["hard_pct"], bottom=yr_df["easy_pct"] + yr_df["gray_pct"], color="#ef4444", label="Hard (Z4–Z5)")
    ax.axhline(80, color="#0f172a", ls="--", lw=1.2, label="80% Easy Target")
    ax.set_ylabel("% of Annual Run Time")
    ax.set_title("Annual Polarization Shift (Easy vs. Gray vs. Hard)")
    ax.legend(fontsize=8)

    # 3. Recovery / RHR Cost per +10 min
    ax = axes[1, 0]
    if cost_rows:
        cdf = pd.DataFrame(cost_rows)
        x = np.arange(len(cdf))
        ax.bar(x - 0.18, cdf["d_rhr"], width=0.35, color="#ef4444", label="Δ Next-Day RHR (bpm / 10m)")
        ax.axhline(0, color="#64748b", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(cdf["zone"])
        ax.set_ylabel("Δ Next-Day RHR (bpm per 10m)", color="#ef4444")
        ax2 = ax.twinx()
        ax2.bar(x + 0.18, cdf["d_rec"], width=0.35, color="#3b82f6", alpha=0.75, label="Δ Recovery (% / 10m)")
        ax2.set_ylabel("Δ Next-Day Recovery (% per 10m)", color="#3b82f6")
    ax.set_title("Next-Morning Recovery & RHR Cost per +10 Min in Zone")

    # 4. HR vs Power 3-zone comparison
    ax = axes[1, 1]
    if not pz_sub.empty:
        cats = ["Easy (Z1–2)", "Moderate (Z3)", "Hard (Z4–5)"]
        hr_v = [pz_sub["easy_pct"].mean(), pz_sub["gray_pct"].mean(), pz_sub["hard_pct"].mean()]
        pw_v = [pz_sub["pz_easy_pct"].mean(), pz_sub["pz_mod_pct"].mean(), pz_sub["pz_hard_pct"].mean()]
        x = np.arange(3)
        ax.bar(x - 0.18, hr_v, width=0.35, color="#f59e0b", label="Heart Rate Zones")
        ax.bar(x + 0.18, pw_v, width=0.35, color="#6366f1", label="Running Power Zones")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel("% of Run Time")
        ax.legend()
    ax.set_title("Heart Rate Zones vs. Running Power Zones (Same Runs)")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "training_zone_distribution.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
