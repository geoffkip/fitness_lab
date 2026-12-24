#!/usr/bin/env python3
"""Outdoor vs. Treadmill & Hill/Elevation Running Biomechanics Analysis.

Compares 800 outdoor runs against 244 treadmill runs across cadence, stride length,
ground contact time (GCT), vertical oscillation, power, HR, Running Efficiency (EF),
and next-day WHOOP recovery; and quantifies hill/elevation-gain impact on speed,
Grade-Adjusted Pace (GAP), and aerobic efficiency.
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
ART_DIR = get_artifact_dir("physiology", "run_treadmill_hills_biomechanics")
os.makedirs(ART_DIR, exist_ok=True)


def load_biomech_runs(conn: sqlite3.Connection) -> pd.DataFrame:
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
        if not (dk and dm and hr and dk >= 1.6 and dm >= 10.0 and hr >= 110):
            continue
        try:
            d = json.loads(rj)
        except Exception:
            continue
        dist_mi = dk * 0.621371
        pace_min = dm / dist_mi
        speed_m_min = (dk * 1000.0) / dm
        ef = speed_m_min / hr
        gap_mps = d.get("avgGradeAdjustedSpeed")
        gap_ef = ((float(gap_mps) * 60.0) / hr) if (gap_mps and float(gap_mps) > 0) else np.nan
        elev_m = d.get("elevationGain")
        elev_ft_per_mi = (float(elev_m) * 3.28084) / dist_mi if elev_m is not None else np.nan
        recs.append(
            {
                "date": dt,
                "is_treadmill": 1 if at == "treadmill_running" else 0,
                "surface": "Treadmill" if at == "treadmill_running" else "Outdoor",
                "dist_mi": dist_mi,
                "dur_min": dm,
                "pace_min": pace_min,
                "avg_hr": float(hr),
                "ef": ef,
                "gap_ef": gap_ef,
                "cadence": float(d["averageRunningCadenceInStepsPerMinute"]) if d.get("averageRunningCadenceInStepsPerMinute") else np.nan,
                "stride_cm": float(d["avgStrideLength"]) if d.get("avgStrideLength") else np.nan,
                "gct_ms": float(d["avgGroundContactTime"]) if d.get("avgGroundContactTime") else np.nan,
                "vosc_cm": float(d["avgVerticalOscillation"]) if d.get("avgVerticalOscillation") else np.nan,
                "power_w": float(d["avgPower"]) if d.get("avgPower") else np.nan,
                "elev_ft_mi": elev_ft_per_mi,
            }
        )
    return pd.DataFrame(recs)


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        df = load_biomech_runs(conn)
        whoop = pd.read_sql_query("SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms FROM daily_whoop ORDER BY date", conn)

    print("=== OUTDOOR VS. TREADMILL & HILL/ELEVATION BIOMECHANICS ===")
    if df.empty:
        print("No Garmin running biomechanics records found.")
        return

    whoop["next_rec"] = whoop["recovery_score"].shift(-1)
    whoop["d_rhr"] = whoop["rhr_bpm"].shift(-1) - whoop["rhr_bpm"]
    df = df.merge(whoop[["date", "recovery_score", "next_rec", "d_rhr"]], on="date", how="left")

    out_df = df[df["is_treadmill"] == 0]
    trd_df = df[df["is_treadmill"] == 1]
    print(f"Outdoor runs: n={len(out_df)} | Treadmill runs: n={len(trd_df)}")

    comp_metrics = [
        ("pace_min", "Pace (min/mi)"),
        ("avg_hr", "Avg HR (bpm)"),
        ("ef", "Running EF"),
        ("cadence", "Cadence (spm)"),
        ("stride_cm", "Stride (cm)"),
        ("gct_ms", "Ground Contact (ms)"),
        ("vosc_cm", "Vert Osc (cm)"),
        ("power_w", "Power (W)"),
        ("next_rec", "Next-Day Rec (%)"),
        ("d_rhr", "Δ Next-Day RHR"),
    ]
    comp_rows = []
    print("\n--- Outdoor vs. Treadmill Comparison ---")
    for col, lbl in comp_metrics:
        a = out_df[col].dropna()
        b = trd_df[col].dropna()
        if len(a) >= 10 and len(b) >= 10:
            diff = b.mean() - a.mean()
            _, p = stats.ttest_ind(b, a, equal_var=False)
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            comp_rows.append({"metric": lbl, "outdoor": a.mean(), "treadmill": b.mean(), "diff": diff, "p": p})
            print(f"  {lbl:20s}: Outdoor={a.mean():6.2f} vs Treadmill={b.mean():6.2f} | Δ(Tread-Out)={diff:+6.2f} (p={p:.4f}) {sig}")

    # Controlled comparison for Treadmill vs Outdoor (controlling for dist_mi & avg_hr)
    csub = df.dropna(subset=["is_treadmill", "dist_mi", "avg_hr", "cadence", "gct_ms", "ef"])
    if len(csub) >= 30:
        Xc = sm.add_constant(csub[["is_treadmill", "dist_mi", "avg_hr"]])
        b_cad = sm.OLS(csub["cadence"], Xc).fit(cov_type="HC3")
        b_gct = sm.OLS(csub["gct_ms"], Xc).fit(cov_type="HC3")
        b_ef = sm.OLS(csub["ef"], Xc).fit(cov_type="HC3")
        print(
            f"\nHR+Distance Controlled Treadmill vs Outdoor (n={len(csub)}): "
            f"Cadence {b_cad.params['is_treadmill']:+.2f} spm (p={b_cad.pvalues['is_treadmill']:.4f}) | "
            f"GCT {b_gct.params['is_treadmill']:+.1f} ms (p={b_gct.pvalues['is_treadmill']:.4f}) | "
            f"EF {b_ef.params['is_treadmill']:+.4f} (p={b_ef.pvalues['is_treadmill']:.4f})"
        )

    # Hill / Elevation Gain analysis on Outdoor runs
    hills = out_df.dropna(subset=["elev_ft_mi", "pace_min", "ef"]).copy()
    hills = hills[hills["elev_ft_mi"] <= 400]
    hill_tiers = []
    if len(hills) >= 30:
        fh = sm.OLS(hills["pace_min"] * 60.0, sm.add_constant(hills[["elev_ft_mi", "avg_hr", "dist_mi"]])).fit(cov_type="HC3")
        sec_per_100ft = float(fh.params["elev_ft_mi"]) * 100.0
        print(
            f"\n--- Hills & Elevation Gain Impact (n={len(hills)} outdoor runs) ---\n"
            f"  HR+Dist Controlled Pace Cost: {sec_per_100ft:+.1f} sec/mi per +100 ft/mi elevation gain (p={fh.pvalues['elev_ft_mi']:.4f})"
        )
        bins = [-1, 35, 70, 110, 500]
        lbls = ["Flat (<35 ft/mi)", "Rolling (35–70)", "Hilly (70–110)", "Steep (110+)"]
        hills["h_tier"] = pd.cut(hills["elev_ft_mi"], bins=bins, labels=lbls)
        for lbl in lbls:
            g = hills[hills["h_tier"] == lbl]
            if len(g) >= 5:
                hill_tiers.append(
                    {
                        "tier": lbl,
                        "n": len(g),
                        "pace": g["pace_min"].mean(),
                        "ef": g["ef"].mean(),
                        "gap_ef": g["gap_ef"].mean(),
                        "cadence": g["cadence"].mean(),
                    }
                )
                print(
                    f"  {lbl:17s} (n={len(g):3d}): Pace={g['pace_min'].mean():.2f}/mi, "
                    f"Raw EF={g['ef'].mean():.3f}, GAP EF={g['gap_ef'].mean():.3f}, Cad={g['cadence'].mean():.1f}"
                )

    # Plot 2x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Outdoor vs. Treadmill Biomechanics & Hill/Elevation Impact", fontsize=14, fontweight="bold")

    # 1. Outdoor vs Treadmill key form ratios
    ax = axes[0, 0]
    if not out_df.empty and not trd_df.empty:
        k_cols = ["cadence", "gct_ms", "stride_cm"]
        k_lbls = ["Cadence\n(spm)", "GCT\n(ms)", "Stride\n(cm)"]
        x = np.arange(len(k_cols))
        out_m = [out_df[c].mean() for c in k_cols]
        trd_m = [trd_df[c].mean() for c in k_cols]
        ax.bar(x - 0.18, out_m, width=0.35, color="#10b981", label="Outdoor")
        ax.bar(x + 0.18, trd_m, width=0.35, color="#3b82f6", label="Treadmill")
        ax.set_xticks(x)
        ax.set_xticklabels(k_lbls)
        ax.legend()
    ax.set_title("Running Form: Outdoor vs. Treadmill")

    # 2. EF distribution Outdoor vs Treadmill
    ax = axes[0, 1]
    if len(out_df) >= 5 and len(trd_df) >= 5:
        ax.hist(out_df["ef"].dropna(), bins=28, alpha=0.65, color="#10b981", label=f"Outdoor (μ={out_df['ef'].mean():.3f})", density=True)
        ax.hist(trd_df["ef"].dropna(), bins=24, alpha=0.65, color="#3b82f6", label=f"Treadmill (μ={trd_df['ef'].mean():.3f})", density=True)
        ax.legend()
    ax.set_title("Running Efficiency (EF) Distribution")
    ax.set_xlabel("EF (m/min per bpm)")

    # 3. Elevation gain vs Raw EF vs Grade-Adjusted EF
    ax = axes[1, 0]
    if hill_tiers:
        hdf = pd.DataFrame(hill_tiers)
        x = np.arange(len(hdf))
        ax.bar(x - 0.18, hdf["ef"], width=0.35, color="#f59e0b", label="Raw EF")
        ax.bar(x + 0.18, hdf["gap_ef"], width=0.35, color="#6366f1", label="Grade-Adjusted EF (GAP)")
        ax.set_xticks(x)
        ax.set_xticklabels(hdf["tier"], fontsize=9)
        ax.set_ylim(0.9, max(hdf["ef"].max(), hdf["gap_ef"].max()) + 0.12)
        ax.legend()
    ax.set_title("Hills: Raw Efficiency vs. Grade-Adjusted Efficiency")
    ax.set_ylabel("Efficiency Factor")

    # 4. Elevation scatter vs pace
    ax = axes[1, 1]
    if len(hills) >= 15:
        ax.scatter(hills["elev_ft_mi"], hills["pace_min"], alpha=0.45, s=20, color="#ef4444")
        z = np.polyfit(hills["elev_ft_mi"], hills["pace_min"], 1)
        xs = np.linspace(hills["elev_ft_mi"].min(), hills["elev_ft_mi"].max(), 50)
        ax.plot(xs, np.polyval(z, xs), color="#0f172a", lw=2.2, label=f"{z[0]*60*100:+.1f} sec/mi per +100 ft/mi")
        ax.legend()
    ax.set_title("Elevation Gain vs. Running Pace (Outdoor)")
    ax.set_xlabel("Elevation Gain (ft / mile)")
    ax.set_ylabel("Pace (min / mile)")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "treadmill_hills_biomechanics.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
