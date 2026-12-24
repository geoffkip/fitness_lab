#!/usr/bin/env python3
"""HR & Power Training Zone Distribution, Forward VO2 Gains & Mileage-Tier Audit.

Analyzes Garmin hrTimeInZone_1..5 (1,013 runs) and powerTimeInZone_1..5 (558 runs) to:
  1. Map your personal Garmin HR zone bpm & pace ranges vs. Karvonen %HRR (RHR ~40, Max ~185).
  2. Test reverse-causality-free FORWARD 28-day VO2 Max gains by zone (holding starting VO2 fixed).
  3. Compare Easy (Z1-Z2) vs. Steady Garmin Z3 vs. Hard (Z4-Z5) across weekly mileage tiers:
     <12, 12-18 (~15), 18-25, 25+, 30+, 35+, and 40+ mi/wk (sustained 28d avg & single 7d peaks).
  4. Compare direct single-run next-morning WHOOP Recovery & RHR cost across Z2, Z3, and Z4 runs.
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


def _fmt_pace(p_min: float) -> str:
    if not np.isfinite(p_min):
        return "—"
    m = int(p_min)
    s = int(round((p_min - m) * 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m}:{s:02d}/mi"


def load_zone_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = conn.execute(
        """
        SELECT date, activity_type, distance_km, duration_min, avg_hr, max_hr, raw_json
        FROM activities
        WHERE source='garmin' AND activity_type IN ('running', 'treadmill_running') AND raw_json IS NOT NULL
        ORDER BY date
        """
    ).fetchall()
    recs = []
    for dt, at, dk, dm, hr, mhr, rj in rows:
        try:
            d = json.loads(rj)
        except Exception:
            continue
        z = [float(d.get(f"hrTimeInZone_{i}") or 0.0) / 60.0 for i in range(1, 6)]
        tot_z = sum(z)
        if tot_z < 5.0 or not (dk and dm and hr and dk > 0 and dm > 0 and hr > 90):
            continue
        pz = [float(d.get(f"powerTimeInZone_{i}") or 0.0) / 60.0 for i in range(1, 6)]
        tot_pz = sum(pz)
        dist_mi = float(dk) * 0.621371
        pace_min = float(dm) / dist_mi
        ef = ((float(dk) * 1000.0) / float(dm)) / float(hr)
        dom_z = int(np.argmax(z)) + 1
        recs.append(
            {
                "date": dt,
                "year": int(dt[:4]),
                "type": at,
                "dist_mi": dist_mi,
                "dur_min": float(dm),
                "avg_hr": float(hr),
                "max_hr": float(mhr) if mhr else np.nan,
                "pace_min": pace_min,
                "ef": ef,
                "dom_z": dom_z,
                "z1": z[0],
                "z2": z[1],
                "z3": z[2],
                "z4": z[3],
                "z5": z[4],
                "tot_min": tot_z,
                "easy_m": z[0] + z[1],
                "gray_m": z[2],
                "hard_m": z[3] + z[4],
                "easy_pct": (z[0] + z[1]) / tot_z * 100.0,
                "gray_pct": z[2] / tot_z * 100.0,
                "hard_pct": (z[3] + z[4]) / tot_z * 100.0,
                "pz_easy_pct": (pz[0] + pz[1]) / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
                "pz_mod_pct": pz[2] / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
                "pz_hard_pct": (pz[3] + pz[4]) / tot_pz * 100.0 if tot_pz >= 5.0 else np.nan,
            }
        )
    return pd.DataFrame(recs)


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        zdf = load_zone_runs(conn)
        whoop = pd.read_sql_query("SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms FROM daily_whoop ORDER BY date", conn)
        gvo2 = pd.read_sql_query("SELECT date, vo2_max FROM daily_garmin WHERE vo2_max IS NOT NULL ORDER BY date", conn)

    print("=== HR & POWER TRAINING ZONE DISTRIBUTION, FORWARD VO2 & MILEAGE-TIER AUDIT ===")
    if zdf.empty:
        print("No Garmin HR zone records found.")
        return

    tot_min = zdf["tot_min"].sum()
    z_shares = [zdf[f"z{i}"].sum() / tot_min * 100.0 for i in range(1, 6)]
    print(
        f"All Runs (n={len(zdf)}, {tot_min/60.0:.1f} hrs): "
        f"Z1={z_shares[0]:.1f}%, Z2={z_shares[1]:.1f}%, Z3={z_shares[2]:.1f}%, Z4={z_shares[3]:.1f}%, Z5={z_shares[4]:.1f}%"
    )
    print(
        f"3-Zone Split: Easy (Z1–Z2) = {z_shares[0]+z_shares[1]:.1f}% | "
        f"Steady Garmin Z3 = {z_shares[2]:.1f}% | Hard (Z4–Z5) = {z_shares[3]+z_shares[4]:.1f}%"
    )

    pz_sub = zdf.dropna(subset=["pz_easy_pct"])
    if not pz_sub.empty:
        print(
            f"Power Zones (n={len(pz_sub)} runs): Easy (P1–P2) = {pz_sub['pz_easy_pct'].mean():.1f}% | "
            f"Moderate (P3) = {pz_sub['pz_mod_pct'].mean():.1f}% | Hard (P4–P5) = {pz_sub['pz_hard_pct'].mean():.1f}%"
        )

    # 1. Personal Garmin HR & Pace profile per dominant zone
    print("\n--- Personal Garmin Zone HR & Pace Profile (Karvonen Note: RHR ~40, Max ~185) ---")
    for z in (1, 2, 3, 4, 5):
        g = zdf[zdf["dom_z"] == z]
        if len(g) >= 3:
            p10, p50, p90 = np.percentile(g["avg_hr"], [10, 50, 90])
            print(
                f"  Zone {z} dominant (n={len(g):3d}): Median HR={p50:5.1f} bpm ({p10:.0f}–{p90:.0f}), "
                f"Median Pace={_fmt_pace(g['pace_min'].median())}, EF={g['ef'].mean():.3f}, Dist={g['dist_mi'].mean():.1f} mi"
            )

    # 2. Year-by-year breakdown
    yr_df = zdf.groupby("year")[["z1", "z2", "z3", "z4", "z5", "tot_min"]].sum()
    yr_df["easy_pct"] = (yr_df["z1"] + yr_df["z2"]) / yr_df["tot_min"] * 100.0
    yr_df["gray_pct"] = yr_df["z3"] / yr_df["tot_min"] * 100.0
    yr_df["hard_pct"] = (yr_df["z4"] + yr_df["z5"]) / yr_df["tot_min"] * 100.0
    print("\n--- Year-by-Year HR Zone Distribution ---")
    for yr, r in yr_df.iterrows():
        print(f"  {yr}: Easy(Z1-2)={r['easy_pct']:5.1f}% | Z3={r['gray_pct']:5.1f}% | Hard(Z4-5)={r['hard_pct']:5.1f}% ({r['tot_min']/60.0:5.1f}h)")

    # 3. Direct Single-Run Next-Morning Recovery Cost by Dominant Zone
    whoop["next_rec"] = whoop["recovery_score"].shift(-1)
    whoop["d_rhr"] = whoop["rhr_bpm"].shift(-1) - whoop["rhr_bpm"]
    whoop["d_hrv"] = whoop["hrv_rmssd_ms"].shift(-1) - whoop["hrv_rmssd_ms"]
    rd = zdf.merge(whoop[["date", "recovery_score", "next_rec", "d_rhr", "d_hrv"]], on="date", how="inner")
    single_cost = []
    if not rd.empty:
        print("\n--- Direct Single-Run Next-Morning WHOOP Impact by Dominant Zone ---")
        for z, lbl in [(2, "Zone 2 Easy"), (3, "Zone 3 Steady"), (4, "Zone 4 Hard")]:
            g = rd[rd["dom_z"] == z].dropna(subset=["next_rec", "d_rhr"])
            if len(g) >= 5:
                single_cost.append({"zone": lbl, "n": len(g), "next_rec": g["next_rec"].mean(), "d_rhr": g["d_rhr"].mean(), "d_hrv": g["d_hrv"].mean()})
                print(
                    f"  {lbl:15s} (n={len(g):3d}, {g['dist_mi'].mean():.1f}mi @ {_fmt_pace(g['pace_min'].mean())}): "
                    f"NextRec={g['next_rec'].mean():.1f}%, ΔRHR={g['d_rhr'].mean():+.2f} bpm, ΔHRV={g['d_hrv'].mean():+.1f} ms"
                )

    # 4. Forward 28-Day VO2 Max Gains (Reverse-Causality Free) & Mileage Tiers (<12 through 40+)
    daily = zdf.groupby("date").agg(
        dist_mi=("dist_mi", "sum"),
        easy_m=("easy_m", "sum"),
        gray_m=("gray_m", "sum"),
        hard_m=("hard_m", "sum"),
    ).reset_index()

    full = pd.DataFrame({"date": pd.date_range(zdf["date"].min(), zdf["date"].max(), freq="D").strftime("%Y-%m-%d")})
    full = full.merge(daily, on="date", how="left")
    for col in ("dist_mi", "easy_m", "gray_m", "hard_m"):
        full[col] = full[col].fillna(0.0)
    full = full.merge(gvo2, on="date", how="left").merge(whoop[["date", "recovery_score", "rhr_bpm", "hrv_rmssd_ms"]], on="date", how="left")
    full["vo2_ff"] = full["vo2_max"].ffill(limit=14)
    full["mi_wk_28d"] = full["dist_mi"].rolling(28).sum() / 4.0
    full["mi_wk_7d"] = full["dist_mi"].rolling(7).sum()
    full["easy_h_28d"] = full["easy_m"].rolling(28).sum() / 60.0
    full["gray_h_28d"] = full["gray_m"].rolling(28).sum() / 60.0
    full["hard_h_28d"] = full["hard_m"].rolling(28).sum() / 60.0
    full["tot_h_28d"] = full["easy_h_28d"] + full["gray_h_28d"] + full["hard_h_28d"]
    full["easy_pct"] = np.where(full["tot_h_28d"] > 0.5, full["easy_h_28d"] / full["tot_h_28d"] * 100.0, np.nan)
    full["gray_pct"] = np.where(full["tot_h_28d"] > 0.5, full["gray_h_28d"] / full["tot_h_28d"] * 100.0, np.nan)
    full["hard_pct"] = np.where(full["tot_h_28d"] > 0.5, full["hard_h_28d"] / full["tot_h_28d"] * 100.0, np.nan)
    full["vo2_fwd28"] = full["vo2_ff"].shift(-28) - full["vo2_ff"]
    full["vo2_past28"] = full["vo2_ff"] - full["vo2_ff"].shift(28)

    w = full.iloc[::7].copy()
    fwd_betas = []
    wf = w.dropna(subset=["vo2_fwd28", "vo2_ff", "easy_h_28d", "gray_h_28d", "hard_h_28d"])
    if len(wf) >= 25:
        Xf = sm.add_constant(wf[["easy_h_28d", "gray_h_28d", "hard_h_28d", "vo2_ff"]])
        ff = sm.OLS(wf["vo2_fwd28"], Xf).fit(cov_type="HC3")
        print(f"\n--- Reverse-Causality-Free FORWARD 28-Day ΔVO2 Max per +1 Hr/28d (n={len(wf)} wks, holding start VO2 fixed) ---")
        for col, lbl in [("easy_h_28d", "Easy (Z1–Z2)"), ("gray_h_28d", "Steady (Z3)"), ("hard_h_28d", "Hard (Z4–Z5)")]:
            b, se, p = float(ff.params[col]), float(ff.bse[col]), float(ff.pvalues[col])
            fwd_betas.append({"zone": lbl, "beta": b, "se": se, "p": p})
            print(f"  {lbl:14s}: {b:+.3f} VO2 pts/hr (p={p:.4f})")

    # Sustained 28d Mileage Tiers (<12, 12-18, 18-25, 25+, 30+, 35+, 40+) + Single-Week 40+ Peak
    tier_defs = [
        ("<12", (w["mi_wk_28d"] >= 4) & (w["mi_wk_28d"] < 12), "28d"),
        ("12–18\n(~15)", (w["mi_wk_28d"] >= 12) & (w["mi_wk_28d"] < 18), "28d"),
        ("18–25", (w["mi_wk_28d"] >= 18) & (w["mi_wk_28d"] < 25), "28d"),
        ("25+", w["mi_wk_28d"] >= 25, "28d"),
        ("30+", w["mi_wk_28d"] >= 30, "28d"),
        ("35+", w["mi_wk_28d"] >= 35, "28d"),
        ("40+\n(7d pk)", w["mi_wk_7d"] >= 40, "7d"),
    ]
    tier_summary = []
    print(f"\n--- Mileage-Tier Comparison (Max 28d avg: {w['mi_wk_28d'].max():.1f} mi/wk | Max single 7d peak: {w['mi_wk_7d'].max():.1f} mi) ---")
    for lbl, mask, kind in tier_defs:
        sub = w[mask].dropna(subset=["easy_pct"])
        sv = sub.dropna(subset=["vo2_ff"])
        sf = sub.dropna(subset=["vo2_fwd28", "vo2_ff"])
        clean_lbl = lbl.replace("\n", " ")
        if len(sub) == 0:
            print(f"  {clean_lbl:14s}: n=0 weeks")
            continue
        hi = sv[sv["easy_pct"] >= 40]
        lo = sv[sv["easy_pct"] < 40]
        rec_m = sv["recovery_score"].mean() if len(sv) else np.nan
        rhr_m = sv["rhr_bpm"].mean() if len(sv) else np.nan
        vo2_m = sv["vo2_ff"].mean() if len(sv) else np.nan
        fwd_m = sf["vo2_fwd28"].mean() if len(sf) else np.nan
        tier_summary.append(
            {
                "label": lbl,
                "n": len(sub),
                "easy_pct": sub["easy_pct"].mean(),
                "gray_pct": sub["gray_pct"].mean(),
                "hard_pct": sub["hard_pct"].mean(),
                "vo2": vo2_m,
                "fwd_dv": fwd_m,
                "rec": rec_m,
                "rhr": rhr_m,
            }
        )
        print(
            f"  {clean_lbl:14s} (n={len(sub):3d}): {sub['easy_pct'].mean():4.1f}% E / {sub['gray_pct'].mean():4.1f}% Z3 / {sub['hard_pct'].mean():4.1f}% H | "
            f"VO2={vo2_m:5.2f} | Fwd28d Δ={fwd_m:+.2f} | Rec={rec_m:4.1f}% | RHR={rhr_m:4.1f} "
            f"[Easy>=40% n={len(hi)}, <40% n={len(lo)}]"
        )

    # Single-week peaks table for 25+, 30+, 35+, 40+
    print("\n--- Single 7-Day High-Mileage Weeks (25+, 30+, 35+, 40+ mi/wk) ---")
    for thr in (25, 30, 35, 40):
        s7 = w[w["mi_wk_7d"] >= thr].dropna(subset=["easy_pct"])
        if len(s7):
            print(
                f"  7d >= {thr:2d} mi (n={len(s7):2d} wks, avg {s7['mi_wk_7d'].mean():4.1f} mi): "
                f"{s7['easy_pct'].mean():4.1f}% E / {s7['gray_pct'].mean():4.1f}% Z3 / {s7['hard_pct'].mean():4.1f}% H | "
                f"VO2={s7['vo2_ff'].mean():.2f}, Rec={s7['recovery_score'].mean():.1f}%, RHR={s7['rhr_bpm'].mean():.1f}"
            )

    # Plot 2x3 comprehensive figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.suptitle("Training Zone Distribution, Forward VO2 Max Gains & Mileage Ladder (<12 to 40+ mi/wk)", fontsize=14, fontweight="bold")

    # 1. Career 5-zone bar
    ax = axes[0, 0]
    cols5 = ["#94a3b8", "#38bdf8", "#f59e0b", "#f97316", "#ef4444"]
    ax.bar(["Z1\n~131", "Z2\n~148", "Z3\n~153", "Z4\n~162", "Z5\n~168"], z_shares, color=cols5, alpha=0.9)
    for i, v in enumerate(z_shares):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, max(z_shares) + 12)
    ax.set_ylabel("% of Total Running Time")
    ax.set_title(f"Career 5-Zone HR Split (n={len(zdf)} runs)")

    # 2. Forward 28-Day VO2 Max Gain (Reverse-Causality Free)
    ax = axes[0, 1]
    if fwd_betas:
        fdf = pd.DataFrame(fwd_betas)
        cols3 = ["#10b981", "#f59e0b", "#ef4444"]
        ax.bar(fdf["zone"], fdf["beta"], yerr=1.96 * fdf["se"], color=cols3, alpha=0.88, capsize=4)
        ax.axhline(0, color="#0f172a", lw=1.1)
        for i, (_, r) in enumerate(fdf.iterrows()):
            sig = "***" if r["p"] < 0.001 else ("*" if r["p"] < 0.05 else "")
            ax.text(i, r["beta"] + (0.015 if r["beta"] >= 0 else -0.025), f"{r['beta']:+.3f} {sig}", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylabel("Forward 28d ΔVO2 Max / Hr")
    ax.set_title("Forward 28d VO2 Gain (Reverse-Causality Free)")

    # 3. Year-by-year stacked
    ax = axes[0, 2]
    yrs = [str(y) for y in yr_df.index]
    ax.bar(yrs, yr_df["easy_pct"], color="#10b981", label="Easy (Z1–Z2)")
    ax.bar(yrs, yr_df["gray_pct"], bottom=yr_df["easy_pct"], color="#f59e0b", label="Steady (Z3)")
    ax.bar(yrs, yr_df["hard_pct"], bottom=yr_df["easy_pct"] + yr_df["gray_pct"], color="#ef4444", label="Hard (Z4–Z5)")
    ax.set_ylabel("% of Annual Run Time")
    ax.set_title("Annual HR Zone Shift (2020–2026)")
    ax.legend(fontsize=8)

    # 4. Mileage Ladder: VO2 Max & WHOOP Recovery (<12 -> 40+)
    ax = axes[1, 0]
    if tier_summary:
        tdf = pd.DataFrame(tier_summary)
        x = np.arange(len(tdf))
        ax.bar(x - 0.18, tdf["vo2"], width=0.36, color="#6366f1", label="Garmin VO2 Max")
        ax.set_ylim(44, max(53.5, tdf["vo2"].max() + 1.5))
        ax.set_ylabel("Garmin VO2 Max", color="#6366f1")
        ax.set_xticks(x)
        ax.set_xticklabels(tdf["label"], fontsize=8.5)
        ax2 = ax.twinx()
        ax2.plot(x + 0.18, tdf["rec"], marker="o", lw=2.4, color="#10b981", label="WHOOP Rec (%)")
        ax2.set_ylim(55, 86)
        ax2.set_ylabel("WHOOP Recovery (%)", color="#10b981")
        ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Mileage Ladder (<12 to 40+): VO2 Max & Recovery")

    # 5. Zone Mix across Mileage Tiers (Hard Z4-5 drops at 30+ mi/wk!)
    ax = axes[1, 1]
    if tier_summary:
        tdf = pd.DataFrame(tier_summary)
        x = np.arange(len(tdf))
        ax.bar(x, tdf["easy_pct"], color="#10b981", label="Easy (Z1–Z2)")
        ax.bar(x, tdf["gray_pct"], bottom=tdf["easy_pct"], color="#f59e0b", label="Steady (Z3)")
        ax.bar(x, tdf["hard_pct"], bottom=tdf["easy_pct"] + tdf["gray_pct"], color="#ef4444", label="Hard (Z4–Z5)")
        ax.set_xticks(x)
        ax.set_xticklabels(tdf["label"], fontsize=8.5)
        ax.set_ylabel("% of Weekly Run Time")
        ax.legend(fontsize=8)
    ax.set_title("Intensity Mix by Mileage Tier (Hard Drops at 30+)")

    # 6. HR Zones vs Power Zones (Same Runs)
    ax = axes[1, 2]
    if not pz_sub.empty:
        cats = ["Easy (Z1–2)", "Steady (Z3)", "Hard (Z4–5)"]
        hr_v = [pz_sub["easy_pct"].mean(), pz_sub["gray_pct"].mean(), pz_sub["hard_pct"].mean()]
        pw_v = [pz_sub["pz_easy_pct"].mean(), pz_sub["pz_mod_pct"].mean(), pz_sub["pz_hard_pct"].mean()]
        x = np.arange(3)
        ax.bar(x - 0.18, hr_v, width=0.35, color="#f59e0b", label="Garmin HR Zones")
        ax.bar(x + 0.18, pw_v, width=0.35, color="#6366f1", label="Running Power Zones")
        ax.set_xticks(x)
        ax.set_xticklabels(cats)
        ax.set_ylabel("% of Run Time")
        ax.legend(fontsize=8.5)
    ax.set_title("Why Garmin Z3 Feels Easy: HR vs. Power Zones")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "training_zone_distribution.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
