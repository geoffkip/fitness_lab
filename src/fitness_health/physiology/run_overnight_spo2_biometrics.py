#!/usr/bin/env python3
"""Overnight SpO2, Respiratory Rate & Skin-Temperature Stability Audit.

Combines 25,915 high-resolution overnight Pixel Watch SpO2 readings (Oct-Dec 2026)
with 1,527 nights of WHOOP SpO2, Respiratory Rate, and Skin Temperature to quantify:
  - Nocturnal oxygen dip frequency (<92% and <90% readings per night)
  - Correlation between Pixel nightly SpO2 stability and next-morning WHOOP recovery/sleep
  - Lifestyle & physiological drivers of WHOOP Respiratory Rate & Skin Temp spikes
    (alcohol, late dinners, high strain, illness, and summer vs. winter seasonality).
"""

from __future__ import annotations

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
ART_DIR = get_artifact_dir("physiology", "run_overnight_spo2_biometrics")
os.makedirs(ART_DIR, exist_ok=True)


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        spo2_pts = pd.read_sql_query(
            """
            SELECT date, value_num AS spo2
            FROM google_data_points
            WHERE data_type='oxygen-saturation' AND value_num BETWEEN 70 AND 100
            ORDER BY date
            """,
            conn,
        )
        whoop = pd.read_sql_query(
            """
            SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms,
                   sleep_duration_min, deep_min, rem_min, day_strain,
                   respiratory_rate, spo2_pct, skin_temp_c
            FROM daily_whoop ORDER BY date
            """,
            conn,
        )
        j_all = pd.read_sql_query(
            """
            SELECT date, question, answered_yes FROM whoop_journal
            WHERE question IN ('Have any alcoholic drinks?', 'Ate food close to bedtime?', 'Feeling sick or ill?', 'Experienced stress?')
            """,
            conn,
        )

    print("=== OVERNIGHT SpO2, RESPIRATORY RATE & SKIN-TEMP STABILITY ===")
    if whoop.empty:
        print("No WHOOP biometric rows available.")
        return

    # 1. High-resolution Pixel overnight SpO2 analysis
    pix_nightly = pd.DataFrame()
    if not spo2_pts.empty:
        pix_nightly = (
            spo2_pts.groupby("date")["spo2"]
            .agg(
                samples="count",
                mean_spo2="mean",
                p05_spo2=lambda s: float(np.percentile(s, 5)),
                min_spo2="min",
                pct_below_92=lambda s: float((s < 92.0).mean() * 100.0),
                pct_below_90=lambda s: float((s < 90.0).mean() * 100.0),
            )
            .reset_index()
        )
        pix_nightly = pix_nightly[pix_nightly["samples"] >= 30]
        print(
            f"Pixel High-Res SpO2: {len(spo2_pts):,} readings across {len(pix_nightly)} nights | "
            f"Mean={spo2_pts['spo2'].mean():.2f}% | Nightly P05={pix_nightly['p05_spo2'].mean():.2f}% | "
            f"Min={pix_nightly['min_spo2'].mean():.2f}% | % time <92%={pix_nightly['pct_below_92'].mean():.2f}% | "
            f"% time <90%={pix_nightly['pct_below_90'].mean():.2f}%"
        )
        pm = pix_nightly.merge(whoop, on="date", how="inner")
        if len(pm) >= 15:
            r_rec, p_rec = stats.pearsonr(pm["p05_spo2"], pm["recovery_score"].fillna(pm["recovery_score"].mean()))
            r_whoop, p_whoop = stats.pearsonr(pm["mean_spo2"], pm["spo2_pct"].fillna(pm["spo2_pct"].mean()))
            print(
                f"Pixel vs WHOOP Overlap (n={len(pm)} nights): Pixel Mean ({pm['mean_spo2'].mean():.2f}%) vs "
                f"WHOOP SpO2 ({pm['spo2_pct'].mean():.2f}%), r={r_whoop:+.3f} (p={p_whoop:.4f}) | "
                f"Pixel P05 -> Recovery r={r_rec:+.3f} (p={p_rec:.4f})"
            )

    # 2. Long-term WHOOP SpO2, Respiratory Rate & Skin Temp drivers
    w = whoop.copy()
    w["dt"] = pd.to_datetime(w["date"])
    w["month"] = w["dt"].dt.month
    w["strain_prev"] = w["day_strain"].shift(1)
    qmap = {
        "Have any alcoholic drinks?": "alcohol",
        "Ate food close to bedtime?": "late_meal",
        "Feeling sick or ill?": "sick",
        "Experienced stress?": "stress",
    }
    if not j_all.empty:
        j_all["col"] = j_all["question"].map(qmap)
        jp = j_all.pivot_table(index="date", columns="col", values="answered_yes", aggfunc="max").reset_index()
        w = w.merge(jp, on="date", how="left")
    for c in ("alcohol", "late_meal", "sick", "stress"):
        if c not in w.columns:
            w[c] = np.nan

    print(
        f"\nWHOOP 4-Year Baselines (n={len(w)} nights): "
        f"SpO2={w['spo2_pct'].mean():.2f}% (±{w['spo2_pct'].std():.2f}) | "
        f"Resp Rate={w['respiratory_rate'].mean():.2f} rpm (±{w['respiratory_rate'].std():.2f}) | "
        f"Skin Temp={w['skin_temp_c'].mean():.2f}°C (±{w['skin_temp_c'].std():.2f})"
    )

    # Controlled OLS for Respiratory Rate, Skin Temp, and SpO2
    reg = w.dropna(subset=["respiratory_rate", "skin_temp_c", "spo2_pct", "alcohol", "late_meal", "strain_prev"]).copy()
    reg["high_strain"] = (reg["strain_prev"] >= 14.0).astype(float)
    reg["sick"] = reg["sick"].fillna(0.0)
    reg["stress"] = reg["stress"].fillna(0.0)
    driver_rows = []
    if len(reg) >= 40:
        X = sm.add_constant(reg[["alcohol", "late_meal", "high_strain", "stress", "sick"]])
        print(f"\n--- Controlled Drivers of Overnight Vitals (n={len(reg)} nights) ---")
        for out_c, olbl in [("respiratory_rate", "Resp Rate (rpm)"), ("skin_temp_c", "Skin Temp (°C)"), ("spo2_pct", "WHOOP SpO2 (%)")]:
            fit = sm.OLS(reg[out_c], X).fit(cov_type="HC3")
            parts = []
            for v in ("alcohol", "late_meal", "high_strain", "stress", "sick"):
                b, p = float(fit.params[v]), float(fit.pvalues[v])
                if out_c == "respiratory_rate":
                    driver_rows.append({"driver": v, "rr_b": b, "rr_p": p})
                parts.append(f"{v}: {b:+.3f} (p={p:.3f})")
            print(f"  {olbl:16s} -> " + " | ".join(parts))

    # Monthly seasonality of Skin Temp & Resp Rate
    m_df = w.groupby("month")[["respiratory_rate", "skin_temp_c", "spo2_pct"]].mean()

    # Plot 2x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Overnight SpO2, Respiratory Rate & Skin-Temperature Stability", fontsize=14, fontweight="bold")

    # 1. Pixel High-Res SpO2 histogram
    ax = axes[0, 0]
    if not spo2_pts.empty:
        ax.hist(spo2_pts["spo2"], bins=30, color="#38bdf8", alpha=0.85, edgecolor="#0f172a", lw=0.4)
        ax.axvline(92.0, color="#f59e0b", ls="--", lw=1.5, label="92% Dip Threshold")
        ax.axvline(90.0, color="#ef4444", ls="--", lw=1.5, label="90% Desat Threshold")
        ax.axvline(spo2_pts["spo2"].mean(), color="#10b981", lw=2.0, label=f"Mean {spo2_pts['spo2'].mean():.1f}%")
        ax.legend(fontsize=8.5)
    ax.set_title("Pixel Watch High-Res Overnight SpO2 Distribution")
    ax.set_xlabel("SpO2 (%)")
    ax.set_ylabel("Reading Count")

    # 2. Nightly Pixel SpO2 mean & P05 trend
    ax = axes[0, 1]
    if not pix_nightly.empty:
        xdt = pd.to_datetime(pix_nightly["date"])
        ax.plot(xdt, pix_nightly["mean_spo2"], lw=2.0, color="#38bdf8", label="Nightly Mean SpO2")
        ax.plot(xdt, pix_nightly["p05_spo2"], lw=1.8, color="#f59e0b", label="Nightly 5th Percentile")
        ax.fill_between(xdt, pix_nightly["p05_spo2"], pix_nightly["mean_spo2"], color="#38bdf8", alpha=0.15)
        ax.tick_params(axis="x", rotation=25)
        ax.legend(fontsize=8.5)
    ax.set_title("Nightly Pixel SpO2 Stability (Mean vs. 5th Percentile)")
    ax.set_ylabel("SpO2 (%)")

    # 3. Drivers of Respiratory Rate elevation
    ax = axes[1, 0]
    if driver_rows:
        ddf = pd.DataFrame(driver_rows)
        cols = ["#ef4444" if v > 0 else "#10b981" for v in ddf["rr_b"]]
        ax.barh(ddf["driver"], ddf["rr_b"], color=cols, alpha=0.85)
        ax.axvline(0, color="#0f172a", lw=1.1)
        for i, (_, r) in enumerate(ddf.iterrows()):
            sig = "**" if r["rr_p"] < 0.01 else ("*" if r["rr_p"] < 0.05 else "")
            ax.text(r["rr_b"] + (0.01 if r["rr_b"] >= 0 else -0.01), i, f"{r['rr_b']:+.2f} {sig}", va="center", ha="left" if r["rr_b"] >= 0 else "right", fontsize=9)
    ax.set_title("Controlled Drivers of Overnight Respiratory Rate (rpm)")
    ax.set_xlabel("Δ Breaths / Min")

    # 4. Monthly seasonality of Skin Temp & Resp Rate
    ax = axes[1, 1]
    if not m_df.empty:
        months = m_df.index
        ax.plot(months, m_df["skin_temp_c"], marker="o", lw=2.3, color="#f97316", label="Skin Temp (°C)")
        ax.set_ylabel("Skin Temp (°C)", color="#f97316")
        ax2 = ax.twinx()
        ax2.plot(months, m_df["respiratory_rate"], marker="s", lw=2.0, color="#6366f1", label="Resp Rate (rpm)")
        ax2.set_ylabel("Resp Rate (rpm)", color="#6366f1")
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"])
    ax.set_title("Annual Seasonal Rhythm: Skin Temp & Respiratory Rate")

    plt.tight_layout()
    out = os.path.join(ART_DIR, "overnight_spo2_biometrics.png")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved chart: {out}")


if __name__ == "__main__":
    main()
