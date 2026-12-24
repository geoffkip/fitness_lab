#!/usr/bin/env python3
"""Travel, Jet-Lag, Timezone-Shift & Return-Home Causal Impact Analysis.

Quantifies how flights, jet lag, sleeping away from home, vacation days, and
multi-timezone trips (+6h/+8h Eastbound, -3h Westbound, and Return-Home flights)
affect WHOOP Recovery, RHR, HRV, Sleep Duration, Deep+REM, and Daily Steps.
Includes a dedicated case study of the April 2024 Spain trip (Barcelona / El Campello / Relleu).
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
ART_DIR = get_artifact_dir("causal", "run_travel_impact")
os.makedirs(ART_DIR, exist_ok=True)

EASTBOUND_TRIPS = [
    ("Netherlands Jun 2023 (+6h)", "2023-06-15", "2023-06-29"),
    ("Malawi Mar 2025 (+6/+7h)", "2025-03-29", "2025-04-11"),
    ("East Africa Dec 2025 (+8h)", "2025-12-23", "2026-01-01"),
]

WESTBOUND_TRIPS = [
    ("San Diego Dec 2023 (-3h)", "2023-12-23", "2024-01-01"),
    ("West Coast Jun 2025 (-3h)", "2025-06-09", "2025-06-12"),
    ("West Coast Sep 2026 (-3h)", "2026-09-06", "2026-09-11"),
]

SPAIN_2024_WINDOW = ("2024-04-08", "2024-04-28")


def _parse_tz_hrs(raw_json: str | None) -> float:
    if not raw_json:
        return np.nan
    try:
        tz = json.loads(raw_json).get("timezone_offset")
        if not tz:
            return np.nan
        sign = 1 if tz[0] == "+" else -1
        hh, mm = tz[1:].split(":")
        return sign * (int(hh) + int(mm) / 60.0)
    except Exception:
        return np.nan


def load_travel_panel(conn: sqlite3.Connection) -> pd.DataFrame:
    whoop = pd.read_sql_query(
        """
        SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms,
               sleep_duration_min, deep_min, rem_min, sleep_efficiency_pct,
               day_strain, respiratory_rate, skin_temp_c, raw_json
        FROM daily_whoop
        ORDER BY date
        """,
        conn,
    )
    whoop["dt"] = pd.to_datetime(whoop["date"])
    whoop["year"] = whoop["dt"].dt.year
    whoop["sleep_h"] = whoop["sleep_duration_min"] / 60.0
    whoop["restorative_min"] = whoop["deep_min"].fillna(0.0) + whoop["rem_min"].fillna(0.0)
    whoop["tz_hrs"] = whoop["raw_json"].apply(_parse_tz_hrs)

    goog = pd.read_sql_query("SELECT date, steps, vo2_max AS pixel_vo2 FROM daily_google", conn)
    df = whoop.merge(goog, on="date", how="left")

    j_map = {
        "Traveled on a plane?": "plane",
        "Experienced jet lag?": "jet_lag",
        "Slept in the same bed as usual?": "same_bed",
        "Took a vacation day?": "vacation",
        "Travelled in a car or train?": "car_train",
        "Have any alcoholic drinks?": "alcohol",
        "Ate food close to bedtime?": "late_meal",
    }
    j_df = pd.read_sql_query("SELECT date, question, answered_yes FROM whoop_journal", conn)
    j_df = j_df[j_df["question"].isin(j_map)].copy()
    if not j_df.empty:
        j_df["col"] = j_df["question"].map(j_map)
        jp = j_df.pivot_table(index="date", columns="col", values="answered_yes", aggfunc="max").reset_index()
        df = df.merge(jp, on="date", how="left")

    for col in ("plane", "jet_lag", "same_bed", "vacation", "car_train", "alcohol", "late_meal"):
        if col not in df.columns:
            df[col] = np.nan
    df["away_bed"] = 1.0 - df["same_bed"]
    df["strain_prev"] = df["day_strain"].shift(1)
    return df


def _pool_event_study(df_idx: pd.DataFrame, trips: list[tuple[str, str, str]], day_range: range, anchor: str = "start") -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for _, s_str, e_str in trips:
        s_dt, e_dt = pd.Timestamp(s_str), pd.Timestamp(e_str)
        base = df_idx.loc[(df_idx.index >= s_dt - pd.Timedelta(days=10)) & (df_idx.index <= s_dt - pd.Timedelta(days=2))]
        if len(base) < 3:
            continue
        b_rec = base["recovery_score"].mean()
        b_rhr = base["rhr_bpm"].mean()
        b_hrv = base["hrv_rmssd_ms"].mean()
        b_slp = base["sleep_h"].mean()
        b_dr = base["restorative_min"].mean()
        ref = s_dt if anchor == "start" else e_dt
        for d_off in day_range:
            td = ref + pd.Timedelta(days=d_off)
            if td in df_idx.index:
                r = df_idx.loc[td]
                rows.append(
                    {
                        "day": d_off,
                        "rec": float(r["recovery_score"]),
                        "d_rec": float(r["recovery_score"] - b_rec),
                        "d_rhr": float(r["rhr_bpm"] - b_rhr),
                        "d_hrv": float(r["hrv_rmssd_ms"] - b_hrv),
                        "slp": float(r["sleep_h"]),
                        "d_slp": float(r["sleep_h"] - b_slp),
                        "d_dr": float(r["restorative_min"] - b_dr),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby("day").mean()


def run_controlled_fe_models(df: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    req_cols = ["plane", "jet_lag", "away_bed", "vacation", "alcohol", "late_meal", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_h"]
    reg = df.dropna(subset=req_cols).copy()
    if len(reg) < 40:
        return {}
    yr_dums = pd.get_dummies(reg["year"], prefix="yr", drop_first=True, dtype=float)
    X = pd.concat([reg[["plane", "jet_lag", "away_bed", "vacation", "alcohol", "late_meal", "strain_prev"]].fillna(0.0), yr_dums], axis=1)
    X = sm.add_constant(X)

    results: dict[str, dict[str, dict[str, float]]] = {}
    for outcome in ("recovery_score", "rhr_bpm", "hrv_rmssd_ms", "sleep_h", "restorative_min", "sleep_efficiency_pct"):
        y = reg[outcome].dropna()
        if len(y) < 40:
            continue
        fit = sm.OLS(y, X.loc[y.index]).fit(cov_type="HC3")
        results[outcome] = {}
        for var in ("plane", "jet_lag", "away_bed", "vacation", "alcohol"):
            results[outcome][var] = {
                "beta": float(fit.params[var]),
                "se": float(fit.bse[var]),
                "p": float(fit.pvalues[var]),
                "n": int(len(y)),
            }
    return results


def plot_event_study(east_df: pd.DataFrame, west_df: pd.DataFrame, ret_df: pd.DataFrame, spain_df: pd.DataFrame) -> str:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Personal Travel & Jet-Lag Event Study (+6h/+8h Eastbound, -3h Westbound, Return Home & Spain 2024)", fontsize=14, fontweight="bold")

    # Panel 1: Recovery trajectory Eastbound vs Westbound
    ax = axes[0, 0]
    if not east_df.empty:
        ax.plot(east_df.index, east_df["d_rec"], marker="o", lw=2.5, color="#ef4444", label="Eastbound +6h to +8h (n=3)")
    if not west_df.empty:
        ax.plot(west_df.index, west_df["d_rec"], marker="s", lw=2.2, color="#3b82f6", label="Westbound -3h (n=3)")
    ax.axhline(0, color="#64748b", ls="--", lw=1)
    ax.axvline(0, color="#0f172a", ls=":", lw=1.2, label="Arrival Day 0")
    ax.set_title("Outbound Recovery Trajectory (Δ vs. Pre-Trip Baseline)")
    ax.set_xlabel("Days Relative to Arrival")
    ax.set_ylabel("Δ WHOOP Recovery (% pts)")
    ax.legend(fontsize=9)

    # Panel 2: Return-Home delayed slump
    ax = axes[0, 1]
    if not ret_df.empty:
        ax.bar(ret_df.index - 0.18, ret_df["d_rec"], width=0.35, color="#f59e0b", alpha=0.88, label="Δ Recovery (% pts)")
        ax2 = ax.twinx()
        ax2.plot(ret_df.index + 0.18, ret_df["d_hrv"], marker="D", lw=2.4, color="#8b5cf6", label="Δ HRV (ms)")
        ax2.set_ylabel("Δ HRV (ms)", color="#8b5cf6")
        ax2.axhline(0, color="#8b5cf6", ls=":", lw=0.8, alpha=0.5)
    ax.axhline(0, color="#64748b", ls="--", lw=1)
    ax.set_title("Return-Home Slump After Eastbound Trips (-6h to -8h)")
    ax.set_xlabel("Days After Returning Home")
    ax.set_ylabel("Δ WHOOP Recovery (% pts)")
    ax.legend(loc="upper right", fontsize=9)

    # Panel 3: Eastbound Sleep & Deep+REM shock and rebound
    ax = axes[1, 0]
    if not east_df.empty:
        ax.bar(east_df.index, east_df["d_dr"], color=["#ef4444" if v < 0 else "#10b981" for v in east_df["d_dr"]], alpha=0.85, label="Δ Deep+REM (min)")
        ax2 = ax.twinx()
        ax2.plot(east_df.index, east_df["slp"], marker="o", lw=2.3, color="#0284c7", label="Total Sleep (h)")
        ax2.axhline(7.0, color="#0284c7", ls="--", lw=1, alpha=0.6)
        ax2.set_ylabel("Total Sleep (hrs)", color="#0284c7")
    ax.axhline(0, color="#64748b", ls="--", lw=1)
    ax.set_title("Eastbound (+6h–+8h) Sleep & Restorative Rebound")
    ax.set_xlabel("Days Relative to Arrival")
    ax.set_ylabel("Δ Deep + REM (min)")

    # Panel 4: April 2024 Spain Case Study
    ax = axes[1, 1]
    if not spain_df.empty:
        x_lbls = [d[5:] for d in spain_df["date"]]
        x = np.arange(len(spain_df))
        cols = ["#ef4444" if r < 34 else ("#f59e0b" if r < 67 else "#10b981") for r in spain_df["recovery_score"]]
        ax.bar(x, spain_df["recovery_score"], color=cols, alpha=0.85, label="Recovery (%)")
        ax2 = ax.twinx()
        ax2.plot(x, spain_df["hrv_rmssd_ms"], marker="o", lw=2.0, color="#6366f1", label="HRV (ms)")
        ax2.set_ylabel("HRV (ms)", color="#6366f1")
        ax.set_xticks(x[::2])
        ax.set_xticklabels(x_lbls[::2], rotation=40, ha="right", fontsize=8)
        # Annotate phases if dates present
        if "2024-04-10" in spain_df["date"].values:
            i_arr = list(spain_df["date"]).index("2024-04-10")
            ax.axvline(i_arr, color="#dc2626", ls="--", lw=1.2)
            ax.text(i_arr + 0.2, 95, "Arrive Spain\n(3.7h sleep)", fontsize=8, color="#dc2626", fontweight="bold")
        if "2024-04-22" in spain_df["date"].values:
            i_ret = list(spain_df["date"]).index("2024-04-22")
            ax.axvline(i_ret, color="#d97706", ls="--", lw=1.2)
            ax.text(i_ret + 0.2, 95, "Return Home\n(Slump)", fontsize=8, color="#d97706", fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_title("Case Study: April 2024 Spain Trip (Barcelona → El Campello)")
    ax.set_ylabel("WHOOP Recovery (%)")

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "travel_event_study.png")
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_causal_and_contexts(fe_res: dict[str, dict[str, dict[str, float]]], df: pd.DataFrame) -> str:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("Controlled Causal Effects of Travel Behaviors (Year-FE + Alcohol/Strain Adjusted)", fontsize=13, fontweight="bold")

    # Panel 1: Forest plot for Recovery (%)
    ax = axes[0]
    rec_fe = fe_res.get("recovery_score") or {}
    labels_map = [
        ("vacation", "Vacation Day"),
        ("away_bed", "Away From Home Bed"),
        ("jet_lag", "Experienced Jet Lag"),
        ("alcohol", "Alcohol (Confounder)"),
        ("plane", "Traveled on a Plane"),
    ]
    if rec_fe:
        ys = np.arange(len(labels_map))
        betas = [rec_fe[k]["beta"] for k, _ in labels_map]
        cis = [1.96 * rec_fe[k]["se"] for k, _ in labels_map]
        cols = ["#10b981" if b > 0 else "#ef4444" for b in betas]
        ax.barh(ys, betas, xerr=cis, color=cols, alpha=0.85, capsize=4)
        ax.axvline(0, color="#0f172a", lw=1.2)
        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for _, lbl in labels_map])
        for y_i, (k, _) in enumerate(labels_map):
            b, p = rec_fe[k]["beta"], rec_fe[k]["p"]
            sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            ax.text(b + (0.6 if b >= 0 else -0.6), y_i, f"{b:+.1f}% {sig}", va="center", ha="left" if b >= 0 else "right", fontsize=9, fontweight="bold")
    ax.set_title("Controlled Effect on WHOOP Recovery (%) (±95% CI)")
    ax.set_xlabel("Causal Estimate β (% Recovery Points)")

    # Panel 2: Context Comparison (Home Normal vs Away Work vs Away Vacation vs Home Staycation)
    ax = axes[1]
    sub = df.dropna(subset=["away_bed", "vacation", "recovery_score", "hrv_rmssd_ms"]).copy()
    if not sub.empty:
        ctx_defs = [
            ("Home\n(Normal)", (sub["away_bed"] == 0) & (sub["vacation"] == 0)),
            ("Away\n(Non-Vac)", (sub["away_bed"] == 1) & (sub["vacation"] == 0)),
            ("Away\n(Vacation)", (sub["away_bed"] == 1) & (sub["vacation"] == 1)),
            ("Home\n(Staycation)", (sub["away_bed"] == 0) & (sub["vacation"] == 1)),
        ]
        names, recs, hrvs = [], [], []
        for nm, mask in ctx_defs:
            g = sub[mask]
            if len(g) >= 3:
                names.append(f"{nm}\n(n={len(g)})")
                recs.append(g["recovery_score"].mean())
                hrvs.append(g["hrv_rmssd_ms"].mean())
        x = np.arange(len(names))
        ax.bar(x - 0.18, recs, width=0.35, color="#38bdf8", label="Recovery (%)")
        ax2 = ax.twinx()
        ax2.plot(x + 0.18, hrvs, marker="o", lw=2.5, color="#10b981", label="HRV (ms)")
        ax2.set_ylabel("HRV RMSSD (ms)", color="#10b981")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(55, 86)
        ax.set_ylabel("Mean Recovery (%)")
        ax.set_title("Travel Context: Stress Relief Boosts Vacation HRV")
        ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "travel_causal_and_spain.png")
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        df = load_travel_panel(conn)

    print("=== TRAVEL, JET-LAG & TIMEZONE-SHIFT CAUSAL IMPACT ===")
    print(f"Panel rows: {len(df)} days ({df['date'].min()} to {df['date'].max()})")

    # Raw Welch tests for headline journal behaviors
    for col, lbl in [
        ("plane", "Plane travel"),
        ("jet_lag", "Jet lag"),
        ("vacation", "Vacation day"),
        ("away_bed", "Away from home bed"),
        ("car_train", "Car/Train travel"),
    ]:
        sub = df.dropna(subset=[col, "recovery_score"])
        y1, y0 = sub[sub[col] == 1], sub[sub[col] == 0]
        if len(y1) >= 5 and len(y0) >= 5:
            d_rec = y1["recovery_score"].mean() - y0["recovery_score"].mean()
            _, p_rec = stats.ttest_ind(y1["recovery_score"], y0["recovery_score"], equal_var=False)
            d_dr = y1["restorative_min"].mean() - y0["restorative_min"].mean()
            d_hrv = y1["hrv_rmssd_ms"].mean() - y0["hrv_rmssd_ms"].mean()
            d_st = y1["steps"].dropna().mean() - y0["steps"].dropna().mean()
            print(
                f"Raw {lbl} (n={len(y1)}): ΔRecovery = {d_rec:+.2f}% (p={p_rec:.4f}) | "
                f"ΔHRV = {d_hrv:+.2f} ms | ΔDeep+REM = {d_dr:+.1f} min | ΔSteps = {d_st:+.0f}/day"
            )

    # Year-FE & confounder-controlled OLS
    fe_res = run_controlled_fe_models(df)
    if fe_res:
        print("\n--- Controlled Year-FE OLS (controlling for year, alcohol, late meal, prior strain) ---")
        for var in ("plane", "vacation", "away_bed", "jet_lag", "alcohol"):
            rec_v = fe_res["recovery_score"][var]
            rhr_v = fe_res["rhr_bpm"][var]
            hrv_v = fe_res["hrv_rmssd_ms"][var]
            slp_v = fe_res["sleep_h"][var]
            print(
                f"FE {var:9s} (n={rec_v['n']}): Recovery {rec_v['beta']:+.2f}% (p={rec_v['p']:.4f}) | "
                f"RHR {rhr_v['beta']:+.2f} bpm (p={rhr_v['p']:.4f}) | "
                f"HRV {hrv_v['beta']:+.2f} ms (p={hrv_v['p']:.4f}) | Sleep {slp_v['beta']:+.2f}h"
            )

    # Pooled timezone-shift event studies
    df_idx = df.set_index("dt")
    east_df = _pool_event_study(df_idx, EASTBOUND_TRIPS, range(-2, 8), anchor="start")
    west_df = _pool_event_study(df_idx, WESTBOUND_TRIPS, range(-2, 8), anchor="start")
    ret_df = _pool_event_study(df_idx, EASTBOUND_TRIPS, range(1, 8), anchor="end")
    spain_df = df[(df["date"] >= SPAIN_2024_WINDOW[0]) & (df["date"] <= SPAIN_2024_WINDOW[1])].copy()

    if not east_df.empty and 0 in east_df.index and 2 in east_df.index:
        print(
            f"\nEastbound (+6h to +8h, n=3 trips): Day 0 Arrival = {east_df.loc[0, 'rec']:.1f}% "
            f"(Δ{east_df.loc[0, 'd_rec']:+.1f}%, Sleep {east_df.loc[0, 'slp']:.2f}h, ΔDeep+REM {east_df.loc[0, 'd_dr']:+.0f}m) -> "
            f"Day +2 Adapted = {east_df.loc[2, 'rec']:.1f}% (Δ{east_df.loc[2, 'd_rec']:+.1f}%, ΔRHR {east_df.loc[2, 'd_rhr']:+.1f} bpm)"
        )
    if not ret_df.empty and 1 in ret_df.index and 6 in ret_df.index:
        print(
            f"Return-Home (-6h to -8h, n=3 trips): Return +1d = {ret_df.loc[1, 'rec']:.1f}% (Sleep {ret_df.loc[1, 'slp']:.2f}h) -> "
            f"Delayed Slump Return +6d = {ret_df.loc[6, 'rec']:.1f}% (Δ{ret_df.loc[6, 'd_rec']:+.1f}%, ΔHRV {ret_df.loc[6, 'd_hrv']:+.1f} ms)"
        )
    if not spain_df.empty:
        settled = spain_df[(spain_df["date"] >= "2024-04-13") & (spain_df["date"] <= "2024-04-21")]
        if not settled.empty:
            print(
                f"April 2024 Spain Case Study (Settled Apr 13–21): Mean Recovery = {settled['recovery_score'].mean():.1f}%, "
                f"Mean RHR = {settled['rhr_bpm'].mean():.1f} bpm, Mean HRV = {settled['hrv_rmssd_ms'].mean():.1f} ms "
                f"(peak {settled['hrv_rmssd_ms'].max():.1f} ms), Mean Steps = {settled['steps'].mean():,.0f}/day"
            )

    f1 = plot_event_study(east_df, west_df, ret_df, spain_df)
    f2 = plot_causal_and_contexts(fe_res, df)
    print(f"\nSaved charts:\n  - {f1}\n  - {f2}")


if __name__ == "__main__":
    main()
