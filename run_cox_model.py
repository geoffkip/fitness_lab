#!/usr/bin/env python3
"""Fit a Time-Varying Cox Proportional Hazards model for Green-Recovery Streak Survival on health.db."""

import json
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import CoxPHFitter, CoxTimeVaryingFitter

sys.path.insert(0, "/home/antigravity")
from train_shap_models import load_daily_panel

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def main():
    conn = sqlite3.connect(DB_PATH)
    df = load_daily_panel(conn)
    conn.close()

    df["hrv_30d_med"] = df["hrv_rmssd_ms"].rolling(30, min_periods=10).median().shift(1)
    df["hrv_vs_med"] = df["hrv_rmssd_ms"] - df["hrv_30d_med"]
    df["next_rec"] = df["recovery_score"].shift(-1)
    df["ran"] = (df["run_min"] > 0).astype(float)
    df["lifted"] = (df["strength_min"] > 0).astype(float)

    covs = ["day_strain", "ran", "lifted", "sleep_hrs", "rhr_vs_med", "hrv_vs_med", "strain_3d_sum"]
    sub = df[["date", "recovery_score", "next_rec"] + covs].dropna().reset_index(drop=True)

    # Build Green-recovery spells (each spell starts when recovery_score >= 67 after a <67 day or start)
    tv_rows = []
    spell_id = 0
    in_spell = False
    t_day = 0

    for i in range(len(sub)):
        r = sub.iloc[i]
        is_green = r["recovery_score"] >= 67.0
        next_drops = r["next_rec"] < 67.0

        if is_green:
            if not in_spell:
                spell_id += 1
                in_spell = True
                t_day = 0
            # Check consecutive calendar day
            tv_rows.append({
                "spell_id": spell_id,
                "start": t_day,
                "stop": t_day + 1,
                "event": 1 if next_drops else 0,
                "day_strain": r["day_strain"],
                "ran": r["ran"],
                "lifted": r["lifted"],
                "sleep_hrs": r["sleep_hrs"],
                "rhr_vs_med": r["rhr_vs_med"],
                "hrv_vs_med": r["hrv_vs_med"],
                "strain_3d_sum": r["strain_3d_sum"],
            })
            t_day += 1
            if next_drops:
                in_spell = False
        else:
            in_spell = False

    tv_df = pd.DataFrame(tv_rows)
    ctv = CoxTimeVaryingFitter(penalizer=0.01)
    ctv.fit(tv_df, id_col="spell_id", event_col="event", start_col="start", stop_col="stop")

    summ = ctv.summary[["coef", "exp(coef)", "se(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(4)

    # Also fit spell-level CoxPH on Day-1 covariates for clean survival curve visualization
    first_days = tv_df.groupby("spell_id").agg(
        duration=("stop", "max"),
        event=("event", "max"),
        day_strain=("day_strain", "mean"),
        ran=("ran", "mean"),
        lifted=("lifted", "mean"),
        sleep_hrs=("sleep_hrs", "mean"),
        rhr_vs_med=("rhr_vs_med", "mean"),
        hrv_vs_med=("hrv_vs_med", "mean"),
        strain_3d_sum=("strain_3d_sum", "mean"),
    ).reset_index(drop=True)
    cph = CoxPHFitter(penalizer=0.01).fit(first_days, duration_col="duration", event_col="event")

    # Charts
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    # Forest plot of Hazard Ratios
    hrs = summ["exp(coef)"].values
    lo = summ["exp(coef) lower 95%"].values
    hi = summ["exp(coef) upper 95%"].values
    names = summ.index.tolist()
    y_pos = np.arange(len(names))
    ax1.axvline(1.0, color="#475569", linestyle="--", linewidth=1.2)
    ax1.errorbar(hrs, y_pos, xerr=[hrs - lo, hi - hrs], fmt="o", color="#2563eb", ecolor="#93c5fd", elinewidth=3, capsize=4)
    ax1.set_yticks(y_pos); ax1.set_yticklabels(names)
    ax1.set_xlabel("Hazard Ratio (exp(coef)) for Dropping Below Green")
    ax1.set_title("Time-Varying Cox PH: Hazard Ratios (95% CI)", fontweight="bold")

    # Survival curves: Moderate Lift/Walk vs High-Strain Run
    base_row = first_days[covs].median().to_dict()
    scen_lift = pd.DataFrame([{**base_row, "day_strain": 10.0, "ran": 0.0, "lifted": 1.0}])
    scen_run = pd.DataFrame([{**base_row, "day_strain": 15.0, "ran": 1.0, "lifted": 0.0}])
    scen_rest = pd.DataFrame([{**base_row, "day_strain": 6.0, "ran": 0.0, "lifted": 0.0}])

    s_rest = cph.predict_survival_function(scen_rest)
    s_lift = cph.predict_survival_function(scen_lift)
    s_run = cph.predict_survival_function(scen_run)

    ax2.step(s_rest.index, s_rest.values.ravel() * 100, where="post", color="#16a34a", linewidth=2, label="Rest/Walk (Strain 6)")
    ax2.step(s_lift.index, s_lift.values.ravel() * 100, where="post", color="#2563eb", linewidth=2, label="Strength Day (Strain 10)")
    ax2.step(s_run.index, s_run.values.ravel() * 100, where="post", color="#dc2626", linewidth=2, label="Hard Run (Strain 15)")
    ax2.set_xlim(0, 7)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Consecutive Green Days")
    ax2.set_ylabel("Probability of Staying Green (≥67%)")
    ax2.set_title(f"Cox Survival Curves (C-index = {cph.concordance_index_:.3f})", fontweight="bold")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "cox_hazard_ratios.png"), dpi=150)
    plt.close(fig)

    print(json.dumps({
        "n_green_days": int(len(tv_df)),
        "n_spells": int(spell_id),
        "n_drops_below_green": int(tv_df["event"].sum()),
        "cph_concordance_index": round(float(cph.concordance_index_), 3),
        "time_varying_cox_summary": summ.to_dict(orient="index"),
    }, indent=2))


if __name__ == "__main__":
    main()
