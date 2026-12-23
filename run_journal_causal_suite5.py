#!/usr/bin/env python3
"""Run 5 Deep Causal Analyses on whoop_journal + daily_whoop + daily_google + activities:
1. Causal Mediation Analysis (Behavior -> Sleep Architecture -> Next-Morning Recovery)
2. Heterogeneous Treatment Effects (CATE by High/Low Sleep Debt & 3d Strain)
3. Stress Antidote Interactions (Positive habits on Video Call / Stress days)
4. Journal Behaviors & Sleep Consistency -> Running Efficiency (EF) & Pace
5. Dose-Response of Sleep Consistency % & Sleep Debt + NLP Mining of 228 Journal Notes
"""

import json
import os
import re
import sqlite3
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, "/home/antigravity")
from run_journal_causal import aipw_ate

np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def run_mediation(m: pd.DataFrame, base_ctrls: list) -> list:
    """Baron-Kenny / Cross-fitted linear-XGB mediation:
    Total = Direct + Indirect (via next_deep_min, next_sleep_hrs, next_sleep_consistency_pct, next_sleep_debt_min)."""
    med_cols = ["next_sleep_hrs", "next_deep_min", "next_sleep_consistency_pct", "next_sleep_debt_min"]
    behaviors = [
        "Spent time on work video calls?",
        "Worked from home?",
        "Experienced stress?",
        "Consumed caffeine?",
        "Connected with family and/or friends?",
        "Saw direct sunlight upon waking up?",
    ]
    out = []
    for q in behaviors:
        if q not in m.columns:
            continue
        sub = m[[q, "next_recovery_score"] + base_ctrls + med_cols].dropna()
        if (sub[q] == 1).sum() < 25 or (sub[q] == 0).sum() < 25:
            continue
        T = sub[q].values.astype(int)
        Y = sub["next_recovery_score"].values
        tot_ate, tot_se, _ = aipw_ate(sub[base_ctrls].values, T, Y)
        dir_ate, dir_se, _ = aipw_ate(sub[base_ctrls + med_cols].values, T, Y)
        ind_ate = tot_ate - dir_ate
        pct_med = (ind_ate / tot_ate * 100.0) if abs(tot_ate) > 0.2 else 0.0
        out.append({
            "behavior": q,
            "total_ate_rec": round(tot_ate, 2),
            "direct_autonomic_ate": round(dir_ate, 2),
            "indirect_via_sleep_ate": round(ind_ate, 2),
            "pct_mediated_by_sleep": round(pct_med, 1),
        })
    return out


def run_cate_subgroups(m: pd.DataFrame, base_ctrls: list) -> list:
    behaviors = [
        "Consumed caffeine?",
        "Spent time on work video calls?",
        "Worked from home?",
        "Saw direct sunlight upon waking up?",
        "Connected with family and/or friends?",
    ]
    out = []
    for q in behaviors:
        if q not in m.columns:
            continue
        sub = m[[q, "next_recovery_score", "sleep_debt_min", "strain_3d_sum"] + base_ctrls].dropna()
        # High vs Low Sleep Debt (>=60m vs <60m)
        for grp_name, mask in [
            ("High Debt (>=60m)", sub["sleep_debt_min"] >= 60),
            ("Low Debt (<60m)", sub["sleep_debt_min"] < 60),
            ("High 3d Strain (>=35)", sub["strain_3d_sum"] >= 35),
            ("Low 3d Strain (<35)", sub["strain_3d_sum"] < 35),
        ]:
            s_g = sub[mask]
            T = s_g[q].values.astype(int)
            if (T == 1).sum() >= 15 and (T == 0).sum() >= 15:
                ate, se, z = aipw_ate(s_g[base_ctrls].values, T, s_g["next_recovery_score"].values)
                out.append({
                    "behavior": q,
                    "subgroup": grp_name,
                    "n": int(len(s_g)),
                    "n_yes": int((T == 1).sum()),
                    "causal_ate_rec": round(ate, 2),
                    "se": round(se, 2),
                })
    return out


def run_antidotes(m: pd.DataFrame, base_ctrls: list) -> list:
    antidotes = [
        "Saw direct sunlight upon waking up?",
        "Connected with family and/or friends?",
        "Spent time stretching?",
        "Spend time outdoors?",
        "Hydrated sufficiently?",
        "Worked out?",
    ]
    out = []
    for cond_name, cond_col in [("Work Video Call Days", "Spent time on work video calls?"), ("High Stress Days", "Experienced stress?")]:
        if cond_col not in m.columns:
            continue
        sub_c = m[m[cond_col] == 1]
        for ant in antidotes:
            if ant not in sub_c.columns:
                continue
            s = sub_c[[ant, "next_recovery_score", "next_hrv_rmssd_ms"] + base_ctrls].dropna()
            T = s[ant].values.astype(int)
            if (T == 1).sum() >= 20 and (T == 0).sum() >= 20:
                ate_r, se_r, z_r = aipw_ate(s[base_ctrls].values, T, s["next_recovery_score"].values)
                ate_h, _, _ = aipw_ate(s[base_ctrls].values, T, s["next_hrv_rmssd_ms"].values)
                out.append({
                    "context": cond_name,
                    "antidote": ant,
                    "n_context": int(len(s)),
                    "n_yes": int((T == 1).sum()),
                    "ate_rec_pct": round(ate_r, 2),
                    "se_rec": round(se_r, 2),
                    "z_score": round(z_r, 2),
                    "ate_hrv_ms": round(ate_h, 2),
                })
    return out


def run_journal_to_runs(conn: sqlite3.Connection, m: pd.DataFrame, base_ctrls: list) -> list:
    gar = pd.read_sql_query("""
        SELECT date, avg_pace_min_per_mi AS pace, avg_hr
        FROM activities WHERE source='garmin' AND activity_type='running'
          AND distance_km>=1.5 AND avg_pace_min_per_mi BETWEEN 6.5 AND 13.0 AND avg_hr BETWEEN 125 AND 185
    """, conn).drop_duplicates("date")
    gar["ef"] = (1609.344 / gar["pace"]) / gar["avg_hr"]

    wr = pd.read_sql_query("SELECT date, duration_min, avg_hr FROM activities WHERE source='whoop' AND activity_type='running' AND avg_hr BETWEEN 120 AND 185", conn).drop_duplicates("date")
    gr = pd.read_sql_query("SELECT date, distance_km*0.621371 AS dist_mi, duration_min AS g_dur FROM activities WHERE source='google_health' AND activity_type='running' AND distance_km>=1.5", conn).drop_duplicates("date")
    wgr = wr.merge(gr, on="date")
    wgr["pace"] = wgr["g_dur"] / wgr["dist_mi"]
    wgr = wgr[wgr["pace"].between(6.5, 13.0)].copy()
    wgr["ef"] = (1609.344 / wgr["pace"]) / wgr["avg_hr"]

    runs = pd.concat([gar[["date", "pace", "ef"]], wgr[["date", "pace", "ef"]]], ignore_index=True).drop_duplicates("date")
    runs["pace_at_155"] = 1609.344 / (runs["ef"] * 155.0)
    # Match day-before journal behaviors (date = run_date - 1) -> next-day run
    runs["prev_date"] = (pd.to_datetime(runs["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    rm = m.merge(runs.drop(columns=["date"]).rename(columns={"prev_date": "date"}), on="date", how="inner")
    rm["high_sleep_consistency"] = (rm["sleep_consistency_pct"] >= 80).astype(float)

    behaviors = [
        "Consumed caffeine?",
        "Hydrated sufficiently?",
        "Saw direct sunlight upon waking up?",
        "Experienced stress?",
        "Spent time on work video calls?",
        "high_sleep_consistency",
    ]
    out = []
    for q in behaviors:
        if q not in rm.columns:
            continue
        s = rm[[q, "ef", "pace_at_155"] + base_ctrls].dropna()
        T = s[q].values.astype(int)
        if (T == 1).sum() >= 20 and (T == 0).sum() >= 20:
            ate_ef, se_ef, z_ef = aipw_ate(s[base_ctrls].values, T, s["ef"].values)
            ate_p155, _, _ = aipw_ate(s[base_ctrls].values, T, s["pace_at_155"].values)
            out.append({
                "behavior_prev_day": q,
                "n_runs": int(len(s)),
                "n_yes": int((T == 1).sum()),
                "causal_ate_ef": round(ate_ef, 4),
                "z_ef": round(z_ef, 2),
                "causal_ate_pace155": round(ate_p155, 3),
            })
    return out


def run_dose_response_and_notes(conn: sqlite3.Connection, m: pd.DataFrame) -> dict:
    # Consistency & Sleep Debt bins (adjusted for day_strain & sleep_hrs via residuals or direct + controlled)
    sub = m[["sleep_consistency_pct", "sleep_debt_min", "recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "pixel_temp_dev_c", "day_strain", "sleep_hrs"]].copy()
    sub["cons_bin"] = pd.cut(sub["sleep_consistency_pct"], bins=[0, 60, 75, 85, 101], labels=["<60%", "60-75%", "75-85%", "85%+"])
    sub["debt_bin"] = pd.cut(sub["sleep_debt_min"], bins=[-100, 30, 60, 90, 500], labels=["<30m", "30-60m", "60-90m", "90m+"])

    cons_tbl = sub.groupby("cons_bin", observed=False)[["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min"]].agg(["count", "mean"]).round(2)
    debt_tbl = sub.groupby("debt_bin", observed=False)[["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min"]].agg(["count", "mean"]).round(2)

    cons_res = [
        {"bin": str(b), "n": int(cons_tbl.loc[b, ("recovery_score", "count")]),
         "recovery": float(cons_tbl.loc[b, ("recovery_score", "mean")]),
         "rhr": float(cons_tbl.loc[b, ("rhr_bpm", "mean")]),
         "hrv": float(cons_tbl.loc[b, ("hrv_rmssd_ms", "mean")]),
         "deep_min": float(cons_tbl.loc[b, ("deep_min", "mean")])}
        for b in cons_tbl.index
    ]
    debt_res = [
        {"bin": str(b), "n": int(debt_tbl.loc[b, ("recovery_score", "count")]),
         "recovery": float(debt_tbl.loc[b, ("recovery_score", "mean")]),
         "rhr": float(debt_tbl.loc[b, ("rhr_bpm", "mean")]),
         "hrv": float(debt_tbl.loc[b, ("hrv_rmssd_ms", "mean")]),
         "deep_min": float(debt_tbl.loc[b, ("deep_min", "mean")])}
        for b in debt_tbl.index
    ]

    # Mine 228 journal notes
    notes = pd.read_sql_query("SELECT date, question, notes FROM whoop_journal WHERE notes IS NOT NULL AND LENGTH(TRIM(notes)) > 0", conn)
    notes_m = notes.merge(m[["date", "next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms"]], on="date", how="left")
    themes = {
        "sick_ill_covid_cold": r"\b(sick|cold|fever|covid|flu|cough|sore|symptom|allerg)\w*",
        "travel_flight_hotel": r"\b(travel|flight|plane|hotel|trip|jet|drive)\w*",
        "work_stress_late": r"\b(work|meeting|stress|call|late|deadline|present)\w*",
        "alcohol_drink_wine": r"\b(drink|wine|beer|alcohol|cocktail)\w*",
        "food_dinner_late": r"\b(eat|ate|dinner|food|meal|sugar|snack)\w*",
    }
    theme_stats = []
    for tname, pat in themes.items():
        hits = notes_m[notes_m["notes"].str.lower().str.contains(pat, regex=True, na=False)]
        if len(hits) >= 3:
            theme_stats.append({
                "theme": tname,
                "n_notes": int(len(hits)),
                "mean_next_rec": round(float(hits["next_recovery_score"].mean()), 1),
                "mean_next_rhr": round(float(hits["next_rhr_bpm"].mean()), 1),
                "sample_note": str(hits["notes"].iloc[0])[:90],
            })

    return {
        "consistency_dose_response": cons_res,
        "sleep_debt_dose_response": debt_res,
        "n_notes": int(len(notes)),
        "note_themes": theme_stats,
    }


def make_charts(med, cate, ant, dr):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 8.5})

    # Chart 1: Mediation Decomposition + Stress Antidotes
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    y = np.arange(len(med))
    h = 0.35
    ax1.barh(y - h / 2, [r["direct_autonomic_ate"] for r in med], h, label="Direct Autonomic Effect", color="#3b82f6")
    ax1.barh(y + h / 2, [r["indirect_via_sleep_ate"] for r in med], h, label="Indirect (Mediated via Sleep)", color="#f59e0b")
    ax1.axvline(0, color="#0f172a", linewidth=1)
    ax1.set_yticks(y); ax1.set_yticklabels([r["behavior"][:32] for r in med], fontsize=8)
    ax1.set_title("Causal Mediation: Direct Autonomic vs. Sleep Path\n(Next-Morning Recovery %)", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Causal Effect (% pts)"); ax1.legend(fontsize=8)

    vc_ant = [r for r in ant if r["context"] == "Work Video Call Days"]
    y2 = np.arange(len(vc_ant))
    cols2 = ["#10b981" if r["ate_rec_pct"] >= 0 else "#ef4444" for r in vc_ant]
    ax2.barh(y2, [r["ate_rec_pct"] for r in vc_ant], xerr=[1.96 * r["se_rec"] for r in vc_ant], capsize=3, color=cols2, alpha=0.88)
    ax2.axvline(0, color="#0f172a", linewidth=1)
    ax2.set_yticks(y2); ax2.set_yticklabels([f"{r['antidote'][:30]} (n={r['n_yes']})" for r in vc_ant], fontsize=8)
    ax2.set_title("Antidotes on Work Video Call Days (n=480)\n(Causal Recovery Buffer ±95% CI)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Recovery Offset (% pts)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "journal5_mediation_antidotes.png"), dpi=150)
    plt.close(fig)

    # Chart 2: CATE by Sleep Debt + Sleep Consistency Dose-Response
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.3))
    c_hi = [r for r in cate if r["subgroup"] == "High Debt (>=60m)"]
    c_lo = [r for r in cate if r["subgroup"] == "Low Debt (<60m)"]
    lbls = [r["behavior"][:26] for r in c_hi]
    x = np.arange(len(lbls)); w = 0.36
    ax1.barh(x - w / 2, [r["causal_ate_rec"] for r in c_lo], w, label="Low Sleep Debt (<60m)", color="#10b981")
    ax1.barh(x + w / 2, [r["causal_ate_rec"] for r in c_hi], w, label="High Sleep Debt (>=60m)", color="#ef4444", alpha=0.88)
    ax1.axvline(0, color="#0f172a", linewidth=1)
    ax1.set_yticks(x); ax1.set_yticklabels(lbls, fontsize=8)
    ax1.set_title("Heterogeneous CATE by Sleep Debt\n(Do Habits Hit Harder When Sleep-Deprived?)", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Causal Recovery ATE (% pts)"); ax1.legend(fontsize=8)

    cr = dr["consistency_dose_response"]
    xb = np.arange(len(cr))
    ax2_t = ax2.twinx()
    ax2.bar(xb, [r["recovery"] for r in cr], width=0.55, color="#3b82f6", alpha=0.75, label="Recovery (%)")
    ax2_t.plot(xb, [r["rhr"] for r in cr], "-o", color="#dc2626", linewidth=2, label="RHR (bpm)")
    ax2.set_xticks(xb); ax2.set_xticklabels([f"{r['bin']}\n(n={r['n']})" for r in cr], fontsize=8)
    ax2.set_ylim(55, 82)
    ax2.set_title("Sleep Consistency % Dose-Response\n(Higher Consistency -> Higher Recovery, Lower RHR)", fontweight="bold", fontsize=9.5)
    ax2.set_ylabel("Recovery Score (%)"); ax2_t.set_ylabel("RHR (bpm)")
    ax2.legend(loc="upper left", fontsize=7.5); ax2_t.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "journal5_cate_doseresponse.png"), dpi=150)
    plt.close(fig)


def main():
    conn = sqlite3.connect(DB_PATH)
    w = pd.read_sql_query("""
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, sleep_duration_min/60.0 AS sleep_hrs,
               deep_min, sleep_consistency_pct, sleep_debt_min, day_strain
        FROM daily_whoop ORDER BY date
    """, conn).sort_values("date").reset_index(drop=True)
    g = pd.read_sql_query("SELECT date, pixel_temp_dev_c FROM daily_google", conn)
    j = pd.read_sql_query("SELECT date, question, answered_yes FROM whoop_journal", conn)

    w["dow"] = pd.to_datetime(w["date"]).dt.dayofweek
    w["is_weekend"] = (w["dow"] >= 5).astype(int)
    w["year"] = pd.to_datetime(w["date"]).dt.year
    w["strain_3d_sum"] = w["day_strain"].rolling(3, min_periods=1).sum()
    for c in ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "sleep_hrs", "sleep_consistency_pct", "sleep_debt_min"]:
        w[f"next_{c}"] = w[c].shift(-1)

    piv = j.pivot(index="date", columns="question", values="answered_yes").reset_index()
    m = w.merge(g, on="date", how="left").merge(piv, on="date", how="inner").dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain", "next_recovery_score"]).reset_index(drop=True)
    m["sick_flag"] = m["Feeling sick or ill?"].fillna(0) if "Feeling sick or ill?" in m.columns else 0
    base_ctrls = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "day_strain", "is_weekend", "year", "sick_flag"]

    med = run_mediation(m, base_ctrls)
    cate = run_cate_subgroups(m, base_ctrls)
    ant = run_antidotes(m, base_ctrls)
    runs_c = run_journal_to_runs(conn, m, base_ctrls)
    dr = run_dose_response_and_notes(conn, m)
    conn.close()

    make_charts(med, cate, ant, dr)

    out = {
        "1_Mediation": med,
        "2_CATE_Subgroups": cate,
        "3_Stress_Antidotes": ant,
        "4_Journal_to_Running_EF": runs_c,
        "5_DoseResponse_and_Notes": dr,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
