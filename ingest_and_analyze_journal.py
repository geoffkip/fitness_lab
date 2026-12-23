#!/usr/bin/env python3
"""Ingest 96,999 WHOOP journal_entries.csv rows into health.db (whoop_journal table)
and run controlled impact analysis on Recovery, RHR, HRV, Deep Sleep, and REM."""

import json
import os
import sqlite3
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

DB_PATH = "/home/antigravity/health.db"
CSV_PATH = "/home/antigravity/upload/5eb5ec6c-0f78-4586-b09b-c0937c30eda5/extracted/journal_entries.csv"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def main():
    df = pd.read_csv(CSV_PATH)
    # Map Cycle start time -> morning date of that cycle: (Cycle start time + 6h)[:10]
    cst = pd.to_datetime(df["Cycle start time"], errors="coerce")
    df["cycle_date"] = (cst + pd.Timedelta(hours=6)).dt.strftime("%Y-%m-%d")
    df["answered_yes"] = df["Answered yes"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    df["notes_clean"] = df["Notes"].where(df["Notes"].notna(), None)
    df = df.dropna(subset=["cycle_date", "Question text"]).drop_duplicates(subset=["cycle_date", "Question text"], keep="last")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS whoop_journal (
            date TEXT NOT NULL,
            question TEXT NOT NULL,
            answered_yes INTEGER NOT NULL,
            notes TEXT,
            cycle_start_time TEXT,
            PRIMARY KEY (date, question)
        )
    """)
    conn.execute("DELETE FROM whoop_journal")
    conn.executemany(
        "INSERT INTO whoop_journal (date, question, answered_yes, notes, cycle_start_time) VALUES (?, ?, ?, ?, ?)",
        list(zip(df["cycle_date"], df["Question text"], df["answered_yes"], df["notes_clean"], df["Cycle start time"]))
    )
    conn.commit()

    # Load daily_whoop and align cycle_date behaviors -> NEXT morning recovery/sleep/RHR/HRV
    w = pd.read_sql_query("""
        SELECT date, recovery_score, rhr_bpm, hrv_rmssd_ms, respiratory_rate,
               sleep_duration_min/60.0 AS sleep_hrs, deep_min, rem_min, day_strain
        FROM daily_whoop ORDER BY date
    """, conn).sort_values("date").reset_index(drop=True)
    conn.close()

    for c in ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "deep_min", "rem_min", "sleep_hrs"]:
        w[f"next_{c}"] = w[c].shift(-1)

    piv = df.pivot(index="cycle_date", columns="Question text", values="answered_yes").reset_index().rename(columns={"cycle_date": "date"})
    m = w.merge(piv, on="date", how="inner").dropna(subset=["next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms"]).reset_index(drop=True)

    # Evaluate every journal question with >= 25 Yes and >= 25 No days
    impacts = []
    q_cols = [c for c in piv.columns if c != "date"]
    for q in q_cols:
        sub = m[[q, "next_recovery_score", "next_rhr_bpm", "next_hrv_rmssd_ms", "next_deep_min", "next_rem_min", "day_strain"]].dropna()
        yes = sub[sub[q] == 1]
        no = sub[sub[q] == 0]
        if len(yes) < 25 or len(no) < 25:
            continue
        d_rec = float(yes["next_recovery_score"].mean() - no["next_recovery_score"].mean())
        d_rhr = float(yes["next_rhr_bpm"].mean() - no["next_rhr_bpm"].mean())
        d_hrv = float(yes["next_hrv_rmssd_ms"].mean() - no["next_hrv_rmssd_ms"].mean())
        d_deep = float(yes["next_deep_min"].mean() - no["next_deep_min"].mean())
        _, p_rec = ttest_ind(yes["next_recovery_score"], no["next_recovery_score"], equal_var=False)
        impacts.append({
            "question": q,
            "n_yes": int(len(yes)),
            "n_no": int(len(no)),
            "yes_pct": round(len(yes) / len(sub) * 100, 1),
            "rec_delta_pct": round(d_rec, 2),
            "rhr_delta_bpm": round(d_rhr, 2),
            "hrv_delta_ms": round(d_hrv, 2),
            "deep_delta_min": round(d_deep, 1),
            "p_val_rec": round(float(p_rec), 4),
        })

    imp_df = pd.DataFrame(impacts).sort_values("rec_delta_pct", ascending=False)
    top_pos = imp_df.head(10).to_dict("records")
    top_neg = imp_df.tail(10).sort_values("rec_delta_pct").to_dict("records")

    # Chart top positive & negative recovery drivers
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 8.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    show = pd.concat([imp_df.head(8), imp_df.tail(8).iloc[::-1]]).iloc[::-1]
    cols = ["#10b981" if v >= 0 else "#ef4444" for v in show["rec_delta_pct"]]
    ax1.barh(range(len(show)), show["rec_delta_pct"], color=cols, alpha=0.88)
    ax1.axvline(0, color="#334155", linewidth=1)
    ax1.set_yticks(range(len(show)))
    ax1.set_yticklabels([f"{q[:34]} (n={n})" for q, n in zip(show["question"], show["n_yes"])], fontsize=7.5)
    ax1.set_title("WHOOP Journal: Top Positive & Negative Recovery Drivers\n(Next-Morning Recovery Delta %)", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Next-Morning Recovery Change (% pts)")

    cols_rhr = ["#ef4444" if v >= 0 else "#3b82f6" for v in show["rhr_delta_bpm"]]
    ax2.barh(range(len(show)), show["rhr_delta_bpm"], color=cols_rhr, alpha=0.85)
    ax2.axvline(0, color="#334155", linewidth=1)
    ax2.set_yticks(range(len(show))); ax2.set_yticklabels([""] * len(show))
    ax2.set_title("Corresponding Next-Morning RHR Shift\n(Blue = Lower RHR, Red = Higher RHR)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Next-Morning RHR Change (bpm)")

    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "whoop_journal_impacts.png"), dpi=150)
    plt.close(fig)

    n_notes = int(df["notes_clean"].notna().sum())
    print(json.dumps({
        "rows_ingested": int(len(df)),
        "unique_days": int(df["cycle_date"].nunique()),
        "date_range": f"{df['cycle_date'].min()} to {df['cycle_date'].max()}",
        "unique_questions": int(df["Question text"].nunique()),
        "entries_with_notes": n_notes,
        "questions_tested_ge25_yes_no": int(len(imp_df)),
        "top_10_positive_recovery": top_pos,
        "top_10_negative_recovery": top_neg,
    }, indent=2))


if __name__ == "__main__":
    main()
