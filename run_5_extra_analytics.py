#!/usr/bin/env python3
"""
Run All 5 Extra Analytics:
  1. Personal Food Spike Leaderboard (Meal-by-Meal Peak Delta & iAUC)
  2. Evening Glucose -> Overnight Sleep, HRV, RHR & Next-Day WHOOP Recovery
  3. Unlogged Meal Detector from 2s Pixel Watch HR (pixel_hr_2s)
  4. Upgraded GlucoFM Dual-Stream Relative-Delta (Delta-BG) Model + Cross-Era Metabolic Score
  5. Post-Run Insulin-Sensitivity "Half-Life" Optimizer (iAUC/g-carb by hours since run)
"""

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/antigravity")
from run_glucofm_style_model import (
    load_all_cgm_5min, build_daily_grids, build_forecast_windows,
    GlucoFMDualStreamNet, SingleStreamTransformer, eval_masked_mae, DEVICE
)

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 10,
})


def cluster_meals(df_nut):
    """Group nutrition_logs rows within 30 min into distinct meal events."""
    df = df_nut.copy()
    df["ts"] = pd.to_datetime(df["logged_at"], errors="coerce")
    df = df.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    meals = []
    cur = []
    for _, r in df.iterrows():
        if not cur or (r["ts"] - cur[-1]["ts"]).total_seconds() <= 1800:
            cur.append(r)
        else:
            meals.append(cur)
            cur = [r]
    if cur:
        meals.append(cur)

    out = []
    for grp in meals:
        g = pd.DataFrame(grp)
        cals = float(g["calories"].sum())
        carbs = float(g["carbs_g"].sum())
        if carbs < 15.0 and cals < 150.0:
            continue
        names = [str(x).split("] ")[-1] for x in g["meal_name"].head(2)]
        label = " + ".join(names) + (f" (+{len(g)-2})" if len(g) > 2 else "")
        out.append({
            "ts": g["ts"].min(),
            "date": g["ts"].min().strftime("%Y-%m-%d"),
            "label": label[:44],
            "calories": cals,
            "carbs_g": carbs,
            "protein_g": float(g["protein_g"].sum()),
            "fat_g": float(g["fat_g"].sum()),
            "sugar_g": float(g["sugar_g"].sum()),
        })
    return pd.DataFrame(out)


def analytic_1_and_5(df_cgm):
    conn = sqlite3.connect(DB_PATH)
    df_nut = pd.read_sql(
        "SELECT date, logged_at, meal_name, calories, protein_g, carbs_g, fat_g, sugar_g "
        "FROM nutrition_logs WHERE date >= '2025-05-01' ORDER BY logged_at",
        conn,
    )
    acts = pd.read_sql(
        "SELECT start_time, activity_type, duration_min, distance_km FROM activities "
        "WHERE activity_type='running' AND start_time IS NOT NULL",
        conn,
    )
    conn.close()

    # Parse run end times (EST)
    run_ends = []
    for _, r in acts.iterrows():
        st = str(r["start_time"])
        try:
            if "Z" in st or "+" in st:
                t = pd.to_datetime(st, format="ISO8601", utc=True).tz_convert("America/New_York").tz_localize(None)
            else:
                t = pd.to_datetime(st)
            run_ends.append(t + pd.Timedelta(minutes=float(r["duration_min"] or 30.0)))
        except Exception:
            continue
    run_ends = sorted(run_ends)

    meals = cluster_meals(df_nut)
    cgm_ts = df_cgm["ts_est"].values
    cgm_bg = df_cgm["bg"].values

    scored = []
    for _, m in meals.iterrows():
        t0 = np.datetime64(m["ts"])
        i0 = np.searchsorted(cgm_ts, t0 - np.timedelta64(15, "m"), side="left")
        i_pre = np.searchsorted(cgm_ts, t0 + np.timedelta64(5, "m"), side="right")
        i_end = np.searchsorted(cgm_ts, t0 + np.timedelta64(120, "m"), side="right")
        if i_pre - i0 < 1 or i_end - i_pre < 6:
            continue
        bg0 = float(np.mean(cgm_bg[i0:i_pre]))
        post_ts = cgm_ts[i_pre:i_end]
        post_bg = cgm_bg[i_pre:i_end]
        mins = (post_ts - t0).astype("timedelta64[s]").astype(float) / 60.0
        peak_bg = float(np.max(post_bg))
        delta_peak = peak_bg - bg0
        excess = np.maximum(0.0, post_bg - bg0)
        iauc = float(np.trapezoid(excess, mins))
        bg_2h = float(post_bg[-1])

        # Hours since last run
        hrs_run = np.nan
        for re in reversed(run_ends):
            if re <= m["ts"]:
                hrs_run = (m["ts"] - re).total_seconds() / 3600.0
                break

        scored.append({
            **m.to_dict(),
            "bg0": bg0,
            "peak_bg": peak_bg,
            "delta_peak": delta_peak,
            "iauc": iauc,
            "bg_2h_delta": bg_2h - bg0,
            "delta_per_g": delta_peak / max(1.0, m["carbs_g"]),
            "iauc_per_g": iauc / max(1.0, m["carbs_g"]),
            "hrs_since_run": hrs_run,
        })

    df_m = pd.DataFrame(scored)
    print("=" * 88)
    print(f"1. PERSONAL FOOD SPIKE LEADERBOARD (n={len(df_m)} CGM-Paired Meals)")
    print("=" * 88)
    top_spikers = df_m.sort_values("delta_peak", ascending=False).head(8)
    print("TOP 8 BIGGEST SPIKERS (by Peak Delta BG):")
    print(top_spikers[["date", "label", "carbs_g", "bg0", "peak_bg", "delta_peak", "iauc"]].round(1).to_string(index=False))

    best_flat = df_m[df_m["carbs_g"] >= 25.0].sort_values("delta_peak", ascending=True).head(8)
    print("\nTOP 8 FLATTEST / BEST-TOLERATED MEALS (>=25g Carbs):")
    print(best_flat[["date", "label", "carbs_g", "bg0", "peak_bg", "delta_peak", "iauc"]].round(1).to_string(index=False))

    print("\n" + "=" * 88)
    print("5. POST-RUN INSULIN-SENSITIVITY 'HALF-LIFE' OPTIMIZER")
    print("=" * 88)
    df_m["run_bin"] = pd.cut(
        df_m["hrs_since_run"].fillna(999.0),
        bins=[-0.1, 4.0, 12.0, 24.0, 1000.0],
        labels=["0-4h Post-Run", "4-12h Post-Run", "12-24h Post-Run", ">24h / No Run"],
    )
    grp_run = df_m.groupby("run_bin", observed=False).agg(
        n_meals=("delta_peak", "count"),
        mean_carbs=("carbs_g", "mean"),
        mean_delta=("delta_peak", "mean"),
        delta_per_g=("delta_per_g", "mean"),
        iauc_per_g=("iauc_per_g", "mean"),
    ).round(2)
    print(grp_run.to_string())
    return df_m, grp_run


def analytic_2_sleep_recovery(df_cgm):
    print("\n" + "=" * 88)
    print("2. EVENING GLUCOSE (20:00-23:00) -> OVERNIGHT SLEEP, HRV, RHR & NEXT-DAY RECOVERY")
    print("=" * 88)
    eve = df_cgm[df_cgm["ts_est"].dt.hour.between(20, 22)].groupby("date").agg(
        eve_mean=("bg", "mean"),
        eve_peak=("bg", "max"),
        n_pts=("bg", "count"),
    ).reset_index()
    eve = eve[eve["n_pts"] >= 12].copy()
    eve["next_date"] = (pd.to_datetime(eve["date"]) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    conn = sqlite3.connect(DB_PATH)
    whoop = pd.read_sql(
        "SELECT date AS next_date, recovery_score, rhr_bpm, hrv_rmssd_ms, deep_min, rem_min, sleep_efficiency_pct "
        "FROM daily_whoop",
        conn,
    )
    conn.close()
    m = eve.merge(whoop, on="next_date", how="inner")
    m["era"] = np.where(m["date"] >= "2026-01-01", "Jan 2026", "May-Jun 2025")
    print(f"Matched nights with evening CGM + next-day WHOOP: n={len(m)}")
    for col, lbl in [
        ("recovery_score", "Next-Day WHOOP Recovery (%)"),
        ("hrv_rmssd_ms", "Next-Day WHOOP HRV (ms)"),
        ("rhr_bpm", "Next-Day WHOOP RHR (bpm)"),
        ("deep_min", "Deep Sleep (min)"),
        ("rem_min", "REM Sleep (min)"),
        ("sleep_efficiency_pct", "Sleep Efficiency (%)"),
    ]:
        v = m[["eve_mean", col]].dropna()
        if len(v) >= 6:
            r, p = stats.pearsonr(v["eve_mean"], v[col])
            print(f"  Evening Mean BG vs {lbl:28s} (n={len(v):2d}): r={r:+.3f} (p={p:.3g})")
    # Within-era check for 2025 only
    m25 = m[m["era"] == "May-Jun 2025"]
    if len(m25) >= 6:
        r25, p25 = stats.pearsonr(m25["eve_mean"], m25["hrv_rmssd_ms"])
        r25_rec, p25_rec = stats.pearsonr(m25["eve_mean"], m25["recovery_score"])
        print(f"  Within-2025 Only (n={len(m25)}): Eve BG vs HRV r={r25:+.3f} (p={p25:.3g}) | vs Recovery r={r25_rec:+.3f} (p={p25_rec:.3g})")
    return m


def analytic_3_unlogged_meal_detector():
    print("\n" + "=" * 88)
    print("3. UNLOGGED MEAL DETECTOR FROM 2-SECOND PIXEL WATCH HR (Dec 9-13, 2026)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH)
    hr_df = pd.read_sql("SELECT ts_est, date_est, bpm FROM pixel_hr_2s ORDER BY ts_est", conn)
    nut_df = pd.read_sql("SELECT logged_at, carbs_g FROM nutrition_logs WHERE date >= '2026-12-09'", conn)
    acts = pd.read_sql("SELECT start_time, duration_min FROM activities WHERE date >= '2026-12-09'", conn)
    conn.close()

    hr_df["ts"] = pd.to_datetime(hr_df["ts_est"], format="ISO8601")
    nut_df["ts"] = pd.to_datetime(nut_df["logged_at"], errors="coerce")
    nut_df = nut_df.dropna(subset=["ts"])
    # Distinct meal timestamps (>=20g carbs or meal cluster)
    meal_times = nut_df.groupby(nut_df["ts"].dt.floor("30min"))["carbs_g"].sum()
    meal_times = meal_times[meal_times >= 15.0].index.tolist()

    # Build 15-min daytime windows (08:00-22:00) excluding active workout windows
    work_ivs = []
    for _, a in acts.iterrows():
        try:
            st = str(a["start_time"])
            t = pd.to_datetime(st, format="ISO8601", utc=True).tz_convert("America/New_York").tz_localize(None) if ("Z" in st or "+" in st) else pd.to_datetime(st)
            work_ivs.append((t - pd.Timedelta(minutes=10), t + pd.Timedelta(minutes=float(a["duration_min"] or 30) + 20)))
        except Exception:
            continue

    hr_df["win"] = hr_df["ts"].dt.floor("15min")
    # Overnight min HR per date
    night_min = hr_df[hr_df["ts"].dt.hour.between(0, 6)].groupby("date_est")["bpm"].quantile(0.05).to_dict()

    rows = []
    for win_t, grp in hr_df.groupby("win"):
        if not (8 <= win_t.hour <= 21) or len(grp) < 100:
            continue
        if any(lo <= win_t <= hi for lo, hi in work_ivs):
            continue
        bpm = grp["bpm"].values
        rhr_d = night_min.get(win_t.strftime("%Y-%m-%d"), 42.0)
        dhr = float(np.mean(bpm) - rhr_d)
        rmssd = float(np.sqrt(np.mean(np.diff(bpm) ** 2)))
        sd = float(np.std(bpm))
        is_post_meal = any(10 <= (win_t - mt).total_seconds() / 60.0 <= 90 for mt in meal_times)
        is_fasting = all(abs((win_t - mt).total_seconds() / 60.0) > 150 for mt in meal_times)
        if is_post_meal or is_fasting:
            rows.append({"ts": win_t, "dhr": dhr, "rmssd": rmssd, "sd": sd, "is_meal": int(is_post_meal)})

    wdf = pd.DataFrame(rows)
    m1 = wdf[wdf["is_meal"] == 1]
    m0 = wdf[wdf["is_meal"] == 0]
    t_hr, p_hr = stats.ttest_ind(m1["dhr"], m0["dhr"], equal_var=False)
    t_rm, p_rm = stats.ttest_ind(m1["rmssd"], m0["rmssd"], equal_var=False)

    # 5-fold blocked CV AUC
    X = wdf[["dhr", "rmssd", "sd"]].values
    y = wdf["is_meal"].values
    kf = KFold(n_splits=5, shuffle=False)
    oof = np.zeros(len(wdf))
    for tr, te in kf.split(X):
        clf = LogisticRegression().fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    auc = float(roc_auc_score(y, oof))
    print(f"Daytime 15-min windows (Dec 9-13): Post-Meal n={len(m1)} vs Non-Meal/Fasting n={len(m0)}")
    print(f"  Delta-HR above overnight min : Post-Meal = +{m1['dhr'].mean():.1f} bpm vs Non-Meal = +{m0['dhr'].mean():.1f} bpm (p={p_hr:.3g})")
    print(f"  2s RMSSD Micro-Jitter        : Post-Meal = {m1['rmssd'].mean():.2f} vs Non-Meal = {m0['rmssd'].mean():.2f} bpm (p={p_rm:.3g})")
    print(f"  Unlogged Meal Detector 5-Fold Blocked ROC-AUC (2s HR only): {auc:.3f}")
    return wdf, auc


def analytic_4_glucofm_delta(df_cgm):
    print("\n" + "=" * 88)
    print("4. UPGRADED GlucoFM RELATIVE-DELTA (Delta-BG) MODEL & CROSS-ERA METABOLIC SCORES")
    print("=" * 88)
    X, M, S, E, days = build_daily_grids(df_cgm)

    # Cross-era State & Event summary
    era_rows = []
    for di, d in enumerate(days):
        m_d = M[di] > 0
        if m_d.sum() < 24:
            continue
        era = "May-Jun 2025" if d < "2026-01-01" else ("Jan 2026" if d < "2026-12-01" else "Dec 2026")
        x_obs = X[di][m_d]
        e_obs = np.abs(E[di][m_d])
        era_rows.append({
            "era": era,
            "state_mean": float(S[di][m_d].mean()),
            "event_abs_mean": float(e_obs.mean()),
            "event_p95": float(np.percentile(e_obs, 95)),
            "tir_70_140": float(100.0 * np.mean((x_obs >= 70) & (x_obs <= 140))),
        })
    edf = pd.DataFrame(era_rows).groupby("era").agg(
        days=("state_mean", "count"),
        slow_state_mean=("state_mean", "mean"),
        fast_event_abs=("event_abs_mean", "mean"),
        fast_event_p95=("event_p95", "mean"),
        tir_70_140=("tir_70_140", "mean"),
    ).round(1)
    print("Cross-Era GlucoFM State (Baseline) vs. Event (Excursion) Phenotype:")
    print(edf.to_string())

    # Relative-Delta 2h trajectory forecasting: target = hy - last_obs
    samples = build_forecast_windows(X, M, S, E, days, ctx_steps=24, horizon_steps=24)
    test_days = set(days[-18:]) | {"2026-12-13"}
    tr_s = [s for s in samples if s[0] not in test_days]
    te_s = [s for s in samples if s[0] in test_days]

    def pack_rel(slist):
        cx = np.stack([s[2] for s in slist])
        cs = np.stack([s[3] for s in slist])
        ce = np.stack([s[4] for s in slist])
        cm = np.stack([s[5] for s in slist])
        circ = np.stack([s[6] for s in slist])
        hy = np.stack([s[7] for s in slist])
        hm = np.stack([s[8] for s in slist])
        last_obs = np.array([cx[i, cm[i] > 0][-1] for i in range(len(slist))], dtype=np.float32)[:, None]
        return cx - last_obs, cs - last_obs, ce, cm, circ, hy - last_obs, hm

    cx_tr, cs_tr, ce_tr, cm_tr, circ_tr, dy_tr, hm_tr = pack_rel(tr_s)
    cx_te, cs_te, ce_te, cm_te, circ_te, dy_te, hm_te = pack_rel(te_s)
    sd_d = float(dy_tr.std())

    mae_pers = eval_masked_mae(np.zeros_like(dy_te), dy_te, hm_te)

    # Single-Stream Relative
    ds_ss = TensorDataset(
        torch.tensor(cx_tr / sd_d), torch.tensor(cm_tr), torch.tensor(circ_tr),
        torch.tensor(dy_tr / sd_d), torch.tensor(hm_tr)
    )
    m_ss = SingleStreamTransformer().to(DEVICE)
    opt = torch.optim.AdamW(m_ss.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(25):
        m_ss.train()
        for cx_b, cm_b, c_b, y_b, m_b in DataLoader(ds_ss, batch_size=64, shuffle=True):
            p = m_ss(cx_b.to(DEVICE), cm_b.to(DEVICE), c_b.to(DEVICE))
            loss = (torch.abs(p - y_b.to(DEVICE)) * m_b.to(DEVICE)).sum() / m_b.to(DEVICE).sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    m_ss.eval()
    with torch.no_grad():
        pred_ss = m_ss(torch.tensor(cx_te / sd_d).to(DEVICE), torch.tensor(cm_te).to(DEVICE), torch.tensor(circ_te).to(DEVICE)).cpu().numpy() * sd_d
    mae_ss = eval_masked_mae(pred_ss, dy_te, hm_te)

    # GlucoFM Dual-Stream Relative
    ds_fm = TensorDataset(
        torch.tensor(cs_tr / sd_d), torch.tensor(ce_tr / sd_d), torch.tensor(cm_tr), torch.tensor(circ_tr),
        torch.tensor(dy_tr / sd_d), torch.tensor(hm_tr)
    )
    m_fm = GlucoFMDualStreamNet().to(DEVICE)
    opt = torch.optim.AdamW(m_fm.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(25):
        m_fm.train()
        for cs_b, ce_b, cm_b, c_b, y_b, m_b in DataLoader(ds_fm, batch_size=64, shuffle=True):
            p = m_fm(cs_b.to(DEVICE), ce_b.to(DEVICE), cm_b.to(DEVICE), c_b.to(DEVICE))
            loss = (torch.abs(p - y_b.to(DEVICE)) * m_b.to(DEVICE)).sum() / m_b.to(DEVICE).sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward(); opt.step()
    m_fm.eval()
    with torch.no_grad():
        pred_fm = m_fm(torch.tensor(cs_te / sd_d).to(DEVICE), torch.tensor(ce_te / sd_d).to(DEVICE), torch.tensor(cm_te).to(DEVICE), torch.tensor(circ_te).to(DEVICE)).cpu().numpy() * sd_d
    mae_fm = eval_masked_mae(pred_fm, dy_te, hm_te)

    print(f"\nRelative-Delta (Delta-BG) 2h Trajectory MAE across ALL Held-Out Days (n={len(te_s)}):")
    print(f"  Persistence (Delta=0)         : {mae_pers:.2f} mg/dL")
    print(f"  Single-Stream Transformer     : {mae_ss:.2f} mg/dL")
    print(f"  GlucoFM Dual-Stream           : {mae_fm:.2f} mg/dL")
    return edf, (mae_pers, mae_ss, mae_fm)


def main():
    df_cgm = load_all_cgm_5min()
    df_m, grp_run = analytic_1_and_5(df_cgm)
    m_sleep = analytic_2_sleep_recovery(df_cgm)
    wdf, auc_meal = analytic_3_unlogged_meal_detector()
    edf, rel_maes = analytic_4_glucofm_delta(df_cgm)

    # Combined 4-panel visual summary
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))

    # Panel 1: Top 8 Spikers
    ax = axes[0, 0]
    top = df_m.sort_values("delta_peak", ascending=False).head(8).iloc[::-1]
    lbls = [f"{r['label'][:26]} ({r['carbs_g']:.0f}g)" for _, r in top.iterrows()]
    ax.barh(lbls, top["delta_peak"], color="#f472b6", height=0.6)
    ax.set_xlabel("Peak Glucose Rise Above Pre-Meal (mg/dL)")
    ax.set_title("1. Top 8 Meal Glucose Spikers", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Panel 2: Post-Run Insulin Sensitivity Half-Life
    ax = axes[0, 1]
    bins = grp_run.index.astype(str).tolist()
    vals = grp_run["iauc_per_g"].fillna(0).values
    bars = ax.bar(bins, vals, color=["#34d399", "#38bdf8", "#fbbf24", "#f87171"], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("2h iAUC per Gram of Carb (mg*min/dL/g)")
    ax.set_title("5. Post-Run Insulin-Sensitivity Window", fontweight="bold")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Evening Glucose vs Next-Day HRV
    ax = axes[1, 0]
    for era_n, col in [("May-Jun 2025", "#38bdf8"), ("Jan 2026", "#f472b6")]:
        sub = m_sleep[m_sleep["era"] == era_n]
        ax.scatter(sub["eve_mean"], sub["hrv_rmssd_ms"], color=col, s=55, alpha=0.85, label=era_n)
    ax.set_xlabel("Evening Mean Glucose (20:00–23:00, mg/dL)")
    ax.set_ylabel("Next-Day WHOOP HRV (ms)")
    ax.set_title("2. Evening Glucose vs. Next-Day HRV", fontweight="bold")
    ax.legend(frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel 4: Upgraded Relative-Delta GlucoFM vs Persistence
    ax = axes[1, 1]
    names = ["Persistence\n(Delta=0)", "Single-Stream\n(Delta-BG)", "GlucoFM\nDual-Stream"]
    bars = ax.bar(names, rel_maes, color=["#64748b", "#a78bfa", "#34d399"], width=0.5)
    for b, v in zip(bars, rel_maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Held-Out 2h Delta-BG MAE (mg/dL)")
    ax.set_title(f"4. Upgraded Relative-Delta GlucoFM (Meal AUC={auc_meal:.2f})", fontweight="bold")
    ax.set_ylim(0, max(rel_maes) * 1.2)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "extra_5_analytics.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
