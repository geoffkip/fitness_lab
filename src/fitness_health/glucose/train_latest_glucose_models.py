#!/usr/bin/env python3
"""
Retrain All Glucose Models on Full Latest Data (through Dec 16 Stelo / Dec 19 HR & Nutrition)
=============================================================================================
1. Non-Invasive 5-Min Models on all n=965 paired Dec 13-16 points:
   - Leave-One-Day-Out (LODO) CV across all 4 days (strict zero leakage!)
   - 5-Fold Contiguous Blocked CV
   - Compares Ridge vs ExtraTrees across: HR Only, HR + Nutrition, HR + Nutrition + Daily Baseline
2. GlucoFM Dual-Stream (State + Event) Delta-BG Transformer on ALL CGM eras (incl. all 965 Dec 13-16 pts)
3. Generates non-invasive inference for Dec 17-19 (incl. Today's 5.27-mi run day!)
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fitness_health.glucose.run_2s_hr_glucose_model import extract_features_at_timestamps
from fitness_health.glucose.run_glucofm_style_model import (
    load_all_cgm_5min, build_daily_grids, build_forecast_windows,
    GlucoFMDualStreamNet, SingleStreamTransformer, eval_masked_mae, DEVICE
)

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("glucose", "train_latest_glucose_models")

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


def load_paired_dec13_16():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    hr_df = pd.read_sql(
        "SELECT ts_est, date_est, bpm FROM pixel_hr_2s WHERE date_est >= '2026-12-12' ORDER BY ts_est",
        conn,
    )
    bg_rows = conn.execute(
        "SELECT value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND date >= '2026-12-13'"
    ).fetchall()
    meals = pd.read_sql(
        "SELECT logged_at, carbs_g, sugar_g, protein_g, fat_g FROM nutrition_logs WHERE date >= '2026-12-13' ORDER BY logged_at",
        conn,
    )
    whoop_d = pd.read_sql("SELECT date, rhr_bpm, hrv_rmssd_ms, recovery_score FROM daily_whoop WHERE date >= '2026-12-12'", conn)
    pix_d = pd.read_sql("SELECT date, pixel_rhr, pixel_hrv_ms, steps FROM daily_google WHERE date >= '2026-12-12'", conn)
    conn.close()

    hr_df["ts"] = pd.to_datetime(hr_df["ts_est"], format="ISO8601")
    pts = []
    for val, rj in bg_rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        ts_est = pd.to_datetime(ts, format="ISO8601", utc=True).tz_convert("America/New_York").tz_localize(None)
        pts.append((ts_est, float(val)))
    bg_df = pd.DataFrame(pts, columns=["ts", "bg"]).sort_values("ts").reset_index(drop=True)
    meals["ts"] = pd.to_datetime(meals["logged_at"], errors="coerce")
    meals = meals.dropna(subset=["ts"]).copy()

    daily_meta = whoop_d.merge(pix_d, on="date", how="outer").set_index("date")
    return hr_df, bg_df, meals, daily_meta


def add_daily_baseline(feat_df, daily_meta):
    out = feat_df.copy()
    ds = out["ts"].dt.strftime("%Y-%m-%d")
    for col in ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "pixel_rhr", "pixel_hrv_ms"]:
        out[col] = ds.map(daily_meta[col]).astype(float)
    return out


def eval_lodo_and_bcv(X_df, y, dates, cols, mod_fn):
    # Leave-One-Day-Out CV
    uniq_days = sorted(np.unique(dates))
    oof_lodo = np.zeros(len(y))
    for d in uniq_days:
        m_te = dates == d
        m_tr = ~m_te
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(X_df.loc[m_tr, cols].values))
        X_te = sc.transform(imp.transform(X_df.loc[m_te, cols].values))
        oof_lodo[m_te] = mod_fn().fit(X_tr, y[m_tr]).predict(X_te)

    # 5-fold Contiguous Blocked CV
    kf = KFold(n_splits=5, shuffle=False)
    oof_bcv = np.zeros(len(y))
    for tr, te in kf.split(X_df):
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        X_tr = sc.fit_transform(imp.fit_transform(X_df.iloc[tr][cols].values))
        X_te = sc.transform(imp.transform(X_df.iloc[te][cols].values))
        oof_bcv[te] = mod_fn().fit(X_tr, y[tr]).predict(X_te)

    return {
        "lodo_mae": float(mean_absolute_error(y, oof_lodo)),
        "lodo_r2": float(r2_score(y, oof_lodo)),
        "lodo_r": float(stats.pearsonr(y, oof_lodo)[0]),
        "bcv_mae": float(mean_absolute_error(y, oof_bcv)),
        "bcv_r2": float(r2_score(y, oof_bcv)),
        "oof_lodo": oof_lodo,
    }


def main():
    hr_df, bg_df, meals, daily_meta = load_paired_dec13_16()
    feat_bg = add_daily_baseline(
        extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0),
        daily_meta,
    )
    y = bg_df["bg"].values
    dates = bg_df["ts"].dt.strftime("%Y-%m-%d").values

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]
    nut_cols = ["meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal"]
    base_cols = ["rhr_bpm", "hrv_rmssd_ms", "recovery_score", "pixel_rhr", "pixel_hrv_ms"]

    specs = [
        ("2s HR Only (Ridge)", hr_cols, lambda: Ridge(alpha=15.0)),
        ("2s HR Only (ExtraTrees)", hr_cols, lambda: ExtraTreesRegressor(n_estimators=250, max_depth=6, random_state=42, n_jobs=2)),
        ("2s HR + Nut (Ridge)", hr_cols + nut_cols, lambda: Ridge(alpha=20.0)),
        ("2s HR + Nut (ExtraTrees)", hr_cols + nut_cols, lambda: ExtraTreesRegressor(n_estimators=250, max_depth=6, random_state=42, n_jobs=2)),
        ("2s HR + Nut + Baseline (ET)", hr_cols + nut_cols + base_cols, lambda: ExtraTreesRegressor(n_estimators=250, max_depth=6, random_state=42, n_jobs=2)),
    ]

    print("=" * 92)
    print(f"1. NON-INVASIVE 5-MIN MODELS — ALL PAIRED DEC 13-16 DATA (n={len(y)} Stelo pts, 4 full days)")
    print("=" * 92)
    res_map = {}
    best_name, best_mae = None, 999.0
    for name, cols, fn in specs:
        r = eval_lodo_and_bcv(feat_bg, y, dates, cols, fn)
        res_map[name] = (r, cols, fn)
        print(f"  {name:28s} | LODO MAE={r['lodo_mae']:.2f} (R2={r['lodo_r2']:+.3f}, r={r['lodo_r']:+.3f}) | BCV MAE={r['bcv_mae']:.2f} (R2={r['bcv_r2']:+.3f})")
        if r["lodo_mae"] < best_mae:
            best_mae = r["lodo_mae"]
            best_name = name

    print(f"\n  >>> BEST STRICT ZERO-LEAKAGE (LODO) MODEL: {best_name} (MAE={best_mae:.2f} mg/dL)")
    # Per-day LODO breakdown for best model
    best_oof = res_map[best_name][0]["oof_lodo"]
    print(f"  Per-Day Blind LODO Breakdown ({best_name}):")
    for d in sorted(np.unique(dates)):
        md = dates == d
        print(f"    {d} (n={md.sum():3d}): Actual={y[md].mean():.1f} | Pred={best_oof[md].mean():.1f} | MAE={mean_absolute_error(y[md], best_oof[md]):.2f} | r={stats.pearsonr(y[md], best_oof[md])[0]:+.3f}")

    # 2. GlucoFM Dual-Stream Delta-BG Transformer on ALL CGM eras (incl. all 965 Dec 13-16 pts)
    print("\n" + "=" * 92)
    print("2. GlucoFM DUAL-STREAM (State+Event) DELTA-BG TRANSFORMER — ALL CGM ERAS")
    print("=" * 92)
    df_cgm = load_all_cgm_5min()
    X, M, S, E, days = build_daily_grids(df_cgm)
    samples = build_forecast_windows(X, M, S, E, days, ctx_steps=24, horizon_steps=24)
    print(f"  Loaded {len(df_cgm):,} deduplicated 5-min CGM pts across {len(days)} days ({len(samples):,} 2h->2h windows)")

    test_days = set(days[-18:]) | {"2026-12-13", "2026-12-14", "2026-12-15", "2026-12-16"}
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

    ds_ss = TensorDataset(torch.tensor(cx_tr / sd_d), torch.tensor(cm_tr), torch.tensor(circ_tr), torch.tensor(dy_tr / sd_d), torch.tensor(hm_tr))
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

    ds_fm = TensorDataset(torch.tensor(cs_tr / sd_d), torch.tensor(ce_tr / sd_d), torch.tensor(cm_tr), torch.tensor(circ_tr), torch.tensor(dy_tr / sd_d), torch.tensor(hm_tr))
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

    print(f"  Held-out 2h Delta-BG MAE (n={len(te_s)} windows):")
    print(f"    Persistence (Delta=0)         : {mae_pers:.2f} mg/dL")
    print(f"    Single-Stream Transformer     : {mae_ss:.2f} mg/dL")
    print(f"    GlucoFM Dual-Stream           : {mae_fm:.2f} mg/dL")

    dec_idx = [i for i, s in enumerate(te_s) if s[0] >= "2026-12-13"]
    print(f"  Specifically on Dec 13-16 Stelo ({len(dec_idx)} 2h windows):")
    print(f"    Persistence={eval_masked_mae(np.zeros_like(dy_te[dec_idx]), dy_te[dec_idx], hm_te[dec_idx]):.2f} | "
          f"Single-Stream={eval_masked_mae(pred_ss[dec_idx], dy_te[dec_idx], hm_te[dec_idx]):.2f} | "
          f"GlucoFM Dual-Stream={eval_masked_mae(pred_fm[dec_idx], dy_te[dec_idx], hm_te[dec_idx]):.2f} mg/dL")

    # 3. Fit final best non-invasive model on ALL 965 points & infer Today (Dec 19)
    print("\n" + "=" * 92)
    print(f"3. TODAY (DEC 19) NON-INVASIVE ESTIMATED GLUCOSE — USING RETRAINED {best_name}")
    print("=" * 92)
    _, best_cols, best_fn = res_map[best_name]
    imp_f, sc_f = SimpleImputer(strategy="median"), StandardScaler()
    X_all = sc_f.fit_transform(imp_f.fit_transform(feat_bg[best_cols].values))
    final_mod = best_fn().fit(X_all, y)

    grid_19 = pd.date_range("2026-12-19 00:00:00", "2026-12-19 15:45:00", freq="5min")
    fg_19 = add_daily_baseline(extract_features_at_timestamps(grid_19, hr_df, meals, rhr_base=44.0), daily_meta)
    valid19 = fg_19["hr_5m_mean"].notna()
    pred_19 = final_mod.predict(sc_f.transform(imp_f.transform(fg_19.loc[valid19, best_cols].values)))
    df19 = pd.DataFrame({
        "hour": fg_19.loc[valid19, "ts"].dt.hour.values,
        "hr_bpm": fg_19.loc[valid19, "hr_5m_mean"].values,
        "est_bg": pred_19,
    })
    h19 = df19.groupby("hour").agg(hr_bpm=("hr_bpm", "mean"), est_bg=("est_bg", "mean"), min_bg=("est_bg", "min"), max_bg=("est_bg", "max")).round(1)
    print(f"  Today (00:00-15:45 EST) Estimated Mean={pred_19.mean():.1f} mg/dL | Overnight(00-06h)={df19[df19['hour']<6]['est_bg'].mean():.1f} mg/dL")
    print(h19.to_string())

    # 3-panel summary chart
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel 1: LODO MAE comparison
    names = list(res_map.keys())
    short_names = ["HR Only\n(Ridge)", "HR Only\n(ET)", "HR+Nut\n(Ridge)", "HR+Nut\n(ET)", "HR+Nut+Base\n(ET)"]
    lodo_vals = [res_map[n][0]["lodo_mae"] for n in names]
    bcv_vals = [res_map[n][0]["bcv_mae"] for n in names]
    xs = np.arange(len(names))
    w = 0.36
    axes[0].bar(xs - w/2, lodo_vals, width=w, color="#34d399", label="Strict LODO CV")
    axes[0].bar(xs + w/2, bcv_vals, width=w, color="#38bdf8", label="5-Fold Blocked CV")
    for x, v in zip(xs - w/2, lodo_vals):
        axes[0].text(x, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(short_names, fontsize=8.0)
    axes[0].set_ylabel("MAE (mg/dL, lower is better)")
    axes[0].set_title(f"Non-Invasive Models (n={len(y)} pts)", fontweight="bold")
    axes[0].legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: GlucoFM Delta-BG across all eras + Dec 13-16
    fm_names = ["Persistence", "Single-Stream\n(ΔBG)", "GlucoFM\nDual-Stream"]
    fm_vals = [mae_pers, mae_ss, mae_fm]
    bars = axes[1].bar(fm_names, fm_vals, color=["#64748b", "#a78bfa", "#34d399"], width=0.52)
    for b, v in zip(bars, fm_vals):
        axes[1].text(b.get_x() + b.get_width()/2, v + 0.25, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
    axes[1].set_ylabel("2h Forecast MAE (mg/dL)")
    axes[1].set_title(f"GlucoFM ΔBG (n={len(te_s)} Windows)", fontweight="bold")
    axes[1].set_ylim(0, max(fm_vals) * 1.2)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Today (Dec 19) Non-Invasive Estimated Hourly Curve
    hrs = h19.index.values
    axes[2].plot(hrs, h19["est_bg"], marker="o", linewidth=2.4, color="#34d399", label="Est. Glucose (mg/dL)")
    axes[2].fill_between(hrs, h19["min_bg"], h19["max_bg"], color="#34d399", alpha=0.16)
    axes[2].axhline(140, color="#ef4444", linestyle=":", linewidth=1.0, alpha=0.65)
    axes[2].axhline(100, color="#64748b", linestyle=":", linewidth=1.0, alpha=0.55)
    axes[2].set_xticks(hrs[::2])
    axes[2].set_xticklabels([f"{h:02d}:00" for h in hrs[::2]], fontsize=8)
    axes[2].set_xlabel("Hour (EST, Sat Dec 19)")
    axes[2].set_ylabel("Estimated Glucose (mg/dL)")
    axes[2].set_title("Today (Dec 19) Non-Invasive Est. Curve", fontweight="bold")
    axes[2].legend(loc="upper left", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "latest_retrained_glucose_models.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
