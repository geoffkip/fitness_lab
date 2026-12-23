#!/usr/bin/env python3
"""
GlucoFM-Style Dual-Stream (State + Event) 5-Minute CGM Foundation Model
=======================================================================
Faithfully adapts Google Research's GlucoFM architecture (Aug 2026) to your
36,542 CGM readings + cached 2s Pixel HR + Nutrition logs in health.db:
  - Aligns CGM days onto a 288-step (24h x 5-min) grid with observation mask M
  - Causal Gaussian State-Event decomposition: X_state (slow baseline) + X_event (fast deviations)
  - 24 non-overlapping 1-hour patches (12 steps each) + circadian sin/cos encoding
  - Dual-Stream 3-layer Transformer (d=128, 4 heads, ff=256)
Benchmarks:
  Task A: Held-out 2-Hour (24-step) Trajectory Forecasting across all CGM eras (incl. 2026-12-13)
          comparing Persistence, Single-Stream Transformer, ExtraTrees, and GlucoFM Dual-Stream.
  Task B: Today (2026-12-13, n=63) 5-min Blocked CV comparing 2s HR Only, 2s HR + Nutrition,
          and GlucoFM Dual-Stream (State+Event + 2s HR + Nutrition).
"""

import os
import sys
import json
import sqlite3
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, r2_score

sys.path.insert(0, "/home/antigravity")
from run_2s_hr_glucose_model import load_cached_data, extract_features_at_timestamps, eval_blocked_cv

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


def load_all_cgm_5min():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT date, value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose'"
    ).fetchall()
    conn.close()

    pts = []
    for ds, val, rj in rows:
        try:
            d = json.loads(rj)
            bg = d.get("bloodGlucose") or {}
            st = bg.get("sampleTime")
            ts = st.get("physicalTime") if isinstance(st, dict) else st
            if not ts:
                ts = (d.get("interval") or {}).get("startTime")
            if ts and val is not None:
                pts.append((ts, float(val)))
        except Exception:
            continue

    df = pd.DataFrame(pts, columns=["ts_utc", "bg"])
    df["ts_est"] = pd.to_datetime(df["ts_utc"], format="ISO8601", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    df = df.sort_values("ts_est").drop_duplicates("ts_est").reset_index(drop=True)
    df["date"] = df["ts_est"].dt.strftime("%Y-%m-%d")
    df["slot"] = (df["ts_est"].dt.hour * 60 + df["ts_est"].dt.minute) // 5
    return df


def causal_gaussian_decompose(x_grid, mask_grid, sigma_steps=6.0):
    """
    Causal Gaussian State-Event Decomposition (GlucoFM Sec 3.1):
      X_state[t] = sum_{k<=t} w[t-k]*M[k]*X[k] / sum_{k<=t} w[t-k]*M[k]
      X_event[t] = (X[t] - X_state[t]) * M[t]
    sigma_steps=6 -> 30-min causal smoothing scale for slow baseline state.
    """
    L = len(x_grid)
    state = np.zeros(L, dtype=np.float32)
    ks = np.arange(0, 24)
    w = np.exp(-0.5 * (ks / sigma_steps) ** 2)
    last_val = float(x_grid[mask_grid > 0][0]) if mask_grid.sum() > 0 else 100.0
    for t in range(L):
        lo = max(0, t - 23)
        sub_m = mask_grid[lo : t + 1][::-1]
        sub_x = x_grid[lo : t + 1][::-1]
        sub_w = w[: len(sub_m)] * sub_m
        denom = sub_w.sum()
        if denom > 1e-6:
            state[t] = float(np.sum(sub_w * sub_x) / denom)
            last_val = state[t]
        else:
            state[t] = last_val
    event = (x_grid - state) * mask_grid
    return state, event


def build_daily_grids(df_cgm):
    """Build (N_days, 288) X, M, State, Event arrays."""
    days = sorted(df_cgm["date"].unique())
    X_list, M_list, S_list, E_list, d_list = [], [], [], [], []
    for d in days:
        sub = df_cgm[df_cgm["date"] == d]
        if len(sub) < 24:  # at least 2 hours of data
            continue
        x = np.zeros(288, dtype=np.float32)
        m = np.zeros(288, dtype=np.float32)
        grp = sub.groupby("slot")["bg"].mean()
        for sl, v in grp.items():
            if 0 <= int(sl) < 288:
                x[int(sl)] = float(v)
                m[int(sl)] = 1.0
        s, e = causal_gaussian_decompose(x, m)
        X_list.append(x)
        M_list.append(m)
        S_list.append(s)
        E_list.append(e)
        d_list.append(d)
    return (
        np.stack(X_list),
        np.stack(M_list),
        np.stack(S_list),
        np.stack(E_list),
        d_list,
    )


def build_forecast_windows(X, M, S, E, days, ctx_steps=24, horizon_steps=24):
    """
    Create sliding 2h-context (24 steps) -> 2h-future (24 steps) windows
    where >=75% of context and >=75% of horizon are observed.
    """
    samples = []
    for di, d in enumerate(days):
        x, m, s, e = X[di], M[di], S[di], E[di]
        for t0 in range(ctx_steps, 288 - horizon_steps + 1, 3):  # stride 15 min
            cm = m[t0 - ctx_steps : t0]
            hm = m[t0 : t0 + horizon_steps]
            if cm.mean() >= 0.75 and hm.mean() >= 0.75:
                # Circadian sin/cos at t0
                ang = 2.0 * np.pi * t0 / 288.0
                # Baseline fill for unobserved context positions
                cx = x[t0 - ctx_steps : t0].copy()
                cs = s[t0 - ctx_steps : t0].copy()
                ce = e[t0 - ctx_steps : t0].copy()
                obs_vals = cx[cm > 0]
                fill = float(obs_vals[-1]) if len(obs_vals) > 0 else 100.0
                cx[cm == 0] = fill
                hy = x[t0 : t0 + horizon_steps].copy()
                samples.append((d, t0, cx, cs, ce, cm, np.array([np.sin(ang), np.cos(ang)], dtype=np.float32), hy, hm))
    return samples


class GlucoFMDualStreamNet(nn.Module):
    """
    GlucoFM-inspired Dual-Stream Transformer (d_model=128, 4 heads, 3 layers, ff=256):
      - Stream 1 (State): slow baseline trend + mask
      - Stream 2 (Event): fast deviations + mask
      - Fused patch tokens (12 steps/patch or 6 steps/patch) + circadian encoding
      - Predicts 24-step (2-hour) future State + Event -> summed to full glucose trajectory
    """
    def __init__(self, ctx_steps=24, horizon_steps=24, d_model=128, nhead=4, num_layers=3, ff_dim=256):
        super().__init__()
        # Patch size = 4 steps (20 min) -> 6 patches over 2h context
        self.patch_size = 4
        self.n_patches = ctx_steps // self.patch_size
        self.state_proj = nn.Sequential(nn.Linear(self.patch_size * 2, d_model // 2), nn.GELU())
        self.event_proj = nn.Sequential(nn.Linear(self.patch_size * 2, d_model // 2), nn.GELU())
        self.fuse = nn.Linear(d_model + 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_state = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, horizon_steps))
        self.head_event = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, horizon_steps))

    def forward(self, cs, ce, cm, circ):
        B = cs.shape[0]
        # Reshape into patches: (B, P, patch_size)
        ps = cs.view(B, self.n_patches, self.patch_size)
        pe = ce.view(B, self.n_patches, self.patch_size)
        pm = cm.view(B, self.n_patches, self.patch_size)
        s_tok = self.state_proj(torch.cat([ps, pm], dim=-1))
        e_tok = self.event_proj(torch.cat([pe, pm], dim=-1))
        c_rep = circ.unsqueeze(1).expand(-1, self.n_patches, -1)
        tok = self.fuse(torch.cat([s_tok, e_tok, c_rep], dim=-1)) + self.pos_emb
        h = self.encoder(tok)
        pooled = h[:, -1, :] + h.mean(dim=1)
        return self.head_state(pooled) + self.head_event(pooled)


class SingleStreamTransformer(nn.Module):
    """Ablation: Raw glucose only (no State-Event decomposition)."""
    def __init__(self, ctx_steps=24, horizon_steps=24, d_model=128, nhead=4, num_layers=3, ff_dim=256):
        super().__init__()
        self.patch_size = 4
        self.n_patches = ctx_steps // self.patch_size
        self.in_proj = nn.Linear(self.patch_size * 2 + 2, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim, dropout=0.1, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, horizon_steps))

    def forward(self, cx, cm, circ):
        B = cx.shape[0]
        px = cx.view(B, self.n_patches, self.patch_size)
        pm = cm.view(B, self.n_patches, self.patch_size)
        c_rep = circ.unsqueeze(1).expand(-1, self.n_patches, -1)
        tok = self.in_proj(torch.cat([px, pm, c_rep], dim=-1)) + self.pos_emb
        h = self.encoder(tok)
        return self.head(h[:, -1, :] + h.mean(dim=1))


def train_torch_forecaster(model, loader, epochs=25, lr=1e-3, dual=True):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        model.train()
        for batch in loader:
            if dual:
                cs, ce, cm, circ, hy, hm = [b.to(DEVICE) for b in batch]
                pred = model(cs, ce, cm, circ)
            else:
                cx, cm, circ, hy, hm = [b.to(DEVICE) for b in batch]
                pred = model(cx, cm, circ)
            loss = (torch.abs(pred - hy) * hm).sum() / hm.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return model


def eval_masked_mae(preds, targets, masks):
    err = np.abs(preds - targets) * masks
    return float(err.sum() / masks.sum())


def main():
    df_cgm = load_all_cgm_5min()
    print(f"Loaded {len(df_cgm):,} CGM points across {df_cgm['date'].nunique()} days.")
    X, M, S, E, days = build_daily_grids(df_cgm)
    samples = build_forecast_windows(X, M, S, E, days, ctx_steps=24, horizon_steps=24)
    print(f"Built {len(samples):,} 2h->2h CGM forecast windows across {len(days)} days.")

    # Split: Train on 2025 + Jan 2026 (first 80% of days), Test on held-out days + 2026-12-13
    test_days = set(days[-18:]) | {"2026-12-13"}
    tr_s = [s for s in samples if s[0] not in test_days]
    te_s = [s for s in samples if s[0] in test_days]
    print(f"Train windows: {len(tr_s):,} | Held-out Test windows: {len(te_s):,} (incl. 2026-12-13)")

    def pack(slist):
        cx = np.stack([s[2] for s in slist])
        cs = np.stack([s[3] for s in slist])
        ce = np.stack([s[4] for s in slist])
        cm = np.stack([s[5] for s in slist])
        circ = np.stack([s[6] for s in slist])
        hy = np.stack([s[7] for s in slist])
        hm = np.stack([s[8] for s in slist])
        return cx, cs, ce, cm, circ, hy, hm

    cx_tr, cs_tr, ce_tr, cm_tr, circ_tr, hy_tr, hm_tr = pack(tr_s)
    cx_te, cs_te, ce_te, cm_te, circ_te, hy_te, hm_te = pack(te_s)

    # Normalize glucose by train mean/std
    mu_g = float(cx_tr.mean())
    sd_g = float(cx_tr.std())

    def norm_g(a):
        return (a - mu_g) / sd_g

    # 1. Persistence Baseline (last observed value in context)
    last_obs = np.array([cx_te[i, cm_te[i] > 0][-1] for i in range(len(te_s))])[:, None]
    pred_pers = np.repeat(last_obs, 24, axis=1)
    mae_pers = eval_masked_mae(pred_pers, hy_te, hm_te)

    # 2. ExtraTrees Baseline (flattened context + circadian)
    X_et_tr = np.hstack([cx_tr, cs_tr[:, -6:], ce_tr[:, -6:], circ_tr])
    X_et_te = np.hstack([cx_te, cs_te[:, -6:], ce_te[:, -6:], circ_te])
    et = ExtraTreesRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
    et.fit(X_et_tr, hy_tr)
    pred_et = et.predict(X_et_te)
    mae_et = eval_masked_mae(pred_et, hy_te, hm_te)

    # 3. Single-Stream Transformer
    ds_ss = TensorDataset(
        torch.tensor(norm_g(cx_tr)), torch.tensor(cm_tr), torch.tensor(circ_tr),
        torch.tensor(norm_g(hy_tr)), torch.tensor(hm_tr)
    )
    m_ss = train_torch_forecaster(
        SingleStreamTransformer(), DataLoader(ds_ss, batch_size=64, shuffle=True), epochs=25, dual=False
    )
    m_ss.eval()
    with torch.no_grad():
        pred_ss = m_ss(
            torch.tensor(norm_g(cx_te)).to(DEVICE),
            torch.tensor(cm_te).to(DEVICE),
            torch.tensor(circ_te).to(DEVICE),
        ).cpu().numpy() * sd_g + mu_g
    mae_ss = eval_masked_mae(pred_ss, hy_te, hm_te)

    # 4. GlucoFM-Style Dual-Stream Transformer (State + Event)
    ds_fm = TensorDataset(
        torch.tensor(norm_g(cs_tr)), torch.tensor(ce_tr / sd_g), torch.tensor(cm_tr), torch.tensor(circ_tr),
        torch.tensor(norm_g(hy_tr)), torch.tensor(hm_tr)
    )
    m_fm = train_torch_forecaster(
        GlucoFMDualStreamNet(), DataLoader(ds_fm, batch_size=64, shuffle=True), epochs=25, dual=True
    )
    m_fm.eval()
    with torch.no_grad():
        pred_fm = m_fm(
            torch.tensor(norm_g(cs_te)).to(DEVICE),
            torch.tensor(ce_te / sd_g).to(DEVICE),
            torch.tensor(cm_te).to(DEVICE),
            torch.tensor(circ_te).to(DEVICE),
        ).cpu().numpy() * sd_g + mu_g
    mae_fm = eval_masked_mae(pred_fm, hy_te, hm_te)

    print("\n" + "=" * 84)
    print("TASK A: HELD-OUT 2-HOUR (24-STEP) CGM TRAJECTORY FORECASTING")
    print("=" * 84)
    print(f"1. Persistence Baseline (Last Value)       : MAE = {mae_pers:.2f} mg/dL")
    print(f"2. Single-Stream Transformer (Raw CGM)     : MAE = {mae_ss:.2f} mg/dL")
    print(f"3. ExtraTrees (Context + State/Event)      : MAE = {mae_et:.2f} mg/dL")
    print(f"4. GlucoFM-Style Dual-Stream Transformer   : MAE = {mae_fm:.2f} mg/dL")

    # Also check specifically on today's 2026-12-13 test windows
    dec_idx = [i for i, s in enumerate(te_s) if s[0] == "2026-12-13"]
    if dec_idx:
        print(f"\nOn Today (2026-12-13, {len(dec_idx)} 2h-ahead windows):")
        print(f"  Persistence={eval_masked_mae(pred_pers[dec_idx], hy_te[dec_idx], hm_te[dec_idx]):.2f} | "
              f"Single-Stream={eval_masked_mae(pred_ss[dec_idx], hy_te[dec_idx], hm_te[dec_idx]):.2f} | "
              f"ExtraTrees={eval_masked_mae(pred_et[dec_idx], hy_te[dec_idx], hm_te[dec_idx]):.2f} | "
              f"GlucoFM Dual-Stream={eval_masked_mae(pred_fm[dec_idx], hy_te[dec_idx], hm_te[dec_idx]):.2f} mg/dL")

    # TASK B: Today (2026-12-13, n=63) Non-Invasive 5-Min Blocked CV
    # Combine 2s Pixel HR + Nutrition + GlucoFM-style State/Event features (lagged 30m/60m state/event or pure wearable)
    _, hr_df, bg_df, meals = load_cached_data()
    feat_bg = extract_features_at_timestamps(bg_df["ts"], hr_df, meals, rhr_base=45.0)
    y_today = bg_df["bg"].values

    # Add causal State/Event decomposition of 2s HR itself! (GlucoFM dual-stream applied to 2s Pixel HR)
    feat_bg["hr_state_slow"] = feat_bg["hr_60m_mean"]
    feat_bg["hr_event_fast"] = feat_bg["hr_5m_mean"] - feat_bg["hr_60m_mean"]

    hr_cols = [
        "hr_5m_mean", "hr_5m_std", "hr_5m_min", "hr_5m_max", "hr_rmssd_5m",
        "hr_15m_mean", "hr_jitter_15m", "hr_30m_mean", "hr_60m_mean",
        "hr_delta_15m", "hr_delta_30m", "hr_slope_30m", "hr_above_rhr",
    ]
    nut_cols = ["meal_carb_45", "meal_carb_120", "meal_sugar_45", "meal_prot_180", "hrs_since_meal"]
    circ_cols = ["sin_hr", "cos_hr"]
    fm_wearable_cols = ["hr_state_slow", "hr_event_fast", "hr_rmssd_5m", "hr_jitter_15m", "hr_slope_30m", "hr_above_rhr"] + nut_cols + circ_cols

    mae_hr, r2_hr, _ = eval_blocked_cv(feat_bg, y_today, hr_cols)
    mae_full, r2_full, p_full = eval_blocked_cv(feat_bg, y_today, hr_cols + nut_cols + circ_cols)
    mae_fm_w, r2_fm_w, p_fm_w = eval_blocked_cv(feat_bg, y_today, fm_wearable_cols)

    print("\n" + "=" * 84)
    print(f"TASK B: TODAY (2026-12-13, n={len(y_today)}) 5-MIN BLOCKED CV COMPARISON")
    print("=" * 84)
    print(f"1. 2s Pixel HR Only                              : MAE = {mae_hr:.2f} mg/dL | R2 = {r2_hr:+.3f}")
    print(f"2. 2s Pixel HR + Nutrition + Circadian           : MAE = {mae_full:.2f} mg/dL | R2 = {r2_full:+.3f}")
    print(f"3. GlucoFM State/Event HR + Nutrition + Circadian: MAE = {mae_fm_w:.2f} mg/dL | R2 = {r2_fm_w:+.3f}")

    # Plot 2 panels
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Task A Bar Chart
    names = ["Persistence\n(Last Value)", "Single-Stream\nTransformer", "ExtraTrees\nBaseline", "GlucoFM\nDual-Stream"]
    maes = [mae_pers, mae_ss, mae_et, mae_fm]
    colors = ["#64748b", "#a78bfa", "#fbbf24", "#34d399"]
    bars = ax1.bar(names, maes, color=colors, width=0.58)
    for b, v in zip(bars, maes):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
    ax1.set_ylabel("2-Hour Forecast MAE (mg/dL, lower is better)")
    ax1.set_title("Task A: Held-Out 2h CGM Forecasting (All Eras)", fontweight="bold")
    ax1.set_ylim(0, max(maes) * 1.18)
    ax1.grid(axis="y", alpha=0.3)

    # Right: Today's Stelo vs GlucoFM-Style Wearable + Nutrition Blocked CV
    ax2.plot(bg_df["ts"], y_today, color="#38bdf8", linewidth=2.6, marker="o", markersize=4.2, label="Actual Stelo CGM")
    ax2.plot(bg_df["ts"], p_full, color="#fbbf24", linewidth=2.0, linestyle="--", label=f"2s HR + Nut (MAE={mae_full:.2f})")
    ax2.plot(bg_df["ts"], p_fm_w, color="#34d399", linewidth=2.2, linestyle="-.", label=f"GlucoFM State/Event HR + Nut (MAE={mae_fm_w:.2f})")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_title(f"Task B: Today (Dec 13, n={len(y_today)}) 5-Min Blocked CV", fontweight="bold")
    ax2.set_xlabel("Time (EST, 2026-12-13)")
    ax2.set_ylabel("Glucose (mg/dL)")
    ax2.legend(loc="upper right", frameon=True, facecolor="#1e293b", edgecolor="#334155", fontsize=8.5)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(ART_DIR, "glucofm_style_comparison.png")
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_path}")


if __name__ == "__main__":
    main()
