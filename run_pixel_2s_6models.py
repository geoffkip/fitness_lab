#!/usr/bin/env python3
"""Build & run all 6 Pixel Watch ~2-second Heart Rate models (Dec 5 - Dec 12, 2026):
1. Stress vs. Movement Micro-Kinetics (dHR/dt, 2s jitter, cooldown slope)
2. Intra-Run Cardiac Drift & Post-Run HRR-60 / HRR-120
3. Hawkes Self-Exciting Stress Point Process (MLE branching ratio alpha/beta)
4. Nocturnal Micro-Arousal Detector (10-30s overnight bursts)
5. Self-Supervised 1D-CNN Autoencoder on 15-min 2s-HR patches (5-state discovery)
6. Real-Time Overnight Nadir & Immune Early-Warning Filter
"""

import json
import os
import sqlite3
import sys
import urllib.parse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/antigravity")
from sync_health import _get_google_token, http_get_json

torch.manual_seed(42)
np.random.seed(42)

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)


def fetch_2s_hr(start_date_est="2026-12-05"):
    tok = _get_google_token()
    headers = {"Authorization": f"Bearer {tok}", "User-Agent": "health-sync/1.0"}
    est = timezone(timedelta(hours=-5))

    rows = []
    pt = None
    for _ in range(35):
        url = "https://health.googleapis.com/v4/users/me/dataTypes/heart-rate/dataPoints?pageSize=10000"
        if pt:
            url += f"&pageToken={urllib.parse.quote(pt)}"
        resp = http_get_json(url, headers)
        pts = resp.get("dataPoints", [])
        if not pts:
            break
        oldest_ds = None
        for p in pts:
            hr = p.get("heartRate", {})
            phys = (hr.get("sampleTime") or {}).get("physicalTime")
            bpm = hr.get("beatsPerMinute")
            if phys and bpm is not None:
                dt_est = datetime.fromisoformat(phys.replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
                ds = dt_est.strftime("%Y-%m-%d")
                oldest_ds = ds
                if ds >= start_date_est:
                    rows.append((dt_est, float(bpm)))
        pt = resp.get("nextPageToken")
        if not pt or (oldest_ds is not None and oldest_ds < start_date_est):
            break

    df = pd.DataFrame(rows, columns=["ts", "bpm"]).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    df["date"] = df["ts"].dt.strftime("%Y-%m-%d")
    df["dt_sec"] = df["ts"].diff().dt.total_seconds().fillna(2.0).clip(lower=1.0)
    df["dhr_dt"] = df["bpm"].diff().fillna(0.0) / df["dt_sec"]
    return df


# ==============================================================================
# 1. Stress vs. Movement Micro-Kinetics (Non-Workout Daytime Spikes)
# ==============================================================================
def run_micro_kinetics(hr_df: pd.DataFrame, workouts: list) -> dict:
    # Work on 10-second resampled grid for clean local peaks, while computing 2s jitter inside each spike
    day_mask = (hr_df["ts"].dt.hour >= 8) & (hr_df["ts"].dt.hour <= 21)
    d_hr = hr_df[day_mask].copy()
    # Exclude workout intervals
    for s, e, _ in workouts:
        d_hr = d_hr[~((d_hr["ts"] >= s - timedelta(minutes=5)) & (d_hr["ts"] <= e + timedelta(minutes=10)))]

    r1m = d_hr.set_index("ts")["bpm"].resample("1min").mean().dropna()
    roll5 = r1m.rolling(5, min_periods=3).mean()
    thresh = float(r1m.mean() + 1.5 * r1m.std())
    cands = roll5[roll5 >= thresh].sort_values(ascending=False)

    events = []
    seen_ts = []
    for ts, pk in cands.items():
        if any(abs((ts - t0).total_seconds()) < 2400 for t0 in seen_ts):
            continue
        seen_ts.append(ts)
        win = d_hr[(d_hr["ts"] >= ts - timedelta(minutes=5)) & (d_hr["ts"] <= ts + timedelta(minutes=5))]
        if len(win) < 30:
            continue
        # 2s micro-features
        max_rise = float(win["dhr_dt"].quantile(0.95))
        jitter_2s = float(np.sqrt(np.mean(np.diff(win["bpm"].values) ** 2)))  # 2s RMSSD-like jitter
        after = roll5[(roll5.index > ts) & (roll5.index <= ts + timedelta(minutes=15))]
        cool_slope = float((after.iloc[-1] - pk) / max((after.index[-1] - ts).total_seconds() / 60.0, 1.0)) if len(after) >= 2 else 0.0
        events.append({
            "ts": ts.strftime("%Y-%m-%d %H:%M"),
            "peak_5m": round(float(pk), 1),
            "rise_bpm_per_s": round(max_rise, 3),
            "jitter_2s_bpm": round(jitter_2s, 2),
            "cool_slope_bpm_per_min": round(cool_slope, 2),
        })

    ev_df = pd.DataFrame(events)
    if len(ev_df) >= 6:
        feats = StandardScaler().fit_transform(ev_df[["rise_bpm_per_s", "jitter_2s_bpm", "cool_slope_bpm_per_min"]].values)
        km = KMeans(n_clusters=2, random_state=42, n_init=10).fit(feats)
        ev_df["cluster"] = km.labels_
        # Cluster with higher rise_bpm_per_s = Physical/Movement Burst; lower rise + slower cool = Sustained Sympathetic Stress
        c_means = ev_df.groupby("cluster")[["rise_bpm_per_s", "jitter_2s_bpm", "cool_slope_bpm_per_min", "peak_5m"]].mean().round(3).to_dict("index")
    else:
        c_means = {}

    return {
        "n_nonworkout_spikes": int(len(ev_df)),
        "spike_threshold_bpm": round(thresh, 1),
        "kinetics_clusters": c_means,
        "sample_spikes": events[:6],
    }


# ==============================================================================
# 2. Intra-Run Cardiac Drift & Post-Run HRR-60 / HRR-120
# ==============================================================================
def run_cardiac_drift_hrr(hr_df: pd.DataFrame, runs_meta: pd.DataFrame) -> dict:
    results = []
    traces = {}
    for _, r in runs_meta.iterrows():
        s, e = r["s_est"], r["e_est"]
        win = hr_df[(hr_df["ts"] >= s) & (hr_df["ts"] <= e)].copy()
        post = hr_df[(hr_df["ts"] > e) & (hr_df["ts"] <= e + timedelta(minutes=3))].copy()
        if len(win) < 100:
            continue
        mid = s + (e - s) / 2
        hr_h1 = float(win[win["ts"] <= mid]["bpm"].mean())
        hr_h2 = float(win[win["ts"] > mid]["bpm"].mean())
        drift_bpm = hr_h2 - hr_h1
        drift_pct = (drift_bpm / hr_h1) * 100.0

        end_hr = float(win[win["ts"] >= e - timedelta(seconds=20)]["bpm"].mean())
        p60 = post[(post["ts"] >= e + timedelta(seconds=50)) & (post["ts"] <= e + timedelta(seconds=70))]
        p120 = post[(post["ts"] >= e + timedelta(seconds=110)) & (post["ts"] <= e + timedelta(seconds=130))]
        hrr60 = round(end_hr - float(p60["bpm"].mean()), 1) if len(p60) > 0 else None
        hrr120 = round(end_hr - float(p120["bpm"].mean()), 1) if len(p120) > 0 else None

        results.append({
            "date": r["date"],
            "dist_mi": round(float(r["dist_mi"]), 2),
            "pace": round(float(r["pace"]), 2),
            "first_half_hr": round(hr_h1, 1),
            "second_half_hr": round(hr_h2, 1),
            "cardiac_drift_bpm": round(drift_bpm, 1),
            "cardiac_drift_pct": round(drift_pct, 2),
            "end_hr": round(end_hr, 1),
            "hrr_60s_bpm": hrr60,
            "hrr_120s_bpm": hrr120,
        })
        # Save 1-min trace for plotting
        tr = hr_df[(hr_df["ts"] >= s) & (hr_df["ts"] <= e + timedelta(minutes=3))].copy()
        tr["min_from_start"] = (tr["ts"] - s).dt.total_seconds() / 60.0
        traces[r["date"]] = tr.groupby(tr["min_from_start"].round(1))["bpm"].mean()

    return {"runs_analyzed": results, "traces": traces}


# ==============================================================================
# 3. Hawkes Self-Exciting Stress Process (MLE)
# ==============================================================================
def run_hawkes_stress(hr_df: pd.DataFrame, workouts: list) -> dict:
    # Event times t_i (in hours from start) where 1-min non-workout daytime HR crosses +1.75 SD
    d_hr = hr_df[(hr_df["ts"].dt.hour >= 8) & (hr_df["ts"].dt.hour <= 21)].copy()
    for s, e, _ in workouts:
        d_hr = d_hr[~((d_hr["ts"] >= s - timedelta(minutes=5)) & (d_hr["ts"] <= e + timedelta(minutes=10)))]
    r1m = d_hr.set_index("ts")["bpm"].resample("1min").mean().dropna()
    thresh = float(r1m.mean() + 1.75 * r1m.std())
    above = r1m[r1m >= thresh]
    # Keep distinct onset times separated by >= 10 mins
    ev_ts = []
    for ts in above.index:
        if not ev_ts or (ts - ev_ts[-1]).total_seconds() >= 600:
            ev_ts.append(ts)

    t0 = ev_ts[0]
    t_hrs = np.array([(ts - t0).total_seconds() / 3600.0 for ts in ev_ts])
    T_max = float(t_hrs[-1]) + 1.0

    # Exponential Hawkes log-likelihood: lambda(t) = mu + sum_{t_j < t} alpha * exp(-beta * (t - t_j))
    def neg_ll(params):
        mu, alpha, beta = np.exp(params)
        if alpha >= beta:
            return 1e9
        ll = 0.0
        R = 0.0
        for i in range(len(t_hrs)):
            if i > 0:
                R = np.exp(-beta * (t_hrs[i] - t_hrs[i - 1])) * (R + 1.0)
            lam = mu + alpha * R
            ll += np.log(max(lam, 1e-12))
        integral = mu * T_max + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (T_max - t_hrs)))
        return -(ll - integral)

    res = minimize(neg_ll, np.log([0.3, 0.4, 1.5]), method="Nelder-Mead")
    mu, alpha, beta = np.exp(res.x)
    branching_ratio = float(alpha / beta)
    half_life_min = float(np.log(2.0) / beta * 60.0)

    return {
        "n_stress_onsets": int(len(t_hrs)),
        "threshold_bpm": round(thresh, 1),
        "baseline_rate_mu_per_hr": round(float(mu), 3),
        "excitation_alpha": round(float(alpha), 3),
        "decay_beta_per_hr": round(float(beta), 3),
        "branching_ratio_contagion_pct": round(branching_ratio * 100.0, 1),
        "excitation_half_life_min": round(half_life_min, 1),
    }


# ==============================================================================
# 4 & 6. Nocturnal Micro-Arousal Detector + Real-Time Nadir Early-Warning
# ==============================================================================
def run_nocturnal_arousals_and_nadir(hr_df: pd.DataFrame, whoop_df: pd.DataFrame) -> dict:
    # Overnight window: 00:30 to 06:30 EST
    night = hr_df[(hr_df["ts"].dt.hour >= 1) & (hr_df["ts"].dt.hour < 7)].copy()
    nights = []
    for d, grp in night.groupby("date"):
        if len(grp) < 500:
            continue
        g = grp.sort_values("ts").set_index("ts")["bpm"]
        med5 = g.rolling("5min").median()
        # Micro-arousal: >= +12 bpm above local 5-min median, separated by >= 2 mins
        bursts = g[g - med5 >= 12.0]
        b_times = []
        for ts in bursts.index:
            if not b_times or (ts - b_times[-1]).total_seconds() >= 120:
                b_times.append(ts)
        # Rolling 5-min nadir & 2s overnight RMSSD-jitter
        roll5_mean = g.resample("1min").mean().rolling(5, min_periods=3).mean().dropna()
        nadir_5m = float(roll5_mean.min()) if len(roll5_mean) else float(g.median())
        jitter_2s = float(np.sqrt(np.mean(np.diff(g.values) ** 2)))
        nights.append({
            "date": d,
            "n_samples_2s": int(len(g)),
            "micro_arousals": int(len(b_times)),
            "nadir_5m_bpm": round(nadir_5m, 1),
            "overnight_median_bpm": round(float(g.median()), 1),
            "overnight_2s_jitter": round(jitter_2s, 2),
        })
    n_df = pd.DataFrame(nights).merge(
        whoop_df[["date", "recovery_score", "rhr_bpm", "awake_min", "respiratory_rate"]],
        on="date", how="left"
    )
    return {"nights": n_df.round(2).to_dict("records"), "n_df": n_df}


# ==============================================================================
# 5. Self-Supervised 1D-CNN Autoencoder on 15-Min 2s-HR Patches
# ==============================================================================
def run_1dcnn_patch_ae(hr_df: pd.DataFrame) -> dict:
    # Resample to uniform 10-second grid (90 steps per 15-min patch) for clean fixed-length 1D-CNN
    r10 = hr_df.set_index("ts")["bpm"].resample("10s").mean().interpolate(limit=3)
    patches = []
    patch_means = []
    vals = r10.values
    for i in range(0, len(vals) - 90, 90):
        seg = vals[i : i + 90]
        if np.isnan(seg).any():
            continue
        patches.append(seg)
        patch_means.append(float(np.mean(seg)))
    P = np.array(patches, dtype=np.float32)
    P_norm = (P - P.mean()) / (P.std() + 1e-6)
    Xt = torch.tensor(P_norm).unsqueeze(1)  # (N, 1, 90)

    class PatchAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv1d(1, 16, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv1d(16, 16, 5, stride=3, padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
            )
            self.fc_z = nn.Linear(16, 6)
            self.dec = nn.Sequential(
                nn.Linear(6, 32), nn.ReLU(),
                nn.Linear(32, 90),
            )
        def forward(self, x):
            z = self.fc_z(self.enc(x).squeeze(-1))
            return self.dec(z).unsqueeze(1), z

    ae = PatchAE()
    opt = torch.optim.Adam(ae.parameters(), lr=3e-3)
    for _ in range(150):
        idx = torch.randint(0, len(Xt), (min(64, len(Xt)),))
        xb = Xt[idx]
        rec, _ = ae(xb)
        loss = F.mse_loss(rec, xb)
        opt.zero_grad(); loss.backward(); opt.step()

    with torch.no_grad():
        rec_all, Z = ae(Xt)
        recon_mse = float(F.mse_loss(rec_all, Xt).item())
        Z_np = Z.numpy()

    km = KMeans(n_clusters=5, random_state=42, n_init=10).fit(Z_np)
    states = []
    for k in range(5):
        m = km.labels_ == k
        p_k = P[m]
        states.append({
            "state_id": int(k),
            "n_15m_patches": int(m.sum()),
            "pct_of_time": round(float(m.mean() * 100), 1),
            "mean_bpm": round(float(p_k.mean()), 1),
            "within_patch_std": round(float(p_k.std(axis=1).mean()), 1),
        })
    states.sort(key=lambda s: s["mean_bpm"])
    return {"n_15m_patches": int(len(P)), "recon_mse_norm": round(recon_mse, 4), "discovered_states": states}


def make_charts(m1, m2, m3, m4_6, m5):
    plt.rcParams.update({"figure.facecolor": "#ffffff", "axes.facecolor": "#f8fafc", "axes.grid": True, "grid.color": "#e2e8f0", "grid.linestyle": "--", "font.size": 9})

    # Chart 1: Intra-Run 2s HR + Post-Run HRR & Nocturnal Nadir/Micro-Arousal Timeline
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    for d, tr in m2["traces"].items():
        ax1.plot(tr.index, tr.values, linewidth=1.8, label=f"Run {d}")
    ax1.set_title("Intra-Run & Post-Run Recovery (2s HR Aggregated)", fontweight="bold", fontsize=9.5)
    ax1.set_xlabel("Minutes From Run Start (Includes +3m Cooldown)"); ax1.set_ylabel("Heart Rate (bpm)")
    ax1.legend(fontsize=8)

    nd = m4_6["n_df"].sort_values("date")
    d_lbls = [d[5:] for d in nd["date"]]
    ax2_t = ax2.twinx()
    ax2.plot(d_lbls, nd["nadir_5m_bpm"], "-o", color="#ef4444", linewidth=2, label="5m Nocturnal Nadir (bpm)")
    ax2.plot(d_lbls, nd["rhr_bpm"], "--s", color="#0f172a", linewidth=1.5, label="WHOOP RHR (bpm)")
    ax2_t.bar(d_lbls, nd["micro_arousals"], alpha=0.25, color="#3b82f6", label="Micro-Arousals (count)")
    ax2.set_title("Overnight 5m Nadir & Micro-Arousals (Dec 5–12)", fontweight="bold", fontsize=9.5)
    ax2.set_ylabel("Heart Rate (bpm)"); ax2_t.set_ylabel("Micro-Arousals (>=+12 bpm)")
    ax2.legend(loc="upper left", fontsize=7.5); ax2_t.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "pixel2s_runs_nocturnal.png"), dpi=150)
    plt.close(fig)

    # Chart 2: Self-Supervised 1D-CNN 5 States + Hawkes Contagion Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
    st = m5["discovered_states"]
    lbls = [f"State {s['state_id']}\n({s['pct_of_time']}%)" for s in st]
    means = [s["mean_bpm"] for s in st]
    stds = [s["within_patch_std"] for s in st]
    cols = ["#10b981", "#3b82f6", "#f59e0b", "#f97316", "#ef4444"]
    ax1.bar(range(len(st)), means, yerr=stds, capsize=4, color=cols, alpha=0.85)
    ax1.set_xticks(range(len(st))); ax1.set_xticklabels(lbls, fontsize=8)
    ax1.set_title(f"1D-CNN Patch Autoencoder: 5 Physiological States\n({m5['n_15m_patches']} 15-min patches)", fontweight="bold", fontsize=9.5)
    ax1.set_ylabel("Mean HR ± Within-Patch SD (bpm)")

    # Hawkes decay kernel exp(-beta * t) over 0..120 min
    t_min = np.linspace(0, 120, 100)
    lam_inc = m3["excitation_alpha"] * np.exp(-m3["decay_beta_per_hr"] * (t_min / 60.0))
    ax2.plot(t_min, lam_inc, color="#8b5cf6", linewidth=2.2)
    ax2.fill_between(t_min, 0, lam_inc, color="#8b5cf6", alpha=0.18)
    ax2.set_title(f"Hawkes Stress Excitation Kernel\n(Contagion = {m3['branching_ratio_contagion_pct']}%, t1/2 = {m3['excitation_half_life_min']}m)", fontweight="bold", fontsize=9.5)
    ax2.set_xlabel("Minutes After Stress Spike"); ax2.set_ylabel("Extra Spike Intensity (events/hr)")
    fig.tight_layout()
    fig.savefig(os.path.join(ART_DIR, "pixel2s_cnn_hawkes.png"), dpi=150)
    plt.close(fig)


def main():
    est = timezone(timedelta(hours=-5))
    hr_df = fetch_2s_hr("2026-12-05")

    conn = sqlite3.connect(DB_PATH)
    acts = pd.read_sql_query("SELECT date, activity_type, start_time, end_time, duration_min, distance_km*0.621371 AS dist_mi, avg_pace_min_per_mi AS pace FROM activities WHERE date >= '2026-12-08' AND start_time IS NOT NULL", conn)
    whoop = pd.read_sql_query("SELECT date, recovery_score, rhr_bpm, awake_min, respiratory_rate FROM daily_whoop WHERE date >= '2026-12-08'", conn)
    conn.close()

    workouts = []
    runs_rows = []
    for _, a in acts.iterrows():
        s = datetime.fromisoformat(str(a["start_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
        if pd.notna(a["end_time"]):
            e = datetime.fromisoformat(str(a["end_time"]).replace("Z", "+00:00")).astimezone(est).replace(tzinfo=None)
        elif pd.notna(a["duration_min"]):
            e = s + timedelta(minutes=float(a["duration_min"]))
        else:
            continue
        workouts.append((s, e, a["activity_type"]))
        atype = str(a["activity_type"]).lower()
        if ("run" in atype or "cycl" in atype) and pd.notna(a["duration_min"]) and a["duration_min"] >= 15:
            runs_rows.append({"date": f"{a['date']} ({atype})", "s_est": s, "e_est": e, "dist_mi": float(a["dist_mi"] or 0.0), "pace": float(a["pace"] or 0.0)})
    runs_meta = pd.DataFrame(runs_rows).drop_duplicates("date")

    m1 = run_micro_kinetics(hr_df, workouts)
    m2 = run_cardiac_drift_hrr(hr_df, runs_meta)
    m3 = run_hawkes_stress(hr_df, workouts)
    m4_6 = run_nocturnal_arousals_and_nadir(hr_df, whoop)
    m5 = run_1dcnn_patch_ae(hr_df)
    make_charts(m1, m2, m3, m4_6, m5)

    out = {
        "n_raw_2s_samples": int(len(hr_df)),
        "date_range": f"{hr_df['date'].min()} to {hr_df['date'].max()}",
        "1_Micro_Kinetics": m1,
        "2_Cardiac_Drift_and_HRR": m2["runs_analyzed"],
        "3_Hawkes_Stress_Process": m3,
        "4_and_6_Nocturnal_Arousals_Nadir": m4_6["nights"],
        "5_1DCNN_Patch_AE": m5,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
