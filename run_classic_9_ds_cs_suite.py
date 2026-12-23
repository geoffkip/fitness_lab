#!/usr/bin/env python3
"""
9-Algorithm Classic Data Science, Computer Science & Signal Processing Suite
=============================================================================
1. Manifold Learning (PCA, t-SNE, Isomap) on Daily Physiology
2. Density & Hierarchical Clustering (DBSCAN + Agglomerative)
3. Association Rule Mining (Apriori on 95k WHOOP Journal rows -> Yellow/Red vs Green)
4. Classical State Estimation (Kalman Filter w/ Outlier Gating on Stelo CGM & 2s HR)
5. Classical Forecasting (STL Decomposition + SARIMAX on WHOOP HRV/RHR)
6. Frequency Analysis (FFT / Lomb-Scargle Periodogram on HRV & RHR)
7. Classic Supervised Baselines (k-NN Similar-Day Finder, SVM/SVR, Naive Bayes)
8. Classic CS Graph Algorithms (PageRank + Louvain Community Detection)
9. Signal Processing (Butterworth, Savitzky-Golay, Hilbert Envelope, Welch PSD)
"""

import os
import sys
import json
import sqlite3
import warnings
from itertools import combinations
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
from scipy import signal, stats
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap
from sklearn.cluster import DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, silhouette_score
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DB_PATH = "/home/antigravity/health.db"
ART_DIR = "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/5dd66cd6-2fc4-4a48-a1f2-92582e7077bd"
os.makedirs(ART_DIR, exist_ok=True)
np.random.seed(42)

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#161922",
    "axes.edgecolor": "#2d3343",
    "axes.labelcolor": "#e2e8f0",
    "text.color": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#232838",
    "font.size": 9.5,
})


def load_daily_df():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    w = pd.read_sql(
        "SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, spo2_pct, "
        "skin_temp_c, respiratory_rate, day_strain, sleep_duration_min, deep_min, rem_min, "
        "sleep_efficiency_pct, sleep_consistency_pct FROM daily_whoop ORDER BY date",
        conn,
    )
    g = pd.read_sql(
        "SELECT date, steps, pixel_rhr, pixel_hrv_ms, pixel_resp_rate FROM daily_google",
        conn,
    )
    gar = pd.read_sql(
        "SELECT date, SUM(distance_km) AS run_km FROM activities "
        "WHERE source='garmin' AND activity_type='running' GROUP BY date",
        conn,
    )
    conn.close()
    df = w.merge(g, on="date", how="left").merge(gar, on="date", how="left")
    df["run_km"] = df["run_km"].fillna(0.0)
    df["sleep_hrs"] = df["sleep_duration_min"] / 60.0
    df["dt"] = pd.to_datetime(df["date"])
    return df.sort_values("dt").reset_index(drop=True)


def run_1_manifold(df):
    print("=" * 88)
    print("1. MANIFOLD LEARNING (PCA, t-SNE, Isomap) ON DAILY PHYSIOLOGY")
    print("=" * 88)
    feats = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate",
             "day_strain", "sleep_hrs", "deep_min", "rem_min", "sleep_efficiency_pct"]
    sub = df.dropna(subset=["recovery_score", "rhr_bpm", "hrv_rmssd_ms"]).copy().reset_index(drop=True)
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(sub[feats].values))

    pca = PCA(n_components=3, random_state=42)
    Z_pca = pca.fit_transform(X)
    evr = pca.explained_variance_ratio_
    print(f"  n={len(sub)} days | PCA explained variance: PC1={evr[0]*100:.1f}%, PC2={evr[1]*100:.1f}%, PC3={evr[2]*100:.1f}% (Total={evr.sum()*100:.1f}%)")
    # Print top loadings for PC1 & PC2
    l1 = sorted(zip(feats, pca.components_[0]), key=lambda x: abs(x[1]), reverse=True)[:4]
    l2 = sorted(zip(feats, pca.components_[1]), key=lambda x: abs(x[1]), reverse=True)[:4]
    print(f"  PC1 top drivers: {[(k, round(float(v), 2)) for k, v in l1]}")
    print(f"  PC2 top drivers: {[(k, round(float(v), 2)) for k, v in l2]}")

    Z_tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto").fit_transform(X)
    Z_iso = Isomap(n_neighbors=15, n_components=2).fit_transform(X)

    # Era labels
    def era_tag(d):
        if "2026-01-01" <= d <= "2026-02-15":
            return "Stressed Jan-Feb 2026"
        if "2026-09-01" <= d <= "2026-10-10":
            return "Peak Sep-Oct 2026"
        if d >= "2026-12-01":
            return "Dec 2026"
        return "Other History"

    sub["era"] = sub["date"].apply(era_tag)
    sub["pc1"], sub["pc2"] = Z_pca[:, 0], Z_pca[:, 1]
    sub["tsne1"], sub["tsne2"] = Z_tsne[:, 0], Z_tsne[:, 1]
    sub["iso1"], sub["iso2"] = Z_iso[:, 0], Z_iso[:, 1]

    for e in ["Peak Sep-Oct 2026", "Dec 2026", "Stressed Jan-Feb 2026"]:
        s = sub[sub["era"] == e]
        if len(s):
            print(f"  {e:22s} (n={len(s):2d}): PC1={s['pc1'].mean():+.2f}, PC2={s['pc2'].mean():+.2f} | Rec={s['recovery_score'].mean():.1f}%, RHR={s['rhr_bpm'].mean():.1f}, HRV={s['hrv_rmssd_ms'].mean():.1f}")
    return sub, X, feats


def run_2_clustering(sub, X):
    print("\n" + "=" * 88)
    print("2. DENSITY & HIERARCHICAL CLUSTERING (DBSCAN + Agglomerative Ward)")
    print("=" * 88)
    db = DBSCAN(eps=1.8, min_samples=12).fit(X)
    labels_db = db.labels_
    n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
    n_outliers = int((labels_db == -1).sum())
    print(f"  DBSCAN (eps=1.8, min_samples=12): {n_clusters_db} dense core cluster(s), {n_outliers} outlier days ({100*n_outliers/len(sub):.1f}%)")
    # Most recent outlier days
    out_df = sub[labels_db == -1].sort_values("date", ascending=False).head(5)
    print("  Most recent DBSCAN physiological outlier days:")
    for _, r in out_df.iterrows():
        print(f"    {r['date']}: Rec={r['recovery_score']:.0f}% | RHR={r['rhr_bpm']:.0f} | HRV={r['hrv_rmssd_ms']:.1f} | Strain={r['day_strain']:.1f} | Sleep={r['sleep_hrs']:.1f}h")

    # Agglomerative Ward k=2..5 best silhouette
    best_k, best_sil, best_lab = 2, -1.0, None
    for k in [2, 3, 4, 5]:
        lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
        sil = float(silhouette_score(X, lab))
        if sil > best_sil:
            best_sil, best_k, best_lab = sil, k, lab
    print(f"  Agglomerative (Ward) best k={best_k} (silhouette={best_sil:.3f}):")
    sub["agg_cluster"] = best_lab
    for c in range(best_k):
        g = sub[sub["agg_cluster"] == c]
        print(f"    Cluster {c} (n={len(g):3d}): Rec={g['recovery_score'].mean():.1f}% | RHR={g['rhr_bpm'].mean():.1f} | HRV={g['hrv_rmssd_ms'].mean():.1f} | Strain={g['day_strain'].mean():.1f} | Sleep={g['sleep_hrs'].mean():.1f}h")
    sub["db_outlier"] = (labels_db == -1).astype(int)
    return sub


def run_3_apriori(df):
    print("\n" + "=" * 88)
    print("3. ASSOCIATION RULE MINING (Apriori on 95,263 WHOOP Journal rows)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    j = pd.read_sql("SELECT date, question, answered_yes FROM whoop_journal WHERE answered_yes IN (0, 1)", conn)
    conn.close()

    # Keep questions answered >= 100 times with at least 5% yes rate
    stats_q = j.groupby("question")["answered_yes"].agg(["count", "mean"])
    keep_q = stats_q[(stats_q["count"] >= 100) & (stats_q["mean"] >= 0.05) & (stats_q["mean"] <= 0.90)].index.tolist()
    piv = j[j["question"].isin(keep_q)].pivot_table(index="date", columns="question", values="answered_yes", aggfunc="max").fillna(0)
    piv = piv.reset_index()

    # Match next-day recovery zone
    rec = df[["date", "recovery_score"]].copy()
    rec["prev_date"] = (pd.to_datetime(rec["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    m = piv.merge(rec[["prev_date", "recovery_score"]], left_on="date", right_on="prev_date", how="inner")
    m["is_yel_red"] = (m["recovery_score"] < 67.0).astype(int)
    m["is_green"] = (m["recovery_score"] >= 67.0).astype(int)
    base_yr = float(m["is_yel_red"].mean())
    base_gr = float(m["is_green"].mean())
    N = len(m)
    print(f"  Matched {N} journal-days x {len(keep_q)} habits | Base Yellow/Red rate={base_yr*100:.1f}%, Green rate={base_gr*100:.1f}%")

    # Short clean labels
    def clean_lbl(q):
        q = q.replace("?", "").replace("Have you ", "").replace("Did you ", "").replace("Consumed ", "")
        return q[:30].strip()

    # Compute 1-item and 2-item Apriori rules (min_support >= 5% -> >= N*0.05)
    min_sup = max(25, int(0.05 * N))
    Xmat = m[keep_q].values.astype(int)
    yr_v = m["is_yel_red"].values
    gr_v = m["is_green"].values

    rules_yr, rules_gr = [], []
    # Frequent 1-itemsets
    freq1 = [i for i in range(len(keep_q)) if Xmat[:, i].sum() >= min_sup]
    for i in freq1:
        cnt = int(Xmat[:, i].sum())
        c_yr = float(yr_v[Xmat[:, i] == 1].mean())
        c_gr = float(gr_v[Xmat[:, i] == 1].mean())
        rules_yr.append((clean_lbl(keep_q[i]), cnt, cnt / N, c_yr, c_yr / base_yr))
        rules_gr.append((clean_lbl(keep_q[i]), cnt, cnt / N, c_gr, c_gr / base_gr))

    # Frequent 2-itemsets
    for i, j_idx in combinations(freq1, 2):
        mask = (Xmat[:, i] == 1) & (Xmat[:, j_idx] == 1)
        cnt = int(mask.sum())
        if cnt < min_sup:
            continue
        c_yr = float(yr_v[mask].mean())
        c_gr = float(gr_v[mask].mean())
        name = f"{clean_lbl(keep_q[i])} + {clean_lbl(keep_q[j_idx])}"
        rules_yr.append((name, cnt, cnt / N, c_yr, c_yr / base_yr))
        rules_gr.append((name, cnt, cnt / N, c_gr, c_gr / base_gr))

    rules_yr.sort(key=lambda x: x[4], reverse=True)
    rules_gr.sort(key=lambda x: x[4], reverse=True)

    print("  Top 6 Apriori Rules -> YELLOW/RED Recovery (<67%):")
    for name, cnt, sup, conf, lift in rules_yr[:6]:
        print(f"    [{lift:.2f}x lift | {conf*100:.0f}% conf | n={cnt:3d}] {name}")
    print("  Top 6 Apriori Rules -> GREEN Recovery (>=67%):")
    for name, cnt, sup, conf, lift in rules_gr[:6]:
        print(f"    [{lift:.2f}x lift | {conf*100:.0f}% conf | n={cnt:3d}] {name}")
    return rules_yr[:8], rules_gr[:8]


def kalman_1d_gated(z, q=4.0, r=36.0, gate=30.0):
    """1D Random-Walk Kalman Filter with innovation gating to reject sensor compression lows."""
    n = len(z)
    x_est = np.zeros(n)
    p_est = np.zeros(n)
    x, p = float(z[0]), 25.0
    rejected = np.zeros(n, dtype=bool)
    for i in range(n):
        # Predict
        x_pred = x
        p_pred = p + q
        innov = z[i] - x_pred
        # Gate sudden downward compression drops (> gate mg/dL below filter state)
        if innov < -gate:
            rejected[i] = True
            x, p = x_pred, p_pred
        else:
            k = p_pred / (p_pred + r)
            x = x_pred + k * innov
            p = (1.0 - k) * p_pred
        x_est[i] = x
        p_est[i] = p
    return x_est, np.sqrt(p_est), rejected


def run_4_kalman():
    print("\n" + "=" * 88)
    print("4. CLASSICAL STATE ESTIMATION (Kalman Filter w/ Outlier Gating on Stelo CGM)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    rows = conn.execute(
        "SELECT value_num, raw_json FROM google_data_points WHERE data_type='blood-glucose' AND date >= '2026-12-13'"
    ).fetchall()
    conn.close()
    pts = []
    for val, rj in rows:
        d = json.loads(rj)
        st = d["bloodGlucose"]["sampleTime"]
        ts = st["physicalTime"] if isinstance(st, dict) else st
        ts_est = pd.to_datetime(ts, format="ISO8601", utc=True).tz_convert("America/New_York").tz_localize(None)
        pts.append((ts_est, float(val)))
    cgm = pd.DataFrame(pts, columns=["ts", "bg"]).sort_values("ts").reset_index(drop=True)
    x_est, sd_est, rej = kalman_1d_gated(cgm["bg"].values, q=8.0, r=36.0, gate=32.0)
    cgm["kf_bg"] = x_est
    cgm["kf_sd"] = sd_est
    cgm["rejected"] = rej
    print(f"  Processed n={len(cgm)} Stelo readings (Dec 13-16) | Raw SD={cgm['bg'].std():.2f} -> Kalman SD={cgm['kf_bg'].std():.2f} mg/dL")
    print(f"  Gated {int(rej.sum())} sudden compression-like drops:")
    for _, rr in cgm[cgm["rejected"]].iterrows():
        print(f"    {rr['ts'].strftime('%Y-%m-%d %H:%M')}: raw={rr['bg']:.0f} mg/dL vs Kalman latent={rr['kf_bg']:.1f} mg/dL")
    return cgm


def run_5_stl_sarimax(df):
    print("\n" + "=" * 88)
    print("5. CLASSICAL FORECASTING (STL Decomposition + SARIMAX on Daily WHOOP HRV)")
    print("=" * 88)
    s = df.set_index("dt")["hrv_rmssd_ms"].dropna().asfreq("D").interpolate(limit_direction="both")
    s_recent = s.iloc[-365:]
    stl = STL(s_recent, period=7, robust=True).fit()
    trend_var = float(np.var(stl.trend) / np.var(s_recent))
    seas_var = float(np.var(stl.seasonal) / np.var(s_recent))
    resid_var = float(np.var(stl.resid) / np.var(s_recent))
    print(f"  STL (365 days, period=7d): Trend={trend_var*100:.1f}%, Weekly Seasonality={seas_var*100:.1f}%, Residual={resid_var*100:.1f}% of HRV variance")
    # Weekly pattern by day of week
    dow_eff = stl.seasonal.groupby(stl.seasonal.index.dayofweek).mean()
    days_lbl = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    print("  Weekly HRV Seasonality (ms): " + ", ".join([f"{days_lbl[i]}={dow_eff.iloc[i]:+.1f}" for i in range(7)]))

    # SARIMAX(1,0,1)(1,0,1,7) 14-day holdout forecast
    tr, te = s_recent.iloc[:-14], s_recent.iloc[-14:]
    mod = SARIMAX(tr, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False)
    fit = mod.fit(disp=False)
    fc = fit.forecast(steps=14)
    mae_sar = float(mean_absolute_error(te, fc))
    mae_naive = float(mean_absolute_error(te, np.full(len(te), tr.iloc[-7:].mean())))
    print(f"  14-Day Holdout Forecast MAE: SARIMAX(1,0,1)(1,0,1,7)={mae_sar:.2f} ms vs 7d-Mean Baseline={mae_naive:.2f} ms")
    return s_recent, stl, te, fc


def run_6_fft_lomb(df):
    print("\n" + "=" * 88)
    print("6. FREQUENCY ANALYSIS (Lomb-Scargle Periodogram on HRV & RHR)")
    print("=" * 88)
    sub = df.dropna(subset=["hrv_rmssd_ms", "rhr_bpm"]).copy()
    t = (sub["dt"] - sub["dt"].min()).dt.total_seconds().values / 86400.0
    periods = np.linspace(3.0, 400.0, 2000)
    ang_freqs = 2.0 * np.pi / periods

    top_out = {}
    for col, lbl in [("hrv_rmssd_ms", "HRV"), ("rhr_bpm", "RHR")]:
        y = sub[col].values - sub[col].mean()
        pgram = signal.lombscargle(t, y, ang_freqs, normalize=True)
        # Find top 3 distinct peaks
        peaks, _ = signal.find_peaks(pgram, distance=20)
        top_idx = peaks[np.argsort(pgram[peaks])[::-1][:4]]
        top_p = [(round(float(periods[i]), 1), round(float(pgram[i]), 3)) for i in top_idx]
        top_out[lbl] = (periods, pgram, top_p)
        print(f"  {lbl} dominant cycles (period days, normalized power): {top_p}")
    return top_out


def run_7_classic_baselines(df):
    print("\n" + "=" * 88)
    print("7. CLASSIC SUPERVISED BASELINES (k-NN Similar-Day Finder, SVM/SVR, Naive Bayes)")
    print("=" * 88)
    feats = ["rhr_bpm", "hrv_rmssd_ms", "respiratory_rate", "sleep_hrs", "day_strain"]
    d = df.dropna(subset=feats + ["recovery_zone", "recovery_score"]).copy().reset_index(drop=True)
    d["next_hrv"] = d["hrv_rmssd_ms"].shift(-1)
    d = d.dropna(subset=["next_hrv"]).reset_index(drop=True)

    # Classification: Predict today's recovery_zone from non-recovery vitals (time-series split)
    zone_map = {"red": 0, "yellow": 1, "green": 2}
    y_cls = d["recovery_zone"].str.lower().map(zone_map).fillna(1).astype(int).values
    X = d[feats].values
    y_reg = d["next_hrv"].values

    tscv = TimeSeriesSplit(n_splits=5)
    cls_res = {}
    for name, mod in [
        ("k-NN (k=15)", KNeighborsClassifier(n_neighbors=15)),
        ("RBF SVM (SVC)", SVC(C=2.0, kernel="rbf", random_state=42)),
        ("Gaussian Naive Bayes", GaussianNB()),
    ]:
        accs, f1s = [], []
        for tr, te in tscv.split(X):
            sc = StandardScaler()
            m = mod.fit(sc.fit_transform(X[tr]), y_cls[tr])
            p = m.predict(sc.transform(X[te]))
            accs.append(accuracy_score(y_cls[te], p))
            f1s.append(f1_score(y_cls[te], p, average="macro", zero_division=0))
        cls_res[name] = (float(np.mean(accs)), float(np.mean(f1s)))
        print(f"  [Zone Classifier] {name:22s}: Acc={np.mean(accs)*100:.1f}% | Macro-F1={np.mean(f1s):.3f}")

    reg_res = {}
    for name, mod in [
        ("k-NN Reg (k=15)", KNeighborsRegressor(n_neighbors=15)),
        ("RBF SVR", SVR(C=5.0, epsilon=1.0)),
    ]:
        maes = []
        for tr, te in tscv.split(X):
            sc = StandardScaler()
            m = mod.fit(sc.fit_transform(X[tr]), y_reg[tr])
            maes.append(mean_absolute_error(y_reg[te], m.predict(sc.transform(X[te]))))
        reg_res[name] = float(np.mean(maes))
        print(f"  [Next-Day HRV]    {name:22s}: MAE={np.mean(maes):.2f} ms")

    # k-NN "5 Most Similar Past Days" to 2026-12-19
    sc_all = StandardScaler().fit(X)
    X_all = sc_all.transform(X)
    tgt_idx = d.index[d["date"] == "2026-12-18"].tolist()
    if not tgt_idx:
        tgt_idx = [len(d) - 1]
    ti = tgt_idx[-1]
    nn = NearestNeighbors(n_neighbors=6).fit(X_all[:-7])
    dists, idxs = nn.kneighbors(X_all[ti:ti+1])
    print(f"  k-NN 5 Most Similar Historical Days to {d.loc[ti,'date']} (Rec={d.loc[ti,'recovery_score']:.0f}%, RHR={d.loc[ti,'rhr_bpm']:.0f}, HRV={d.loc[ti,'hrv_rmssd_ms']:.1f}):")
    for dist, idx in zip(dists[0][:5], idxs[0][:5]):
        r = d.loc[idx]
        print(f"    {r['date']} (d={dist:.2f}): Rec={r['recovery_score']:.0f}% | RHR={r['rhr_bpm']:.0f} | HRV={r['hrv_rmssd_ms']:.1f} | Next HRV={r['next_hrv']:.1f} ms")
    return cls_res, reg_res


def run_8_graph_pagerank_louvain(df):
    print("\n" + "=" * 88)
    print("8. CLASSIC CS GRAPH ALGORITHMS (PageRank + Louvain Community Detection)")
    print("=" * 88)
    cols = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "spo2_pct", "respiratory_rate",
            "day_strain", "sleep_hrs", "deep_min", "rem_min", "sleep_efficiency_pct",
            "steps", "pixel_rhr", "pixel_hrv_ms"]
    sub = df[cols].dropna(thresh=8)
    corr = sub.corr().abs().fillna(0.0)
    G = nx.Graph()
    for c in cols:
        G.add_node(c)
    for i, c1 in enumerate(cols):
        for c2 in cols[i+1:]:
            w = float(corr.loc[c1, c2])
            if w >= 0.15:
                G.add_edge(c1, c2, weight=w)
    pr = nx.pagerank(G, weight="weight")
    comms = list(nx.community.louvain_communities(G, weight="weight", seed=42))
    print("  Top 5 Most Central Metrics (Weighted PageRank):")
    for k, v in sorted(pr.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"    {k:22s}: {v:.4f}")
    print(f"  Louvain Detected {len(comms)} Tightly Coupled Communities:")
    for ci, cm in enumerate(comms):
        print(f"    Community {ci}: {sorted(list(cm))}")
    return G, pr, comms


def run_9_signal_processing():
    print("\n" + "=" * 88)
    print("9. SIGNAL PROCESSING (Butterworth, Savitzky-Golay, Hilbert Envelope, Welch PSD)")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    hr = pd.read_sql(
        "SELECT ts_est, bpm FROM pixel_hr_2s WHERE date_est='2026-12-19' ORDER BY ts_est",
        conn,
    )
    conn.close()
    hr["ts"] = pd.to_datetime(hr["ts_est"], format="ISO8601")
    # Resample to uniform 10-second grid (fs = 0.1 Hz) for clean DSP
    s = hr.set_index("ts")["bpm"].resample("10s").mean().interpolate(limit_direction="both")
    x = s.values
    fs = 0.1  # Hz (1 sample per 10 sec)

    # 1. Butterworth low-pass (cutoff = 0.002 Hz -> ~8.3 min smoothing)
    b, a = signal.butter(3, 0.002 / (0.5 * fs), btype="low")
    x_butter = signal.filtfilt(b, a, x)

    # 2. Savitzky-Golay filter (window ~10 min = 61 samples, polyorder 3)
    x_savgol = signal.savgol_filter(x, window_length=61, polyorder=3)

    # 3. Hilbert Envelope on detrended band-passed (1-15 min oscillations)
    b_bp, a_bp = signal.butter(2, [0.0005 / (0.5 * fs), 0.02 / (0.5 * fs)], btype="band")
    x_bp = signal.filtfilt(b_bp, a_bp, x - np.mean(x))
    hilb_env = np.abs(signal.hilbert(x_bp))

    # 4. Welch Power Spectral Density
    freqs, psd = signal.welch(x - np.mean(x), fs=fs, nperseg=min(512, len(x)//2))
    # Band powers (mHz)
    vlf = np.trapezoid(psd[(freqs >= 0.0001) & (freqs < 0.001)], freqs[(freqs >= 0.0001) & (freqs < 0.001)])
    lf = np.trapezoid(psd[(freqs >= 0.001) & (freqs < 0.01)], freqs[(freqs >= 0.001) & (freqs < 0.01)])
    hf = np.trapezoid(psd[(freqs >= 0.01) & (freqs <= 0.05)], freqs[(freqs >= 0.01) & (freqs <= 0.05)])

    print(f"  Uniform 10s grid for Sat Dec 19: n={len(x)} samples (fs=0.1 Hz)")
    print(f"  Raw SD={np.std(x):.2f} | Butterworth LP SD={np.std(x_butter):.2f} | Savitzky-Golay SD={np.std(x_savgol):.2f} bpm")
    print(f"  Peak Hilbert Autonomic Envelope: {hilb_env.max():.1f} bpm (during 13:13 run) | Overnight mean: {hilb_env[:2160].mean():.2f} bpm")
    print(f"  Welch PSD Band Power: VLF(>16m)={vlf:.1f} | LF(1.6-16m)={lf:.1f} | HF(20s-1.6m)={hf:.1f} bpm^2")
    return s.index, x, x_butter, x_savgol, hilb_env, freqs, psd


def main():
    df = load_daily_df()
    sub, X, feats = run_1_manifold(df)
    sub = run_2_clustering(sub, X)
    rules_yr, rules_gr = run_3_apriori(df)
    cgm_kf = run_4_kalman()
    s_rec, stl, te_sar, fc_sar = run_5_stl_sarimax(df)
    lomb_out = run_6_fft_lomb(df)
    cls_res, reg_res = run_7_classic_baselines(df)
    G, pr, comms = run_8_graph_pagerank_louvain(df)
    t_dsp, x_raw, x_but, x_sg, h_env, freqs, psd = run_9_signal_processing()

    # FIGURE 1: Manifold (PCA + t-SNE) + DBSCAN Outliers + Louvain/PageRank Graph
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    era_colors = {"Other History": "#475569", "Stressed Jan-Feb 2026": "#f472b6", "Peak Sep-Oct 2026": "#34d399", "Dec 2026": "#38bdf8"}
    for ax, xcol, ycol, title in [(axes[0], "pc1", "pc2", "1. PCA Manifold (Eras)"), (axes[1], "tsne1", "tsne2", "1-2. t-SNE + DBSCAN Outliers")]:
        for e, col in era_colors.items():
            s = sub[sub["era"] == e]
            ax.scatter(s[xcol], s[ycol], c=col, s=16 if e == "Other History" else 34, alpha=0.45 if e == "Other History" else 0.92, label=e)
        if "t-SNE" in title:
            out = sub[sub["db_outlier"] == 1]
            ax.scatter(out[xcol], out[ycol], facecolors="none", edgecolors="#fbbf24", s=55, linewidths=0.9, label=f"DBSCAN Outlier ({len(out)})")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=7.2, loc="best", frameon=True, facecolor="#1e293b", edgecolor="#334155")
        ax.grid(alpha=0.25)

    ax = axes[2]
    pos = nx.spring_layout(G, weight="weight", seed=42)
    comm_cols = ["#38bdf8", "#34d399", "#f472b6", "#fbbf24", "#a78bfa"]
    node_c = []
    for n in G.nodes():
        for ci, cm in enumerate(comms):
            if n in cm:
                node_c.append(comm_cols[ci % len(comm_cols)])
                break
    sizes = [pr[n] * 9500 for n in G.nodes()]
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.35, edge_color="#94a3b8")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_c, node_size=sizes, edgecolors="#0f1117", linewidths=1.0)
    short_lbl = {n: n.replace("_score", "").replace("_rmssd_ms", "").replace("_efficiency_pct", "_eff").replace("_duration", "") for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels=short_lbl, ax=ax, font_size=7.0, font_color="#e2e8f0")
    ax.set_title("8. PageRank & Louvain Communities", fontweight="bold")
    ax.axis("off")

    plt.tight_layout()
    p1 = os.path.join(ART_DIR, "classic_1_manifold_cluster_graph.png")
    plt.savefig(p1, dpi=160, bbox_inches="tight")
    plt.close()

    # FIGURE 2: Apriori + STL + Lomb-Scargle + Classic Baselines
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    # Apriori lift
    ax = axes[0, 0]
    top_yr = rules_yr[:6][::-1]
    ax.barh([r[0][:30] for r in top_yr], [r[4] for r in top_yr], color="#f472b6", height=0.58)
    ax.axvline(1.0, color="#94a3b8", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Lift vs. Baseline Yellow/Red Rate")
    ax.set_title("3. Apriori Journal Rules → Yellow/Red Recovery", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # STL Trend + 14d SARIMAX Forecast
    ax = axes[0, 1]
    ax.plot(s_rec.index[-90:], s_rec.iloc[-90:], color="#64748b", alpha=0.65, label="Daily HRV")
    ax.plot(stl.trend.index[-90:], stl.trend.iloc[-90:], color="#38bdf8", linewidth=2.2, label="STL Trend")
    ax.plot(fc_sar.index, fc_sar.values, color="#34d399", linewidth=2.3, linestyle="--", label="SARIMAX 14d Forecast")
    ax.set_title("5. STL Decomposition + SARIMAX HRV Forecast", fontweight="bold")
    ax.set_ylabel("HRV (ms)")
    ax.legend(fontsize=8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    # Lomb-Scargle
    ax = axes[1, 0]
    p_h, pg_h, _ = lomb_out["HRV"]
    p_r, pg_r, _ = lomb_out["RHR"]
    ax.plot(p_h, pg_h, color="#34d399", linewidth=1.7, label="HRV Cycles")
    ax.plot(p_r, pg_r, color="#f472b6", linewidth=1.5, alpha=0.85, label="RHR Cycles")
    ax.set_xlim(3, 120)
    ax.set_xlabel("Cycle Period (days)")
    ax.set_ylabel("Normalized Power")
    ax.set_title("6. Lomb-Scargle Periodogram (Hidden Cycles)", fontweight="bold")
    ax.legend(fontsize=8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    # Classic Baselines Accuracy
    ax = axes[1, 1]
    bnames = list(cls_res.keys())
    baccs = [cls_res[n][0] * 100 for n in bnames]
    bars = ax.bar(bnames, baccs, color=["#38bdf8", "#34d399", "#fbbf24"], width=0.52)
    for b, v in zip(bars, baccs):
        ax.text(b.get_x() + b.get_width()/2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold")
    ax.set_ylim(0, 100)
    ax.set_ylabel("5-Fold Time-Series CV Accuracy (%)")
    ax.set_title("7. Classic Baselines (Recovery Zone)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    p2 = os.path.join(ART_DIR, "classic_2_apriori_knn_stl_fft.png")
    plt.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close()

    # FIGURE 3: Kalman Filter CGM + Signal Processing (Dec 19 2s HR) + Welch PSD
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    ax = axes[0]
    ax.plot(cgm_kf["ts"], cgm_kf["bg"], color="#64748b", alpha=0.55, linewidth=1.2, label="Raw Stelo CGM")
    ax.plot(cgm_kf["ts"], cgm_kf["kf_bg"], color="#34d399", linewidth=1.8, label="Kalman Filtered")
    rej = cgm_kf[cgm_kf["rejected"]]
    if len(rej):
        ax.scatter(rej["ts"], rej["bg"], color="#f472b6", s=30, zorder=5, label=f"Gated Dips ({len(rej)})")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_title("4. Kalman Filter w/ Outlier Gating (Stelo)", fontweight="bold")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.legend(fontsize=8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(t_dsp, x_raw, color="#64748b", alpha=0.35, linewidth=0.9, label="Raw 10s HR")
    ax.plot(t_dsp, x_but, color="#38bdf8", linewidth=1.7, label="Butterworth LP")
    ax.plot(t_dsp, x_sg, color="#fbbf24", linewidth=1.3, alpha=0.85, label="Savitzky-Golay")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title("9. DSP Filters on Dec 19 Pixel HR", fontweight="bold")
    ax.set_ylabel("Heart Rate (bpm)")
    ax.legend(fontsize=8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    ax = axes[2]
    mask_f = freqs > 0
    ax.semilogy(freqs[mask_f] * 1000.0, psd[mask_f], color="#a78bfa", linewidth=2.0, label="Welch PSD")
    ax.axvline(1.0, color="#34d399", linestyle=":", linewidth=1.1, label="VLF/LF (1 mHz = 16.7m)")
    ax.axvline(10.0, color="#fbbf24", linestyle=":", linewidth=1.1, label="LF/HF (10 mHz = 1.7m)")
    ax.set_xlabel("Frequency (mHz)")
    ax.set_ylabel("Power Spectral Density (bpm²/Hz)")
    ax.set_title("9. Welch PSD on Dec 19 Pixel HR", fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    p3 = os.path.join(ART_DIR, "classic_3_kalman_and_dsp.png")
    plt.savefig(p3, dpi=160, bbox_inches="tight")
    plt.close()

    print(f"\nSaved plots:\n  {p1}\n  {p2}\n  {p3}")


if __name__ == "__main__":
    main()
