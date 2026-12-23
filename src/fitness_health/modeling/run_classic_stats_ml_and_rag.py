#!/usr/bin/env python3
"""
Classic Statistical, ML, Outlier & Semantic RAG Suite
=====================================================
1. Mixed-Effects (Hierarchical Linear) Model (statsmodels MixedLM) across Era/Quarter blocks
2. Regularization & Boosting (LassoCV, ElasticNetCV, LightGBM, HistGradientBoosting)
3. Nonparametric & Experimental Tests (Permutation, Kruskal-Wallis, ANOVA, Power Analysis)
4. Classic Outlier Detectors (Isolation Forest + Local Outlier Factor)
5. Semantic Search / RAG over nutrition_logs, whoop_journal & life_events
"""
from fitness_health.config import get_artifact_dir, get_db_path, get_settings

import os
import sqlite3
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV, ElasticNetCV
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import statsmodels.formula.api as smf
from statsmodels.stats.power import TTestIndPower

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DB_PATH = get_db_path()
ART_DIR = get_artifact_dir("modeling", "run_classic_stats_ml_and_rag")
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


def load_panel():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    w = pd.read_sql(
        "SELECT date, recovery_score, recovery_zone, rhr_bpm, hrv_rmssd_ms, "
        "respiratory_rate, day_strain, sleep_duration_min, deep_min, rem_min, "
        "sleep_efficiency_pct, sleep_consistency_pct FROM daily_whoop ORDER BY date",
        conn,
    )
    g = pd.read_sql(
        "SELECT date, steps, pixel_rhr, pixel_hrv_ms FROM daily_google",
        conn,
    )
    conn.close()
    df = w.merge(g, on="date", how="left")
    df["dt"] = pd.to_datetime(df["date"])
    df["sleep_hrs"] = df["sleep_duration_min"] / 60.0
    df["year_q"] = df["dt"].dt.to_period("Q").astype(str)
    df["dow"] = df["dt"].dt.day_name()
    df["next_hrv"] = df["hrv_rmssd_ms"].shift(-1)
    df["next_rhr"] = df["rhr_bpm"].shift(-1)
    df["next_rec"] = df["recovery_score"].shift(-1)
    df["strain_3d"] = df["day_strain"].rolling(3, min_periods=1).sum()
    return df.sort_values("dt").reset_index(drop=True)


def run_1_mixed_effects(df):
    print("=" * 88)
    print("1. MIXED-EFFECTS (HIERARCHICAL LINEAR) MODEL (Random Intercept by Year-Quarter)")
    print("=" * 88)
    sub = df.dropna(subset=["next_hrv", "hrv_rmssd_ms", "rhr_bpm", "sleep_hrs", "day_strain", "deep_min", "rem_min"]).copy()
    for c in ["hrv_rmssd_ms", "rhr_bpm", "sleep_hrs", "day_strain", "deep_min", "rem_min"]:
        sub[f"{c}_z"] = (sub[c] - sub[c].mean()) / sub[c].std()

    md = smf.mixedlm(
        "next_hrv ~ hrv_rmssd_ms_z + rhr_bpm_z + sleep_hrs_z + day_strain_z + deep_min_z + rem_min_z",
        data=sub,
        groups=sub["year_q"],
    )
    mdf = md.fit(reml=False)
    print(f"  n={len(sub)} days across {sub['year_q'].nunique()} Year-Quarter random-effect blocks")
    for k in ["hrv_rmssd_ms_z", "rhr_bpm_z", "sleep_hrs_z", "day_strain_z", "deep_min_z", "rem_min_z"]:
        print(f"    Fixed effect {k:16s}: coef={mdf.params[k]:+6.2f} ms per +1 SD | p={mdf.pvalues[k]:.3g}")
    # Random intercept variance (ICC)
    var_re = float(mdf.cov_re.iloc[0, 0])
    var_resid = float(mdf.scale)
    icc = var_re / (var_re + var_resid)
    print(f"  Random-Intercept Variance={var_re:.2f} | Residual Variance={var_resid:.2f} | ICC={icc:.3f} ({icc*100:.1f}% variance between quarters)")
    return mdf


def run_2_lasso_enet_lgbm(df):
    print("\n" + "=" * 88)
    print("2. REGULARIZATION & BOOSTING (LassoCV, ElasticNetCV, LightGBM, HistGBT)")
    print("=" * 88)
    feats = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate",
             "day_strain", "strain_3d", "sleep_hrs", "deep_min", "rem_min",
             "sleep_efficiency_pct", "sleep_consistency_pct", "steps", "pixel_rhr"]
    sub = df.dropna(subset=["next_hrv", "recovery_score", "rhr_bpm", "hrv_rmssd_ms"]).copy().reset_index(drop=True)
    X_raw = sub[feats].values
    y = sub["next_hrv"].values

    tscv = TimeSeriesSplit(n_splits=5)
    models = {
        "LassoCV (L1)": lambda: LassoCV(cv=5, random_state=42, max_iter=5000),
        "ElasticNetCV (L1+L2)": lambda: ElasticNetCV(cv=5, l1_ratio=[0.2, 0.5, 0.8], random_state=42, max_iter=5000),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, num_leaves=15, random_state=42, verbose=-1),
        "HistGradientBoosting": lambda: HistGradientBoostingRegressor(max_iter=120, learning_rate=0.04, max_leaf_nodes=15, random_state=42),
    }

    res = {}
    for name, fn in models.items():
        maes, r2s = [], []
        for tr, te in tscv.split(X_raw):
            imp, sc = SimpleImputer(strategy="median"), StandardScaler()
            X_tr = sc.fit_transform(imp.fit_transform(X_raw[tr]))
            X_te = sc.transform(imp.transform(X_raw[te]))
            m = fn().fit(X_tr, y[tr])
            p = m.predict(X_te)
            maes.append(mean_absolute_error(y[te], p))
            r2s.append(r2_score(y[te], p))
        res[name] = (float(np.mean(maes)), float(np.mean(r2s)))
        print(f"  {name:22s}: 5-Fold Time-Series CV MAE={np.mean(maes):.2f} ms | R2={np.mean(r2s):+.3f}")

    # Strict Lasso feature selection on full data
    imp, sc = SimpleImputer(strategy="median"), StandardScaler()
    X_all = sc.fit_transform(imp.fit_transform(X_raw))
    las = LassoCV(cv=5, random_state=42, max_iter=5000).fit(X_all, y)
    kept = [(f, round(float(c), 2)) for f, c in zip(feats, las.coef_) if abs(c) > 0.01]
    dropped = [f for f, c in zip(feats, las.coef_) if abs(c) <= 0.01]
    print(f"  LassoCV Selected ({len(kept)}/{len(feats)}, alpha={las.alpha_:.3f}): {sorted(kept, key=lambda x: abs(x[1]), reverse=True)}")
    print(f"  LassoCV Zeroed Out: {dropped}")

    # LightGBM top importances
    lgbm_f = lgb.LGBMRegressor(n_estimators=120, learning_rate=0.04, num_leaves=15, random_state=42, verbose=-1).fit(X_all, y)
    imp_df = sorted(zip(feats, lgbm_f.feature_importances_), key=lambda x: x[1], reverse=True)[:5]
    print(f"  LightGBM Top 5 Features (split count): {imp_df}")
    return res


def perm_test(a, b, n_perm=5000):
    obs = float(np.mean(a) - np.mean(b))
    pool = np.concatenate([a, b])
    na = len(a)
    cnt = 0
    for _ in range(n_perm):
        np.random.shuffle(pool)
        if abs(np.mean(pool[:na]) - np.mean(pool[na:])) >= abs(obs):
            cnt += 1
    return obs, (cnt + 1) / (n_perm + 1)


def run_3_nonparam_and_power(df):
    print("\n" + "=" * 88)
    print("3. NONPARAMETRIC, PERMUTATION & STATISTICAL POWER TESTS")
    print("=" * 88)
    # 3a. Day-of-week ANOVA & Kruskal-Wallis on Recovery Score
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    groups = [df.loc[df["dow"] == d, "recovery_score"].dropna().values for d in dow_order]
    f_stat, p_anova = stats.f_oneway(*groups)
    kw_stat, p_kw = stats.kruskal(*groups)
    print(f"  Day-of-Week Recovery Score: ANOVA F={f_stat:.2f} (p={p_anova:.3g}) | Kruskal-Wallis H={kw_stat:.2f} (p={p_kw:.3g})")
    dow_means = ", ".join([f"{d[:3]}={g.mean():.1f}%" for d, g in zip(dow_order, groups)])
    print(f"    Means: {dow_means}")

    # 3b. Permutation Tests + 80% Power Analysis on Key WHOOP Journal Habits
    conn = sqlite3.connect(DB_PATH, timeout=30)
    j = pd.read_sql("SELECT date, question, answered_yes FROM whoop_journal WHERE answered_yes IN (0, 1)", conn)
    conn.close()
    rec = df[["date", "recovery_score", "hrv_rmssd_ms"]].copy()
    rec["prev_date"] = (pd.to_datetime(rec["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")

    target_qs = [
        "Took a magnesium supplement?",
        "Have any alcoholic drinks?",
        "Took creatine?",
        "Walked after a meal?",
        "Viewed a screen device in bed?",
        "Worked late?",
    ]
    power_tool = TTestIndPower()
    pwr_rows = []
    print("\n  Habit Permutation Tests (Next-Day HRV, 5,000 perms) & Days Needed for 80% Power:")
    for q in target_qs:
        sub_j = j[j["question"] == q].drop_duplicates("date")
        m = sub_j.merge(rec[["prev_date", "hrv_rmssd_ms", "recovery_score"]], left_on="date", right_on="prev_date", how="inner")
        a = m.loc[m["answered_yes"] == 1, "hrv_rmssd_ms"].dropna().values
        b = m.loc[m["answered_yes"] == 0, "hrv_rmssd_ms"].dropna().values
        if len(a) < 10 or len(b) < 10:
            continue
        diff, p_perm = perm_test(a, b, n_perm=5000)
        pooled_sd = float(np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2)))
        cohen_d = abs(diff) / pooled_sd if pooled_sd > 0 else 0.0
        n_80 = int(np.ceil(power_tool.solve_power(effect_size=max(cohen_d, 0.05), alpha=0.05, power=0.80, alternative="two-sided"))) if cohen_d >= 0.05 else 9999
        print(f"    {q:33s} | n={len(a):3d}Y/{len(b):3d}N | ΔHRV={diff:+5.2f} ms | perm p={p_perm:.4f} | d={cohen_d:.2f} | N/grp for 80% pwr={n_80}")
        pwr_rows.append((q.replace("?", "")[:24], diff, p_perm, cohen_d, n_80))
    return pwr_rows


def run_4_outliers(df):
    print("\n" + "=" * 88)
    print("4. CLASSIC OUTLIER DETECTORS (Isolation Forest + Local Outlier Factor)")
    print("=" * 88)
    feats = ["recovery_score", "rhr_bpm", "hrv_rmssd_ms", "respiratory_rate", "day_strain", "sleep_hrs"]
    sub = df.dropna(subset=feats).copy().reset_index(drop=True)
    X = StandardScaler().fit_transform(sub[feats].values)

    iso = IsolationForest(contamination=0.03, random_state=42)
    sub["iso_flag"] = (iso.fit_predict(X) == -1).astype(int)
    sub["iso_score"] = -iso.score_samples(X)

    lof = LocalOutlierFactor(n_neighbors=25, contamination=0.03)
    sub["lof_flag"] = (lof.fit_predict(X) == -1).astype(int)
    sub["lof_score"] = -lof.negative_outlier_factor_

    both = sub[(sub["iso_flag"] == 1) & (sub["lof_flag"] == 1)].sort_values("iso_score", ascending=False)
    print(f"  n={len(sub)} days | IsoForest flagged {sub['iso_flag'].sum()} | LOF flagged {sub['lof_flag'].sum()} | Consensus (Both)={len(both)}")
    print("  Top 6 Consensus Anomaly Days:")
    for _, r in both.head(6).iterrows():
        print(f"    {r['date']}: Rec={r['recovery_score']:.0f}% | RHR={r['rhr_bpm']:.0f} | HRV={r['hrv_rmssd_ms']:.1f} | Strain={r['day_strain']:.1f} | Sleep={r['sleep_hrs']:.1f}h")
    return sub


def run_5_semantic_rag():
    print("\n" + "=" * 88)
    print("5. SEMANTIC SEARCH / RAG OVER nutrition_logs, whoop_journal & life_events")
    print("=" * 88)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    nuts = pd.read_sql("SELECT date, meal_name, calories, carbs_g, protein_g, fat_g FROM nutrition_logs WHERE date >= '2025-05-01' AND meal_name IS NOT NULL", conn)
    jnotes = pd.read_sql("SELECT date, question, notes FROM whoop_journal WHERE notes IS NOT NULL AND length(trim(notes)) > 3", conn)
    levs = pd.read_sql("SELECT date, category, title, notes FROM life_events", conn)
    conn.close()

    docs = []
    # Aggregate meals per day for richer retrieval
    for d, grp in nuts.groupby("date"):
        items = ", ".join([str(x).split("] ")[-1][:40] for x in grp["meal_name"].head(6)])
        docs.append((d, "nutrition", f"[{d} meals] {items} | {grp['calories'].sum():.0f} kcal, {grp['carbs_g'].sum():.0f}g C"))
    for _, r in jnotes.iterrows():
        docs.append((r["date"], "journal_note", f"[{r['date']} journal] {r['question']} -> {r['notes']}"))
    for _, r in levs.iterrows():
        docs.append((r["date"], "life_event", f"[{r['date']} event: {r['category']}] {r['title']} — {r['notes'] or ''}"))

    texts = [t for _, _, t in docs]
    print(f"  Indexed {len(docs)} documents ({len(nuts['date'].unique())} meal-days, {len(jnotes)} journal notes, {len(levs)} life events)")

    # Use dense TF-IDF + LSA semantic embeddings (fast, zero-network, deterministic)
    engine = "TF-IDF + LSA (64-dim dense semantic vectors)"
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, stop_words="english", max_features=4000)
    X_tfidf = vec.fit_transform(texts)
    n_comp = min(64, X_tfidf.shape[1] - 1, X_tfidf.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    embs = svd.fit_transform(X_tfidf)

    queries = [
        "high carb rice pasta noodles dinner",
        "vaccine turkey trip sick stressed",
        "protein yogurt eggs avocado breakfast",
    ]
    print(f"  Embedding Engine: {engine}")
    for q in queries:
        qv = svd.transform(vec.transform([q]))
        sims = cosine_similarity(qv, embs)[0]
        top3 = np.argsort(sims)[::-1][:3]
        print(f"\n  Query: \"{q}\"")
        for idx in top3:
            d, src, txt = docs[idx]
            print(f"    [{sims[idx]:.3f} | {src:12s}] {txt[:110]}")


def main():
    df = load_panel()
    run_1_mixed_effects(df)
    ml_res = run_2_lasso_enet_lgbm(df)
    pwr_rows = run_3_nonparam_and_power(df)
    out_df = run_4_outliers(df)
    run_5_semantic_rag()

    # 3-panel summary chart
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: ML Boosting / Regularization MAE
    ax = axes[0]
    mnames = list(ml_res.keys())
    maes = [ml_res[k][0] for k in mnames]
    bars = ax.bar([n.replace(" (", "\n(") for n in mnames], maes, color=["#38bdf8", "#a78bfa", "#34d399", "#fbbf24"], width=0.55)
    for b, v in zip(bars, maes):
        ax.text(b.get_x() + b.get_width()/2, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=8.5)
    ax.set_ylabel("5-Fold Time-Series CV MAE (ms)")
    ax.set_title("2. Lasso / ElasticNet / LightGBM (Next HRV)", fontweight="bold")
    ax.set_ylim(0, max(maes) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Habit Effect Sizes (ΔHRV ms)
    ax = axes[1]
    if pwr_rows:
        pr_s = sorted(pwr_rows, key=lambda x: x[1])
        cols_b = ["#f472b6" if x[1] < 0 else "#34d399" for x in pr_s]
        ax.barh([x[0] for x in pr_s], [x[1] for x in pr_s], color=cols_b, height=0.55)
        ax.axvline(0, color="#94a3b8", linewidth=1.1)
        for i, x in enumerate(pr_s):
            ax.text(x[1] + (0.15 if x[1] >= 0 else -0.15), i, f"{x[1]:+.1f} (p={x[2]:.3f})",
                    va="center", ha="left" if x[1] >= 0 else "right", fontsize=7.8)
    ax.set_xlabel("Next-Day ΔHRV (ms, Permutation Test)")
    ax.set_title("3. Habit Permutation Effects (5k Perms)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    # Panel 3: Isolation Forest vs LOF Outlier Map
    ax = axes[2]
    norm = out_df[(out_df["iso_flag"] == 0) & (out_df["lof_flag"] == 0)]
    only_one = out_df[(out_df["iso_flag"] ^ out_df["lof_flag"]) == 1]
    both = out_df[(out_df["iso_flag"] == 1) & (out_df["lof_flag"] == 1)]
    ax.scatter(norm["rhr_bpm"], norm["hrv_rmssd_ms"], c="#475569", s=16, alpha=0.45, label=f"Normal ({len(norm)})")
    ax.scatter(only_one["rhr_bpm"], only_one["hrv_rmssd_ms"], c="#fbbf24", s=34, alpha=0.85, label=f"Single Detector ({len(only_one)})")
    ax.scatter(both["rhr_bpm"], both["hrv_rmssd_ms"], c="#f472b6", s=58, edgecolors="#ffffff", linewidths=0.8, label=f"Consensus Outlier ({len(both)})")
    ax.set_xlabel("RHR (bpm)")
    ax.set_ylabel("HRV (ms)")
    ax.set_title("4. Isolation Forest & LOF Outliers", fontweight="bold")
    ax.legend(fontsize=8, frameon=True, facecolor="#1e293b", edgecolor="#334155")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_p = os.path.join(ART_DIR, "classic_stats_ml_outliers.png")
    plt.savefig(out_p, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot: {out_p}")


if __name__ == "__main__":
    main()
